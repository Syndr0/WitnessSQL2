"""WitnessSynth: a small database on which the current query and one localized edit of it disagree.

DeltaRepair passes the edit's site query (rows the edited clause treats differently). Two sources:
  d0   real rows sliced from the database, seeded by the site query, closed under foreign keys;
  smt  bounded symbolic search (symbolic.py) over the tables both versions read.
Every witness is confirmed by executing both versions in SQLite and is then minimized by row deletion
(SQLDriller-style, foreign-key closed). An unsat SMT search without approximations is a bounded proof
that the edit does not change the result set.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import z3
from sqlglot import exp as E

from . import db
from .delta import aliases_in
from .sqlnorm import Unsupported, alias_of, sources, sql, tables_used
from .symbolic import Encoder, differ


@dataclass
class Witness:
    source: str
    rows: dict              # table -> [row dict]
    out_a: list
    out_b: list
    site_rows: list = field(default_factory=list)


@dataclass
class Result:
    status: str             # witness | equivalent | none | invalid
    witness: Witness | None = None
    notes: list = field(default_factory=list)
    ms: int = 0


@dataclass
class Config:
    use_d0: bool = True
    use_smt: bool = True
    d0_seed_rows: int = 20
    d0_slice_cap: int = 80
    smt_bounds: tuple = (1, 2, 3)
    smt_rlimit: int = 30_000_000      # deterministic Z3 resource budget per check (reproducible runs)
    cegis_rounds: int = 3
    safety_s: float = 600.0            # wall-clock backstop only; the real budgets are rlimit and VM instructions


def synthesize(path: Path, a: E.Expression, b: E.Expression, site: str | None, cfg: Config = Config()) -> Result:
    start = time.monotonic()
    schema = db.schema_of(path)
    sa, sb = sql(a), sql(b)
    res = Result("none")
    try:
        full_a, full_b = db.run(path, sa, timeout=15), db.run(path, sb, timeout=15)
    except db.QueryError as exc:
        res.status, res.notes = "invalid", [f"d0 execution: {str(exc)[:80]}"]
        return res
    deadline = start + cfg.safety_s
    found = None
    if cfg.use_d0:
        try:
            found = _slice(path, schema, a, b, site, cfg, deadline)
            res.notes.append("d0: found" if found else "d0: no distinguishing slice")
        except (db.QueryError, Unsupported) as exc:
            res.notes.append(f"d0: {str(exc)[:60]}")
    if found is None and cfg.use_smt and time.monotonic() < deadline:
        try:
            found, proof, why = _smt(path, schema, a, b, cfg, deadline)
            res.notes.append("smt: found" if found else ("smt: bounded proof" if proof else f"smt: none in bound ({why})"))
            if found is None and proof:
                res.status = "equivalent"
        except Unsupported as exc:
            res.notes.append(f"smt: unsupported ({str(exc)[:50]})")
    if found is not None:
        source, rows = found
        rows = _minimize(schema, rows, sa, sb)
        out_a, out_b = db.outputs(schema, rows, [sa, sb])
        res.status = "witness"
        res.witness = Witness(source, rows, out_a, out_b, _site_rows(schema, rows, a, site))
    res.ms = int((time.monotonic() - start) * 1000)
    return res


def distinguishes(schema, rows, sa, sb) -> bool:
    x, y = db.outputs(schema, rows, [sa, sb])
    return x is not None and y is not None and not db.same(x, y)


# ---------------------------------------------------------------- D0 slicing

def base_aliases(tree: E.Expression) -> dict[str, str]:
    """alias -> table for every base-table source in the query (canonical aliases are unique per scope chain)."""
    out = {}
    for s in tree.find_all(E.Select):
        for src in sources(s):
            if isinstance(src, E.Table):
                out.setdefault(alias_of(src), src.name.lower())
    return out


def _block_seed_sqls(tree: E.Expression) -> list[str]:
    """For every uncorrelated query block with base tables: base rows that pass that block's WHERE clause."""
    out = []
    for s in tree.find_all(E.Select):
        base = [x for x in sources(s) if isinstance(x, E.Table)]
        if not base or aliases_in(s):
            continue
        q = E.Select(expressions=[E.alias_(E.Column(this=E.to_identifier("rowid"), table=E.to_identifier(alias_of(x), quoted=True)),
                                           alias_of(x), quoted=True) for x in base])
        q.set("from", s.args["from"].copy())
        q.set("joins", [j.copy() for j in s.args.get("joins") or []])
        if s.args.get("where") is not None:
            q.set("where", s.args["where"].copy())
        if tree.args.get("with") is not None:
            q.set("with", tree.args["with"].copy())
        out.append(sql(q))
    return list(dict.fromkeys(out))


class _Rows:
    """Full rows of D0 fetched by rowid, with foreign-key parents."""

    def __init__(self, path, schema):
        self.path, self.schema, self.cache, self.parents = path, schema, {}, {}
        self.con = db.open_ro(path)

    def row(self, t, rid):
        k = (t, rid)
        if k not in self.cache:
            name = self.schema.table(t).name
            cur = self.con.execute(f'SELECT * FROM "{name}" WHERE rowid = ?', (rid,))
            cols = [d[0] for d in cur.description]
            r = cur.fetchone()
            self.cache[k] = dict(zip(cols, r)) if r else None
        return self.cache[k]

    def closure(self, keys):
        out, todo = set(), list(keys)
        while todo:
            k = todo.pop()
            if k in out or self.row(*k) is None:
                continue
            out.add(k)
            todo += self._parents(k)
        return out

    def _parents(self, k):
        if k not in self.parents:
            t, _ = k
            r, found = self.row(*k), []
            for child, parent, pcols in self.schema.table(t).fks:
                vals = [r.get(c) if c in r else next((v for n, v in r.items() if n.lower() == c.lower()), None)
                        for c in child]
                if any(v is None for v in vals):
                    continue
                cond = " AND ".join(f'"{c}" = ?' for c in pcols)
                hit = self.con.execute(f'SELECT rowid FROM "{parent}" WHERE {cond} LIMIT 1', vals).fetchone()
                if hit:
                    found.append((parent.lower(), hit[0]))
            self.parents[k] = found
        return self.parents[k]

    def rows(self, keys):
        out = {}
        for t, rid in sorted(keys, key=lambda k: (k[0], k[1])):
            out.setdefault(t, []).append(self.row(t, rid))
        return out


def _seeds(path, tree_sql: str, aliases: dict, limit: int, deadline) -> list:
    if not tree_sql or time.monotonic() > deadline:
        return []
    try:
        res = db.run(path, f"SELECT * FROM ({tree_sql}) LIMIT {limit}", timeout=10.0)
    except db.QueryError:
        return []
    keys = []
    # column names of the seed query are the aliases, in order
    names = [a for a in aliases]
    for r in res:
        for al, rid in zip(names, r):
            if rid is not None:
                keys.append((aliases[al], rid))
    return keys


def _seed_aliases(seed_sql: str | None) -> list[str]:
    if not seed_sql:
        return []
    import sqlglot
    q = sqlglot.parse_one(seed_sql, read="sqlite")
    return [p.alias.lower() for p in q.expressions]


def _slice(path, schema, a, b, site, cfg, deadline):
    """Grow a real-row slice in stages until it distinguishes: rows the edited site treats differently,
    then rows passing each block's filters, then more of them plus a sample of every table read."""
    rows = _Rows(path, schema)
    tables = {**base_aliases(a), **base_aliases(b)}
    sa, sb = sql(a), sql(b)
    blocks = list(dict.fromkeys(_block_seed_sqls(a) + _block_seed_sqls(b)))
    stages = [([site] if site else [], cfg.d0_seed_rows, cfg.d0_slice_cap),
              (blocks, cfg.d0_seed_rows, cfg.d0_slice_cap),
              (blocks, cfg.d0_seed_rows * 10, cfg.d0_slice_cap * 5)]
    keys, tried = set(), set()
    for k, (queries, limit, cap) in enumerate(stages):
        for q in queries:
            al = _seed_aliases(q)
            keys |= set(_seeds(path, q, {x: tables.get(x, x) for x in al}, limit, deadline))
        if k == len(stages) - 1:
            for t in sorted(tables_used(a) | tables_used(b)):
                if t in schema.tables:
                    name = schema.table(t).name
                    keys |= {(t, r[0]) for r in rows.con.execute(f'SELECT rowid FROM "{name}" ORDER BY rowid LIMIT 5')}
        chosen = frozenset(rows.closure(sorted(keys)[:cap]))
        if not chosen or chosen in tried:
            continue
        tried.add(chosen)
        if distinguishes(schema, rows.rows(chosen), sa, sb):
            return "d0", rows.rows(chosen)
        if time.monotonic() > deadline:
            break
    return None


# ---------------------------------------------------------------- SMT

def _literal_value(lit: E.Literal) -> list:
    if lit.is_string:
        v = lit.this.replace("%", "").replace("_", " ") if any(ch in lit.this for ch in "%_") else lit.this
        return [v] if v else []
    try:
        v = int(lit.this) if lit.this.lstrip("-").isdigit() else float(lit.this)
    except ValueError:
        return []
    return [v, v + 1, v - 1]


def _literals(*trees) -> dict[str, list]:
    """Literals each column is compared with (column name -> values): the values a witness needs to pass or
    fail those predicates, attached only to that column."""
    out = {}
    for t in trees:
        for node in t.find_all(E.Binary, E.In, E.Between, E.Like):
            cols = [c for c in node.iter_expressions() if isinstance(c, E.Column)]
            lits = [x for x in node.find_all(E.Literal) if x.parent is node or isinstance(x.parent, (E.In, E.Between))]
            for c in cols:
                for lit in lits:
                    out.setdefault(c.name.lower(), []).extend(_literal_value(lit))
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


def _tables_with_parents(schema, used: set[str], cap: int = 10) -> list[str]:
    out, todo = [], sorted(t for t in used if t in schema.tables)
    while todo and len(out) < cap:
        t = todo.pop(0)
        if t in out:
            continue
        out.append(t)
        todo += [p.lower() for _, p, _ in schema.table(t).fks if p.lower() not in out]
    return out


def _decode(enc: Encoder, model: z3.ModelRef) -> dict:
    rows = {}
    for t, slots in enc.slots.items():
        tab = enc.schema.table(t)
        for s in slots:
            if not z3.is_true(model.eval(s.exists, model_completion=True)):
                continue
            r = {}
            for c in tab.columns:
                sym = s.cells.get(c.name.lower())
                if sym is not None:
                    if z3.is_true(model.eval(sym.null, model_completion=True)):
                        r[c.name] = None
                        continue
                    v = model.eval(sym.val, model_completion=True)
                    if sym.sort == "int":
                        r[c.name] = v.as_long()
                    elif sym.sort == "real":
                        r[c.name] = float(v.as_fraction())
                    else:
                        r[c.name] = v.as_string()
                elif c.notnull and c.default is None:
                    aff = c.affinity
                    r[c.name] = 0 if aff == "int" else (0.0 if aff in ("real", "numeric") else "")
            rows.setdefault(t, []).append(r)
    return rows


def _block_model(enc: Encoder, model: z3.ModelRef):
    lits = []
    for t, slots in enc.slots.items():
        for s in slots:
            lits.append(s.exists == model.eval(s.exists, model_completion=True))
            for sym in s.cells.values():
                lits.append(sym.null == model.eval(sym.null, model_completion=True))
                lits.append(sym.val == model.eval(sym.val, model_completion=True))
    return z3.Not(z3.And(lits))


def _smt(path, schema, a, b, cfg, deadline):
    used = _tables_with_parents(schema, tables_used(a) | tables_used(b))
    lits = _literals(a, b)
    domains = lambda t, c: tuple(db.sample_values(path, schema.table(t).name, schema.table(t).col(c).name)) + \
        tuple(lits.get(c.lower(), ()))
    types = lambda t, c: db.storage(path, schema.table(t).name, c)
    sa, sb = sql(a), sql(b)
    proof = True
    why = Counter()
    for k in cfg.smt_bounds:
        if time.monotonic() > deadline:
            why["deadline"] += 1
            return None, False, dict(why)
        z3.z3._main_ctx = None           # fresh context: the model depends only on this problem, not on earlier ones
        enc = Encoder(schema, {t: k for t in used}, types, domains)
        goal = differ(enc.query(a), enc.query(b))
        facts = enc.constraints()
        solver = z3.Solver()
        solver.set("rlimit", cfg.smt_rlimit)
        solver.set("timeout", 120_000)     # backstop only; rlimit is the binding budget
        solver.add(*facts, goal)
        for with_domain in (True, False):
            solver.push()
            if with_domain:
                solver.add(*enc.domain_constraints())
            for _ in range(cfg.cegis_rounds):
                if time.monotonic() > deadline:
                    why["deadline"] += 1
                    return None, False, dict(why)
                verdict = solver.check()
                if verdict == z3.unsat:
                    why[f"unsat{k}{'d' if with_domain else ''}"] += 1
                    break
                if verdict == z3.unknown:
                    why["unknown"] += 1
                    proof = False
                    break
                model = solver.model()
                rows = _decode(enc, model)
                if distinguishes(schema, rows, sa, sb):
                    return ("smt", rows), False, dict(why)
                why["spurious"] += 1
                proof = False         # the encoding over-approximated somewhere; refine with a blocking clause
                solver.add(_block_model(enc, model))
            solver.pop()
            if verdict == z3.sat:
                break
        if enc.uf_used:
            why["approx"] += 1
            proof = False
    return None, proof, dict(why)


# ---------------------------------------------------------------- minimization and site trace

def _minimize(schema, rows: dict, sa: str, sb: str) -> dict:
    """Delete rows (chunks, then single rows) while the witness still distinguishes and stays insertable."""
    items = [(t, i) for t, rs in rows.items() for i in range(len(rs))]

    def build(keep):
        out = {}
        for t, i in keep:
            out.setdefault(t, []).append(rows[t][i])
        return out

    def ok(keep):
        return distinguishes(schema, build(keep), sa, sb)

    n = 2
    while len(items) >= 2:
        chunk = max(1, len(items) // n)
        reduced = False
        for start in range(0, len(items), chunk):
            trial = items[:start] + items[start + chunk:]
            if trial and ok(trial):
                items, n, reduced = trial, max(n - 1, 2), True
                break
        if not reduced:
            if chunk == 1:
                break
            n = min(len(items), n * 2)
    return build(items)


def _site_rows(schema, rows, tree, site) -> list:
    """Rows of the witness that the edited clause treats differently (the localized evidence)."""
    if not site:
        return []
    try:
        w = db.WitnessDB(schema, rows)
        res = w.query(f"SELECT * FROM ({site}) LIMIT 3")
        aliases = _seed_aliases(site)
        tables = base_aliases(tree)
        out = []
        for r in res:
            item = {}
            for al, rid in zip(aliases, r):
                if rid is None:
                    continue
                t = tables.get(al, al)
                cur = w.con.execute(f'SELECT * FROM "{schema.table(t).name}" WHERE rowid = ?', (rid,))
                vals = cur.fetchone()
                item[al] = dict(zip([d[0] for d in cur.description], vals)) if vals else None
            out.append(item)
        w.close()
        return out
    except Exception:          # the trace is optional evidence; never fail a witness over it
        return []
