"""Bounded symbolic evaluation of SQLite queries with Z3 (VeriEQL-style encoding).

Every base table gets K tuple slots, each with an existence flag; every cell is a (null, value) pair.
Queries are evaluated into symbolic relations following SQL's logical order with three-valued logic,
SQLite storage classes, comparison affinity and integer division. Functions outside the modelled fragment
become uninterpreted functions: the encoding then over-approximates and every model is re-checked by
executing it in SQLite, so results never depend on the approximation being exact.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import z3
from sqlglot import exp as E

from .sqlnorm import Unsupported, alias_of, has_aggregate, sources

MAX_TUPLES = 96
TEXT_LEN = 16


@dataclass
class Sym:
    null: z3.BoolRef
    val: object             # z3 expression of sort Int, Real, String or Bool
    sort: str               # int | real | text | bool
    aff: str | None = None  # comparison affinity: 'num', 'text' or None (expressions, literals)


def _num_sort(s: str) -> bool:
    return s in ("int", "real", "bool")


def as_num(x: Sym) -> Sym:
    if x.sort == "bool":
        return Sym(x.null, z3.If(x.val, z3.IntVal(1), z3.IntVal(0)), "int", x.aff)
    return x


def to_real(v):
    return z3.ToReal(v) if z3.is_int(v) else v


def null_sym() -> Sym:
    # built on demand: z3 terms belong to the context that is current when they are made
    return Sym(z3.BoolVal(True), z3.IntVal(0), "int")


def const(v) -> Sym:
    if v is None:
        return null_sym()
    if isinstance(v, bool):
        return Sym(z3.BoolVal(False), z3.IntVal(int(v)), "int")
    if isinstance(v, int):
        return Sym(z3.BoolVal(False), z3.IntVal(v), "int")
    if isinstance(v, float):
        return Sym(z3.BoolVal(False), z3.RealVal(repr(v)), "real")
    return Sym(z3.BoolVal(False), z3.StringVal(str(v)), "text")


def truth(x: Sym) -> z3.BoolRef:
    """SQL 'IS TRUE'."""
    if x.sort == "bool":
        return z3.And(z3.Not(x.null), x.val)
    if x.sort == "text":
        raise Unsupported("text used as a condition")
    return z3.And(z3.Not(x.null), x.val != 0)


def tbool(t: z3.BoolRef, null: z3.BoolRef) -> Sym:
    return Sym(null, t, "bool")


def same(a: Sym, b: Sym) -> z3.BoolRef:
    """NULL-safe equality of two values as Python compares fetched results (1 == 1.0, '1' != 1)."""
    if _num_sort(a.sort) and _num_sort(b.sort):
        a, b = as_num(a), as_num(b)
        eq = to_real(a.val) == to_real(b.val) if a.sort != b.sort else a.val == b.val
    elif a.sort == b.sort == "text":
        eq = a.val == b.val
    else:
        eq = z3.BoolVal(False)
    return z3.Or(z3.And(a.null, b.null), z3.And(z3.Not(a.null), z3.Not(b.null), eq))


# ---------------------------------------------------------------- relations

@dataclass
class Slot:
    """One tuple slot of a base table; cells are created lazily for the columns a query touches."""
    enc: "Encoder"
    table: str
    index: int
    exists: z3.BoolRef
    cells: dict = field(default_factory=dict)

    def cell(self, col: str) -> Sym:
        col = col.lower()
        if col not in self.cells:
            self.cells[col] = self.enc.new_cell(self.table, self.index, col)
        return self.cells[col]


class Nulls:
    """Binding of the NULL-extended side of a LEFT JOIN."""

    def cell(self, col):
        return null_sym()


@dataclass
class Values:
    """Binding of a derived table / CTE row."""
    cols: dict

    def cell(self, col):
        try:
            return self.cols[col.lower()]
        except KeyError:
            raise Unsupported(f"unknown derived column {col}") from None


@dataclass
class Row:
    exists: z3.BoolRef
    binds: dict          # alias -> Slot | Nulls | Values


@dataclass
class Out:
    rows: list           # [(exists, [Sym])]
    names: list


@dataclass
class Ctx:
    row: Row | None
    outer: "Ctx | None" = None
    group: list | None = None    # [(member condition, Row)] when evaluating aggregates


# ---------------------------------------------------------------- encoder

class Encoder:
    """Symbolic database plus query evaluator. types(table, col) -> 'int'|'real'|'text'."""

    def __init__(self, schema, bound: dict[str, int], types, domains=None):
        self.schema, self.bound, self.types = schema, bound, types
        self.domains = domains or (lambda t, c: ())
        self.facts: list = []
        self.slots = {t: [Slot(self, t, i, z3.Bool(f"e|{t}|{i}")) for i in range(k)] for t, k in bound.items()}
        self.ctes: dict[str, Out] = {}
        self.uf_used = False
        self._fresh = 0

    # cells ---------------------------------------------------------
    def new_cell(self, table, i, col) -> Sym:
        try:
            column = self.schema.table(table).col(col)
        except StopIteration:
            raise Unsupported(f"unknown column {table}.{col}") from None
        sort = self.types(table, column.name)
        name = f"{table}|{i}|{col}"
        null = z3.Bool("n|" + name)
        val = {"int": z3.Int, "real": z3.Real, "text": z3.String}[sort]("v|" + name)
        if sort == "text":
            self.facts.append(z3.Length(val) <= TEXT_LEN)
            self.facts.append(z3.InRe(val, z3.Star(z3.Range(" ", "~"))))
        if column.notnull or column.pk:
            self.facts.append(z3.Not(null))
        aff = {"int": "num", "real": "num", "numeric": "num", "text": "text"}.get(column.affinity)
        return Sym(null, val, sort, aff)

    def all_cells(self):
        for t, slots in self.slots.items():
            for s in slots:
                for col, sym in s.cells.items():
                    yield t, s, col, sym

    def constraints(self) -> list:
        """Schema constraints over the cells in use: NOT NULL, keys, foreign keys."""
        out = list(self.facts)
        for t, slots in self.slots.items():
            tab = self.schema.table(t)
            for key in tab.uniques:
                cols = [k.lower() for k in key]
                for i in range(len(slots)):
                    for j in range(i + 1, len(slots)):
                        a, b = slots[i], slots[j]
                        eq = [z3.And(z3.Not(a.cell(c).null), z3.Not(b.cell(c).null), a.cell(c).val == b.cell(c).val)
                              for c in cols]
                        out.append(z3.Not(z3.And(a.exists, b.exists, *eq)))
            for child, parent, pcols in tab.fks:
                p = parent.lower()
                if p not in self.slots:
                    continue
                for s in slots:
                    if not any(c.lower() in s.cells for c in child):
                        continue
                    cs = [s.cell(c) for c in child]
                    match = [z3.And(ps.exists, *[z3.Not(ps.cell(pc).null) for pc in pcols],
                                    *[_eq_val(x, ps.cell(pc)) for x, pc in zip(cs, pcols)])
                             for ps in self.slots[p]]
                    out.append(z3.Implies(z3.And(s.exists, *[z3.Not(x.null) for x in cs]), z3.Or(match)))
        return out

    def domain_constraints(self) -> list:
        """Prefer real values of the database and the queries' own literals (realistic witnesses)."""
        out = []
        for t, s, col, sym in self.all_cells():
            vals = self.domains(t, col)
            if not vals:
                continue
            opts = [sym.null]
            for v in vals:
                c = const(v)
                if (c.sort == "text") == (sym.sort == "text"):
                    opts.append(z3.And(z3.Not(sym.null), _eq_val(sym, c)))
            out.append(z3.Or(opts))
        return out

    # queries -------------------------------------------------------
    def query(self, q: E.Expression, outer: Ctx | None = None) -> Out:
        if q.args.get("with"):
            for cte in q.args["with"].expressions:
                self.ctes[cte.alias.lower()] = self.query(cte.this)
        if isinstance(q, E.Subquery):
            return self.query(q.this, outer)
        if isinstance(q, (E.Union, E.Intersect, E.Except)):
            return self._setop(q, outer)
        if not isinstance(q, E.Select):
            raise Unsupported(type(q).__name__)
        return self._select(q, outer)

    def _setop(self, q, outer) -> Out:
        a, b = self.query(q.left, outer), self.query(q.right, outer)
        if len(a.names) != len(b.names):
            raise Unsupported("set operation arity")
        if isinstance(q, E.Union):
            rows = a.rows + b.rows
        elif isinstance(q, E.Intersect):
            rows = [(z3.And(e, _member(v, b.rows)), v) for e, v in a.rows]
        else:
            rows = [(z3.And(e, z3.Not(_member(v, b.rows))), v) for e, v in a.rows]
        if q.args.get("distinct", True) or not isinstance(q, E.Union):
            rows = _distinct(rows)
        return Out(rows, a.names)

    def _source(self, src) -> list[tuple]:
        if isinstance(src, E.Table):
            name = src.name.lower()
            if name in self.ctes:
                return [(e, Values(dict(zip(self.ctes[name].names, v)))) for e, v in self.ctes[name].rows]
            if name not in self.slots:
                raise Unsupported(f"table {name} not in the symbolic database")
            return [(s.exists, s) for s in self.slots[name]]
        if isinstance(src, E.Subquery):
            out = self.query(src.this)
            return [(e, Values(dict(zip(out.names, v)))) for e, v in out.rows]
        raise Unsupported(f"source {type(src).__name__}")

    def _from(self, s: E.Select, outer) -> list[Row]:
        srcs = sources(s)
        if not srcs:
            return [Row(z3.BoolVal(True), {})]
        first = srcs[0]
        rows = [Row(e, {alias_of(first): b}) for e, b in self._source(first)]
        for j in s.args.get("joins") or []:
            side = (j.side or "").upper()
            if side not in ("", "LEFT") or j.args.get("using"):
                raise Unsupported(f"{side} join")
            items = self._source(j.this)
            al = alias_of(j.this)
            on = j.args.get("on")
            new = []
            for r in rows:
                matches = []
                for e, b in items:
                    row = Row(z3.And(r.exists, e), {**r.binds, al: b})
                    cond = truth(self.expr(on, Ctx(row, outer))) if on is not None else z3.BoolVal(True)
                    row.exists = z3.And(row.exists, cond)
                    matches.append(row)
                new += matches
                if side == "LEFT":
                    new.append(Row(z3.And(r.exists, z3.Not(z3.Or([m.exists for m in matches] or [z3.BoolVal(False)]))),
                                   {**r.binds, al: Nulls()}))
            rows = new
            if len(rows) > MAX_TUPLES:
                raise Unsupported("bound too large")
        return rows

    def _select(self, s: E.Select, outer) -> Out:
        if any(isinstance(n, E.Window) for n in s.find_all(E.Window)):
            raise Unsupported("window function")
        rows = self._from(s, outer)
        where = s.args.get("where")
        if where is not None:
            for r in rows:
                r.exists = z3.And(r.exists, truth(self.expr(where.this, Ctx(r, outer))))
        names = [p.alias_or_name.lower() for p in s.expressions]
        if any(isinstance(p, E.Star) for p in s.expressions):
            raise Unsupported("star")
        group = s.args.get("group")
        aggregated = group is not None or any(has_aggregate(x) for x in
                                              s.expressions + [s.args.get("having"), s.args.get("order")] if x)
        order = s.args.get("order")
        out = []
        if aggregated:
            keys = [[self.expr(g, Ctx(r, outer)) for g in group.expressions] for r in rows] if group else None
            reps = range(len(rows)) if group else [None]
            for i in reps:
                if i is None:
                    exists, members, rep = z3.BoolVal(True), [(r.exists, r) for r in rows], (rows[0] if rows else None)
                else:
                    eqk = lambda j: z3.And(*[same(a, b) for a, b in zip(keys[j], keys[i])])
                    members = [(z3.And(rows[j].exists, eqk(j)), rows[j]) for j in range(len(rows))]
                    exists = z3.And(rows[i].exists, *[z3.Not(members[j][0]) for j in range(i)])
                    rep = rows[i]
                ctx = Ctx(rep, outer, members)
                if s.args.get("having") is not None:
                    exists = z3.And(exists, truth(self.expr(s.args["having"].this, ctx)))
                vals = [self.expr(p, ctx) for p in s.expressions]
                okeys = [self.expr(o.this, ctx) for o in order.expressions] if order else []
                out.append((exists, vals, okeys))
        else:
            for r in rows:
                ctx = Ctx(r, outer)
                vals = [self.expr(p, ctx) for p in s.expressions]
                okeys = [self.expr(o.this, ctx) for o in order.expressions] if order else []
                out.append((r.exists, vals, okeys))
        if s.args.get("distinct"):
            keep = _distinct([(e, v) for e, v, _ in out])
            out = [(k[0], v, o) for k, (_, v, o) in zip(keep, out)]
        limit, offset = s.args.get("limit"), s.args.get("offset")
        if limit is not None or offset is not None:
            n = _int_literal(limit.expression) if limit is not None else None
            off = _int_literal(offset.expression) if offset is not None else 0
            desc = [bool(o.args.get("desc")) for o in order.expressions] if order else []
            ranked = []
            for i, (e, v, ok) in enumerate(out):
                before = [z3.If(z3.And(out[j][0], _precedes(out[j][2], ok, desc, j < i)), 1, 0)
                          for j in range(len(out)) if j != i]
                rank = z3.Sum(before) if before else z3.IntVal(0)
                cond = [rank >= off] + ([rank < off + n] if n is not None else [])
                ranked.append((z3.And(e, *cond), v, ok))
            out = ranked
        return Out([(e, v) for e, v, _ in out], names)

    # expressions ---------------------------------------------------
    def expr(self, e, ctx: Ctx) -> Sym:
        m = getattr(self, "_" + type(e).__name__.lower(), None)
        if m is None:
            if isinstance(e, E.Func):
                return self._uf(e, ctx)
            raise Unsupported(f"expression {type(e).__name__}")
        return m(e, ctx)

    def _alias(self, e, ctx):
        return self.expr(e.this, ctx)

    _paren = _alias

    def _column(self, e, ctx):
        al = (e.table or "").lower()
        c = ctx
        while c is not None:
            if c.row is not None and al in c.row.binds:
                return c.row.binds[al].cell(e.name)
            c = c.outer
        raise Unsupported(f"unresolved column {e.sql()}")

    def _literal(self, e, ctx):
        if e.is_string:
            return const(e.this)
        t = e.this
        return const(int(t)) if t.lstrip("-").isdigit() else const(float(t))

    def _null(self, e, ctx):
        return null_sym()

    def _boolean(self, e, ctx):
        return const(1 if e.this else 0)

    def _neg(self, e, ctx):
        x = as_num(self.expr(e.this, ctx))
        if x.sort == "text":
            raise Unsupported("negated text")
        return Sym(x.null, -x.val, x.sort)

    def _arith(self, e, ctx, op):
        a, b = as_num(self.expr(e.this, ctx)), as_num(self.expr(e.expression, ctx))
        if "text" in (a.sort, b.sort):
            a, b = _text_to_num(a), _text_to_num(b)
        null = z3.Or(a.null, b.null)
        if a.sort == b.sort == "int":
            x, y, sort = a.val, b.val, "int"
        else:
            x, y, sort = to_real(a.val), to_real(b.val), "real"
        if op == "+":
            return Sym(null, x + y, sort)
        if op == "-":
            return Sym(null, x - y, sort)
        if op == "*":
            return Sym(null, x * y, sort)
        zero = y == 0
        if op == "/":
            if sort == "int":     # SQLite truncates integer division toward zero
                q = z3.If(x * y >= 0, z3.Abs(x) / z3.Abs(y), -(z3.Abs(x) / z3.Abs(y)))
            else:
                q = x / y
            return Sym(z3.Or(null, zero), q, sort)
        if sort != "int":
            raise Unsupported("real modulo")
        r = z3.If(x >= 0, z3.Abs(x) % z3.Abs(y), -(z3.Abs(x) % z3.Abs(y)))
        return Sym(z3.Or(null, zero), r, "int")

    def _add(self, e, ctx):
        return self._arith(e, ctx, "+")

    def _sub(self, e, ctx):
        return self._arith(e, ctx, "-")

    def _mul(self, e, ctx):
        return self._arith(e, ctx, "*")

    def _div(self, e, ctx):
        return self._arith(e, ctx, "/")

    def _mod(self, e, ctx):
        return self._arith(e, ctx, "%")

    def _dpipe(self, e, ctx):
        a, b = self.expr(e.this, ctx), self.expr(e.expression, ctx)
        a, b = _num_to_text(self, a), _num_to_text(self, b)
        return Sym(z3.Or(a.null, b.null), z3.Concat(a.val, b.val), "text")

    # comparisons
    def _cmp(self, e, ctx, op):
        a, b = self.expr(e.this, ctx), self.expr(e.expression, ctx)
        return compare(self, a, b, op)

    def _eq(self, e, ctx):
        return self._cmp(e, ctx, "=")

    def _neq(self, e, ctx):
        return self._cmp(e, ctx, "!=")

    def _gt(self, e, ctx):
        return self._cmp(e, ctx, ">")

    def _gte(self, e, ctx):
        return self._cmp(e, ctx, ">=")

    def _lt(self, e, ctx):
        return self._cmp(e, ctx, "<")

    def _lte(self, e, ctx):
        return self._cmp(e, ctx, "<=")

    def _is(self, e, ctx):
        a, b = self.expr(e.this, ctx), self.expr(e.expression, ctx)
        return tbool(same(a, b), z3.BoolVal(False))

    def _nullsafeeq(self, e, ctx):
        return self._is(e, ctx)

    def _nullsafeneq(self, e, ctx):
        x = self._is(e, ctx)
        return tbool(z3.Not(x.val), z3.BoolVal(False))

    def _not(self, e, ctx):
        x = self.expr(e.this, ctx)
        t = truth(x)
        return tbool(z3.Not(t), x.null if x.sort == "bool" else x.null)

    def _and(self, e, ctx):
        a, b = self.expr(e.this, ctx), self.expr(e.expression, ctx)
        ta, tb = truth(a), truth(b)
        fa, fb = _falsity(a), _falsity(b)
        return tbool(z3.And(ta, tb), z3.And(z3.Not(z3.And(ta, tb)), z3.Not(z3.Or(fa, fb))))

    def _or(self, e, ctx):
        a, b = self.expr(e.this, ctx), self.expr(e.expression, ctx)
        ta, tb = truth(a), truth(b)
        fa, fb = _falsity(a), _falsity(b)
        return tbool(z3.Or(ta, tb), z3.And(z3.Not(z3.Or(ta, tb)), z3.Not(z3.And(fa, fb))))

    def _between(self, e, ctx):
        x = self.expr(e.this, ctx)
        lo = compare(self, x, self.expr(e.args["low"], ctx), ">=")
        hi = compare(self, x, self.expr(e.args["high"], ctx), "<=")
        return _and3(lo, hi)

    def _in(self, e, ctx):
        x = self.expr(e.this, ctx)
        if e.args.get("query") is not None:
            out = self.query(e.args["query"], ctx)
            vals = [(ex, v[0]) for ex, v in out.rows]
        elif e.args.get("unnest") or e.args.get("field"):
            raise Unsupported("IN form")
        else:
            vals = [(z3.BoolVal(True), self.expr(v, ctx)) for v in e.expressions]
        hits = [(ex, compare(self, x, v, "=")) for ex, v in vals]
        t = z3.Or([z3.And(ex, truth(c)) for ex, c in hits] or [z3.BoolVal(False)])
        unknown = z3.Or([z3.And(ex, c.null) for ex, c in hits] or [z3.BoolVal(False)])
        return tbool(t, z3.And(z3.Not(t), unknown))

    def _exists(self, e, ctx):
        out = self.query(e.this, ctx)
        return tbool(z3.Or([ex for ex, _ in out.rows] or [z3.BoolVal(False)]), z3.BoolVal(False))

    def _subquery(self, e, ctx):
        out = self.query(e.this, ctx)
        if len(out.names) != 1:
            raise Unsupported("scalar subquery arity")
        return _first(out.rows)

    def _like(self, e, ctx):
        x = self.expr(e.this, ctx)
        pat = e.expression
        if not (isinstance(pat, E.Literal) and pat.is_string) or e.args.get("escape"):
            return self._uf(e, ctx, sort="bool")
        x = _num_to_text(self, x)
        return tbool(z3.And(z3.Not(x.null), z3.InRe(x.val, like_regex(pat.this))), x.null)

    def _ilike(self, e, ctx):
        return self._like(e, ctx)

    def _case(self, e, ctx):
        operand = e.args.get("this")
        default = e.args.get("default")
        result = self.expr(default, ctx) if default is not None else null_sym()
        for branch in reversed(e.args.get("ifs") or []):
            cond = self.expr(branch.this, ctx)
            if operand is not None:
                cond = compare(self, self.expr(operand, ctx), cond, "=")
            result = _ite(truth(cond), self.expr(branch.args["true"], ctx), result)
        return result

    def _if(self, e, ctx):
        f = e.args.get("false")
        return _ite(truth(self.expr(e.this, ctx)), self.expr(e.args["true"], ctx),
                    self.expr(f, ctx) if f is not None else null_sym())

    def _coalesce(self, e, ctx):
        args = [self.expr(x, ctx) for x in [e.this] + list(e.expressions)]
        result = args[-1]
        for a in reversed(args[:-1]):
            result = _ite(z3.Not(a.null), a, result)
        return result

    def _nullif(self, e, ctx):
        a, b = self.expr(e.this, ctx), self.expr(e.expression, ctx)
        eq = truth(compare(self, a, b, "="))
        return Sym(z3.Or(a.null, eq), a.val, a.sort)

    def _cast(self, e, ctx):
        x = self.expr(e.this, ctx)
        t = e.to.this.name.upper() if hasattr(e.to.this, "name") else str(e.to.this).upper()
        if any(k in t for k in ("REAL", "FLOA", "DOUB", "DECIMAL", "NUMERIC")):
            x = _text_to_num(as_num(x)) if x.sort == "text" else as_num(x)
            return Sym(x.null, to_real(x.val), "real", "num")
        if "INT" in t:
            x = _text_to_num(as_num(x)) if x.sort == "text" else as_num(x)
            v = x.val if x.sort == "int" else z3.If(x.val >= 0, z3.ToInt(x.val), -z3.ToInt(-x.val))
            return Sym(x.null, v, "int", "num")
        if any(k in t for k in ("TEXT", "CHAR")):
            y = _num_to_text(self, x)
            return Sym(y.null, y.val, "text", "text")
        raise Unsupported(f"cast {t}")

    def _abs(self, e, ctx):
        x = as_num(self.expr(e.this, ctx))
        if x.sort == "text":
            raise Unsupported("abs text")
        return Sym(x.null, z3.If(x.val >= 0, x.val, -x.val), x.sort)

    def _round(self, e, ctx):
        # Rounding is modelled as the identity on reals (over-approximation; SQLite re-checks every model).
        x = as_num(self.expr(e.this, ctx))
        if x.sort == "text":
            raise Unsupported("round text")
        self.uf_used = True
        return Sym(x.null, to_real(x.val), "real")

    def _length(self, e, ctx):
        x = self.expr(e.this, ctx)
        if x.sort != "text":
            return self._uf(e, ctx, sort="int")
        return Sym(x.null, z3.Length(x.val), "int")

    def _substring(self, e, ctx):
        x = self.expr(e.this, ctx)
        start, length = e.args.get("start"), e.args.get("length")
        if x.sort != "text" or not isinstance(start, E.Literal) or (length is not None and not isinstance(length, E.Literal)):
            return self._uf(e, ctx, sort="text")
        i = int(start.this)
        if i < 1:
            return self._uf(e, ctx, sort="text")
        n = int(length.this) if length is not None else TEXT_LEN
        return Sym(x.null, z3.SubString(x.val, i - 1, n), "text")

    def _strposition(self, e, ctx):
        x, y = self.expr(e.this, ctx), self.expr(e.args["substr"], ctx)
        if x.sort != "text" or y.sort != "text" or e.args.get("position"):
            return self._uf(e, ctx, sort="int")
        return Sym(z3.Or(x.null, y.null), z3.IndexOf(x.val, y.val, 0) + 1, "int")

    # aggregates
    def _members(self, ctx):
        if ctx.group is None:
            raise Unsupported("aggregate outside a group")
        return ctx.group

    def _agg_args(self, e, ctx):
        arg = e.this
        distinct = isinstance(arg, E.Distinct)
        if distinct:
            if len(arg.expressions) != 1:
                raise Unsupported("multi-column DISTINCT aggregate")
            arg = arg.expressions[0]
        vals = [(m, self.expr(arg, Ctx(r, ctx.outer))) for m, r in self._members(ctx)]
        if distinct:
            vals = [(z3.And(m, z3.Not(z3.Or([z3.And(vals[k][0], z3.Not(vals[k][1].null), same(vals[k][1], v))
                                             for k in range(i)] or [z3.BoolVal(False)]))), v)
                    for i, (m, v) in enumerate(vals)]
        return vals

    def _count(self, e, ctx):
        if isinstance(e.this, E.Star) or e.this is None:
            terms = [z3.If(m, 1, 0) for m, _ in self._members(ctx)]
        else:
            terms = [z3.If(z3.And(m, z3.Not(v.null)), 1, 0) for m, v in self._agg_args(e, ctx)]
        return Sym(z3.BoolVal(False), z3.Sum(terms) if terms else z3.IntVal(0), "int")

    def _sum(self, e, ctx, avg=False):
        vals = [(m, _text_to_num(as_num(v))) for m, v in self._agg_args(e, ctx)]
        real = avg or any(v.sort == "real" for _, v in vals)
        zero = z3.RealVal(0) if real else z3.IntVal(0)
        live = [z3.And(m, z3.Not(v.null)) for m, v in vals]
        total = z3.Sum([z3.If(l, to_real(v.val) if real else v.val, zero) for l, (_, v) in zip(live, vals)]) if vals else zero
        null = z3.Not(z3.Or(live)) if live else z3.BoolVal(True)
        if avg:
            n = z3.Sum([z3.If(l, 1, 0) for l in live]) if live else z3.IntVal(0)
            return Sym(null, total / z3.ToReal(n), "real")
        return Sym(null, total, "real" if real else "int")

    def _avg(self, e, ctx):
        return self._sum(e, ctx, avg=True)

    def _extreme(self, e, ctx, op):
        if e.expressions:
            raise Unsupported("multi-argument MIN/MAX")
        vals = self._agg_args(e, ctx)
        best = null_sym()
        for m, v in vals:
            take = z3.And(m, z3.Not(v.null), z3.Or(best.null, truth(compare(self, v, best, op))))
            best = _ite(take, v, best)
        return best

    def _max(self, e, ctx):
        return self._extreme(e, ctx, ">")

    def _min(self, e, ctx):
        return self._extreme(e, ctx, "<")

    def _uf(self, e, ctx, sort=None):
        """Uninterpreted stand-in for an unmodelled scalar function (consistent across rows)."""
        if isinstance(e, E.AggFunc):
            raise Unsupported(f"aggregate {type(e).__name__}")
        args = [a for a in e.iter_expressions() if not isinstance(a, (E.DataType,))]
        syms = [self.expr(a, ctx) for a in args]
        sort = sort or ("text" if any(s.sort == "text" for s in syms) else "real")
        self.uf_used = True
        z3sort = {"int": z3.IntSort(), "real": z3.RealSort(), "text": z3.StringSort(), "bool": z3.BoolSort()}
        dom = [z3sort[as_num(s).sort if s.sort == "bool" else s.sort] for s in syms]
        f = z3.Function(f"uf|{type(e).__name__}|{e.sql()[:40]}|{len(syms)}", *dom, z3sort[sort]) if syms else None
        val = f(*[as_num(s).val for s in syms]) if f is not None else z3.FreshConst(z3sort[sort])
        null = z3.Or([s.null for s in syms]) if syms else z3.BoolVal(False)
        return Sym(null, val, sort)


# ---------------------------------------------------------------- helpers

def _eq_val(a: Sym, b: Sym):
    if _num_sort(a.sort) and _num_sort(b.sort):
        a, b = as_num(a), as_num(b)
        return to_real(a.val) == to_real(b.val) if a.sort != b.sort else a.val == b.val
    if a.sort == b.sort == "text":
        return a.val == b.val
    return z3.BoolVal(False)


def _falsity(x: Sym):
    if x.sort == "bool":
        return z3.And(z3.Not(x.null), z3.Not(x.val))
    return z3.And(z3.Not(x.null), as_num(x).val == 0)


def _and3(a: Sym, b: Sym) -> Sym:
    ta, tb, fa, fb = truth(a), truth(b), _falsity(a), _falsity(b)
    return tbool(z3.And(ta, tb), z3.And(z3.Not(z3.And(ta, tb)), z3.Not(z3.Or(fa, fb))))


def _ite(c, a: Sym, b: Sym) -> Sym:
    if a.sort == b.sort:
        return Sym(z3.If(c, a.null, b.null), z3.If(c, a.val, b.val), a.sort)
    if z3.is_true(z3.simplify(b.null)):
        return Sym(z3.If(c, a.null, z3.BoolVal(True)), a.val, a.sort)
    if z3.is_true(z3.simplify(a.null)):
        return Sym(z3.If(c, z3.BoolVal(True), b.null), b.val, b.sort)
    if _num_sort(a.sort) and _num_sort(b.sort):
        a, b = as_num(a), as_num(b)
        if a.sort == b.sort:
            return Sym(z3.If(c, a.null, b.null), z3.If(c, a.val, b.val), a.sort)
        return Sym(z3.If(c, a.null, b.null), z3.If(c, to_real(a.val), to_real(b.val)), "real")
    raise Unsupported("mixed text/number branches")


def _first(rows) -> Sym:
    result = null_sym()
    for e, v in reversed(rows):
        result = _ite(e, v[0], result)
    return result




def _text_to_num(x: Sym) -> Sym:
    """SQLite's text-to-number conversion. Literals convert exactly; symbolic text is modelled for the forms
    [-]digits[.d{1,3}] and otherwise as 0 (the leading-prefix rule is left to SQLite's re-check)."""
    if x.sort != "text":
        return x
    if z3.is_string_value(x.val):
        s = x.val.as_string().strip()
        try:
            return const(int(s)) if s.lstrip("-").isdigit() else const(float(s))
        except ValueError:
            return Sym(x.null, z3.IntVal(0), "int")
    v = x.val
    neg = z3.PrefixOf(z3.StringVal("-"), v)
    body = z3.If(neg, z3.SubString(v, 1, z3.Length(v) - 1), v)
    dot = z3.IndexOf(body, z3.StringVal("."), 0)
    ip = z3.If(dot >= 0, z3.SubString(body, 0, dot), body)
    fp = z3.If(dot >= 0, z3.SubString(body, dot + 1, z3.Length(body) - dot - 1), z3.StringVal(""))
    frac = z3.ToReal(z3.StrToInt(fp))
    scale = z3.If(z3.Length(fp) == 1, frac / 10, z3.If(z3.Length(fp) == 2, frac / 100, frac / 1000))
    well = z3.And(z3.InRe(ip, z3.Plus(z3.Range("0", "9"))),
                  z3.Or(dot < 0, z3.And(z3.InRe(fp, z3.Plus(z3.Range("0", "9"))), z3.Length(fp) <= 3)))
    mag = z3.ToReal(z3.StrToInt(ip)) + z3.If(dot >= 0, scale, z3.RealVal(0))
    return Sym(x.null, z3.If(well, z3.If(neg, -mag, mag), z3.RealVal(0)), "real")


def _num_to_text(enc: Encoder, x: Sym) -> Sym:
    if x.sort == "text":
        return x
    x = as_num(x)
    if x.sort == "int":
        v = z3.If(x.val >= 0, z3.IntToStr(x.val), z3.Concat(z3.StringVal("-"), z3.IntToStr(-x.val)))
        return Sym(x.null, v, "text")
    enc.uf_used = True
    f = z3.Function("uf|real2text", z3.RealSort(), z3.StringSort())
    return Sym(x.null, f(x.val), "text")


def compare(enc: Encoder, a: Sym, b: Sym, op: str) -> Sym:
    """SQLite comparison with affinity: a numeric column against text converts the text when it looks numeric,
    a text column against an affinity-less number compares as text; otherwise numbers sort before text."""
    a, b = as_num(a), as_num(b)
    if (a.sort == "text") != (b.sort == "text"):
        t, n = (a, b) if a.sort == "text" else (b, a)
        if n.aff == "num" and t.aff is None:
            t = _text_to_num(t)
        elif t.aff == "text" and n.aff is None:
            n = _num_to_text(enc, n)
        if (t.sort == "text") != (n.sort == "text"):
            # different storage classes: every number sorts before every text value
            lt = (a.sort != "text")
            res = {"=": False, "!=": True, "<": lt, "<=": lt, ">": not lt, ">=": not lt}[op]
            return tbool(z3.BoolVal(res), z3.Or(a.null, b.null))
        a, b = (t, n) if a.sort == "text" else (n, t)
    null = z3.Or(a.null, b.null)
    x, y = a.val, b.val
    if a.sort != "text" and a.sort != b.sort:
        x, y = to_real(x), to_real(y)
    if a.sort == "text":
        rel = {"=": x == y, "!=": x != y, "<": z3.StrLT(x, y) if hasattr(z3, "StrLT") else x < y,
               "<=": x <= y, ">": y < x, ">=": y <= x}[op]
    else:
        rel = {"=": x == y, "!=": x != y, "<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[op]
    return tbool(rel, null)


def like_regex(pattern: str):
    """SQLite LIKE (case-insensitive for ASCII letters) as a Z3 regular expression."""
    any_char = z3.Range(" ", "~")
    parts = []
    for ch in pattern:
        if ch == "%":
            parts.append(z3.Star(any_char))
        elif ch == "_":
            parts.append(any_char)
        elif ch.isalpha() and ch.isascii():
            parts.append(z3.Union(z3.Re(ch.lower()), z3.Re(ch.upper())))
        else:
            parts.append(z3.Re(ch))
    if not parts:
        return z3.Re("")
    return parts[0] if len(parts) == 1 else z3.Concat(*parts)


def _member(vals, rows):
    return z3.Or([z3.And(e, *[same(a, b) for a, b in zip(vals, v)]) for e, v in rows] or [z3.BoolVal(False)])


def _distinct(rows):
    out = []
    for i, (e, v) in enumerate(rows):
        dup = z3.Or([z3.And(rows[j][0], *[same(a, b) for a, b in zip(rows[j][1], v)]) for j in range(i)]
                    or [z3.BoolVal(False)])
        out.append((z3.And(e, z3.Not(dup)), v))
    return out


def _int_literal(e) -> int:
    if isinstance(e, E.Literal) and not e.is_string and e.this.isdigit():
        return int(e.this)
    raise Unsupported("non-literal LIMIT/OFFSET")


def _less(a: Sym, b: Sym, desc: bool):
    """Strict order of ORDER BY keys: NULLs first ascending (SQLite), last descending."""
    if desc:
        a, b = b, a
    a2, b2 = as_num(a), as_num(b)
    if (a2.sort == "text") != (b2.sort == "text"):
        lt = z3.BoolVal(a2.sort != "text")
    elif a2.sort == "text":
        lt = a2.val < b2.val
    else:
        lt = to_real(a2.val) < to_real(b2.val)
    return z3.Or(z3.And(a.null, z3.Not(b.null)), z3.And(z3.Not(a.null), z3.Not(b.null), lt))


def _precedes(kj, ki, desc, tie_first: bool):
    """Row j comes before row i in the ORDER BY (ties broken by position, as an approximation of scan order)."""
    result = z3.BoolVal(tie_first)
    for a, b, d in reversed(list(zip(kj, ki, desc))):
        result = z3.Or(_less(a, b, d), z3.And(same(a, b), result))
    return result


def differ(a: Out, b: Out):
    """The two results differ as sets."""
    if len(a.names) != len(b.names):
        return z3.Or([e for e, _ in a.rows + b.rows] or [z3.BoolVal(False)])
    left = [z3.And(e, z3.Not(_member(v, b.rows))) for e, v in a.rows]
    right = [z3.And(e, z3.Not(_member(v, a.rows))) for e, v in b.rows]
    return z3.Or(left + right or [z3.BoolVal(False)])
