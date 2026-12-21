"""DeltaRepair's edit model: align two canonical queries into localized deltas and apply them.

A delta is one AST site (query block + clause + item) where the current query and an alternative differ,
together with the alternative's fragment. Sites are aligned clause by clause in SQL's logical evaluation
order (FROM, WHERE, GROUP BY, HAVING, SELECT, DISTINCT, ORDER/LIMIT), recursing into nested query blocks
whose surrounding text is identical. When two blocks cannot be aligned the delta is the whole block.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sqlglot import exp as E

from .sqlnorm import QUERY, alias_of, and_all, conjuncts, has_aggregate, nested_queries, own_nodes, sources, sql

STAGE = {"cte": 0, "from": 1, "on": 1, "where": 2, "group": 3, "having": 4, "select": 5, "distinct": 6,
         "order": 7, "block": 8}
CLAUSE = {"from": "FROM", "on": "JOIN ... ON", "where": "WHERE", "group": "GROUP BY", "having": "HAVING",
          "select": "SELECT", "distinct": "DISTINCT", "order": "ORDER BY/LIMIT", "block": "query"}


@dataclass
class Edit:
    slot: str            # where | having | on | select | group | distinct | order | join | source | block
    op: str              # replace | add | drop | set
    key: object = None   # item index, join alias, ...
    new: E.Expression | None = None


@dataclass
class Delta:
    path: tuple
    slot: str
    op: str
    old: str | None
    new: str | None
    edits: list[Edit] = field(default_factory=list)

    @property
    def signature(self) -> tuple:
        return (self.path, self.slot, self.op, self.old, self.new)

    @property
    def stage(self) -> tuple:
        def one(p):
            return STAGE[p[1].split(":")[0]] if p[0] == "in" else {"cte": 0, "src": 1}.get(p[0], 0)
        last = STAGE["order"] + 0.5 if (self.slot, self.op) == ("from", "drop") else STAGE[self.slot.split(":")[0]]
        return tuple(one(p) for p in self.path) + (last,)

    def describe(self) -> str:
        where = CLAUSE[self.slot.split(":")[0]]
        if self.path:
            where += " of the nested query " + "/".join(str(p[0]) if isinstance(p, tuple) else str(p)
                                                        for p in self.path)
        if self.op == "add":
            return f"{where}: only one version has `{self.new}`"
        if self.op == "drop":
            return f"{where}: only one version has `{self.old}`"
        return f"{where}: `{self.old}` versus `{self.new}`"


# ---------------------------------------------------------------- navigation

def block_at(tree: E.Expression, path: tuple) -> E.Expression:
    node = tree
    for step in path:
        kind = step[0]
        if kind == "cte":
            node = node.args["with"].expressions[step[1]].this
        elif kind == "src":
            node = next(s for s in sources(node) if alias_of(s) == step[1]).this
        elif kind == "union":
            node = node.left if step[1] == 0 else node.right
        elif kind == "in":
            _, slot, idx, k = step
            node = nested_queries(_items(node, slot)[idx])[k]
        else:
            raise KeyError(step)
    return node


def _items(s: E.Select, slot: str) -> list[E.Expression]:
    if slot == "where":
        return conjuncts(s.args.get("where") and s.args["where"].this)
    if slot == "having":
        return conjuncts(s.args.get("having") and s.args["having"].this)
    if slot == "select":
        return list(s.expressions)
    if slot == "group":
        return list(s.args["group"].expressions) if s.args.get("group") else []
    if slot == "order":
        return [s.args["order"]] if s.args.get("order") else []
    if slot.startswith("on:"):
        j = _join(s, slot[3:])
        return conjuncts(j.args.get("on")) if j is not None else []
    raise KeyError(slot)


def _join(s: E.Select, alias: str) -> E.Join | None:
    return next((j for j in s.args.get("joins") or [] if alias_of(j.this) == alias), None)


def _set_items(s: E.Select, slot: str, items: list[E.Expression]) -> None:
    cond = and_all(items)
    if slot == "where":
        s.set("where", E.Where(this=cond) if cond is not None else None)
    elif slot == "having":
        s.set("having", E.Having(this=cond) if cond is not None else None)
    elif slot.startswith("on:"):
        _join(s, slot[3:]).set("on", cond)
    elif slot == "select":
        s.set("expressions", [x.copy() for x in items])
    elif slot == "group":
        s.set("group", E.Group(expressions=[x.copy() for x in items]) if items else None)


def aliases_in(e: E.Expression, bound: frozenset = frozenset()) -> set[str]:
    """Aliases that e refers to but does not bind itself (free aliases); nested blocks bind their own sources."""
    if isinstance(e, E.Select):
        bound = bound | {alias_of(s) for s in sources(e)}
    out = set()
    for n in own_nodes(e):
        if n is not e and isinstance(n, QUERY):
            out |= aliases_in(n, bound)
        elif isinstance(n, E.Column) and n.table and n.table.lower() not in bound:
            out.add(n.table.lower())
    return out


def dangling(tree: E.Expression) -> bool:
    """True if an edit separated a column reference from the source it refers to."""
    return bool(aliases_in(tree))


# ---------------------------------------------------------------- diff

def diff(cur: E.Expression, alt: E.Expression, path: tuple = ()) -> list[Delta]:
    """Localized deltas turning cur towards alt, in evaluation order."""
    out = list(_diff_query(cur, alt, path))
    out.sort(key=lambda d: d.stage)
    return out


def _block(cur, alt, path):
    return Delta(path, "block", "replace", sql(cur), sql(alt), [Edit("block", "replace", None, alt.copy())])


def _diff_query(c, a, path):
    if sql(c) == sql(a):
        return
    if type(c) is not type(a) or not isinstance(c, (E.Select, E.Union, E.Intersect, E.Except)):
        yield _block(c, a, path)
        return
    cw, aw = c.args.get("with"), a.args.get("with")
    cc, ac = (cw.expressions if cw else []), (aw.expressions if aw else [])
    if len(cc) != len(ac):
        yield _block(c, a, path)
        return
    for i, (x, y) in enumerate(zip(cc, ac)):
        yield from _diff_query(x.this, y.this, path + (("cte", i),))
    if not isinstance(c, E.Select):
        if bool(c.args.get("distinct")) != bool(a.args.get("distinct")):
            yield _block(c, a, path)
            return
        yield from _diff_query(c.left, a.left, path + (("union", 0),))
        yield from _diff_query(c.right, a.right, path + (("union", 1),))
        return
    yield from _diff_select(c, a, path)


def _diff_select(c: E.Select, a: E.Select, path):
    csrc = {alias_of(s): s for s in sources(c)}
    asrc = {alias_of(s): s for s in sources(a)}
    if not csrc or not asrc:
        yield _block(c, a, path)
        return
    only_a, only_c = set(asrc) - set(csrc), set(csrc) - set(asrc)
    c_where, a_where = _items(c, "where"), _items(a, "where")
    # FROM: sources present in one version only travel together with the WHERE conjuncts that mention them
    for al in sorted(only_a):
        if isinstance(asrc[al], E.Subquery):
            yield _block(c, a, path)
            return
        conds = [x for x in a_where if al in aliases_in(x) and not (aliases_in(x) & (only_a - {al}))]
        join = _join(a, al)
        edits = [Edit("source", "add", al, (join.copy() if join is not None else
                                             E.Join(this=asrc[al].copy(), kind="CROSS")))]
        edits += [Edit("where", "add", None, x.copy()) for x in conds if sql(x) not in map(sql, c_where)]
        yield Delta(path, "from", "add", None, sql(asrc[al]) + "".join(" AND " + sql(x) for x in conds), edits)
    for al in sorted(only_c):
        if isinstance(csrc[al], E.Subquery):
            yield _block(c, a, path)
            return
        if al == alias_of(sources(c)[0]):
            first = (c.args.get("joins") or [None])[0]
            if first is None or (first.side or "") or first.args.get("on"):
                continue
        rest = [e for slot in ("select", "group", "having", "order") for e in _items(c, slot) if al in aliases_in(e)]
        if rest:
            continue      # references must move to other sources first; the drop is retried after those deltas
        conds = [x for x in c_where if al in aliases_in(x)]
        yield Delta(path, "from", "drop", sql(csrc[al]) + "".join(" AND " + sql(x) for x in conds), None,
                    [Edit("source", "drop", al)] + [Edit("where", "drop", sql(x)) for x in conds])
    for al in sorted(set(csrc) & set(asrc)):
        x, y = csrc[al], asrc[al]
        if isinstance(x, E.Subquery) and isinstance(y, E.Subquery):
            yield from _diff_query(x.this, y.this, path + (("src", al),))
        elif type(x) is not type(y) or sql(x) != sql(y):
            yield _block(c, a, path)
            return
        jc, ja = _join(c, al), _join(a, al)
        side_c = (jc.side or "").upper() if jc is not None else ""
        side_a = (ja.side or "").upper() if ja is not None else ""
        if side_c != side_a and jc is not None and ja is not None:
            yield Delta(path, "from", "replace", f"{side_c or 'INNER'} JOIN {al}", f"{side_a or 'INNER'} JOIN {al}",
                        [Edit("join", "set", al, ja.copy())])
        elif jc is not None and ja is not None:
            yield from _diff_items(c, a, f"on:{al}", path)
    yield from _diff_items(c, a, "where", path, skip_alt=lambda e: bool(aliases_in(e) & only_a),
                           skip_cur=lambda e: bool(aliases_in(e) & only_c))
    cg, ag = _items(c, "group"), _items(a, "group")
    if sorted(map(sql, cg)) != sorted(map(sql, ag)):
        yield Delta(path, "group", "replace" if cg and ag else ("add" if ag else "drop"),
                    ", ".join(map(sql, cg)) or None, ", ".join(map(sql, ag)) or None,
                    [Edit("group", "replace", None, E.Tuple(expressions=[g.copy() for g in ag]))])
    yield from _diff_items(c, a, "having", path)
    cs, as_ = c.expressions, a.expressions
    if len(cs) == len(as_):
        for i, (x, y) in enumerate(zip(cs, as_)):
            if sql(x) != sql(y):
                yield from _nested_or_replace(c, "select", i, x, y, path)
    else:
        yield Delta(path, "select", "replace", ", ".join(map(sql, cs)), ", ".join(map(sql, as_)),
                    [Edit("select", "set", None, E.Tuple(expressions=[e.copy() for e in as_]))])
    if bool(c.args.get("distinct")) != bool(a.args.get("distinct")):
        yield Delta(path, "distinct", "add" if a.args.get("distinct") else "drop",
                    "DISTINCT" if c.args.get("distinct") else None, "DISTINCT" if a.args.get("distinct") else None,
                    [Edit("distinct", "set", None, a.args.get("distinct") and a.args["distinct"].copy())])
    co = tuple(sql(c.args[k]) if c.args.get(k) else "" for k in ("order", "limit", "offset"))
    ao = tuple(sql(a.args[k]) if a.args.get(k) else "" for k in ("order", "limit", "offset"))
    if co != ao:
        yield Delta(path, "order", "replace", " ".join(x for x in co if x) or None, " ".join(x for x in ao if x) or None,
                    [Edit("order", "set", None, E.Tuple(expressions=[
                        a.args[k].copy() if a.args.get(k) else E.Null() for k in ("order", "limit", "offset")]))])


def _skeleton(e: E.Expression) -> str:
    x = e.copy()
    for q in nested_queries(x):
        q.replace(E.Placeholder())
    return sql(x)


def _nested_or_replace(c, slot, idx, x, y, path):
    nx, ny = nested_queries(x), nested_queries(y)
    if nx and len(nx) == len(ny) and _skeleton(x) == _skeleton(y):
        for k, (qx, qy) in enumerate(zip(nx, ny)):
            yield from _diff_query(qx, qy, path + (("in", slot, idx, k),))
        return
    yield Delta(path, slot, "replace", sql(x), sql(y), [Edit(slot, "replace", idx, y.copy())])


def _similarity(x: E.Expression, y: E.Expression) -> float:
    cx = {sql(c) for c in x.find_all(E.Column)}
    cy = {sql(c) for c in y.find_all(E.Column)}
    if not cx and not cy:
        return 0.5 if type(x) is type(y) else 0.0
    return len(cx & cy) / len(cx | cy) + (0.01 if type(x) is type(y) else 0.0)


def _diff_items(c, a, slot, path, skip_alt=lambda e: False, skip_cur=lambda e: False):
    ci = [x for x in _items(c, slot)]
    ai = [y for y in _items(a, slot) if not skip_alt(y)]
    rest_c = [(i, x) for i, x in enumerate(ci) if not skip_cur(x)]
    pool = {}
    for y in ai:
        pool.setdefault(sql(y), []).append(y)
    left = []
    for i, x in rest_c:
        if pool.get(sql(x)):
            pool[sql(x)].pop()
        else:
            left.append((i, x))
    right = [y for ys in pool.values() for y in ys]
    pairs = sorted(((_similarity(x, y), i, j) for i, (_, x) in enumerate(left) for j, y in enumerate(right)),
                   reverse=True)
    used_l, used_r = set(), set()
    for s, i, j in pairs:
        if s <= 0 or i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        idx, x = left[i]
        yield from _nested_or_replace(c, slot, idx, x, right[j], path)
    for i, (idx, x) in enumerate(left):
        if i not in used_l:
            yield Delta(path, slot, "drop", sql(x), None, [Edit(slot, "drop", sql(x))])
    for j, y in enumerate(right):
        if j not in used_r:
            yield Delta(path, slot, "add", None, sql(y), [Edit(slot, "add", None, y.copy())])


# ---------------------------------------------------------------- apply

def apply(tree: E.Expression, delta: Delta) -> E.Expression:
    out = tree.copy()
    b = block_at(out, delta.path)
    for ed in delta.edits:
        if ed.slot == "block":
            if delta.path:
                b.replace(ed.new.copy())
            else:
                out = ed.new.copy()
            return out
        if ed.slot in ("where", "having") or ed.slot.startswith("on:"):
            items = _items(b, ed.slot)
            if ed.op == "replace":
                items[ed.key] = ed.new.copy()
            elif ed.op == "add":
                items.append(ed.new.copy())
            else:
                items = [x for x in items if sql(x) != ed.key] if isinstance(ed.key, str) else \
                    [x for i, x in enumerate(items) if i != ed.key]
            _set_items(b, ed.slot, items)
        elif ed.slot == "select":
            items = list(b.expressions)
            if ed.op == "replace":
                items[ed.key] = ed.new.copy()
            else:
                items = list(ed.new.expressions)
            _set_items(b, "select", items)
        elif ed.slot == "group":
            _set_items(b, "group", list(ed.new.expressions))
        elif ed.slot == "distinct":
            b.set("distinct", ed.new.copy() if ed.new is not None else None)
        elif ed.slot == "order":
            for k, v in zip(("order", "limit", "offset"), ed.new.expressions):
                b.set(k, None if isinstance(v, E.Null) else v.copy())
        elif ed.slot == "join":
            j = _join(b, ed.key)
            j.set("side", ed.new.args.get("side"))
            j.set("kind", ed.new.args.get("kind"))
            j.set("on", ed.new.args.get("on") and ed.new.args["on"].copy())
        elif ed.slot == "source":
            joins = list(b.args.get("joins") or [])
            if ed.op == "add":
                joins.append(ed.new.copy())
            elif alias_of(b.args["from"].this) == ed.key:      # promote the first (cross) join into FROM
                b.set("from", E.From(this=joins[0].this.copy()))
                joins = joins[1:]
            else:
                joins = [j for j in joins if alias_of(j.this) != ed.key]
            b.set("joins", joins)
    return out


# ---------------------------------------------------------------- site queries (coverage of the edited site)

def site_query(tree: E.Expression, delta: Delta) -> str | None:
    """SQL returning, for the edited block, the rowids of base rows whose treatment at the site differs between
    the two versions (SQLWitness-style coverage of one predicate, XData-style sibling conjuncts held true).
    None when the site is not a row-level predicate or projection, or the block is correlated."""
    if delta.slot == "select" and delta.edits and isinstance(delta.edits[0].key, int):
        kind = "value"
    elif delta.slot in ("where",) and delta.edits and delta.edits[0].slot == "where":
        kind = "filter"
    else:
        return None
    try:
        b = block_at(tree, delta.path)
    except (KeyError, StopIteration, IndexError):
        return None
    if not isinstance(b, E.Select) or not sources(b):
        return None
    base = [s for s in sources(b) if isinstance(s, E.Table)]
    if not base or _correlated(b):
        return None
    ed = delta.edits[0]
    if kind == "value":
        old, new = b.expressions[ed.key], ed.new
        if has_aggregate(old) or has_aggregate(new) or b.args.get("group"):
            return None
        cond = and_all(_items(b, "where") + [E.NullSafeNEQ(this=E.paren(old.copy()), expression=E.paren(new.copy()))])
    else:
        items = _items(b, "where")
        if ed.op == "replace":
            old, new, shared = items[ed.key], ed.new, [x for i, x in enumerate(items) if i != ed.key]
        elif ed.op == "add":
            old, new, shared = E.true(), ed.new, items
        else:
            target = next(x for x in items if sql(x) == ed.key)
            old, new, shared = target, E.true(), [x for x in items if x is not target]
        kept = lambda p: E.Case(ifs=[E.If(this=E.paren(p.copy()), true=E.Literal.number(1))],
                                default=E.Literal.number(0))
        cond = and_all(shared + [E.NEQ(this=kept(old), expression=kept(new))])
    q = E.Select(expressions=[E.alias_(E.Column(this=E.to_identifier("rowid"), table=E.to_identifier(alias_of(s), quoted=True)),
                                       alias_of(s), quoted=True) for s in base])
    q.set("from", b.args["from"].copy())
    q.set("joins", [j.copy() for j in b.args.get("joins") or []])
    if cond is not None:
        q.set("where", E.Where(this=cond))
    root_with = tree.args.get("with")
    if root_with is not None and delta.path and delta.path[0][0] != "cte":
        q.set("with", root_with.copy())
    return sql(q)


def _correlated(b: E.Select) -> bool:
    return bool(aliases_in(b))
