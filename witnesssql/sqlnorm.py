"""Parse candidate SQL into one canonical AST so that independently written candidates become comparable.

Canonicalisation only applies rewrites that preserve the result *set* (BIRD's execution-accuracy criterion):
qualified columns, deterministic aliases, inner-join conditions in WHERE, symmetric comparisons ordered,
output aliases and ORDER BY without LIMIT dropped at the root.
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp as E
from sqlglot.optimizer.qualify import qualify

from .db import Schema

SYMMETRIC = (E.EQ, E.NEQ, E.NullSafeEQ, E.NullSafeNEQ)
FLIP = {E.GT: E.LT, E.LT: E.GT, E.GTE: E.LTE, E.LTE: E.GTE}
QUERY = (E.Select, E.Union, E.Intersect, E.Except)


class Unsupported(Exception):
    pass


# ---------------------------------------------------------------- tree helpers

def own_nodes(node: E.Expression):
    """Nodes of this query block, not descending into nested query blocks."""
    for n in node.walk(prune=lambda x: x is not node and isinstance(x, QUERY)):
        yield n


def nested_queries(node: E.Expression) -> list[E.Expression]:
    """Query blocks directly nested in node (in document order)."""
    return [n for n in own_nodes(node) if n is not node and isinstance(n, QUERY)]


def conjuncts(e: E.Expression | None) -> list[E.Expression]:
    if e is None:
        return []
    while isinstance(e, E.Paren):
        e = e.this
    if isinstance(e, E.And):
        return conjuncts(e.left) + conjuncts(e.right)
    return [e]


def and_all(items: list[E.Expression]) -> E.Expression | None:
    if not items:
        return None
    out = items[0].copy()
    for x in items[1:]:
        out = E.and_(out, x.copy(), copy=False)
    return out


def sql(e: E.Expression) -> str:
    return e.sql(dialect="sqlite")


def sources(select: E.Select) -> list[E.Expression]:
    """FROM sources in order: the FROM item, then each join's item."""
    out = []
    if select.args.get("from"):
        out.append(select.args["from"].this)
    out += [j.this for j in select.args.get("joins") or []]
    return out


def alias_of(source: E.Expression) -> str:
    return source.alias_or_name.lower()


# ---------------------------------------------------------------- canonicalisation

def parse(text: str) -> E.Expression:
    try:
        tree = sqlglot.parse_one(text.strip().rstrip(";"), read="sqlite")
    except sqlglot.errors.ParseError as exc:
        raise Unsupported(f"parse: {str(exc)[:80]}") from None
    if not isinstance(tree, QUERY):
        raise Unsupported("not a query")
    return tree


def normalize(text: str, schema: Schema) -> E.Expression:
    tree = parse(text)
    try:
        tree = qualify(tree, schema=schema.mapping(), dialect="sqlite", validate_qualify_columns=False,
                       quote_identifiers=True, identify=True)
    except Exception as exc:     # sqlglot raises several types for unresolvable names
        raise Unsupported(f"qualify: {str(exc)[:80]}") from None
    _rename_ctes(tree)
    _canonical_aliases(tree, {}, set())
    _canonical_columns(tree)
    for s in list(tree.find_all(E.Select)):
        _inner_joins_to_where(s)
    _root_outputs(tree)
    tree = tree.transform(_canonical_node)
    return tree


def _rename_ctes(tree: E.Expression) -> None:
    w = tree.args.get("with")
    if not w:
        return
    names = {}
    for i, cte in enumerate(w.expressions, 1):
        names[cte.alias.lower()] = f"cte{i}"
        cte.set("alias", E.TableAlias(this=E.to_identifier(f"cte{i}", quoted=True)))
    for t in tree.find_all(E.Table):
        if not t.args.get("db") and t.name.lower() in names:
            t.set("this", E.to_identifier(names[t.name.lower()], quoted=True))


def _canonical_aliases(node: E.Expression, env: dict[str, str], used: set[str]) -> None:
    if node.args.get("with"):
        for cte in node.args["with"].expressions:
            _canonical_aliases(cte.this, {}, set())
    if isinstance(node, (E.Union, E.Intersect, E.Except)):
        _canonical_aliases(node.left, env, used)
        _canonical_aliases(node.right, env, used)
        return
    if not isinstance(node, E.Select):
        return
    local, taken, derived = {}, set(used) | set(env.values()), 0
    for src in sources(node):
        if isinstance(src, E.Table):
            base = src.name.lower()
            new, k = base, 2
            while new in taken:
                new, k = f"{base}_{k}", k + 1
        elif isinstance(src, E.Subquery):
            derived += 1
            new = f"d{derived}"
            while new in taken:
                derived += 1
                new = f"d{derived}"
            _canonical_aliases(src.this, {}, set())
        else:
            raise Unsupported(f"source {type(src).__name__}")
        taken.add(new)
        local[alias_of(src)] = new
        src.set("alias", E.TableAlias(this=E.to_identifier(new, quoted=True),
                                      columns=(src.args.get("alias").args.get("columns")
                                               if src.args.get("alias") else None)))
    scope = {**env, **local}
    for n in own_nodes(node):
        if isinstance(n, E.Column) and n.table and n.table.lower() in scope:
            n.set("table", E.to_identifier(scope[n.table.lower()], quoted=True))
    for q in nested_queries(node):
        if isinstance(q.parent, E.Subquery) and q.parent in sources(node):
            continue      # derived tables were handled above (no LATERAL in SQLite)
        if isinstance(q.parent, E.CTE):
            continue
        _canonical_aliases(q, scope, taken)


def _leftmost(q: E.Expression) -> E.Select:
    while not isinstance(q, E.Select):
        q = q.left
    return q


def _branches(q: E.Expression) -> list[E.Select]:
    return [q] if isinstance(q, E.Select) else _branches(q.left) + _branches(q.right)


def _rename_outputs(q: E.Expression) -> dict[str, str]:
    """Name the outputs of a CTE or derived table c1, c2, ... by position; returns old -> new."""
    names = {}
    for k, p in enumerate(_leftmost(q).expressions, 1):
        names.setdefault(p.alias_or_name.lower(), f"c{k}")
    for b in _branches(q):
        old = {p.alias_or_name.lower(): f"c{k}" for k, p in enumerate(b.expressions, 1)}
        exprs = {p.alias_or_name.lower(): (p.this if isinstance(p, E.Alias) else p) for p in b.expressions}
        for c in list(own_nodes(b)):     # bare references to output aliases become the expressions themselves
            if isinstance(c, E.Column) and not c.table and c.name.lower() in exprs and \
                    isinstance(c.find_ancestor(E.Order, E.Having, E.Group, E.Select), (E.Order, E.Having, E.Group)):
                c.replace(exprs[c.name.lower()].copy())
        b.set("expressions", [E.alias_(p.this if isinstance(p, E.Alias) else p, f"c{k}", quoted=True)
                              for k, p in enumerate(b.expressions, 1)])
    return names


def _scope_columns(s: E.Select):
    """Columns that may refer to s's sources: s itself and nested blocks other than derived tables and CTEs
    (canonical aliases are unique along a scope chain, so nested blocks never rebind them)."""
    for n in own_nodes(s):
        if isinstance(n, E.Column):
            yield n
    for q in nested_queries(s):
        if isinstance(q.parent, E.CTE) or (isinstance(q.parent, E.Subquery) and q.parent in sources(s)):
            continue
        for b in _branches(q):
            yield from _scope_columns(b)


def _canonical_columns(tree: E.Expression) -> None:
    ctes = {}
    if tree.args.get("with"):
        for cte in tree.args["with"].expressions:
            ctes[cte.alias.lower()] = _rename_outputs(cte.this)
            cte.alias_column_names and cte.args["alias"].set("columns", None)
    for s in list(tree.find_all(E.Select)):
        for src in sources(s):
            if isinstance(src, E.Table) and src.name.lower() in ctes:
                names = ctes[src.name.lower()]
            elif isinstance(src, E.Subquery):
                names = _rename_outputs(src.this)
                if src.args.get("alias") is not None:
                    src.args["alias"].set("columns", None)
            else:
                continue
            al = alias_of(src)
            for c in _scope_columns(s):
                if c.table and c.table.lower() == al and c.name.lower() in names:
                    c.set("this", E.to_identifier(names[c.name.lower()], quoted=True))


def _inner_joins_to_where(select: E.Select) -> None:
    joins = select.args.get("joins") or []
    if any((j.side or "").upper() in ("RIGHT", "FULL") for j in joins):
        return
    moved = []
    for j in joins:
        if (j.side or "") == "" and (j.kind or "").upper() in ("", "INNER", "CROSS") and j.args.get("on"):
            moved += conjuncts(j.args["on"])
            j.set("on", None)
            j.set("kind", "CROSS")
    if moved:
        select.set("where", E.Where(this=and_all(conjuncts(select.args.get("where") and
                                                          select.args["where"].this) + moved)))


def _root_outputs(tree: E.Expression) -> None:
    """At the root, output names and ORDER BY without LIMIT do not affect the result set."""
    if not isinstance(tree, E.Select):
        return
    aliases = {p.alias.lower(): p.this for p in tree.expressions if isinstance(p, E.Alias)}
    order = tree.args.get("order")
    if order:
        if not tree.args.get("limit") and not tree.args.get("offset"):
            tree.set("order", None)
        else:
            for c in list(order.find_all(E.Column)):
                if not c.table and c.name.lower() in aliases:
                    c.replace(aliases[c.name.lower()].copy())
    tree.set("expressions", [p.this if isinstance(p, E.Alias) else p for p in tree.expressions])


def _canonical_node(n: E.Expression) -> E.Expression:
    if isinstance(n, E.Paren) and isinstance(n.this, (E.Column, E.Literal, E.Paren)):
        return n.this
    if isinstance(n, SYMMETRIC):
        a, b = n.left, n.right
        if sql(a) > sql(b):
            return type(n)(this=b, expression=a)
    if type(n) in FLIP and isinstance(n.left, E.Literal) and not isinstance(n.right, E.Literal):
        return FLIP[type(n)](this=n.right, expression=n.left)
    return n


def has_aggregate(e: E.Expression) -> bool:
    return any(isinstance(n, E.AggFunc) for n in own_nodes(e))


def tables_used(tree: E.Expression) -> set[str]:
    ctes = {c.alias.lower() for c in tree.find_all(E.CTE)}
    return {t.name.lower() for t in tree.find_all(E.Table) if t.name.lower() not in ctes}
