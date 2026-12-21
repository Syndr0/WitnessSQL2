"""SQLite access: read-only execution on the real database (D0), schema metadata, witness databases.

Everything here is generic SQLite behaviour; nothing depends on a particular database or question.
"""
from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROW_CAP = 100_000
OPS_PER_SECOND = 20_000_000      # measured SQLite VM rate; converts a nominal timeout into an instruction budget
_TICK = 1000
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
_DENIED_FUNCTIONS = {"load_extension", "writefile", "readfile", "edit", "fts3_tokenizer"}


class QueryError(Exception):
    pass


def _guard(con: sqlite3.Connection, timeout: float) -> None:
    def authorize(action, a, b, *_):
        if action not in _ALLOWED or (action == sqlite3.SQLITE_FUNCTION and (b or "").lower() in _DENIED_FUNCTIONS):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    con.set_authorizer(authorize)
    # The budget is counted in VM instructions so that a query's fate does not depend on machine load;
    # the wall clock is only a backstop at four times the nominal time.
    left, hard = [int(timeout * OPS_PER_SECOND) // _TICK], time.monotonic() + 4 * timeout

    def tick():
        left[0] -= 1
        return int(left[0] < 0 or time.monotonic() > hard)
    con.set_progress_handler(tick, _TICK)
    con.text_factory = lambda v: v.decode("utf8", "replace")


def open_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True, check_same_thread=False)


def query(con: sqlite3.Connection, sql: str, timeout: float = 15.0) -> list[tuple]:
    """Run one read-only SELECT. Errors, timeouts and oversized results raise QueryError."""
    _guard(con, timeout)
    try:
        cur = con.execute(sql)
        if cur.description is None:
            raise QueryError("not a query")
        out = cur.fetchmany(ROW_CAP + 1)
    except sqlite3.Error as exc:
        raise QueryError(str(exc)) from None
    finally:
        con.set_authorizer(None)
        con.set_progress_handler(None, 0)
    if len(out) > ROW_CAP:
        raise QueryError("result exceeds row cap")
    return out


def run(path: Path, sql: str, timeout: float = 15.0) -> list[tuple]:
    with closing(open_ro(path)) as con:
        return query(con, sql, timeout)


def norm(v):
    """Value normalisation used for result comparison: numbers compare by value, as Python sets do."""
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def same(a: list[tuple] | None, b: list[tuple] | None) -> bool:
    """BIRD execution accuracy: result sets are equal (order and duplicates ignored)."""
    if a is None or b is None:
        return False
    return {tuple(map(norm, r)) for r in a} == {tuple(map(norm, r)) for r in b}


# ---------------------------------------------------------------- schema

def affinity(decl: str) -> str:
    """SQLite column affinity rules (section 3.1 of the datatype documentation)."""
    d = (decl or "").upper()
    if "INT" in d:
        return "int"
    if any(k in d for k in ("CHAR", "CLOB", "TEXT")):
        return "text"
    if "BLOB" in d or not d:
        return "blob"
    if any(k in d for k in ("REAL", "FLOA", "DOUB")):
        return "real"
    return "numeric"


@dataclass
class Column:
    name: str
    decl: str
    notnull: bool
    pk: int
    default: object = None

    @property
    def affinity(self) -> str:
        return affinity(self.decl)


@dataclass
class Table:
    name: str
    sql: str
    columns: list[Column]
    uniques: list[tuple[str, ...]] = field(default_factory=list)   # includes the primary key
    fks: list[tuple[tuple[str, ...], str, tuple[str, ...]]] = field(default_factory=list)

    def col(self, name: str) -> Column:
        n = name.lower()
        return next(c for c in self.columns if c.name.lower() == n)

    @property
    def key(self) -> tuple[str, ...]:
        pk = sorted((c for c in self.columns if c.pk), key=lambda c: c.pk)
        return tuple(c.name for c in pk)


@dataclass
class Schema:
    tables: dict[str, Table]        # keyed by lower-case name

    def table(self, name: str) -> Table:
        return self.tables[name.lower()]

    def mapping(self) -> dict[str, dict[str, str]]:
        """sqlglot schema mapping."""
        return {t: {c.name.lower(): (c.decl or "TEXT") for c in tab.columns} for t, tab in self.tables.items()}

    def ddl(self) -> str:
        return ";\n".join(t.sql for t in self.tables.values()) + ";"


def read_schema(con: sqlite3.Connection) -> Schema:
    tables = {}
    for name, sql in con.execute("SELECT name, sql FROM sqlite_master WHERE type='table' "
                                 "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL"):
        cols = [Column(r[1], r[2] or "", bool(r[3]), r[5], r[4]) for r in con.execute(f'PRAGMA table_info("{name}")')]
        t = Table(name, sql, cols)
        if t.key:
            t.uniques.append(t.key)
        for idx in con.execute(f'PRAGMA index_list("{name}")'):
            if idx[2]:
                key = tuple(r[2] for r in con.execute(f'PRAGMA index_info("{idx[1]}")'))
                if key and key not in t.uniques:
                    t.uniques.append(key)
        fks = {}
        for r in con.execute(f'PRAGMA foreign_key_list("{name}")'):
            fks.setdefault(r[0], [r[2], [], []])
            fks[r[0]][1].append(r[3])
            fks[r[0]][2].append(r[4])
        for parent, child_cols, parent_cols in fks.values():
            if parent_cols[0] is None:   # REFERENCES parent: the parent's primary key
                parent_cols = []
            t.fks.append((tuple(child_cols), parent, tuple(parent_cols)))
        tables[name.lower()] = t
    for t in tables.values():           # resolve implicit parent keys; drop references to missing tables
        fixed = []
        for child, parent, pcols in t.fks:
            p = tables.get(parent.lower())
            if p is None:
                continue
            pcols = pcols or p.key
            if len(pcols) == len(child) and all(any(c.name.lower() == x.lower() for c in p.columns) for x in pcols):
                fixed.append((child, p.name, tuple(pcols)))
        t.fks = fixed
    return Schema(tables)


@lru_cache(maxsize=64)
def schema_of(path: Path) -> Schema:
    with closing(open_ro(path)) as con:
        return read_schema(con)


@lru_cache(maxsize=4096)
def storage(path: Path, table: str, column: str) -> str:
    """Storage class actually used by a column in D0 ('int', 'real' or 'text'); affinity alone misleads
    for NUMERIC/DATE columns that hold text."""
    with closing(open_ro(path)) as con:
        rows = con.execute(f'SELECT typeof("{column}"), COUNT(*) FROM (SELECT "{column}" FROM "{table}" '
                           f'WHERE "{column}" IS NOT NULL LIMIT 500) GROUP BY 1').fetchall()
    kinds = {k: n for k, n in rows}
    if not kinds:
        aff = schema_of(path).table(table).col(column).affinity
        return {"int": "int", "real": "real", "numeric": "real"}.get(aff, "text")
    if kinds.get("text", 0) or kinds.get("blob", 0):
        return "text"
    return "real" if kinds.get("real", 0) else "int"


@lru_cache(maxsize=4096)
def sample_values(path: Path, table: str, column: str, k: int = 8) -> tuple:
    """Frequent real values of a column, used to make synthesized witnesses look like real data."""
    with closing(open_ro(path)) as con:
        rows = con.execute(f'SELECT "{column}" FROM (SELECT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL '
                           f'LIMIT 2000) GROUP BY 1 ORDER BY COUNT(*) DESC LIMIT {k}').fetchall()
    return tuple(r[0] for r in rows if not isinstance(r[0], bytes))


# ---------------------------------------------------------------- witness databases

class WitnessDB:
    """A small in-memory database with the real DDL. rows: {table: [{column: value}]}"""

    def __init__(self, schema: Schema, rows: dict[str, list[dict]]):
        self.schema, self.rows = schema, rows
        self.con = sqlite3.connect(":memory:", check_same_thread=False)
        for t in schema.tables.values():
            self.con.execute(t.sql)
        fk = True
        try:
            self.con.execute("PRAGMA foreign_keys=ON")
            self._insert()
        except sqlite3.DatabaseError as exc:
            if "foreign key mismatch" not in str(exc):
                raise QueryError(str(exc)) from None
            fk = False
        if not fk:      # BIRD DDL sometimes references non-unique parent columns; SQLite then refuses all inserts
            self.con.execute("PRAGMA foreign_keys=OFF")
            for t in rows:
                self.con.execute(f'DELETE FROM "{self.schema.table(t).name}"')
            try:
                self._insert()
            except sqlite3.DatabaseError as exc:
                raise QueryError(str(exc)) from None

    def _insert(self) -> None:
        for t in _parents_first(self.schema, self.rows):
            name = self.schema.table(t).name
            for r in self.rows[t]:
                cols = list(r)
                self.con.execute(f'INSERT INTO "{name}" ({", ".join(chr(34) + c + chr(34) for c in cols)}) '
                                 f'VALUES ({", ".join("?" * len(cols))})', [r[c] for c in cols])

    def query(self, sql: str, timeout: float = 5.0) -> list[tuple]:
        return query(self.con, sql, timeout)

    def size(self) -> int:
        return sum(len(v) for v in self.rows.values())

    def close(self) -> None:
        self.con.close()


def _parents_first(schema: Schema, rows: dict) -> list[str]:
    order, seen = [], set()

    def visit(t, stack=()):
        if t in seen or t in stack:
            return
        for _, parent, _ in schema.table(t).fks:
            if parent.lower() in rows:
                visit(parent.lower(), stack + (t,))
        seen.add(t)
        order.append(t)
    for t in rows:
        visit(t.lower())
    return order


def outputs(schema: Schema, rows: dict, sqls: list[str]) -> list[list[tuple] | None]:
    """Execute several queries on one witness; None where a query fails there."""
    try:
        w = WitnessDB(schema, rows)
    except QueryError:
        return [None] * len(sqls)
    out = []
    for s in sqls:
        try:
            out.append(w.query(s))
        except QueryError:
            out.append(None)
    w.close()
    return out
