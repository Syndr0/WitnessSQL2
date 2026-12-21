import sqlite3
import sys
from pathlib import Path

import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DDL = """
CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT NOT NULL, city TEXT, vip INTEGER);
CREATE TABLE orders (oid INTEGER PRIMARY KEY, cid INTEGER REFERENCES customer(id), amount REAL, qty INTEGER,
                     status TEXT, day TEXT);
CREATE TABLE item (iid INTEGER PRIMARY KEY, oid INTEGER NOT NULL REFERENCES orders(oid), sku TEXT, price INTEGER);
"""

ROWS = {
    "customer": [(1, "Ann", "Paris", 1), (2, "Bob", "Rome", 0), (3, "Cid", None, None), (4, "Dee", "Paris", 0)],
    "orders": [(10, 1, 50.0, 2, "paid", "2020-01-05"), (11, 1, 20.0, 1, "open", "2021-03-01"),
               (12, 2, 70.0, 3, "paid", "2021-07-09"), (13, 4, None, 1, "Paid", "2022-02-02")],
    "item": [(100, 10, "a", 5), (101, 10, "b", 7), (102, 12, "a", 5)],
}


_DIR = tempfile.TemporaryDirectory()


def make_d0() -> Path:
    path = Path(_DIR.name) / "shop.sqlite"
    if path.exists():
        return path
    con = sqlite3.connect(path)
    con.executescript(DDL)
    for t, rows in ROWS.items():
        for r in rows:
            con.execute(f"INSERT INTO {t} VALUES ({','.join('?' * len(r))})", r)
    con.commit()
    con.close()
    return path
