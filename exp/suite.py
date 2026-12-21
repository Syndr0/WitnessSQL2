"""Evaluation-only database suite (test-suite accuracy in the spirit of Zhong et al. 2020).

For every BIRD database, three deterministic pseudo-random row subsets (30%, 10%, 3% of each table).
They are independent of WitnessSynth and are used only by report.py, to measure whether a final query
agrees with the gold query beyond the one database BIRD's EX looks at.

usage: python exp/suite.py            -> data/suite/<db_id>-<k>.sqlite
"""
import sqlite3

from data import ROOT, WORK

FRACTIONS = ((300, 17), (100, 53), (30, 97))   # (per-mille kept, hash salt)
SUITE = ROOT / "data" / "suite"


def suite_paths(db_id: str):
    return [SUITE / f"{db_id}-{k}.sqlite" for k in range(len(FRACTIONS))]


def build(db_id: str) -> None:
    src = WORK / "db" / f"{db_id}.sqlite"
    for path, (keep, salt) in zip(suite_paths(db_id), FRACTIONS):
        if path.exists():
            continue
        tmp = path.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        con = sqlite3.connect(tmp)
        con.execute(f"ATTACH DATABASE '{src.resolve().as_uri()}?mode=ro&immutable=1' AS src")
        tables = con.execute("SELECT name, sql FROM src.sqlite_master WHERE type='table' "
                             "AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL").fetchall()
        for name, ddl in tables:
            con.execute(ddl)
            con.execute(f'INSERT INTO main."{name}" SELECT * FROM src."{name}" '
                        f"WHERE ((rowid * 2654435761 + {salt}) % 1000) < {keep}")
        con.commit()
        con.execute("DETACH DATABASE src")
        con.close()
        tmp.replace(path)


def main():
    SUITE.mkdir(parents=True, exist_ok=True)
    for p in sorted((WORK / "db").glob("*.sqlite")):
        build(p.stem)
        print("built", p.stem)


if __name__ == "__main__":
    main()
