"""Development-only audit: was each judged edit decided the way the gold query behaves on its witness and on D0?

usage: python exp/audit.py dev [arms...]      (reads gold; never used by inference or on the test split)
"""
import json
import sys
from collections import Counter

from data import CONFIG, HERE, db_path, gold, questions
from witnesssql import db


def truth(schema, rows, g, cur, new):
    outs = db.outputs(schema, rows, [g, cur, new])
    a, b = db.same(outs[0], outs[1]), db.same(outs[0], outs[2])
    return "cur" if a and not b else "new" if b and not a else "neither"


def main():
    split, arms = sys.argv[1], sys.argv[2:] or ["dr"]
    assert split == "dev", "the audit reads gold and is for the development split only"
    folder = HERE / "runs" / f"{CONFIG['name']}-{split}" / "decisions"
    golds = gold(split)
    for arm in arms:
        on_w, on_d0 = Counter(), Counter()
        for rec in questions(split):
            path = db_path(rec["db_id"])
            schema = db.schema_of(path)
            d = json.loads((folder / f"{rec['question_id']}.json").read_text())
            for s in d.get(arm, {}).get("steps", []):
                if s["status"] != "judged" or not s.get("cur"):
                    continue
                g = golds[rec["question_id"]]
                if s.get("witness"):
                    on_w[(s["verdict"], truth(schema, s["witness"], g, s["cur"], s["new"]))] += 1
                try:
                    G, C, N = (db.run(path, q, timeout=30) for q in (g, s["cur"], s["new"]))
                    t = "cur" if db.same(G, C) and not db.same(G, N) else "new" if db.same(G, N) and not db.same(G, C) \
                        else ("d0-equal" if db.same(C, N) else "neither")
                except db.QueryError:
                    t = "error"
                on_d0[(s["verdict"], t)] += 1
        print(arm, "verdict vs gold on witness:", dict(sorted(on_w.items())))
        print(arm, "verdict vs gold on D0     :", dict(sorted(on_d0.items())))


if __name__ == "__main__":
    main()
