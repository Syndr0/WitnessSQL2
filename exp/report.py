"""Score frozen decisions against gold SQL (the only place gold is read).

usage: python exp/report.py dev|test [--base mcs]
EX is BIRD's criterion: the result set of the final query equals the gold result set on the database.
TS (test-suite style) additionally requires equal results on the three evaluation-only subsets of suite.py,
i.e. semantic agreement beyond the single database EX looks at.
"""
import argparse
import json
import random
from collections import Counter
from math import comb

from data import CONFIG, HERE, candidates, db_path, gold, questions
from suite import suite_paths
from witnesssql import db


def mcnemar(a, b):
    p = sum(x and not y for x, y in zip(a, b))
    m = sum(y and not x for x, y in zip(a, b))
    n, k = p + m, min(p, m)
    pv = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return p, m, pv


def boot(a, b, reps=4000, seed=7):
    rng = random.Random(seed)
    n = len(a)
    diffs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n * 100)
    diffs.sort()
    return diffs[int(0.025 * reps)], diffs[int(0.975 * reps)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("--base", default="mcs")
    args = ap.parse_args()
    folder = HERE / "runs" / f"{CONFIG['name']}-{args.split}"
    recs = questions(args.split)
    golds, cands = gold(args.split), candidates(args.split)
    arms = ["sc", "mcs"] + list(CONFIG["arms"])
    ex = {a: [] for a in arms + ["pass@N"]}
    ts = {a: [] for a in arms}
    stats = {a: Counter() for a in CONFIG["arms"]}
    steps = {a: Counter() for a in CONFIG["arms"]}
    rows = []
    for rec in recs:
        qid = rec["question_id"]
        path = db_path(rec["db_id"])
        d = json.loads((folder / "decisions" / f"{qid}.json").read_text())
        g = db.run(path, golds[qid], timeout=60)
        cache, tcache = {}, {}
        suite = []
        for sp in suite_paths(rec["db_id"]):
            try:
                suite.append((sp, db.run(sp, golds[qid], timeout=60)))
            except db.QueryError:
                pass

        def suite_ok(q):
            if q not in tcache:
                ok = correct(q)
                for sp, gs in suite:
                    if not ok:
                        break
                    try:
                        ok = db.same(db.run(sp, q, timeout=30), gs)
                    except db.QueryError:
                        ok = False
                tcache[q] = ok
            return tcache[q]

        def correct(q):
            if not q:
                return False
            if q not in cache:
                try:
                    cache[q] = db.same(db.run(path, q, timeout=30), g)
                except db.QueryError:
                    cache[q] = False
            return cache[q]
        row = dict(question_id=qid, difficulty=rec["difficulty"])
        for a in arms:
            ok = correct(d[a]["sql"]) if a in d else False
            ex[a].append(ok)
            row[a] = ok
            row[a + ":ts"] = suite_ok(d[a]["sql"]) if a in d else False
            ts[a].append(row[a + ":ts"])
        ex["pass@N"].append(any(correct(q) for q in cands[qid]))
        for a in CONFIG["arms"]:
            if a not in d:
                continue
            x = d[a]
            stats[a]["calls"] += x.get("calls", 0)
            if x.get("changed"):
                start_ok = row["mcs"]
                stats[a]["changed"] += 1
                stats[a]["hybrid" if not x.get("in_pool") else "pool"] += 1
                stats[a]["fixed"] += row[a] and not start_ok
                stats[a]["broke"] += start_ok and not row[a]
                if not x.get("in_pool"):
                    stats[a]["hybrid_correct"] += row[a]
            for s in x.get("steps", []):
                steps[a][s["status"] if s["status"] != "judged" else f"judged:{s['verdict']}"] += 1
                if s.get("source"):
                    steps[a][f"source:{s['source']}"] += 1
        rows.append(row)
    n = len(recs)
    sc_ok = ex["sc"]
    print(f"split={args.split} n={n}  Pass@N={sum(ex['pass@N'])} ({100 * sum(ex['pass@N']) / n:.1f}%)")
    print(f"{'arm':14} {'EX':>4} {'EX%':>6}  {'vs ' + args.base:>10} {'95% CI':>15} {'+/-':>8} {'p':>6}   "
          f"{'SC-right':>8} {'SC-wrong':>8}   {'TS':>4} {'TS vs ' + args.base:>10} {'+/-':>8} {'p':>6}")
    for a in arms:
        e = ex[a]
        p, m, pv = mcnemar(e, ex[args.base])
        lo, hi = boot([int(x) for x in e], [int(x) for x in ex[args.base]])
        right = sum(x for x, s in zip(e, sc_ok) if s)
        wrong = sum(x for x, s in zip(e, sc_ok) if not s)
        print(f"{a:14} {sum(e):4} {100 * sum(e) / n:6.1f}  {100 * (sum(e) - sum(ex[args.base])) / n:+10.1f} "
              f"[{lo:+5.1f},{hi:+5.1f}] {f'+{p}/-{m}':>8} {pv:6.3f}   {right:4}/{sum(sc_ok):<3} {wrong:4}/{n - sum(sc_ok):<3}"
              f"   {sum(ts[a]):4} {100 * (sum(ts[a]) - sum(ts[args.base])) / n:+10.1f} "
              f"{'+%d/-%d' % mcnemar(ts[a], ts[args.base])[:2]:>8} {mcnemar(ts[a], ts[args.base])[2]:6.3f}")
    print("\nrepair statistics (changed = final differs from the starting choice; hybrid = not one of the candidates)")
    for a in CONFIG["arms"]:
        print(f"  {a:14} {dict(stats[a])}")
        print(f"  {'':14} steps {dict(sorted(steps[a].items()))}")
    (folder / "report.json").write_text(json.dumps(dict(n=n, ex={a: sum(v) for a, v in ex.items()},
                                                         ts={a: sum(v) for a, v in ts.items()}, rows=rows,
                                                         stats={a: dict(s) for a, s in stats.items()},
                                                         steps={a: dict(s) for a, s in steps.items()}), indent=1))


if __name__ == "__main__":
    main()
