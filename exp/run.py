"""Run every arm on a split. Decisions are written before any scoring; gold SQL is never read here.

usage: python exp/run.py dev|test [--arms dr,pair] [--limit K]
       python exp/run.py freeze          record the code hash that the test split must match

Arms: sc (self-consistency), mcs (multiple-choice selection, DPC's baseline), and DeltaRepair variants
defined in config.json, each starting from the MCS choice and repairing it with the other candidates.
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

from data import CONFIG, HERE, ROOT, candidates, check_frozen, code_hash, db_path, questions, schema_text
from witnesssql import db, judge, repair, sqlnorm, synth

RUNS = HERE / "runs"


def settings(arm: dict) -> repair.Settings:
    cfg = dict(CONFIG["synth"])
    cfg["smt_bounds"] = tuple(cfg["smt_bounds"])
    return repair.Settings(decompose=arm.get("decompose", True), evidence=arm.get("evidence", "full"),
                           regression=arm.get("regression", True), confirm=arm.get("confirm", True),
                           max_judge=CONFIG["max_judge"],
                           max_steps=CONFIG["max_steps"],
                           synth=synth.Config(use_d0=arm.get("use_d0", True), use_smt=arm.get("use_smt", True), **cfg))


def clusters(results: dict[int, list]) -> list[list[int]]:
    """Candidates grouped by identical D0 result (multiset), largest first, ties by first index."""
    groups = []
    for i, out in results.items():
        hit = next((g for g in groups if Counter(out) == Counter(results[g[0]])), None)
        (hit.append(i) if hit else groups.append([i]))
    groups.sort(key=lambda g: (-len(g), g[0]))
    return groups


def decide(job) -> dict:
    rec, qs, arms, split = job
    out_path = RUNS / f"{CONFIG['name']}-{split}" / "decisions" / f"{rec['question_id']}.json"
    done = json.loads(out_path.read_text()) if out_path.exists() else {}
    if all(a in done for a in arms):
        return done
    try:
        path = db_path(rec["db_id"])
        llm = judge.LLM(ROOT / "data" / "llm-cache", CONFIG["model"])
        results = {}
        for i, q in enumerate(qs):
            if q:
                try:
                    results[i] = db.run(path, q, timeout=15)
                except db.QueryError:
                    pass
        groups = clusters(results)
        sc = groups[0][0] if groups else 0
        done.setdefault("candidates", qs)
        done.setdefault("clusters", groups)
        done["sc"] = dict(sql=qs[sc], index=sc)
        if len(groups) > 1:
            pool = [(qs[g[0]], results[g[0]]) for g in groups]
            k = judge.mcs_choice(llm(judge.mcs_prompt(schema_text(rec["db_id"]), rec, pool))["text"], len(pool))
            mcs = groups[k][0]
        else:
            mcs = sc
        done["mcs"] = dict(sql=qs[mcs], index=mcs)
        schema = db.schema_of(path)
        trees = {}
        for g in groups:
            for i in g:
                try:
                    t = sqlnorm.normalize(qs[i], schema)
                    if db.same(db.run(path, sqlnorm.sql(t), timeout=15), results[i]):
                        trees[i] = t
                except (sqlnorm.Unsupported, db.QueryError):
                    pass
        support = {i: len(g) for g in groups for i in g}
        for name, arm in CONFIG["arms"].items():
            if name not in arms or name in done:
                continue
            start = mcs
            t0 = time.monotonic()
            if start not in trees:
                done[name] = dict(sql=qs[start] if qs else None, steps=[], calls=0, note="champion not normalizable")
                continue
            seen, alts = {sqlnorm.sql(trees[start])}, []
            for i in sorted(trees, key=lambda i: (-support[i], i)):
                s = sqlnorm.sql(trees[i])
                if s not in seen:
                    seen.add(s)
                    alts.append(trees[i])
            sess = repair.Session(path, rec, lambda ts: schema_text(rec["db_id"], ts), llm, settings(arm))
            final = repair.repair(sess, trees[start], alts)
            fs = sqlnorm.sql(final)
            done[name] = dict(sql=fs if fs != sqlnorm.sql(trees[start]) else qs[start], changed=fs != sqlnorm.sql(trees[start]),
                              in_pool=fs in {sqlnorm.sql(t) for t in trees.values()},
                              steps=[asdict(s) for s in sess.steps], calls=sess.calls,
                              seconds=round(time.monotonic() - t0, 1))
    except Exception as exc:     # recorded; the question is retried on the next run
        done["error"] = f"{type(exc).__name__}: {exc}"[:300]
        done["trace"] = traceback.format_exc()[-1500:]
        return done
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(done, indent=1, default=str))
    tmp.replace(out_path)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "test", "freeze"])
    ap.add_argument("--arms", default=",".join(CONFIG["arms"]))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if args.split == "freeze":
        (HERE / "FROZEN").write_text(code_hash() + "\n")
        print("frozen", code_hash())
        return
    check_frozen(args.split)
    arms = args.arms.split(",")
    cands = candidates(args.split)
    recs = questions(args.split)[: args.limit]
    jobs = [(r, cands[r["question_id"]], arms, args.split) for r in recs]
    errors = 0
    with ProcessPoolExecutor(CONFIG["jobs"]) as pool:
        for k, d in enumerate(pool.map(decide, jobs), 1):
            if "error" in d:
                errors += 1
                print("error", d.get("error"))
            if k % 25 == 0:
                print(f"{k}/{len(jobs)} decided, {errors} errors", flush=True)
    print(f"decided {len(jobs)} errors {errors}")


if __name__ == "__main__":
    main()
