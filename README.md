# WitnessSQL 2 — AST-Guided Counterexample Synthesis for Semantic Debugging of LLM-Generated SQL

Given a question, a SQLite database and N candidate queries from one model, WitnessSQL repairs the
chosen query **one localized AST edit at a time**, and adjudicates each edit on a **counterexample
database synthesized for that edit**.

```
candidates ──► SC / MCS choice ──► current query
                                       │
          ┌────────────────────────────┴───────────────────────────┐
          │ DeltaRepair: align current vs. an alternative into     │
          │ clause-level deltas (FROM, WHERE, GROUP BY, HAVING,    │
          │ SELECT, DISTINCT, ORDER/LIMIT; nested blocks by path)  │
          └──────────────┬─────────────────────────────────────────┘
                         │ one delta: (current, current+δ, site query)
          ┌──────────────▼─────────────────────────────────────────┐
          │ WitnessSynth: d0 slice seeded by the site's rows,      │
          │ else bounded SMT (Z3) over both versions; every model  │
          │ re-executed in SQLite (CEGIS), then row-minimized      │
          └──────────────┬─────────────────────────────────────────┘
       bounded proof ◄───┤───► witness + rows the edited clause treats differently
       (δ pruned)        │
          ┌──────────────▼─────────────────────────────────────────┐
          │ judge (LLM) decides the delta on the witness; the      │
          │ rejected result becomes a counterexample that refuses  │
          │ any later edit reproducing it                          │
          └──────────────┬─────────────────────────────────────────┘
                         ▼
                accept δ (current ← current+δ) or keep; next delta
```

The two directions of the loop:

* **DeltaRepair → WitnessSynth.** The delta decides *what* counterexample to build: a database on which
  exactly this one edit changes the result. Because the pair differs at a single site, the synthesis
  problem is small (SMT applies even when the two candidates differ in many places), the site query
  (rows the edited predicate treats differently, with sibling conjuncts held) seeds real-row slicing,
  and a bounded UNSAT is a proof that the edit is irrelevant.
* **WitnessSynth → DeltaRepair.** The witness *localizes*: it prunes edits that do not change semantics,
  shows the concrete rows on which the edited clause behaves differently, and its verdict becomes a
  counterexample constraint for all later edits. Accepted edits from different candidates compose, so
  the final query can be one no candidate wrote.

## Layout

| file | role |
|---|---|
| `witnesssql/db.py` | read-only execution, schema/keys/foreign keys, storage classes, witness databases, EX comparison |
| `witnesssql/sqlnorm.py` | canonical AST: qualified columns, deterministic aliases and CTE/derived output names, inner-join conditions in WHERE |
| `witnesssql/delta.py` | delta alignment, application, dependency handling, site (coverage) queries |
| `witnesssql/symbolic.py` | bounded symbolic evaluator: tuple slots with existence flags, (null, value) cells, 3VL, SQLite affinity and integer division, joins, aggregates, GROUP BY/HAVING, DISTINCT, ORDER/LIMIT, set operations, (correlated) subqueries |
| `witnesssql/synth.py` | WitnessSynth: d0 slicing, SMT with CEGIS refinement, minimization, site trace |
| `witnesssql/judge.py` | LLM calls (cached), MCS baseline prompt, delta adjudication prompt |
| `witnesssql/repair.py` | DeltaRepair loop |
| `exp/` | BIRD Mini-Dev harness: `generate.py`, `run.py`, `report.py` (the only file reading gold SQL) |
| `tests/` | `python -m unittest discover -s tests` |

## Ideas taken from related systems

* VeriEQL: symbolic tuples with deleted flags and (NULL, VALUE) cells, iterating the bound from small to large,
  re-validating counterexamples on a real DBMS.
* XData: targeted constraints, so that the edited conjunct flips while its sibling conjuncts hold.
* SQLWitness: coverage SQL over the FROM product, which here is the site query.
* SQLDriller: row-deletion minimization with foreign-key closure.
* Qr-Hint: stage-ordered localization, FROM → WHERE → GROUP BY → HAVING → SELECT.
* DPC: the protocol of N=5 candidates, with SC and MCS as the comparison arms.

## Rules

* No table, column, value or question is special-cased. Value domains for synthesized rows come from
  the database itself and from the literals each column is compared with in the candidate queries.
* Inference never reads gold SQL. The 50 development questions (`work/run50`) were used to design and
  tune. The 450 test questions run only with the code hash recorded in `exp/FROZEN`.

## Running

Setup: `pip install -r requirements.txt` (Python 3.12); the judge and generator call the `claude` CLI.
The code expects the BIRD Mini-Dev files two levels up, in `work/`. Copies of the small ones are in `data/bird/`; the SQLite databases must be downloaded from BIRD Mini-Dev:

```
mkdir -p ../../work/run50 ../../work/db
cp data/bird/mini.jsonl data/bird/schemas.json ../../work/
cp data/bird/dev_sample.json ../../work/run50/sample.json     # the 50 dev question ids
# put the BIRD Mini-Dev SQLite files at ../../work/db/<db_id>.sqlite
```
`python exp/suite.py` rebuilds the TS row-subset databases in `data/suite/`.
`data/llm-cache/` holds every judge answer used for the reported numbers, so `exp/run.py test` reproduces them without new LLM calls.

```
python exp/generate.py dev            # or --import-from <earlier CLI cache>
python exp/run.py dev                 # all arms of exp/config.json
python exp/report.py dev
python exp/run.py freeze && python exp/run.py test && python exp/report.py test
```

## Results (frozen config `2752e13cc9692f47`, Haiku, N=5 candidates)

Test = 150 held-out BIRD Mini-Dev questions (fixed-seed sample stratified by database; the 50 dev questions excluded).
EX = BIRD execution accuracy on the real database; TS = EX plus agreement with gold on 3 row-subsampled copies of each database.

| arm | EX | EX % | vs MCS (+/−, McNemar p) | TS | judge calls |
|---|---|---|---|---|---|
| SC (majority vote) | 96 | 64.0 | −10 (+7/−17, 0.064) | 89 | 0 |
| MCS (LLM picks a candidate) | 106 | 70.7 | — | 96 | ~150 |
| **dr (DeltaRepair ↔ WitnessSynth)** | **111** | **74.0** | **+5 (+6/−1, 0.125)**, 95% CI [+0.0, +6.7] pts | 99 | 244 |
| pair (no delta decomposition) | 110 | 73.3 | +4 (+7/−3, 0.344) | 98 | 134 |
| no_witness (judge sees no counterexample) | 109 | 72.7 | +3 (+5/−2, 0.453) | 99 | 684 |
| no_smt (real-database slices only) | 109 | 72.7 | +3 (+5/−2, 0.453) | 99 | 159 |
| Pass@5 (oracle upper bound) | 121 | 80.7 | | | |

- dr closes 5 of the 15 questions between MCS and Pass@5 (33%), and 15 of 25 between SC and Pass@5 (60%).
- 11 of dr's correct final queries are hybrids that none of the 5 candidates contained.
- dr vs each ablation differs by 1–2 questions (all p ≥ 0.5): on 150 questions the components cannot be separated statistically.
  The clearest effects are on cost and failure mode: without witnesses the judge needs 2.8× the calls; without decomposition it breaks 3 correct queries instead of 1; without SMT almost no hybrid repairs are found (1 vs 11).
- Dev (50 questions, inspected during development): SC 33, MCS 37, dr 39, Pass@5 40.

Limitations: one model and one candidate pool; the test sample is small; SMT witnesses expose differences (NULLs, ties) that BIRD's EX mostly does not score; MCS itself varies by a few questions between LLM runs (the earlier WitnessSQL run of the same MCS prompt scored 109 on these 150).
