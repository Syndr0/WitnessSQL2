"""DeltaRepair: repair the current query one localized edit at a time, each edit adjudicated on a witness.

  1. DeltaRepair aligns the current query with an alternative candidate into deltas (clause-level AST edits),
     in SQL evaluation order, and hands WitnessSynth one delta at a time: the pair (current, current+delta)
     plus the delta's site query.
  2. WitnessSynth returns a minimal database where that single edit changes the result, a bounded proof that
     it does not (the delta is pruned), or nothing.
  3. The judge sees the delta, the witness and the rows the edited clause treats differently, and decides.
  4. Every verdict becomes a counterexample: (witness, rejected result). A later edit that reproduces a result
     already rejected on some witness is refused without asking the judge (CEGIS-style), so verdicts compose.
The final query can combine clauses from several candidates, i.e. it need not be one of them.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from sqlglot import exp as E

from . import db, judge, synth
from .delta import Delta, Edit, apply, dangling, diff, site_query
from .sqlnorm import sql, tables_used


@dataclass
class Settings:
    decompose: bool = True          # False: one delta per alternative = the whole query (pair-level ablation)
    evidence: str = "full"          # full | data (witness without site/delta) | none (no witness at all)
    regression: bool = True
    confirm: bool = True            # accept an edit only if the judge prefers it in both X/Y orders
    max_judge: int = 6
    max_steps: int = 16             # deltas examined per question (judged or not)
    synth: synth.Config = field(default_factory=synth.Config)


@dataclass
class Step:
    delta: str
    slot: str
    op: str
    status: str
    source: str | None = None
    verdict: str | None = None
    ms: int = 0
    cur: str | None = None          # the pair that was judged and its witness, for auditing
    new: str | None = None
    witness: dict | None = None


def _key_columns(schema) -> dict[str, set[str]]:
    out = {}
    for t, tab in schema.tables.items():
        cols = {c.lower() for k in tab.uniques for c in k}
        cols |= {c.lower() for child, _, _ in tab.fks for c in child}
        out[t] = cols
    return out


def _mentioned(*trees) -> set[str]:
    return {c.name.lower() for t in trees for c in t.find_all(E.Column)}


def _site_label(d: Delta) -> str:
    if d.slot == "select":
        return "Rows on which the two SELECT expressions differ"
    return "Rows that the differing WHERE condition treats differently (kept by exactly one version)"


def _describe(d: Delta, x_is_cur: bool) -> str:
    cur_frag, new_frag = d.old, d.new
    xf, yf = (cur_frag, new_frag) if x_is_cur else (new_frag, cur_frag)
    where = d.describe().split(":")[0]
    if xf is None:
        return f"{where}: only Y has `{yf}`"
    if yf is None:
        return f"{where}: only X has `{xf}`"
    return f"{where}: X has `{xf}`, Y has `{yf}`"


class Session:
    """State for one question: D0 results cache, regression tests, judge budget."""

    def __init__(self, path: Path, rec: dict, schema_text, llm, settings: Settings):
        self.path, self.rec, self.schema_text, self.llm, self.s = path, rec, schema_text, llm, settings
        self.schema = db.schema_of(path)
        self.keys = _key_columns(self.schema)
        self.d0 = {}
        self.tests: list[tuple[dict, list]] = []
        self.calls = 0
        self.steps: list[Step] = []

    def run_d0(self, q: str):
        if not q:
            return None
        if q not in self.d0:
            try:
                self.d0[q] = db.run(self.path, q, timeout=15)
            except db.QueryError:
                self.d0[q] = None
        return self.d0[q]

    def rejected_before(self, q: str) -> bool:
        return any(db.same(db.outputs(self.schema, rows, [q])[0], rejected) for rows, rejected in self.tests)

    def judge(self, cur: E.Expression, new: E.Expression, d: Delta, w: synth.Witness | None, tables) -> str:
        """Returns 'new', 'cur' or 'either'. The X/Y order is a deterministic hash of question and delta; with
        confirm, a preference for the edit must survive the swapped order (pairwise-judge debiasing)."""
        h = hashlib.sha256(f"{self.rec['question_id']}|{d.signature}".encode()).digest()[0]
        first = self._ask(cur, new, d, w, tables, h % 2 == 0)
        if first != "new" or not self.s.confirm:
            return first
        return "new" if self._ask(cur, new, d, w, tables, h % 2 != 0) == "new" else "either"

    def _ask(self, cur, new, d, w, tables, x_is_cur: bool) -> str:
        cs, ns = sql(cur), sql(new)
        x, y = (cs, ns) if x_is_cur else (ns, cs)
        where = _describe(d, x_is_cur) if self.s.evidence == "full" and (d.slot != "block" or d.path) else None
        wit = None
        if w is not None and self.s.evidence in ("full", "data"):
            names = _mentioned(cur, new)
            out_c, out_n = w.out_a, w.out_b
            wit = dict(source=w.source, rows=judge.compact(w.rows, names, self.keys),
                       out_x=[list(r) for r in (out_c if x_is_cur else out_n)],
                       out_y=[list(r) for r in (out_n if x_is_cur else out_c)])
            if self.s.evidence == "full" and w.site_rows and len(w.site_rows) < max(len(v) for v in w.rows.values()):
                wit["site"] = [{al: judge.compact({al: [r]}, names, {al: self.keys.get(tables.get(al, al), set())})[al][0]
                                for al, r in item.items() if r} for item in w.site_rows]
                wit["site_label"] = _site_label(d)
        prompt = judge.delta_prompt(self.schema_text(_tables(cur, new)), self.rec, x, y,
                                    self.run_d0(x), self.run_d0(y), where, wit)
        self.calls += 1
        choice = judge.delta_choice(self.llm(prompt)["text"])
        if choice == "either":
            return "either"
        return "cur" if (choice == "X") == x_is_cur else "new"


def _safe_sql(cur, d) -> str:
    try:
        t = apply(cur, d)
        return "" if dangling(t) else sql(t)
    except Exception:
        return ""


def _tables(*trees) -> set[str]:
    return set().union(*(tables_used(t) for t in trees))


def repair(sess: Session, champion: E.Expression, alternatives: list[E.Expression]) -> E.Expression:
    s = sess.s
    cur = champion
    tried = set()
    for alt in alternatives:
        while sess.calls < s.max_judge and len(sess.steps) < s.max_steps:
            if sql(cur) == sql(alt):
                break
            pending = [d for d in (diff(cur, alt) if s.decompose else []) if d.signature not in tried]
            # edits that change the answer on the user's database are adjudicated first (stage order kept within)
            base = sess.run_d0(sql(cur))
            pending.sort(key=lambda d: db.same(base, sess.run_d0(_safe_sql(cur, d))))
            whole = Delta((), "block", "replace", sql(cur), sql(alt), [Edit("block", "replace", None, alt.copy())])
            if not pending and whole.signature not in tried:
                pending = [whole]          # residual: the deltas left are interdependent; compare whole queries
            if not pending:
                break
            d = pending[0]
            tried.add(d.signature)
            new = apply(cur, d)
            step = Step(d.describe()[:300], d.slot, d.op, "")
            sess.steps.append(step)
            if dangling(new):
                step.status = "dangling"
                continue
            ns = sql(new)
            if sess.run_d0(ns) is None:
                step.status = "invalid"
                continue
            w = None
            if s.evidence != "none":
                try:
                    site = site_query(cur, d) if s.decompose else None
                    r = synth.synthesize(sess.path, cur, new, site, s.synth)
                except Exception as exc:      # a synthesis failure only loses this delta's evidence
                    step.status = f"synth error: {type(exc).__name__}"
                    continue
                step.ms = r.ms
                if r.status != "witness":
                    step.status = r.status
                    continue
                w = r.witness
                step.source = w.source
            if s.regression and sess.rejected_before(ns):
                step.status = "regression"
                continue
            verdict = sess.judge(cur, new, d, w, {**synth.base_aliases(cur), **synth.base_aliases(new)})
            step.status, step.verdict, step.cur, step.new = "judged", verdict, sql(cur), ns
            step.witness = w.rows if w is not None else None
            if w is not None and verdict != "either":
                sess.tests.append((w.rows, w.out_a if verdict == "new" else w.out_b))
            if verdict == "new":
                cur = new
        if sess.calls >= s.max_judge or len(sess.steps) >= s.max_steps:
            break
    return cur
