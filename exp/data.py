"""BIRD Mini-Dev access for the experiments. Inference code uses questions(), candidates(), schema_text();
gold SQL is read only by gold(), which only report.py calls."""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
WORK = (ROOT / ".." / ".." / "work").resolve()
CONFIG = json.loads((HERE / "config.json").read_text())
CANDIDATES = ROOT / "data" / "candidates"
TEST_SIZE = 150      # held-out questions evaluated; a fixed-seed sample stratified by database


def questions(split: str) -> list[dict]:
    """dev = the 50 questions inspected during development (work/run50); test = a stratified sample of the other questions."""
    items = [json.loads(x) for x in (WORK / "mini.jsonl").read_text().splitlines() if x.strip()]
    dev = {r["question_id"] for r in json.loads((WORK / "run50" / "sample.json").read_text())}
    keep = sorted((r for r in items if (r["question_id"] in dev) == (split == "dev")), key=lambda r: r["question_id"])
    if split == "test":
        keep = _stratified(keep, TEST_SIZE)
    return [{k: r[k] for k in ("question_id", "db_id", "difficulty", "question", "evidence")} for r in keep]


def _stratified(items: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Proportional sample per database, so the reduced test set keeps the benchmark's database mix."""
    rng, out = random.Random(seed), []
    dbs = sorted({r["db_id"] for r in items})
    for d in dbs:
        group = [r for r in items if r["db_id"] == d]
        out += rng.sample(group, round(n * len(group) / len(items)))
    return sorted(out, key=lambda r: r["question_id"])


def gold(split: str) -> dict[int, str]:
    items = [json.loads(x) for x in (WORK / "mini.jsonl").read_text().splitlines() if x.strip()]
    ids = {q["question_id"] for q in questions(split)}
    return {r["question_id"]: r["SQL"] for r in items if r["question_id"] in ids}


def db_path(db_id: str) -> Path:
    return WORK / "db" / f"{db_id}.sqlite"


def candidates(split: str) -> dict[int, list[str | None]]:
    return {int(k): v for k, v in json.loads((CANDIDATES / f"{split}.json").read_text()).items()}


SCHEMAS = json.loads((WORK / "schemas.json").read_text())


def schema_text(db_id: str, tables=None) -> str:
    """Annotated schema (the same text the generator saw), optionally restricted to some tables."""
    text = SCHEMAS[db_id]
    if not tables:
        return text
    keep = [b for b in text.split("\n\n")
            if (m := re.search(r"CREATE TABLE `([^`]+)`", b)) and m[1].lower() in {t.lower() for t in tables}]
    return "\n\n".join(keep) or text


CODE = [ROOT / "witnesssql" / n for n in ("db.py", "sqlnorm.py", "delta.py", "symbolic.py", "synth.py",
                                         "judge.py", "repair.py")] + [HERE / "config.json", HERE / "run.py", HERE / "data.py"]


def code_hash() -> str:
    h = hashlib.sha256()
    for p in CODE:
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def check_frozen(split: str) -> None:
    """The test split runs only with exactly the code and configuration frozen after development."""
    if split != "test":
        return
    frozen = HERE / "FROZEN"
    if not frozen.exists() or frozen.read_text().strip() != code_hash():
        raise SystemExit("test split requires exp/FROZEN to match the current code (python exp/run.py freeze)")
