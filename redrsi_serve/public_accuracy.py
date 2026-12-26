"""Optional public task-accuracy fallback for boundary golden-gate failures.

The fixed golden reference is fast but can reject a harmless numerical boundary
case.  When it fails for a *numeric tolerance* reason (not a crash, malformed
output, collapse, etc.), the engine may evaluate a public task set in the same
serving state.  This is a second opinion about task quality, not a replacement
for the golden numerical screen.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import concurrent.futures
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Optional, Sequence


GSM8K_DATASET_ID = "openai/grade-school-math:test"
GSM8K_SOURCE_COMMIT = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_FILE_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
GSM8K_DEFAULT_LIMIT = 200
GSM8K_MAX_NEW_TOKENS = 384
GSM8K_MAX_DROP_PCT = 1.0

_GSM8K_NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_GSM8K_BOXED_RE = re.compile(r"\\boxed\s*\{\s*([^{}]+?)\s*\}")

# Only errors that already came out of the numerical tolerance path may ask for
# the public fallback.  Strict byte-exact mismatch, malformed output, crashes,
# NaN/Inf and repetition collapse stay hard failures.
_BOUNDARY_GOLDEN_PREFIXES = (
    "Precision degradation blocked:",
    "Speculative precision gate failed",
)


def gsm8k_default_path() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1] / "references" / "public_accuracy" / "gsm8k_test.jsonl"


def _canonical_number(value: str) -> Optional[str]:
    cleaned = str(value or "").strip().replace(",", "").replace("$", "")
    cleaned = cleaned.rstrip(".,;:")
    if not cleaned:
        return None
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    return format(number.normalize(), "f")


def extract_gsm8k_final_answer(text: str) -> Optional[str]:
    """Return the canonical numeric answer from a GSM8K response (best effort)."""
    raw = str(text or "")
    if "####" in raw:
        tail = raw.rsplit("####", 1)[1]
        match = _GSM8K_NUMBER_RE.search(tail)
        if match:
            return _canonical_number(match.group(0))
    boxed = _GSM8K_BOXED_RE.search(raw)
    if boxed:
        match = _GSM8K_NUMBER_RE.search(boxed.group(1))
        if match:
            return _canonical_number(match.group(0))
    matches = _GSM8K_NUMBER_RE.findall(raw)
    if not matches:
        return None
    return _canonical_number(matches[-1])


def reference_answer_from_gsm8k(answer_field: str) -> str:
    """Extract the canonical reference answer from GSM8K's ``#### N`` field."""
    raw = str(answer_field or "")
    tail = raw.rsplit("####", 1)[-1]
    match = _GSM8K_NUMBER_RE.search(tail)
    if not match:
        raise ValueError("GSM8K answer lacks a numeric value after ####")
    answer = _canonical_number(match.group(0))
    if answer is None:
        raise ValueError("GSM8K answer cannot be parsed as a finite number")
    return answer


def load_gsm8k_dataset(
    path: pathlib.Path | str,
    *,
    offset: int = 0,
    limit: int = GSM8K_DEFAULT_LIMIT,
) -> Dict[str, Any]:
    """Load a deterministic slice of the GSM8K test split.

    ``limit == 0`` means the whole selected file.  The slice is by file order,
    so repeated calls with the same path and bounds use the same questions.
    """
    raw_bytes = pathlib.Path(path).read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    rows: List[Dict[str, str]] = []
    for line_no, line in enumerate(raw_bytes.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"GSM8K JSON error at line {line_no}: {exc}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("question"), str):
            raise ValueError(f"GSM8K row {line_no} has no question")
        rows.append({
            "id": f"gsm8k-test:{len(rows)}",
            "question": raw["question"],
            "reference": reference_answer_from_gsm8k(str(raw.get("answer") or "")),
        })
    total = len(rows)
    start = max(0, int(offset))
    count = int(limit)
    selected = rows[start:] if count <= 0 else rows[start:start + count]
    if not selected:
        raise ValueError("GSM8K selection is empty")
    return {
        "dataset_id": GSM8K_DATASET_ID,
        "source_commit": GSM8K_SOURCE_COMMIT,
        "sha256": digest,
        "path": str(pathlib.Path(path).resolve()),
        "total_rows": total,
        "offset": start,
        "limit": count,
        "selected_count": len(selected),
        "examples": selected,
    }


def build_gsm8k_prompt(question: str) -> str:
    return f"Question: {question}\nAnswer:"


def evaluate_gsm8k(
    dataset: Dict[str, Any],
    infer_one: Callable[[str], str],
    *,
    max_new_tokens: int = GSM8K_MAX_NEW_TOKENS,
    concurrency: int = 8,
) -> Dict[str, Any]:
    """Evaluate a selected GSM8K slice using the supplied generated-text function."""
    examples = list(dataset.get("examples") or [])
    if not examples:
        raise ValueError("Cannot evaluate an empty public-accuracy dataset")

    def _one(item: Dict[str, str]) -> Dict[str, Any]:
        try:
            text = infer_one(build_gsm8k_prompt(item["question"]))
            prediction = extract_gsm8k_final_answer(text)
            return {
                "id": item["id"],
                "prediction": prediction,
                "correct": prediction == item["reference"],
                "error": "",
            }
        except Exception as exc:
            return {
                "id": item["id"],
                "prediction": None,
                "correct": False,
                "error": f"{type(exc).__name__}: {exc}",
            }

    workers = max(1, min(int(concurrency), len(examples)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(_one, examples))
    correct = sum(1 for case in cases if case.get("correct"))
    errors = sum(1 for case in cases if case.get("error"))
    total = len(cases)
    return {
        "correct": correct,
        "total": total,
        "accuracy": round(correct / total, 6) if total else None,
        "errors": errors,
        "max_new_tokens": int(max_new_tokens),
        "cases": cases,
    }


def is_boundary_golden_accuracy_failure(reason: str) -> bool:
    """True only for tolerance-based numeric failures eligible for public fallback."""
    text = str(reason or "").strip()
    return any(text.startswith(prefix) for prefix in _BOUNDARY_GOLDEN_PREFIXES)


def compare_public_accuracy(
    baseline: Dict[str, Any],
    candidate: Dict[str, Any],
    *,
    max_drop_pct: float = GSM8K_MAX_DROP_PCT,
) -> Dict[str, Any]:
    """A coarse non-inferiority check, not a statistical significance test."""
    total = int(baseline.get("total") or 0)
    if total <= 0 or int(candidate.get("total") or 0) != total:
        raise ValueError("Public accuracy baseline/candidate totals differ")
    if int(baseline.get("errors") or 0) or int(candidate.get("errors") or 0):
        allowed = 0
        passed = False
    else:
        allowed = int(math.ceil(total * float(max_drop_pct) / 100.0))
        passed = int(candidate.get("correct") or 0) >= int(baseline.get("correct") or 0) - allowed
    return {
        "baseline_correct": int(baseline.get("correct") or 0),
        "candidate_correct": int(candidate.get("correct") or 0),
        "total": total,
        "delta_correct": int(candidate.get("correct") or 0) - int(baseline.get("correct") or 0),
        "allowed_drop_cases": allowed,
        "max_drop_pct": float(max_drop_pct),
        "passed": bool(passed),
    }
