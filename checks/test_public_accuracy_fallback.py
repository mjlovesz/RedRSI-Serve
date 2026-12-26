"""Checks for optional GSM8K fallback after borderline golden accuracy failures."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from redrsi_serve.public_accuracy import (
    compare_public_accuracy,
    extract_gsm8k_final_answer,
    is_boundary_golden_accuracy_failure,
    load_gsm8k_dataset,
)
from redrsi_serve.runtime.evaluation import EngineEvaluationMixin


class PublicAccuracyChecks(unittest.TestCase):
    def test_bundled_gsm8k_is_pinned(self):
        from redrsi_serve.public_accuracy import GSM8K_FILE_SHA256, gsm8k_default_path
        dataset = load_gsm8k_dataset(gsm8k_default_path(), limit=1)
        self.assertEqual(dataset["sha256"], GSM8K_FILE_SHA256)
        self.assertEqual(dataset["total_rows"], 1319)
        self.assertEqual(dataset["dataset_id"], "openai/grade-school-math:test")

    def _write_dataset(self, root: pathlib.Path) -> pathlib.Path:
        path = root / "gsm8k.jsonl"
        rows = [
            {"question": "What is 1 plus 1?", "answer": "One plus one is two.\n#### 2"},
            {"question": "What is 2 plus 3?", "answer": "Two plus three is five.\n#### 5"},
        ]
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        return path

    def test_loader_extracts_reference_answers_and_deterministic_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_dataset(pathlib.Path(tmp))
            dataset = load_gsm8k_dataset(path, limit=0)
            self.assertEqual(dataset["total_rows"], 2)
            self.assertEqual(dataset["selected_count"], 2)
            self.assertEqual([x["reference"] for x in dataset["examples"]], ["2", "5"])
            self.assertEqual(dataset["examples"][0]["question"], "What is 1 plus 1?")
            self.assertEqual(len(dataset["sha256"]), 64)
            with self.assertRaises(ValueError):
                load_gsm8k_dataset(path, offset=5, limit=1)

    def test_answer_extraction_handles_gsm8k_and_boxed_forms(self):
        self.assertEqual(extract_gsm8k_final_answer("work...\n#### $1,000"), "1000")
        self.assertEqual(extract_gsm8k_final_answer("therefore \\boxed{7}"), "7")
        self.assertEqual(extract_gsm8k_final_answer("The final value is -3."), "-3")
        self.assertIsNone(extract_gsm8k_final_answer("no number here"))

    def test_only_numeric_boundary_golden_failures_are_eligible(self):
        self.assertTrue(is_boundary_golden_accuracy_failure(
            "Precision degradation blocked: prob_diff=0.2 (tol=0.1)"))
        self.assertTrue(is_boundary_golden_accuracy_failure(
            "Speculative precision gate failed (lp0_err=0.10, jaccard=0.20)"))
        for reason in (
            "Golden #0 HTTP error: timeout",
            "Golden #0 NaN/Inf detected in logprobs",
            "Golden #0 repetition collapse detected",
            "Strict byte-exact mismatch on Golden #0 pos 1",
            "UTF-8 output stream differs on host-only edit",
        ):
            self.assertFalse(is_boundary_golden_accuracy_failure(reason), reason)

    def test_allow_drop_comparison_and_error_handling(self):
        base = {"correct": 8, "total": 10, "errors": 0}
        self.assertTrue(compare_public_accuracy(base, {"correct": 7, "total": 10, "errors": 0}, max_drop_pct=10.0)["passed"])
        self.assertFalse(compare_public_accuracy(base, {"correct": 6, "total": 10, "errors": 0}, max_drop_pct=10.0)["passed"])
        self.assertFalse(compare_public_accuracy(base, {"correct": 9, "total": 10, "errors": 1}, max_drop_pct=10.0)["passed"])
        with self.assertRaises(ValueError):
            compare_public_accuracy(base, {"correct": 0, "total": 9, "errors": 0})


class FakePublicAccuracyEngine(EngineEvaluationMixin):
    """No server; answers test prompts from a mutable answer map."""

    def __init__(self, root: pathlib.Path, dataset: pathlib.Path):
        self.run_dir = root / "run"
        self.run_dir.mkdir()
        self.public_accuracy_dataset = str(dataset)
        self.public_accuracy_limit = 2
        self.public_accuracy_max_drop_pct = 50.0
        self.public_accuracy_reference = {}
        self.speed_concurrency = 1
        self._answers = {"1 plus 1": "#### 2", "2 plus 3": "#### 5"}

    def _flush_cache(self):
        return None

    def _infer_one(self, *, text=None, max_new_tokens=32, timeout=120.0, ignore_eos=True, **kwargs):
        for needle, answer in self._answers.items():
            if needle in (text or ""):
                return {"text": f"work...\n{answer}"}
        return {"text": "#### 0"}


class PublicAccuracyFallbackChecks(unittest.TestCase):
    def test_baseline_then_boundary_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            dataset = PublicAccuracyChecks()._write_dataset(root)
            engine = FakePublicAccuracyEngine(root, dataset)
            engine._lock_public_accuracy_reference()
            self.assertTrue((engine.run_dir / "public_accuracy_reference.json").is_file())
            self.assertEqual(engine.public_accuracy_reference["baseline"]["correct"], 2)

            good = engine._run_public_accuracy_fallback("Precision degradation blocked: test")
            self.assertTrue(good["passed"])
            self.assertEqual(good["candidate"]["correct"], 2)

            # With a 50% allowed drop on 2 questions, 1/2 still passes; 0/2 fails.
            engine._answers["1 plus 1"] = "#### bad"
            half = engine._run_public_accuracy_fallback("Precision degradation blocked: test")
            self.assertTrue(half["passed"])
            self.assertEqual(half["candidate"]["correct"], 1)

            engine._answers["2 plus 3"] = "#### bad"
            bad = engine._run_public_accuracy_fallback("Precision degradation blocked: test")
            self.assertFalse(bad["passed"])
            self.assertEqual(bad["candidate"]["correct"], 0)


if __name__ == "__main__":
    unittest.main()
