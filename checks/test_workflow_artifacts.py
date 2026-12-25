"""Checks that one nested-workflow round writes canonical EvidencePack and Plan artifacts."""

from __future__ import annotations

import hashlib
import json
import pathlib
import tempfile
import threading
import unittest
from types import SimpleNamespace

# Importing the package first avoids the pre-existing team/nested_workflow import
# cycle when this module is run alone.
import redrsi_serve.orchestration  # noqa: F401
from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.nested_workflow import ParallelNestedWorkflowRunner, ThreadSafeTaskNotes
from redrsi_serve.scheduler_and_agents import CentralGPUScheduler
from tests.test_nested_workflow import _FakeResidentEngine, _ScriptedWorkflowLLM


class WorkflowArtifactChecks(unittest.TestCase):
    def test_evidence_pack_and_plan_are_written_for_the_round(self):
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            eng_dir = root / "engine"
            run_dir = root / "run"
            model_dir = root / "model"
            (eng_dir / "python/sglang/srt/layers").mkdir(parents=True)
            model_dir.mkdir(parents=True)
            (model_dir / "config.json").write_text(
                json.dumps({"model_type": "generic_moe", "hidden_size": 4096, "num_hidden_layers": 2}),
                encoding="utf-8",
            )
            norm_fp = eng_dir / "python/sglang/srt/layers/layernorm.py"
            norm_fp.write_text(
                "class RMSNorm:\n"
                "    def __init__(self, eps: float = 1e-6):\n"
                "        self.eps = eps\n\n"
                "    def forward_native(self, x):\n"
                "        var = x.pow(2).mean(dim=-1, keepdim=True)\n"
                "        return x * (var + self.eps).rsqrt()\n",
                encoding="utf-8",
            )

            board = SharedOptimizationBoard(run_dir, "GenericMoE", "NVIDIA H800", 8)
            board.set_baseline(
                commit_sha="base001", latency_ms=12000.0, output_tok_s=700.0,
                launch_cfg={"max_running_requests": 32, "chunked_prefill_size": 8192},
                roofline_info={"total_sol_ms": 3000.0, "sol_max_output_tok_s": 2800.0},
                hotspots=[{"kernel": "[prefill] rmsnorm_kernel", "share_pct": 22.0, "self_ms": 50.0}],
                probe_ms=2300.0,
            )
            fake_eng = _FakeResidentEngine(eng_dir, run_dir, model_dir)
            sched = CentralGPUScheduler(fake_eng, board)
            sched.start()
            try:
                runner = ParallelNestedWorkflowRunner(
                    agent_id="agent_kernel_norm", role="kernel_norm", mission="Optimize RMSNorm",
                    llm=_ScriptedWorkflowLLM(), scheduler=sched, board=board,
                    engine_dir=eng_dir, repo_root=repo_root,
                    task_notes=ThreadSafeTaskNotes(run_dir),
                )
                runner.run_one_workflow_round(threading.Event())
            finally:
                sched.stop()

            round_dir = run_dir / "nested_workflows" / "agent_kernel_norm" / "round_001"
            evidence_path = round_dir / "evidence_pack.json"
            plan_path = round_dir / "plan.json"
            self.assertTrue(evidence_path.is_file())
            self.assertTrue(plan_path.is_file())
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            plan = json.loads(plan_path.read_text(encoding="utf-8"))

            self.assertEqual(evidence["kind"], "evidence_pack")
            self.assertEqual(evidence["schema_version"], "1.0")
            self.assertEqual(evidence["round"], 1)
            self.assertEqual(evidence["role"], "kernel_norm")
            self.assertEqual(evidence["source_commit"], "base001")
            self.assertIn("snapshot", evidence)
            self.assertIn("runtime_overview", evidence)
            self.assertIn("workflow_config", evidence)
            self.assertIn("task_notes", evidence)
            self.assertEqual(evidence["snapshot"].get("stage_waterfall"),
                             evidence["runtime_overview"].get("stage_waterfall"))
            self.assertTrue(evidence["snapshot"].get("profile_status", {}).get("profile_basis") == "fast"
                            or "profile_status" in evidence["snapshot"])

            self.assertEqual(plan["kind"], "plan")
            self.assertEqual(plan["round"], 1)
            self.assertEqual(plan["execution_path"], "split_analyze_implement")
            self.assertEqual(plan["repair_count"], 1)
            self.assertEqual(plan["evidence_pack"]["path"], "evidence_pack.json")
            expected_sha = hashlib.sha256(
                evidence_path.read_text(encoding="utf-8").rstrip("\n").encode("utf-8")
            ).hexdigest()
            self.assertEqual(plan["evidence_pack"]["sha256"], expected_sha)
            self.assertEqual(plan["patch_request"]["target_scope"],
                             "python/sglang/srt/layers/layernorm.py::RMSNorm.forward_native")
            self.assertIn(plan["patch_request"]["eval_mode"], ("", "hot_fast", "hot_graph", "cold_restart"))
            self.assertIn("inv_rms", json.dumps(plan["implement"], ensure_ascii=False))
            self.assertTrue(plan["analyze"])
            self.assertTrue(plan["implement"])
            self.assertEqual(plan["source_commit"], "base001")


if __name__ == "__main__":
    unittest.main()


class ProfileReadinessChecks(unittest.TestCase):
    def _workflow_env(self, root):
        eng_dir = root / "engine"
        run_dir = root / "run"
        model_dir = root / "model"
        (eng_dir / "python/sglang/srt/layers").mkdir(parents=True)
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps({"model_type": "generic_moe", "hidden_size": 4096, "num_hidden_layers": 2}),
            encoding="utf-8",
        )
        (eng_dir / "python/sglang/srt/layers/layernorm.py").write_text(
            "class RMSNorm:\n    def forward_native(self, x):\n        return x\n",
            encoding="utf-8",
        )
        board = SharedOptimizationBoard(run_dir, "GenericMoE", "NVIDIA H800", 8)
        board.set_baseline(
            commit_sha="base001", latency_ms=12000.0, output_tok_s=700.0,
            launch_cfg={"chunked_prefill_size": 8192}, roofline_info={}, hotspots=[], probe_ms=0.0,
        )
        return eng_dir, run_dir, model_dir, board

    def test_run_spec_waits_for_full_shape_profile_and_requests_refresh(self):
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            eng_dir, run_dir, model_dir, board = self._workflow_env(root)
            board.set_run_spec({
                "spec_version": "1.3",
                "slo": {"watermark": {"p50_ttft_ms": 5000, "avg_tpot_ms": 12}},
                "operating_point": {"client_concurrency": 2, "expected_serving_width": 16},
                "workload": {"isl": 3, "osl": 2048},
            })
            engine = _FakeResidentEngine(eng_dir, run_dir, model_dir)
            scheduler = CentralGPUScheduler(engine, board)
            try:
                llm = _ScriptedWorkflowLLM()
                runner = ParallelNestedWorkflowRunner(
                    agent_id="agent_kernel_norm", role="kernel_norm", mission="test",
                    llm=llm, scheduler=scheduler, board=board,
                    engine_dir=eng_dir, repo_root=repo_root,
                    task_notes=ThreadSafeTaskNotes(run_dir),
                )
                runner.run_one_workflow_round(threading.Event())

                self.assertEqual(llm.calls, [])
                self.assertIn("full-shape profile", runner.last_feedback.lower())
                rc = run_dir / "nested_workflows" / "agent_kernel_norm" / "round_001"
                evidence = json.loads((rc / "evidence_pack.json").read_text(encoding="utf-8"))
                self.assertIs(evidence["snapshot"]["profile_evidence_ready"], False)
                self.assertIs(evidence["runtime_overview"]["profile_evidence_ready"], False)
                self.assertFalse((rc / "plan.json").exists())
                self.assertIsNotNone(scheduler._pending_profile)
                self.assertEqual(scheduler._pending_profile["reason"], "profile_evidence_not_ready")
                self.assertEqual(scheduler._pending_profile["coalesced_accepts"], 0)
            finally:
                scheduler.stop(wait=True)

    def test_consecutive_no_gain_requests_profile_refresh_without_inflating_accepts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            eng_dir, run_dir, model_dir, board = self._workflow_env(root)
            engine = _FakeResidentEngine(eng_dir, run_dir, model_dir)
            scheduler = CentralGPUScheduler(engine, board)
            try:
                rec = SimpleNamespace(accepted=False, status="MEASURED", decision="REJECT")
                board.consecutive_gpu_no_gain = 4
                self.assertTrue(scheduler._profile_refresh_due(rec))
                self.assertFalse(scheduler._profile_refresh_due(SimpleNamespace(
                    accepted=True, status="MEASURED", decision="ADOPT")))
                self.assertFalse(scheduler._profile_refresh_due(SimpleNamespace(
                    accepted=False, status="INVALID", decision="INVALID")))
                board.consecutive_gpu_no_gain = 5
                self.assertFalse(scheduler._profile_refresh_due(rec))
                board.consecutive_gpu_no_gain = 8
                self.assertTrue(scheduler._profile_refresh_due(rec))

                scheduler.request_profile_refresh("test")
                self.assertEqual(scheduler._pending_profile["coalesced_accepts"], 0)
                self.assertEqual(scheduler._pending_profile["reason"], "test")
                scheduler.request_profile_refresh("again")
                self.assertEqual(scheduler._pending_profile["reason"], "test")
            finally:
                scheduler.stop(wait=True)
