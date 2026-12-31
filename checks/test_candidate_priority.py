"""CPU checks for the design §4.4.9 shadow candidate-priority policy."""

import json
import queue
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import Mock

from redrsi_serve.board import SharedOptimizationBoard
from redrsi_serve.candidate_priority import (
    all_attempts,
    build_priority_record,
    classify_priority_observation,
    evidence_version_for,
    point_key,
    profile_shape_matches_point,
    rank_shadow_records,
    success_probability,
    wilson_lower,
)
from redrsi_serve.governance.contracts import PatchRequest
from redrsi_serve.orchestration.scheduler import CentralGPUScheduler


def _attempt(seq, role, scope, accepted, speedup, status=None, trial=None, fp="",
             decision=None, apply_mode="hot_sched", telemetry=None):
    return types.SimpleNamespace(
        seq_id=seq, role=role, target_scope=scope, accepted=accepted,
        speedup_pct=speedup, status=status or "MEASURED",
        decision=decision or ("ADOPT" if accepted else "REJECT"),
        trial_id=trial or f"t{seq}", apply_mode=apply_mode, fingerprint=fp,
        eval_telemetry=telemetry or {},
    )


def _board():
    op = {
        "client_concurrency": 2, "requests": 10, "serving_width": 16,
        "admission_per_replica": 2, "expected_isl": 3, "expected_osl": 2048,
        "cache_policy": "no_cache", "input_order_digest": "d0",
        "input_group": "3", "traffic_mode": "closed_loop", "schedule_id": "online-c2",
        "effective_slo": {"watermark": {"p50_ttft_ms": 500, "avg_tpot_ms": 15}},
        "g": 3.0, "eps": 2.0, "drift_threshold": 2.25, "n_repeats": 1,
        "adaptive_repeats": False, "noise_band_pct": None,
        "benchmark_timeout_factor": None,
        "benchmark_policy": {"adaptive_repeats": False},
        "champion_commit": "base",
        "champion_snapshot": {"drain_ms": 1000.0, "p50_ttft_ms": 1.0, "avg_tpot_ms": 1.0},
    }
    profile = {
        "profile_basis": "full_shape", "source_commit": "base",
        "capture_status": "device_events_available", "stage_waterfall": {"profile_basis": "full_shape"},
        "profile_input_tokens": [3, 3], "profile_output_tokens": 2048,
        "profile_requests": 2, "hotspots": [],
    }
    return types.SimpleNamespace(
        operating_point=op, current_commit="base", profiler_report=profile,
        accepted_ledger=[
            _attempt(1, "kernel_norm", "layernorm.py::A", True, 10.0),
            _attempt(3, "kernel_norm", "layernorm.py::C", True, 20.0),
        ],
        rejected_ledger=[
            _attempt(2, "kernel_norm", "layernorm.py::B", False, -1.0),
            _attempt(4, "schedule", "scheduler.py::batch", False, -1.0),
        ],
        reserve_ledger=[], invalid_ledger=[], isolated_ledger=[],
    )


def _scheduler_stub(board):
    s = CentralGPUScheduler.__new__(CentralGPUScheduler)
    s.priority_mode = "shadow"
    s.board = board
    s._estimated_seconds = lambda item: 10.0
    s._service_costs = {}
    s._service_cost_samples = {}
    s._priority_outcome_records = []
    s._hot_evals_since_cold = 99
    s._scheduler_error = ""
    s._journal_lock = threading.Lock()
    s._event = Mock()
    return s


def _item(seq, req, priority=0, queued_at=0.0, kind="candidate", est=10.0):
    return types.SimpleNamespace(
        req=req, kind=kind, priority=priority, seq=seq, queued_at=queued_at,
        est=est, fut=None,
    )


def _request(req_id, scope="layernorm.py::D", role="kernel_norm"):
    return PatchRequest(req_id, "a", role, scope, "hypothesis", proposal_id=req_id)


class CandidatePriorityTests(unittest.TestCase):
    def test_wilson_lower_is_conservative(self):
        self.assertEqual(wilson_lower(0, 0), 0.0)
        self.assertLess(wilson_lower(4, 4), 1.0)
        self.assertLess(wilson_lower(4, 4), 0.9)
        self.assertEqual(wilson_lower(0, 4), 0.0)

    def test_point_key_tracks_frozen_contract(self):
        op = _board().operating_point
        base = point_key(op)
        changed = dict(op, client_concurrency=3)
        self.assertNotEqual(base, point_key(changed))
        changed = dict(op, input_order_digest="other")
        self.assertNotEqual(base, point_key(changed))
        changed = dict(op, cache_policy="prefix_cache")
        self.assertNotEqual(base, point_key(changed))
        changed = dict(op, effective_slo={"watermark": {"p50_ttft_ms": 600}})
        self.assertNotEqual(base, point_key(changed))
        changed = dict(op, benchmark_policy={"adaptive_repeats": True})
        self.assertNotEqual(base, point_key(changed))
        changed = dict(op, unrelated_marker=123)
        self.assertEqual(base, point_key(changed))

    def test_priority_record_uses_survival_rate_and_real_gain(self):
        board = _board()
        request = _request("prop-1")
        record = build_priority_record(request, board, 10.0)
        self.assertEqual(record["objective_mode"], "MAX_THROUGHPUT")
        self.assertEqual(record["success_event"], "ADOPT_MAX_THROUGHPUT")
        self.assertEqual(record["success_sample_n"], 3)  # kernel_norm stratum only
        self.assertEqual(record["success_sample_successes"], 2)
        self.assertLess(record["success_probability_lower"],
                        record["success_probability_point"])
        self.assertEqual(record["gain_conditional_pct"], 15.0)  # median(10,20)
        self.assertEqual(record["gain_source"], "stratum_accepted_median")
        expected = (record["success_probability_lower"] * 15.0 / 10.0)
        self.assertAlmostEqual(record["priority_score"], round(expected, 6))
        self.assertTrue(record["profile_evidence_ready"])
        self.assertEqual(record["evidence_refs"][0]["kind"], "profile")
        self.assertEqual(record["cost_source"], "caller_supplied")
        self.assertEqual(record["semantic_key_basis"], "normalized_fingerprint_proxy_v1")

    def test_missing_evidence_or_history_leaves_score_empty(self):
        board = _board()
        request = _request("prop-1")
        board.profiler_report = dict(board.profiler_report, capture_status="no_device_events")
        record = build_priority_record(request, board, 5.0)
        self.assertIsNone(record["priority_score"])
        self.assertIn("profile_evidence", record["missing_fields"])

        empty = _board()
        empty.accepted_ledger = []
        empty.rejected_ledger = []
        record = build_priority_record(request, empty, 5.0)
        self.assertIsNone(record["gain_conditional_pct"])
        self.assertIsNone(record["priority_score"])

        incomplete = _board()
        incomplete.priority_history_complete = False
        record = build_priority_record(request, incomplete, 5.0)
        self.assertIsNone(record["priority_score"])
        self.assertFalse(record["history_complete"])
        self.assertIn("history_complete", record["missing_fields"])

    def test_profile_shape_and_operating_point_are_required(self):
        board = _board()
        request = _request("prop-1")
        self.assertTrue(profile_shape_matches_point(board.profiler_report, board.operating_point))
        board.profiler_report = dict(board.profiler_report, profile_input_tokens=[4, 4])
        self.assertFalse(profile_shape_matches_point(board.profiler_report, board.operating_point))
        self.assertFalse(evidence_version_for(board, request)["profile_evidence_ready"])
        self.assertIsNone(build_priority_record(request, board, 5.0)["priority_score"])

        board = _board()
        board.operating_point = None
        record = build_priority_record(request, board, 5.0)
        self.assertIsNone(record["priority_score"])
        self.assertIn("operating_point", record["missing_fields"])

    def test_evidence_version_ignores_own_outcome_and_uses_stable_facts(self):
        board = _board()
        request = _request("prop-1")
        own_fp = request.normalized_fingerprint()
        before = evidence_version_for(board, request)["evidence_version"]
        board.rejected_ledger.append(
            _attempt(5, "kernel_norm", "layernorm.py::D", False, -1.0, fp=own_fp))
        after = evidence_version_for(board, request)["evidence_version"]
        self.assertEqual(before, after)  # its own failed outcome is not new evidence

        # Re-recording the same factual outcome with a new seq/trial ID is not new evidence.
        original = board.rejected_ledger[0]
        clone = _attempt(99, original.role, original.target_scope, False,
                         original.speedup_pct, trial="t99", fp=original.fingerprint)
        board.rejected_ledger.append(clone)
        self.assertEqual(after, evidence_version_for(board, request)["evidence_version"])

        board.profiler_report = dict(board.profiler_report,
                                     profile_input_tokens=[3, 3, 3])
        changed = evidence_version_for(board, request)["evidence_version"]
        self.assertNotEqual(before, changed)

    def test_invalid_and_isolate_do_not_change_probability(self):
        board = _board()
        request = _request("prop-1")
        before = build_priority_record(request, board, 10.0)
        board.invalid_ledger.append(
            _attempt(5, "kernel_norm", "layernorm.py::D", False, 0.0,
                     status="INVALID", decision="INVALID"))
        board.isolated_ledger.append(
            _attempt(6, "kernel_norm", "layernorm.py::D", False, 0.0,
                     status="ISOLATE", decision="ISOLATE"))
        after = build_priority_record(request, board, 10.0)
        self.assertEqual(before["success_sample_n"], after["success_sample_n"])
        self.assertEqual(before["success_probability_lower"], after["success_probability_lower"])
        self.assertEqual(before["gain_conditional_pct"], after["gain_conditional_pct"])
        self.assertEqual(before["evidence_version"], after["evidence_version"])
        self.assertEqual(after["eligible_sample_n_global"], 4)
        self.assertEqual(after["excluded_sample_n_global"], 2)
        self.assertEqual(set(after["exclusion_reasons_global"]),
                         {"invalid_measurement", "isolate_pending_attribution"})

    def test_classification_reserve_timeout_confirmation_and_path(self):
        reserve = _attempt(7, "kernel_norm", "layernorm.py::D", False, 0.5, decision="RESERVE")
        c = classify_priority_observation(reserve)
        self.assertTrue(c["eligible_for_observation"])
        self.assertFalse(c["success"])
        timeout = _attempt(8, "kernel_norm", "layernorm.py::D", False, 0.0,
                           status="TIMEOUT", decision="REJECT")
        self.assertEqual(classify_priority_observation(timeout)["outcome_label"], "TIMEOUT_REJECT")
        pre = _attempt(9, "kernel_norm", "layernorm.py::D", False, 0.0,
                       status="", decision="", apply_mode="precheck_reject")
        self.assertFalse(classify_priority_observation(pre)["eligible_for_observation"])

        provisional = _attempt(10, "kernel_norm", "layernorm.py::D", True, 5.0,
                               telemetry={"trial_record": {"confirmed": False}})
        c = classify_priority_observation(provisional)
        self.assertTrue(c["success"])
        self.assertFalse(c["confirmed"])
        self.assertEqual(c["adoption_path"], "adaptive_provisional")
        first = _attempt(11, "kernel_norm", "layernorm.py::D", True, -2.0,
                         telemetry={"trial_record": {"confirmed": True,
                                                     "reason": "Confirm first feasible result"}})
        self.assertEqual(classify_priority_observation(first)["adoption_path"], "first_feasible")

    def test_shadow_duplicate_keeps_evidence_epoch(self):
        board = _board()
        request = _request("prop-1")
        before = build_priority_record(request, board, 10.0)
        attempt = _attempt(5, "kernel_norm", "layernorm.py::D", False, -1.0,
                           fp=request.normalized_fingerprint())
        attempt.eval_telemetry = {"priority_record": before}
        board.rejected_ledger.append(attempt)
        after = build_priority_record(request, board, 10.0)
        self.assertEqual(before["evidence_version"], after["evidence_version"])
        self.assertTrue(after["would_skip"])
        self.assertEqual(after["duplicate_of"], "t5")

    def test_would_skip_rejects_invalid_prior_and_reads_nested_record(self):
        board = _board()
        request = _request("prop-1")
        before = build_priority_record(request, board, 10.0)
        invalid = _attempt(5, "kernel_norm", "layernorm.py::D", False, 0.0,
                           status="INVALID", decision="INVALID",
                           fp=request.normalized_fingerprint(),
                           telemetry={"priority_record": before})
        board.invalid_ledger.append(invalid)
        self.assertFalse(build_priority_record(request, board, 10.0)["would_skip"])

        nested = _attempt(6, "kernel_norm", "layernorm.py::D", False, -1.0,
                          fp=request.normalized_fingerprint())
        nested.eval_telemetry = {"trial_record": {"priority_record": before}}
        board.rejected_ledger.append(nested)
        found = build_priority_record(request, board, 10.0)
        self.assertTrue(found["would_skip"])
        self.assertEqual(found["duplicate_of"], "t6")

    def test_shadow_rank_keeps_missing_score_in_original_slot(self):
        records = [
            {"eligible_for_shadow": True, "priority_score": 2.0, "cost_estimate_sec": 10.0,
             "queue_seq": 2, "original_rank": 2, "proposal_id": "a"},
            {"eligible_for_shadow": True, "priority_score": None, "cost_estimate_sec": 1.0,
             "queue_seq": 1, "original_rank": 1, "proposal_id": "b"},
            {"eligible_for_shadow": True, "priority_score": 8.0, "cost_estimate_sec": 3.0,
             "queue_seq": 3, "original_rank": 3, "proposal_id": "c"},
            {"eligible_for_shadow": False, "priority_score": 99.0, "cost_estimate_sec": 1.0,
             "queue_seq": 4, "proposal_id": "d"},
        ]
        ranked = rank_shadow_records(records)
        self.assertEqual([r["proposal_id"] for r in ranked], ["b", "c", "a"])
        self.assertEqual({r["proposal_id"]: r["shadow_rank"] for r in ranked},
                         {"b": 1, "c": 2, "a": 3})
        self.assertNotIn("shadow_rank", records[3])

    def test_shadow_context_respects_aging_probe_and_unique_boundary(self):
        s = _scheduler_stub(_board())
        normal = _item(7, _request("p1"), 0, 1.0)
        other = _item(8, _request("p2"), 0, 1.0)
        pool, fixed, aging = s._shadow_reorder_context([other, normal], normal, 2.0)
        self.assertEqual([id(x) for x in pool], [id(normal), id(other)])
        self.assertEqual(fixed, "")
        self.assertFalse(aging)

        aged = _item(6, _request("p3"), 0, 0.0)
        pool, fixed, aging = s._shadow_reorder_context([aged, normal], aged, 60.0)
        self.assertEqual(pool, [])
        self.assertEqual(fixed, "aging_hot")
        self.assertTrue(aging)

        cold = _item(5, _request("p4"), 2, 0.0)
        s._hot_evals_since_cold = 3
        pool, fixed, aging = s._shadow_reorder_context([cold, normal], cold, 60.0)
        self.assertEqual(fixed, "aging_cold")
        self.assertTrue(aging)

        probe = _item(4, _request("probe"), 0, 1.0, kind="operator_probe")
        pool, fixed, aging = s._shadow_reorder_context([probe, normal], probe, 2.0)
        self.assertEqual(fixed, "operator_probe")
        self.assertEqual(pool, [])

        pool, fixed, aging = s._shadow_reorder_context([normal], normal, 2.0)
        self.assertEqual(fixed, "insufficient_comparable_candidates")
        self.assertEqual(pool, [])

    def test_scheduler_shadow_hook_writes_sidecar_and_never_changes_choice(self):
        with tempfile.TemporaryDirectory() as root:
            board = _board()
            board.run_dir = Path(root)
            scheduler = _scheduler_stub(board)
            req = _request("prop-2", "layernorm.py::D")
            chosen = _item(7, req, queued_at=1.0)
            other = _item(8, _request("prop-3", "layernorm.py::E"), queued_at=1.0)
            scheduler._observe_priority_shadow([other, chosen], chosen, 1.0)
            self.assertTrue(chosen.priority_record["actual_choice"])
            args = scheduler._event.call_args.kwargs
            self.assertEqual(args["original_choice_req_id"], "prop-2")
            self.assertEqual(args["shadow_choice_req_id"], "prop-2")
            self.assertEqual(args["actual_choice_req_id"], "prop-2")
            self.assertTrue(args["reorder_opportunity"])
            self.assertEqual(args["eligible_count"], 2)
            self.assertIn("candidates", args)
            self.assertTrue((Path(root) / "priority_records.jsonl").is_file())
            line = json.loads((Path(root) / "priority_records.jsonl").read_text().splitlines()[0])
            self.assertEqual(line["decision_id"], chosen.priority_record["decision_id"])
            self.assertEqual(line["cost_source"], "scheduler_default")

    def test_shadow_information_stays_out_of_agent_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            board = SharedOptimizationBoard(Path(root), "model", "device", 16)
            before = board.snapshot_for_agent("kernel_norm")
            scheduler = _scheduler_stub(board)
            chosen = _item(7, _request("prop-2"), queued_at=1.0)
            other = _item(8, _request("prop-3", "layernorm.py::E"), queued_at=1.0)
            scheduler._observe_priority_shadow([other, chosen], chosen, 1.0)
            after = board.snapshot_for_agent("kernel_norm")
            self.assertEqual(before, after)
            visible = json.dumps(after, ensure_ascii=False)
            for forbidden in ("priority_record", "priority_score", "shadow_rank",
                              "candidate_priority_mode"):
                self.assertNotIn(forbidden, visible)
            self.assertTrue((Path(root) / "priority_records.jsonl").is_file())

    def test_publish_queue_does_not_expose_priority_mode_to_agent_state(self):
        with tempfile.TemporaryDirectory() as root:
            board = SharedOptimizationBoard(Path(root), "model", "device", 16)
            scheduler = _scheduler_stub(board)
            scheduler._stop_ev = threading.Event()
            scheduler._ready_q = queue.PriorityQueue()
            scheduler._seq_lock = threading.Lock()
            scheduler._pending_futures = {}
            scheduler._active_item = None
            scheduler._idle_started = None
            scheduler._no_ready_total_sec = 0.0
            scheduler._pending_profile = None
            scheduler._publish_queue()
            scheduler_state = board.gpu_lock_live["scheduler"]
            self.assertNotIn("candidate_priority_mode", scheduler_state)
            self.assertNotIn("priority_score", json.dumps(scheduler_state))

    def test_resume_rebuilds_full_priority_history_and_service_costs(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            board = SharedOptimizationBoard(root, "model", "device", 16)
            for i in range(35):
                req = _request(f"prop-{i}", f"layernorm.py::L{i}")
                board.record_attempt(req, accepted=False, apply_mode="hot_sched",
                                     reject_reason="no gain", trial_status="MEASURED",
                                     decision="REJECT")
            board.gpu_lock_live["scheduler"] = {
                "observed_service_sec": {"hot_sched": 12.5},
                "observed_service_sample_n": {"hot_sched": 5},
            }
            board._persist_unlocked()
            self.assertEqual(len(board.rejected_ledger), 35)

            restored = SharedOptimizationBoard(root, "model", "device", 16)
            restored.restore_from_existing()
            self.assertEqual(len(restored.rejected_ledger), 30)
            self.assertEqual(len(restored.priority_attempt_history), 35)
            self.assertTrue(restored.priority_history_complete)
            self.assertEqual(len(all_attempts(restored)), 35)
            before = success_probability(all_attempts(board), "kernel_norm|layernorm.py")
            after = success_probability(all_attempts(restored), "kernel_norm|layernorm.py")
            self.assertEqual(before["success_sample_n"], after["success_sample_n"])
            self.assertEqual(restored.restored_service_costs, {"hot_sched": 12.5})
            self.assertEqual(restored.restored_service_cost_samples, {"hot_sched": 5})

            engine = types.SimpleNamespace(eval_phase_callback=None, baseline_startup_sec=120.0)
            scheduler = CentralGPUScheduler(engine, restored)
            self.assertEqual(scheduler._service_costs, {"hot_sched": 12.5})
            self.assertEqual(scheduler._service_cost_samples, {"hot_sched": 5})
            scheduler._cpu_pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    unittest.main()
