"""Offline acceptance tests. All engine calls are simulated. Git transactions are real."""
import asyncio
import copy
import json
import pathlib
import subprocess
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from redrsi_serve.async_benchmark import _input_digests, summarize_request_samples
from redrsi_serve.board import PatchRequest, SharedOptimizationBoard
from redrsi_serve.capacity_frontier import build_capacity_frontier_from_board
from redrsi_serve.run_spec import (
    RunSpecError, build_operating_point, combine_repeat_measurements,
    compute_watermark, effective_slo_from_spec, evaluate_window_block, instrument_self_check,
    drain_ms_from_measurement, validate_run_spec, build_stage_report, update_champion,
    refresh_champion_from_retest, operating_point_declaration,
)
from redrsi_serve.runtime.evaluation import EngineEvaluationMixin
from redrsi_serve.runtime.hotswap import EngineHotSwapMixin


SPEC = {
    "spec_version": "1.3",
    "slo": {
        "watermark": {"p50_ttft_ms": 5000, "avg_tpot_ms": 12},
    },
    "operating_point": {"client_concurrency": 2, "requests": 10, "expected_serving_width": 16},
    "workload": {"isl": 3, "osl": 2048},
}
INPUTS = [[10, 11, i] for i in range(10)]


def drain_of(rate):
    """Window drain_ms for the default 10-request window at the given token rate."""
    return round(len(INPUTS) * 2048 * 1000 / rate, 2)


def single_tier_spec():
    return copy.deepcopy(SPEC)


def window(rate=330, tpot=11.0, inputs=INPUTS, spec=SPEC):
    elapsed = len(inputs) * 2048 / rate
    digest, hashes = _input_digests(inputs)
    rows = [
        {"index": i, "ok": True, "input_sha256": h, "ttft_ms": 2800, "avg_tpot_ms": tpot,
         "e2e_ms": 2801 + tpot * 2047, "tokens": 2048, "prompt_tokens": 3,
         "cached_tokens_reported": True, "cached_tokens": 0, "cache_salt": str(i)}
        for i, h in enumerate(hashes)
    ]
    evidence = dict(input_order_digest=digest, input_sha256=hashes, request_samples=rows)
    data = dict(latency_ms=round(1000 * elapsed, 2), drain_sec=round(elapsed, 3),
                qps=len(inputs) / elapsed, qps_per_card=len(inputs) / elapsed / 16, serving_width=16,
                output_tok_s=rate, error_rate=0, errors=0, requests=len(inputs),
                input_order_digest=digest, input_sha256=hashes)
    data.update(summarize_request_samples(rows))
    data["client_telemetry"] = evidence
    return data


def failed_window(*failures, inputs=INPUTS):
    """Generate a full denominator including failed rows, without token timings for HTTP refusals."""
    data = window(inputs=inputs)
    evidence = data.get("client_telemetry", data)
    rows = evidence["request_samples"]
    counts = {}
    for i, failure in enumerate(failures):
        row = rows[i]
        label = f"HTTP_{failure}" if isinstance(failure, int) else failure
        counts[label] = counts.get(label, 0) + 1
        rows[i] = dict(index=i, input_sha256=row["input_sha256"], cache_salt=str(i),
                       ok=False, tokens=0, e2e_ms=800, ttft_ms=None, avg_tpot_ms=None,
                       error_type=label)
        if isinstance(failure, int):
            rows[i]["http_status"] = failure
    data.update(summarize_request_samples(rows))
    data.update(errors=len(failures), error_rate=len(failures) / len(rows), error_types=counts,
                output_tok_s=sum(r["tokens"] for r in rows) / (data["latency_ms"] / 1000.0))
    evidence["error_types"] = counts
    return data


def point(baseline, spec=SPEC):
    return build_operating_point(spec, serving_width=16, baseline_measurement=baseline,
                                 champion_commit="base")


class PolicyTests(unittest.TestCase):
    def test_feasible_track_floor_and_gain(self):
        op = point(window(300))
        self.assertEqual(op["champion_snapshot"]["drain_ms"], drain_of(300))
        for candidate in (225, 300, 305):
            self.assertEqual(evaluate_window_block([window(candidate)], op)["qualified"], False)
        self.assertEqual(evaluate_window_block([window(312)], op)["qualified"], True)

    def test_first_feasible_track(self):
        op = point(window(330, 15))
        self.assertEqual(evaluate_window_block([window(225, 11)], op)["qualified"], True)

    def test_drain_is_the_only_score_and_qps_is_display_only(self):
        w = window()
        drain = drain_ms_from_measurement(w)
        self.assertEqual(drain, w["latency_ms"])
        self.assertAlmostEqual(w["qps"], len(INPUTS) * 1000 / drain, places=4)

    def test_run_spec_contract_is_single_watermark(self):
        validate_run_spec(single_tier_spec())
        bad = single_tier_spec()
        del bad["slo"]["watermark"]
        with self.assertRaises(RunSpecError):
            validate_run_spec(bad)
        bad = single_tier_spec()
        bad["slo"]["watermark"]["avg_tpot_ms"] = 0
        with self.assertRaises(RunSpecError):
            validate_run_spec(bad)

    def test_partial_tpot_is_never_a_percentile(self):
        w = window()
        rows = w["client_telemetry"]["request_samples"]
        rows[-1]["avg_tpot_ms"] = None
        self.assertFalse(summarize_request_samples(rows)["stream_metrics_available"])
        self.assertIsNone(summarize_request_samples(rows)["p95_tpot_ms"])
        self.assertFalse(instrument_self_check(w, point(window()))["ok"])

    def test_missing_or_inconsistent_evidence(self):
        op = point(window())
        for key in ("errors", "error_rate", "requests", "input_order_digest", "client_telemetry",
                    "input_sha256", "serving_width"):
            with self.subTest(key=key):
                bad = window()
                del bad[key]
                self.assertFalse(instrument_self_check(bad, op)["ok"])
        for key, value in (("prompt_tokens", None), ("tokens", 2047), ("ok", False),
                           ("cached_tokens_reported", False), ("cached_tokens", 1),
                           ("avg_tpot_ms", float("nan")), ("input_sha256", "a" * 64)):
            with self.subTest(key=key):
                bad = window()
                bad["client_telemetry"]["request_samples"][3][key] = value
                self.assertFalse(instrument_self_check(bad, op)["ok"])

    def test_no_median_masking(self):
        op = point(window(300))
        op["n_repeats"] = 3
        bad = dict(window(), errors=1, error_rate=0.1)
        windows = [window(), bad, window()]
        self.assertEqual(combine_repeat_measurements(windows)["errors"], 1)
        self.assertEqual(evaluate_window_block(windows, op)["decision"], "INVALID")
        windows[1] = window(330, 11)
        self.assertEqual(evaluate_window_block(windows, op)["qualified"], True)

    def test_service_refusals_are_valid_measurements(self):
        op = point(window())
        for status in (408, 429, 500, 503, 504):
            with self.subTest(status=status):
                bad = failed_window(status)
                check = instrument_self_check(bad, op)
                self.assertTrue(check["ok"] and check["service_failure"])
                result = evaluate_window_block([bad], op)
                self.assertEqual(result["decision"], "REJECT")
                self.assertEqual(result["reason_code"], "service_capacity_failure")
                self.assertFalse(result["feasible"] or result["qualified"])
                self.assertIsNone(bad["p95_ttft_ms"])
                self.assertIsNone(bad["p95_tpot_ms"])

    def test_corrupt_evidence_takes_precedence_over_service_failure(self):
        op = point(window())
        for key, value in (("input_sha256", "a" * 64), ("cached_tokens_reported", False),
                           ("ttft_ms", None), ("avg_tpot_ms", None), ("e2e_ms", 100)):
            with self.subTest(key=key):
                bad = failed_window(503)
                bad["client_telemetry"]["request_samples"][5][key] = value
                self.assertEqual(evaluate_window_block([bad], op)["decision"], "INVALID")
        for change in ({"error_types": {"HTTP_429": 1}}, {"errors": 2}, {"error_rate": 0.2}):
            bad = dict(failed_window(503), **change)
            self.assertEqual(evaluate_window_block([bad], op)["decision"], "INVALID")
        for kind in ("transport_error", "protocol_error"):
            self.assertEqual(evaluate_window_block([failed_window(503, kind)], op)["decision"], "INVALID")
        op["n_repeats"] = 3
        self.assertEqual(evaluate_window_block([failed_window(503)], op)["decision"], "INVALID")
        verdict = evaluate_window_block([failed_window(503), window(), failed_window("transport_error")], op)
        self.assertEqual(verdict["decision"], "INVALID")
        self.assertEqual(verdict["failed_window"], 3)

    def test_closed_collector_http_status(self):
        async def respond(*args, **kwargs):
            reader = asyncio.StreamReader()
            reader.feed_data(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n")
            reader.feed_eof()
            writer = Mock()
            writer.drain = lambda: asyncio.sleep(0)
            writer.wait_closed = lambda: asyncio.sleep(0)
            return reader, writer

        engine = EngineEvaluationMixin()
        engine.engine_kind, engine.model_path, engine.workload_mode = "sglang", "model", "online"
        engine.port, engine.speed_output_len, engine.launch_cfg = 0, 2048, {}
        engine._current_serving_width = lambda: 16
        engine._flush_cache = lambda: None
        engine.slo_targets = {"effective_slo": effective_slo_from_spec(SPEC)}
        with tempfile.TemporaryDirectory() as tmp, patch("asyncio.open_connection", new=respond):
            engine.run_dir = pathlib.Path(tmp)
            measurement = engine._run_speed_subset(INPUTS, 2)
            self.assertEqual(measurement["errors"], 10)
            self.assertEqual(measurement["error_types"], {"HTTP_503": 10})
            self.assertEqual(measurement["output_tok_s"], 0)
            self.assertTrue(instrument_self_check(measurement, point(window()))["service_failure"])
            self.assertIsNone(measurement["p95_tpot_ms"])

    def test_transport_reset_and_timeout_at_collector(self):
        from redrsi_serve.async_benchmark import run_requests
        for failure, expected in ((ConnectionResetError(), "transport_error"),
                                  (asyncio.TimeoutError(), "timeout_unattributed"),
                                  (ValueError("broken frame"), "protocol_error")):
            with patch("redrsi_serve.async_benchmark.post_json_stream", side_effect=failure):
                _, _, info = asyncio.run(run_requests(INPUTS, 2, 2048, 0, "sglang"))
                self.assertEqual(info["error_types"], {expected: len(INPUTS)})
                self.assertFalse(info["stream_metrics_available"])
    def test_collectors_emit_valid_closed_evidence(self):
        async def fake_stream(*args, **kwargs):
            await asyncio.sleep(0.022)
            first = time.perf_counter()
            await asyncio.sleep(0.022)
            last = time.perf_counter()
            meta = {"cached_tokens": 0, "prompt_tokens": 3}
            return [(first, {"meta_info": dict(meta, completion_tokens=1)}),
                    (last, {"meta_info": dict(meta, completion_tokens=2048)})], None

        e = EngineEvaluationMixin()
        e.engine_kind, e.workload_mode, e.model_path = "sglang", "online", "model"
        e.speed_output_len, e.port, e.launch_cfg = 2048, 0, {}
        e._flush_cache = lambda: None
        e._current_serving_width = lambda: 16
        e.slo_targets = {"effective_slo": effective_slo_from_spec(SPEC)}
        with tempfile.TemporaryDirectory() as run_dir, \
                patch("redrsi_serve.async_benchmark.post_json_stream", new=fake_stream):
            e.run_dir = pathlib.Path(run_dir)
            measured = e._run_speed_subset(INPUTS, 2)
            self.assertTrue(pathlib.Path(measured["samples_path"]).is_file())
            check = instrument_self_check(measured, point(window()))
            self.assertTrue(check["ok"], check["reasons"])

    def test_split_baseline_is_not_a_confirmed_floor(self):
        spec = single_tier_spec()
        base = dict(window(330), baseline_windows=[window(), window(), window(330, 15)])
        op = point(base, spec)
        self.assertFalse(op["baseline_all_feasible"])
        self.assertEqual(evaluate_window_block([window(300)], op)["decision"], "VERIFY")


    def test_native_latency_is_the_only_score(self):
        op = point(window(300))
        for change in ({"drain_ms": drain_of(300) / 2}, {"latency_ms": drain_of(300) / 2},
                       {"drain_ms": False}, {"drain_sec": float("nan")}, {"latency_ms": None}):
            w = dict(window(300), **change)
            self.assertIsNone(drain_ms_from_measurement(w))
            self.assertEqual(evaluate_window_block([w], op)["decision"], "INVALID")
        w = dict(window(), drain_ms=drain_of(330))
        self.assertEqual(evaluate_window_block([w], op)["decision"], "VERIFY")

    def test_run_spec_required_values_and_long_window(self):
        cfg = single_tier_spec()
        del cfg["operating_point"]["requests"]
        self.assertEqual(operating_point_declaration(validate_run_spec(cfg))["requests"], 10)
        cfg["operating_point"]["requests"] = 20
        self.assertEqual(validate_run_spec(cfg)["operating_point"]["requests"], 20)
        cfg["operating_point"]["requests"] = 1
        self.assertEqual(validate_run_spec(cfg)["operating_point"]["requests"], 1)
        cfg["operating_point"]["requests"] = 0
        with self.assertRaises(RunSpecError):
            validate_run_spec(cfg)

    def test_declared_cap_including_zero(self):
        for cap, rate, expected in ((0, 299, "REJECT"), (5, 260, "REJECT"), (25, 260, "RESERVE")):
            cfg = dict(SPEC, gates={"track_regression_cap_pct": cap})
            op = point(window(300, 16), validate_run_spec(cfg))
            self.assertEqual(evaluate_window_block([window(rate, 15)], op)["decision"], expected)
        self.assertEqual(evaluate_window_block([window(260, 12.12)], op)["decision"], "RESERVE")
        self.assertEqual(evaluate_window_block([window(225, 12.12)], op)["decision"], "REJECT")

    def test_calibration_updates_the_single_reference(self):
        op = point(window(265))
        update_champion(op, window(300), commit="accepted")
        entry = copy.deepcopy(op["entry_snapshot"])
        refresh_champion_from_retest(op, window(297))
        result = evaluate_window_block([window(307)], op)
        self.assertEqual(result["decision"], "VERIFY")
        self.assertAlmostEqual(result["gain_pct"], 3.367, places=3)
        self.assertEqual(op["champion_commit"], "accepted")
        self.assertEqual(op["entry_snapshot"], entry)

    def test_positive_gains_only_and_strict_repeat_gate(self):
        op = point(window(300))
        for rate, verdict in ((225, "REJECT"), (300, "REJECT"), (302, "RESERVE"), (330, "VERIFY")):
            self.assertEqual(evaluate_window_block([window(rate)], op)["decision"], verdict)
        op["n_repeats"] = 3
        for tpot, retry in ((12.1, True), (15, False)):
            v = evaluate_window_block([window(), window(330, tpot), window()], op)
            self.assertFalse(v["qualified"] or v["feasible"])
            self.assertEqual(v["boundary_retry"], retry)

    def test_no_tail_gate(self):
        w = window()
        rows = w["client_telemetry"]["request_samples"]
        rows[0].update(ttft_ms=9000, avg_tpot_ms=19, e2e_ms=9001 + 19*2047)
        w.update(summarize_request_samples(rows))
        self.assertGreater(w["p95_tpot_ms"], 12)
        self.assertTrue(evaluate_window_block([w], point(window(300)))["qualified"])

    def test_fixed_c_report_preserves_split_baseline_and_has_no_external_decision(self):
        baseline = dict(window(330), baseline_windows=[window(), window(), window(330, 15)])
        op = build_operating_point(SPEC, serving_width=16, baseline_measurement=baseline)
        self.assertFalse(op["champion_all_feasible"])
        report = build_stage_report(spec=SPEC, operating_point=op, board_summary={})
        self.assertFalse(report["internal_feasible"])
        update_champion(op, window(300), commit="current")
        report = build_stage_report(spec=SPEC, operating_point=op, board_summary={"reserve_count": 3})
        self.assertTrue(report["internal_feasible"])
        self.assertEqual(report["champion_commit"], "current")
        self.assertEqual(report["reserve_count"], 3)
        self.assertEqual(report["drain_ms"], drain_of(300))
        self.assertFalse(set(report) & {"verdict", "external_check", "verified_loads", "next_stage_run_spec"})


class TransactionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = pathlib.Path(temp.name)
        self.git("init", "-q")
        self.git("config", "user.name", "Offline test")
        self.git("config", "user.email", "test@example.invalid")
        (self.root / "layer.py").write_text("value = 1\n")
        self.git("add", "layer.py")
        self.git("commit", "-qm", "baseline")
        self.parent = self.git("rev-parse", "HEAD")
        e = self.engine = EngineHotSwapMixin()
        e.engine_dir = self.root
        e.run_dir = self.root / "run"
        e.launch_cfg = {"chunked_prefill_size": 8192}
        e.env_overrides, e.prefill_overrides, e.decode_overrides = {}, {}, {}
        e.decode_host, e.peer_hosts = "", []
        e._hook_supported, e._server_dirty = True, False
        e.golden_speed_inputs, e.golden_probe_inputs = INPUTS, INPUTS
        e.slo_contract, e.best_probe_ms = {"max_error_rate": 0}, 100
        e._run_golden_accuracy = lambda **kw: (True, "pass", [], b"")
        e._run_probe_once = lambda: {"latency_ms": 90, "output_tok_s": 90, "error_rate": 0}
        e._run_speed_subset = lambda *a, **kw: {}
        e._allows_bf16_ulp = lambda req: False
        e._needs_decode_graph_recapture = lambda *a, **kw: False
        e._file_to_module_name = lambda path: "layer"
        e.requires_structural_reload = lambda *a, **kw: False
        e.refresh_accepted_runtime_launch = lambda: None
        e.failure_diagnostics = lambda: {}
        e._send_hook_cmd = Mock(return_value=(True, {}))
        e.run_spec = copy.deepcopy(SPEC)
        e.operating_point = point(window(300))
        self.req = PatchRequest("trial", "a", "schedule", "layer", "test patch",
                                file_path="layer.py", search_code="value = 1", replace_code="value = 2",
                                launch_updates={"chunked_prefill_size": 16384},
                                prefill_launch_updates={"chunked_prefill_size": 4096})

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.root, text=True,
                              capture_output=True, check=True).stdout.strip()

    def trial(self, *windows):
        self.engine._run_speed_once = Mock(side_effect=windows)
        out = self.engine.apply_verify_and_commit_or_revert(self.req, {"layer.py": "value = 2\n"}, 70000)
        self.assertNotEqual(out.get("decision"), "ERROR", out.get("reject_reason"))
        return out

    def record(self, out):
        board = SharedOptimizationBoard(self.engine.run_dir, "model", "test", 16)
        board.current_commit = self.parent
        board.current_launch = {"chunked_prefill_size": 8192}
        board.baseline_tok_s = board.current_best_tok_s = 300
        board.set_operating_point(self.engine.operating_point)
        board.record_attempt(self.req, **{k: v for k, v in out.items() if k != "probe_ms"})
        return board

    def test_reserve_is_not_agent_rejection_or_champion(self):
        out = self.trial(window(302))
        self.assertEqual(out["decision"], "RESERVE")
        self.assertNotIn("client_telemetry", out["eval_telemetry"]["explore_measurement"])
        board = self.record(out)
        self.assertEqual(board.current_commit, self.parent)
        self.assertEqual(board.agent_live["a"]["consecutive_rejects"], 0)
        self.assertEqual(board.consecutive_gpu_no_gain, 1)
        self.assertFalse(board.accepted_ledger or board.rejected_ledger)
        self.assertEqual(board.operating_point_summary()["recent_reserves"][0]["git_ref"],
                         out["eval_telemetry"]["explore_ref"])
        self.assertIsNone(board.operating_point["explore_best"])

    def test_feasible_reject_is_archived_for_capacity_frontier(self):
        from redrsi_serve.run import _finalize_stage_report

        out = self.trial(window(280, 9.0))
        self.assertEqual(out["decision"], "REJECT")
        ref = out["eval_telemetry"].get("capacity_ref")
        self.assertTrue(ref)
        self.assertNotIn("explore_ref", out["eval_telemetry"])
        self.assertIn(ref, self.git("show-ref"))

        board = self.record(out)
        board.base_commit = self.parent
        frontier = build_capacity_frontier_from_board(board)
        reserves = [c for c in frontier["candidates"] if c.get("slot") == "reserve"]
        self.assertEqual(len(reserves), 1)
        self.assertEqual(reserves[0]["decision"], "REJECT")
        self.assertEqual(reserves[0]["snapshot_ref"], ref)
        self.assertTrue(reserves[0]["watermark_feasible"])

        _finalize_stage_report(board, SPEC)
        report = json.loads((board.run_dir / "stage_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["capacity_frontier"]["schema_version"], "1.0")
        self.assertEqual(report["capacity_frontier"]["reserve_slots"], 2)
        self.assertEqual(report["capacity_frontier"]["noise_gates"]["drain_gain_pct"],
                         board.operating_point["g"])
        self.assertEqual(report["capacity_frontier"]["noise_gates"]["watermark_tolerance_pct"],
                         board.operating_point["eps"])
        slots = {c["slot"] for c in report["capacity_frontier"]["candidates"]}
        self.assertIn("entry", slots)
        self.assertIn("champion", slots)

    def test_retest_refreshes_board_and_internal_report_without_replacing_entry(self):
        from redrsi_serve.run import _finalize_stage_report
        from redrsi_serve.orchestration.scheduler import CentralGPUScheduler
        board = SharedOptimizationBoard(self.engine.run_dir, "model", "test", 16)
        board.set_run_spec(SPEC)
        board.set_baseline("base", drain_of(300), 300, {}, {})
        board.set_operating_point(self.engine.operating_point)
        board.request_drift_retest("offline")
        self.engine._run_speed_once = Mock(side_effect=[window(n) for n in (302, 303, 304)])
        scheduler = CentralGPUScheduler(self.engine, board)
        self.addCleanup(scheduler._cpu_pool.shutdown)
        scheduler._maybe_drift_retest()
        self.assertFalse(board.promotion_blocked)
        self.assertEqual(board.current_best_ms, drain_of(303))
        self.assertEqual(board.current_best_tok_s, 303)
        self.assertEqual(board.operating_point["entry_snapshot"]["drain_ms"], drain_of(300))
        self.assertIs(self.engine.operating_point, board.operating_point)
        self.assertFalse(board.accepted_ledger)
        (board.run_dir / "external_check.json").write_text("malformed stale data", encoding="utf-8")
        _finalize_stage_report(board, SPEC)
        report = json.loads((board.run_dir / "stage_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["drain_ms"], drain_of(303))
        self.assertTrue(report["internal_feasible"])
        self.assertFalse(set(report) & {"external_check", "verdict", "next_stage_run_spec"})
        self.assertFalse((board.run_dir / "next_stage_run_spec.json").exists())

    def test_one_over_limit_repeat_survives_in_exploration_snapshot(self):
        self.engine.operating_point["n_repeats"] = 3
        block = [window(335), window(335), window(335, 12.1)]
        out = self.trial(*block, *block)
        self.assertEqual(out["decision"], "RESERVE")
        board = self.record(out)
        self.assertGreater(board.operating_point["explore_best"]["viol"], 1.0)
        self.assertEqual(board.current_commit, self.parent)

    def test_confirmed_candidate_replaces_single_reference(self):
        out = self.trial(window(335), window(330))
        self.assertEqual(out["decision"], "ADOPT")
        board = self.record(out)
        self.assertEqual(board.operating_point["champion_snapshot"]["drain_ms"], drain_of(330))
        self.assertEqual(board.current_commit, board.operating_point["champion_commit"])
        self.assertEqual(board.current_best_ms, drain_of(330))

    def test_track_regression_rolls_back_without_confirmation(self):
        out = self.trial(window(225))
        self.assertFalse(out["accepted"])
        self.assertEqual(self.engine._run_speed_once.call_count, 1)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)

    def test_165_requests_keep_all_five_refusals_and_charge_once(self):
        prompts = [[1, 2, i] for i in range(165)]
        spec = dict(SPEC, operating_point={"client_concurrency": 33, "requests": 165,
                                           "expected_serving_width": 16})
        self.engine.operating_point = point(window(300, inputs=prompts), spec)
        out = self.trial(failed_window(503, 503, 429, 504, 504, inputs=prompts))
        self.assertEqual((out["trial_status"], out["decision"]), ("MEASURED", "REJECT"))
        self.assertEqual(self.engine._run_speed_once.call_count, 1)
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)
        board = self.record(out)
        self.assertEqual(len(board.rejected_ledger), 1)
        self.assertEqual(board.consecutive_gpu_no_gain, 1)
        self.assertFalse(board.invalid_ledger or board.invalid_retries or board.promotion_blocked)
        self.assertEqual(board.agent_live["a"]["consecutive_rejects"], 1)
        rec = json.loads((board.run_dir / "trial_records.jsonl").read_text())
        self.assertEqual((rec["requests"], rec["errors"]), (165, 5))
        self.assertEqual(rec["error_types"], {"HTTP_503": 2, "HTTP_429": 1, "HTTP_504": 2})
        self.assertTrue(rec["evidence_valid"] and rec["service_failure"])
        self.assertFalse(rec["feasible"])
        self.assertIsNone(rec["p95_ttft_ms"])
        self.assertIsNone(rec["p95_tpot_ms"])

    def test_repeated_confirmation_records_exact_failed_window(self):
        self.engine.operating_point["n_repeats"] = 3
        bad = dict(failed_window(503), samples_path="window-2.jsonl")
        out = self.trial(window(), window(), window(), window(), bad, window())
        self.assertEqual(out["decision"], "REJECT")
        rec = out["eval_telemetry"]["trial_record"]
        self.assertEqual((rec["phase"], rec["failed_window"]), ("confirmation", 2))
        self.assertEqual((rec["requests"], rec["errors"]), (10, 1))
        self.assertEqual((rec["block_requests"], rec["block_errors"]), (30, 1))
        self.assertEqual(rec["samples_path"], "window-2.jsonl")
        self.assertIsNone(rec["p95_tpot_ms"])
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)

    def test_unknown_timeout_is_quarantined_across_resume(self):
        out = self.trial(window(), failed_window("timeout_unattributed"))
        self.assertEqual(out["decision"], "ISOLATE")
        board = self.record(out)
        self.assertEqual(len(board.isolated_ledger), 1)
        self.assertFalse(board.invalid_retries or board.rejected_ledger or board.invalid_ledger)
        self.assertFalse(board.consecutive_gpu_no_gain or board.promotion_blocked)
        self.assertEqual(board.agent_live["a"]["consecutive_rejects"], 0)
        restored = SharedOptimizationBoard(board.run_dir, "model", "test", 16)
        self.assertTrue(restored.restore_from_existing())
        self.assertIn("pending diagnosis", restored.check_duplicate(self.req))
        other = copy.deepcopy(self.req)
        other.launch_updates["chunked_prefill_size"] = 32768
        self.assertIsNone(restored.check_duplicate(other))

    def test_network_fault_charges_only_invalid_budget(self):
        out = self.trial(failed_window("transport_error"))
        self.assertEqual(out["decision"], "INVALID")
        board = self.record(out)
        self.assertEqual(len(board.invalid_ledger), 1)
        self.assertEqual(list(board.invalid_retries.values()), [1])
        self.assertFalse(board.rejected_ledger or board.isolated_ledger or board.consecutive_gpu_no_gain)

    def test_quality_failure_stays_error(self):
        self.engine._run_golden_accuracy = lambda **kw: (False, "quality failed", [], b"")
        out = self.engine.apply_verify_and_commit_or_revert(self.req, {"layer.py": "value = 2\n"}, 70000)
        self.assertEqual((out["trial_status"], out["decision"]), ("ERROR", "ERROR"))
        board = self.record(out)
        self.assertEqual(board.error_count, 1)
        self.assertFalse(board.consecutive_gpu_no_gain or board.invalid_retries)
    def test_confirm_invalid_never_commits(self):
        for change in ({"errors": 1}, {"error_rate": 0.1}, {"requests": 9},
                       {"input_order_digest": "bad"}, {"stream_metrics_available": False}):
            with self.subTest(change=change):
                out = self.trial(window(), dict(window(), **change))
                self.assertEqual(out["decision"], "INVALID")
                self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)

    def test_bad_repeat_in_confirmation(self):
        self.engine.operating_point["n_repeats"] = 3
        bad = window()
        bad["client_telemetry"]["request_samples"][2]["cached_tokens"] = 2
        out = self.trial(window(), window(), window(), window(), bad, window())
        self.assertEqual(out["decision"], "INVALID")
        self.assertIn("window 2", out["reject_reason"])

    def test_boundary_tier_is_retried_and_promoted(self):
        spec = single_tier_spec()
        self.engine.run_spec = copy.deepcopy(spec)
        self.engine.operating_point = point(window(300, spec=spec), spec)
        out = self.trial(window(330, 12.15, spec=spec), window(330, spec=spec), window(330, spec=spec))
        self.assertEqual(out["decision"], "ADOPT")
        self.assertTrue(out["eval_telemetry"].get("boundary_retry"))
        self.assertEqual(out["eval_telemetry"]["watermark"]["boundary_retry"], True)
        self.assertEqual(out["eval_telemetry"]["watermark"]["qualified"], False)
        self.assertEqual(self.engine._run_speed_once.call_count, 3)

    def test_boundary_retry_reserve_archives_exploration_base_only(self):
        spec = single_tier_spec()
        self.engine.run_spec = copy.deepcopy(spec)
        op = self.engine.operating_point = point(window(300, spec=spec), spec)
        before_champion = copy.deepcopy(op["champion_snapshot"])
        out = self.trial(window(330, 12.15, spec=spec), window(330, 12.15, spec=spec))
        self.assertEqual(out["decision"], "RESERVE")
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)
        board = self.record(out)
        self.assertEqual(board.operating_point["champion_snapshot"], before_champion)
        explore = board.operating_point["explore_best"]
        self.assertEqual(explore["drain_ms"], drain_of(330))
        self.assertGreater(explore["viol"], 1.0)
        self.assertEqual(self.git("show", explore["git_ref"] + ":layer.py"), "value = 2")
        self.assertEqual(len(board.reserve_ledger), 1)
        self.assertFalse(board.accepted_ledger)

    def test_boundary_never_masks_service_failure(self):
        self.engine.run_spec = single_tier_spec()
        self.engine.operating_point = point(window(300), self.engine.run_spec)
        out = self.trial(window(330, 12.15), failed_window(503))
        self.assertEqual(out["decision"], "REJECT")
        self.assertTrue(out["eval_telemetry"]["service_failure"])
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)

    def test_boundary_needs_fresh_confirmation(self):
        self.engine.run_spec = single_tier_spec()
        self.engine.operating_point = point(window(300), self.engine.run_spec)
        out = self.trial(window(330, 12.15), window(), failed_window(503))
        self.assertEqual(out["decision"], "REJECT")
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)
