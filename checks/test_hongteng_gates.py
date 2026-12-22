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
from redrsi_serve.run_spec import (
    RunSpecError, build_operating_point, combine_repeat_measurements, compute_tier_goodput,
    effective_slo_from_spec, evaluate_window_block, instrument_self_check, validate_run_spec,
)
from redrsi_serve.runtime.evaluation import EngineEvaluationMixin
from redrsi_serve.runtime.hotswap import EngineHotSwapMixin


SPEC = {
    "spec_version": "1.1", "objective": "goodput",
    "slo": {"p95_ttft_ms": 5000, "p95_tpot_ms": 12,
            "tiers_pct": {"standard": 0, "elastic": 20}, "primary_tier": "elastic"},
    "operating_point": {"client_concurrency": 2, "requests": 10, "expected_serving_width": 16},
    "workload": {"isl": 3, "osl": 2048},
}
INPUTS = [[10, 11, i] for i in range(10)]


def window(rate=330, tpot=11.0, inputs=INPUTS, arrival=None):
    elapsed = len(inputs) * 2048 / rate
    digest, hashes = _input_digests(inputs)
    rows = [
        {"index": i, "ok": True, "input_sha256": h, "ttft_ms": 2800, "avg_tpot_ms": tpot,
         "e2e_ms": 2801 + tpot * 2047, "tokens": 2048, "prompt_tokens": 3,
         "cached_tokens_reported": True, "cached_tokens": 0, "cache_salt": str(i)}
        for i, h in enumerate(hashes)
    ]
    evidence = dict(input_order_digest=digest, input_sha256=hashes, request_samples=rows)
    data = dict(latency_ms=round(1000 * elapsed, 2), elapsed_s=elapsed, drain_sec=round(elapsed, 3),
                qps=len(inputs) / elapsed, qps_per_card=len(inputs) / elapsed / 16, serving_width=16,
                output_tok_s=rate, error_rate=0, errors=0, requests=len(inputs),
                input_order_digest=digest, input_sha256=hashes)
    data.update(summarize_request_samples(rows))
    data.update(compute_tier_goodput(rows, effective_slo_from_spec(SPEC), elapsed))
    if arrival is None:
        data["client_telemetry"] = evidence
    else:
        data.update(evidence, request_rate=arrival, plan_count=len(rows), queue_growth_rps=0)
    return data


def failed_window(*failures, inputs=INPUTS, arrival=None):
    """Generate a full denominator including failed rows, without token timings for HTTP refusals."""
    data = window(inputs=inputs, arrival=arrival)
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
    data.update(compute_tier_goodput(rows, effective_slo_from_spec(SPEC), data["elapsed_s"]))
    data.update(errors=len(failures), error_rate=len(failures) / len(rows), error_types=counts,
                output_tok_s=sum(r["tokens"] for r in rows) / data["elapsed_s"])
    evidence["error_types"] = counts
    return data


def point(baseline, spec=SPEC):
    return build_operating_point(spec, serving_width=16, baseline_measurement=baseline,
                                 watermark_mode="track", champion_commit="base")


class PolicyTests(unittest.TestCase):
    def test_feasible_track_floor_and_gain(self):
        op = point(window(300))
        self.assertEqual(op["tier_bests"]["standard"]["score"], 300)
        for candidate in (225, 300, 305):
            self.assertEqual(evaluate_window_block([window(candidate)], op)["qualified_tiers"], [])
        self.assertEqual(evaluate_window_block([window(312)], op)["qualified_tiers"], ["elastic", "standard"])

    def test_first_feasible_track(self):
        op = point(window(330, 15))
        self.assertFalse(op["tier_bests"])
        self.assertEqual(evaluate_window_block([window(225, 13)], op)["qualified_tiers"], ["elastic"])

    def test_capacity_track_floor(self):
        spec = dict(SPEC, objective="capacity", slo={"p50_ttft_ms": 5000, "avg_tpot_ms": 12})
        op = point(window(300), spec)
        self.assertFalse(evaluate_window_block([window(225)], op)["qualified_tiers"])
        self.assertEqual(evaluate_window_block([window(330)], op)["qualified_tiers"], ["capacity"])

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
                    "input_sha256", "elapsed_s", "serving_width", "tier_goodput"):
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
        windows[1] = window(330, 13)
        self.assertEqual(evaluate_window_block(windows, op)["qualified_tiers"], ["elastic"])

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
                self.assertFalse(result["feasible"] or result["qualified_tiers"])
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

    def test_real_http_status_parsing_in_both_collectors(self):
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
        engine.slo_targets = {"objective": "goodput", "effective_slo": effective_slo_from_spec(SPEC)}
        with tempfile.TemporaryDirectory() as tmp, patch("asyncio.open_connection", new=respond):
            engine.run_dir = pathlib.Path(tmp)
            for measurement in (engine._run_speed_subset(INPUTS, 2), engine._run_open_loop_once(500, INPUTS)):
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
    def test_collectors_emit_valid_closed_and_open_evidence(self):
        async def fake_stream(*args, **kwargs):
            await asyncio.sleep(0.002)
            first = time.perf_counter()
            await asyncio.sleep(0.003)
            last = time.perf_counter()
            meta = {"cached_tokens": 0, "prompt_tokens": 3}
            return [(first, {"meta_info": dict(meta, completion_tokens=1)}),
                    (last, {"meta_info": dict(meta, completion_tokens=2048)})], None

        e = EngineEvaluationMixin()
        e.engine_kind, e.workload_mode, e.model_path = "sglang", "online", "model"
        e.speed_output_len, e.port, e.launch_cfg = 2048, 0, {}
        e._flush_cache = lambda: None
        e._current_serving_width = lambda: 16
        e.slo_targets = {"objective": "goodput", "effective_slo": effective_slo_from_spec(SPEC)}
        with tempfile.TemporaryDirectory() as run_dir, \
                patch("redrsi_serve.async_benchmark.post_json_stream", new=fake_stream):
            e.run_dir = pathlib.Path(run_dir)
            closed = e._run_speed_subset(INPUTS, 2)
            opened = e._run_open_loop_once(500, INPUTS)
            for measured in (closed, opened):
                self.assertTrue(pathlib.Path(measured["samples_path"]).is_file())
                check = instrument_self_check(measured, point(window()))
                self.assertTrue(check["ok"], check["reasons"])

    def test_required_open_loop(self):
        for block in ({}, {"required_for_delivery": True}, {"initial_qps": 0.2},
                      {"sample_counts": [10]}, {"required_for_delivery": "false"}):
            with self.assertRaises(RunSpecError):
                validate_run_spec(dict(SPEC, open_loop=block))
        validate_run_spec(dict(SPEC, open_loop={"required_for_delivery": False}))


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
        self.assertIsNone(rec["tier_goodput"])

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

    def test_secondary_only_win_keeps_primary_and_restores_source(self):
        op = self.engine.operating_point = point(window(330, 13.2))
        op["tier_bests"]["standard"] = {"score": 155, "commit": "previous"}
        old = copy.deepcopy(op)
        (self.root / "unrelated").write_text("foreign")
        self.git("add", "unrelated")
        out = self.trial(window(315), window(315))
        self.assertEqual(out["decision"], "TIER_BEST")
        self.assertFalse(out["accepted"])
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)
        self.assertEqual(self.git("diff", "--cached", "--name-only"), "unrelated")
        self.assertEqual((self.root / "layer.py").read_text(), "value = 1\n")
        self.assertEqual(self.engine.launch_cfg["chunked_prefill_size"], 8192)
        self.assertEqual(self.engine._send_hook_cmd.call_args.args[0]["action"], "revert")
        ref = out["eval_telemetry"]["tier_ref"]
        self.assertEqual(self.git("show", ref + ":layer.py"), "value = 2")
        self.assertNotIn("unrelated", self.git("ls-tree", "--name-only", ref))
        launch = json.loads(self.git("show", ref + ":orsi_accepted_launch.json"))
        self.assertEqual(launch["chunked_prefill_size"], 16384)
        overrides = json.loads(self.git("show", ref + ":orsi_accepted_stage_overrides.json"))
        self.assertEqual(overrides["prefill"]["chunked_prefill_size"], 4096)
        board = self.record(out)
        self.assertEqual(board.current_commit, self.parent)
        self.assertFalse(board.accepted_ledger or board.rejected_ledger)
        self.assertEqual(len(board.tier_win_ledger), 1)
        self.assertEqual(board.operating_point["champion_snapshot"], old["champion_snapshot"])
        bests = board.operating_point["tier_bests"]
        self.assertEqual(bests["elastic"], old["tier_bests"]["elastic"])
        self.assertEqual(bests["standard"]["score"], 315)
        self.assertEqual(bests["standard"]["git_ref"], ref)
        restored = SharedOptimizationBoard(self.engine.run_dir, "model", "test", 16)
        self.assertTrue(restored.restore_from_existing())
        self.assertEqual(restored.operating_point["tier_bests"], bests)
        self.assertEqual(len(restored.tier_win_ledger), 1)
        on_disk = json.loads((self.engine.run_dir / "operating_point.json").read_text())
        self.assertEqual(on_disk["tier_bests"], bests)

    def test_no_cross_tier_confirmation(self):
        self.engine.operating_point = point(window(330, 13.2))
        out = self.trial(window(315), window(360, 13.2))
        self.assertEqual(out["decision"], "REJECT")
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)

    def test_only_confirmed_tiers_are_written(self):
        self.engine.operating_point = point(window(300, 13.2))
        board = self.record(self.trial(window(360, 13.2), window(355)))
        self.assertEqual(board.operating_point["watermark_mode"], "enforce")
        self.assertEqual(list(board.operating_point["tier_bests"]), ["elastic"])
        self.assertEqual(board.operating_point["tier_bests"]["elastic"]["score"], 355)
        self.assertNotEqual(self.git("rev-parse", "HEAD"), self.parent)

    def test_unconfirmed_secondary_score_does_not_block_a_future_win(self):
        self.engine.operating_point = point(window(300, 13))
        board = self.record(self.trial(window(360, 13), window(355)))
        op = board.operating_point
        self.assertNotIn("standard", op["tier_bests"])
        self.assertEqual(evaluate_window_block([window(315)], op)["qualified_tiers"], ["standard"])

    def test_archive_failure_rolls_back_and_keeps_primary(self):
        self.engine.operating_point = point(window(330, 13.2))
        self.engine._archive_tier_candidate = Mock(side_effect=RuntimeError("archive failed"))
        self.engine._run_speed_once = Mock(side_effect=[window(315), window(315)])
        out = self.engine.apply_verify_and_commit_or_revert(self.req, {"layer.py": "value = 2\n"}, 70000)
        self.assertEqual(out["decision"], "ERROR")
        self.assertIn("archive failed", out["reject_reason"])
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)
        self.assertEqual((self.root / "layer.py").read_text(), "value = 1\n")
        self.assertNotIn("standard", self.engine.operating_point["tier_bests"])

    def set_open(self):
        e = self.engine
        e.run_spec["open_loop"] = {"required_for_delivery": True, "initial_qps": 0.2,
                                   "sample_counts": [5, 15], "max_queue_growth_rps": 0.01}
        e.operating_point = point(window(300), e.run_spec)

    def test_open_arrivals_keep_their_own_evidence_and_denominator(self):
        self.set_open()
        for failure, decision in ((504, "REJECT"), ("transport_error", "INVALID"),
                                  ("timeout_unattributed", "ISOLATE")):
            with self.subTest(failure=failure):
                self.engine._run_open_loop_once = lambda rate, inputs: failed_window(
                    failure, inputs=inputs, arrival=rate)
                out = self.trial(window(), window())
                self.assertEqual(out["decision"], decision)
                row = out["eval_telemetry"]["trial_record"]
                self.assertEqual((row["phase"], row["traffic_mode"]), ("open_loop", "open_loop"))
                self.assertEqual((row["requests"], row["errors"]), (15, 1))
                self.assertEqual(row["operating_point"]["requests"], 15)
                self.assertEqual(row["offered_qps"], 0.2)
                self.assertIsNone(row["p95_ttft_ms"])
                self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)

    def test_open_backlog_is_measured_reject(self):
        self.set_open()
        self.engine._run_open_loop_once = lambda rate, inputs: dict(
            window(inputs=inputs, arrival=rate), queue_growth_rps=0.2)
        out = self.trial(window(), window())
        self.assertEqual((out["trial_status"], out["decision"]), ("MEASURED", "REJECT"))
        row = out["eval_telemetry"]["trial_record"]
        self.assertEqual(row["reason_code"], "queue_growth")
        self.assertEqual(row["queue_growth_rps"], 0.2)
        self.assertTrue(row["service_failure"])
    def test_open_loop_missing_config_or_bad_evidence(self):
        self.set_open()
        e = self.engine
        e._run_open_loop_once = lambda rate, inputs: window(inputs=inputs[:-1], arrival=rate)
        self.assertEqual(self.trial(window(), window())["decision"], "INVALID")
        e._run_open_loop_once = lambda rate, inputs: dict(window(inputs=inputs, arrival=rate), cached_tokens=1)
        self.assertEqual(self.trial(window(), window())["decision"], "INVALID")
        del e.run_spec["open_loop"]["initial_qps"]
        self.assertEqual(self.trial(window(), window())["decision"], "INVALID")
        self.assertEqual(self.git("rev-parse", "HEAD"), self.parent)

    def test_open_loop_filters_only_failing_tier(self):
        self.set_open()
        e = self.engine
        e._run_open_loop_once = Mock(side_effect=lambda rate, inputs: window(330, 13, inputs, rate))
        out = self.trial(window(), window())
        e._run_open_loop_once.assert_called_once_with(0.2, INPUTS + INPUTS[:5])
        self.assertEqual(out["decision"], "ADOPT")
        self.assertEqual(out["eval_telemetry"]["confirmed_tiers"], ["elastic"])
        bests = self.record(out).operating_point["tier_bests"]
        self.assertEqual(bests["standard"]["score"], 300)
        self.assertEqual(bests["elastic"]["score"], 330)
