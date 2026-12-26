"""Checks for the latest vLLM V1 scheduler-stat log observer."""

from __future__ import annotations

import datetime
import pathlib
import tempfile
import unittest

from redrsi_serve.workload_observation import observe_vllm_workers, observe_worker_logs


VLLM_HEAD = "(EngineCore pid=101) INFO {ts} [loggers.py:347] "
VLLM_AGG_HEAD = "(EngineCore_DP0 pid=100) INFO {ts} [loggers.py:347] "


class VllmWorkloadObservationChecks(unittest.TestCase):
    def test_parses_latest_scheduler_stat_lines_inside_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "engine.log"
            path.write_text("\n".join([
                VLLM_HEAD.format(ts="12-26 09:49:59") + "Engine 000: Avg prompt throughput: 99.0 tokens/s, Avg generation throughput: 99.0 tokens/s, Running: 99 reqs, Waiting: 99 reqs",
                VLLM_HEAD.format(ts="12-26 09:50:00") + "Engine 000: Avg prompt throughput: 10.0 tokens/s, Avg generation throughput: 22.5 tokens/s, Running: 7 reqs, Waiting: 3 reqs, Finished: 4 reqs, GPU KV cache usage: 35.0%, Prefix cache hit rate: 10.0%",
                VLLM_AGG_HEAD.format(ts="12-26 09:50:01") + "2 Engines Aggregated: Avg prompt throughput: 20.0 tokens/s, Avg generation throughput: 50.0 tokens/s, Running: 9 reqs, Waiting: 15 reqs, Finished: 9 reqs, NPU KV cache usage: 45.0%",
                VLLM_HEAD.format(ts="12-26 09:50:03") + "Engine 001: Avg prompt throughput: 20.0 tokens/s, Avg generation throughput: 50.0 tokens/s, Running: 2 reqs, Waiting: 12 reqs, Finished: 1 reqs, GPU KV cache usage: 25.0%",
                VLLM_HEAD.format(ts="12-26 09:50:04") + "Engine 000: Avg prompt throughput: 8.0 tokens/s, Avg generation throughput: 30.0 tokens/s, Running: 3 reqs, Waiting: 8 reqs, Deferred: 2 reqs, Finished: 6 reqs, Preemptions: 1, GPU KV cache usage: 50.0%, Prefix cache hit rate: 20.0%",
                VLLM_HEAD.format(ts="12-27 09:50:01") + "Engine 000: Avg prompt throughput: 77.0 tokens/s, Avg generation throughput: 77.0 tokens/s, Running: 77 reqs, Waiting: 77 reqs",
            ]), encoding="utf-8")
            start = datetime.datetime(2026, 12, 26, 9, 50, 0).timestamp()
            result = observe_vllm_workers([path], start, start + 5)

            self.assertEqual(result["status"], "sampled_native_logs")
            self.assertEqual(result["files"], [str(path)])
            self.assertEqual(set(result["workers"]), {"engine_000", "engine_001", "aggregated"})
            e0 = result["workers"]["engine_000"]
            self.assertEqual(e0["stat_log_events"], 2)
            self.assertEqual(e0["max_logged_running"], 7)
            self.assertEqual(e0["max_logged_queue"], 8)
            self.assertEqual(e0["max_deferred"], 2)
            self.assertEqual(e0["max_prompt_throughput_tps"], 10.0)
            self.assertEqual(e0["max_generation_throughput_tps"], 30.0)
            self.assertEqual(e0["max_kv_cache_usage_pct"], 50.0)
            self.assertEqual(e0["max_prefix_cache_hit_rate_pct"], 20.0)
            self.assertEqual(e0["finished_logged"], 10)
            self.assertEqual(e0["preemptions_logged"], 1)
            self.assertEqual(result["workers"]["engine_001"]["max_logged_queue"], 12)
            self.assertEqual(result["workers"]["aggregated"]["aggregated_engine_count"], 2)
            self.assertEqual(result["workers"]["aggregated"]["max_logged_queue"], 15)

            empty = observe_vllm_workers([path], start + 100, start + 200)
            self.assertEqual(empty["status"], "no_matching_log_samples")
            self.assertEqual(empty["workers"], {})

    def test_year_less_timestamp_resolves_against_window_across_new_year(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "engine.log"
            path.write_text(
                "(EngineCore pid=5) INFO 01-01 00:00:02 [loggers.py:347] Engine 000: "
                "Avg prompt throughput: 1.0 tokens/s, Avg generation throughput: 1.0 tokens/s, "
                "Running: 1 reqs, Waiting: 0 reqs\n",
                encoding="utf-8",
            )
            start = datetime.datetime(2026, 12, 31, 23, 59, 55).timestamp()
            result = observe_vllm_workers([path], start, start + 10)
            self.assertEqual(result["status"], "sampled_native_logs")
            self.assertEqual(result["workers"]["engine_000"]["stat_log_events"], 1)

    def test_dispatch_selects_vllm_observer_and_unknown_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "engine.log"
            path.write_text(
                "(EngineCore pid=5) INFO 12-26 09:50:00 [loggers.py:347] Engine 000: "
                "Avg prompt throughput: 1.0 tokens/s, Avg generation throughput: 1.0 tokens/s, "
                "Running: 1 reqs, Waiting: 2 reqs\n",
                encoding="utf-8",
            )
            start = datetime.datetime(2026, 12, 26, 9, 50, 0).timestamp()
            result = observe_worker_logs("vllm", [path], start, start + 1)
            self.assertIsNotNone(result)
            self.assertEqual(result["workers"]["engine_000"]["max_logged_queue"], 2)
            self.assertIsNone(observe_worker_logs("other-engine", [path], start, start + 1))


if __name__ == "__main__":
    unittest.main()
