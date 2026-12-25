"""Checks for the full-shape profile path: no short input/output evidence."""

import pathlib
import tempfile
import unittest
from unittest.mock import patch

from redrsi_serve.runtime.profiling import (
    EngineProfilingMixin,
    PROFILE_MODE_FULL_SHAPE,
)


class FullShapeProfileTests(unittest.TestCase):
    def test_default_profile_mode_is_full_shape(self):
        engine = EngineProfilingMixin()
        self.assertEqual(engine._resolve_profile_mode(), PROFILE_MODE_FULL_SHAPE)
        engine.profile_mode = "fast"
        self.assertEqual(engine._resolve_profile_mode(), "fast")
        self.assertEqual(engine._resolve_profile_mode("full_shape"), "full_shape")
        with self.assertRaises(ValueError):
            engine._resolve_profile_mode("unknown")

    def test_full_shape_inputs_are_not_sliced_and_span_the_frozen_workload(self):
        engine = EngineProfilingMixin()
        lengths = [256, 1024, 2048, 4096, 5120, 6144]
        engine.golden_speed_inputs = [list(range(n)) for n in lengths]
        picked = engine._profile_full_inputs(4)
        self.assertEqual([len(x) for x in picked], [256, 2048, 4096, 6144])
        self.assertTrue(all(len(x) != 1024 or x[-1] == 1023 for x in picked))

    def test_full_shape_waterfall_uses_full_input_and_output(self):
        engine = EngineProfilingMixin()
        engine.golden_speed_inputs = [list(range(5000))]
        engine.speed_output_len = 720
        engine.launch_cfg = {"chunked_prefill_size": 8192}
        engine.total_prefill_tokens = 5000
        seen = {}

        def fake_subset(inputs, *, concurrency, max_tokens_override=None):
            seen.update(inputs=inputs, concurrency=concurrency, max_tokens_override=max_tokens_override)
            return {"latency_ms": 6000.0, "p50_ttft_ms": 400.0, "avg_tpot_ms": 10.0,
                    "stream_metrics_available": True, "errors": 0, "error_rate": 0.0}

        engine._run_speed_subset = fake_subset
        result = engine._measure_stage_waterfall(full_batch_ms=6000.0, profile_mode="full_shape")
        self.assertEqual(len(seen["inputs"][0]), 5000)
        self.assertEqual(seen["max_tokens_override"], 720)
        self.assertEqual(seen["concurrency"], 1)
        self.assertEqual(result["profile_basis"], "full_shape")
        self.assertEqual(result["single_req_input_tokens"], 5000)
        self.assertEqual(result["single_req_output_tokens"], 720)
        self.assertEqual(result["single_req_tpot_ms"], 10.0)
        self.assertEqual(result["single_req_decode_ms"], 7190.0)
        self.assertNotIn("single_req_decode_64tok_ms", result)

    def test_vllm_trace_profile_uses_full_shape_inputs_and_output(self):
        engine = EngineProfilingMixin()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        engine.run_dir = pathlib.Path(tmp.name)
        engine.engine_kind = "vllm"
        engine._vllm_control_enabled = True
        engine.golden_speed_inputs = [list(range(n)) for n in  [256, 1024, 2048, 4096, 5120, 6144]]
        engine.golden_probe_inputs = [list(range(16)) for _ in range(8)]
        engine.speed_output_len = 96
        engine.speed_input_len = 6144
        engine.speed_requests = 6
        engine.speed_concurrency = 3
        engine._measure_stage_waterfall = lambda **kw: {"profile_basis": "full_shape"}
        calls = []
        engine._infer_one = lambda **kw: (calls.append(kw) or {"text": "", "completion_tokens": 1})
        engine._vllm_control = lambda *a, **kw: True
        engine.build_env = lambda: {}
        engine.python_bin = "python"
        with patch("redrsi_serve.runtime.profiling.export_ascend_traces", return_value=[]), \
             patch("redrsi_serve.runtime.profiling.hardware_hotspots", return_value={"hotspots": [{"kernel": "k"}]}):
            report = engine.collect_fast_profile_detailed(full_batch_ms=1000.0, profile_mode="full_shape")
        self.assertEqual(report["profile_basis"], "full_shape")
        self.assertEqual(report["profile_requests"], 3)
        self.assertEqual(report["profile_output_tokens"], 96)
        self.assertEqual(report["profile_input_tokens"], [256, 2048, 6144])
        self.assertTrue(all(call["max_new_tokens"] == 96 for call in calls))
        self.assertEqual(sorted(len(call["input_ids"]) for call in calls), [256, 2048, 6144])

    def test_fast_mode_remains_explicitly_short(self):
        engine = EngineProfilingMixin()
        engine.golden_speed_inputs = [list(range(256))]
        engine.golden_probe_inputs = [list(range(512)) for _ in range(4)]
        engine.speed_output_len = 96
        engine.engine_kind = "not-sglang"
        engine.total_prefill_tokens = 256
        engine.launch_cfg = {}
        engine._measure_stage_waterfall = lambda **kw: {
            "profile_basis": "fast", "single_req_input_tokens": 4096,
            "single_req_output_tokens": 65,
        }
        report = engine.collect_fast_profile_detailed(full_batch_ms=1000.0, profile_mode="fast")
        self.assertEqual(report["profile_basis"], "fast")
        self.assertEqual(report["profile_requests"], 1)
        self.assertEqual(report["profile_output_tokens"], 65)
        self.assertNotEqual(report["profile_basis"], "full_shape")


if __name__ == "__main__":
    unittest.main()
