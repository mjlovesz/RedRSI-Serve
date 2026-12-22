"""Regression tests for Issue #6:
1. Canonical `sglang_hot_hook` module sharing in `vllm_worker_extension.py` (no split-brain `_CALL_COUNTS`).
2. `freeze_stats` executes AFTER `FastProbe` (`_run_probe_once`) so `FastProbe`-only symbols are counted before Gate 4B dead-branch rejection.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

from redrsi_serve.board import FileEdit, PatchRequest
from redrsi_serve.vllm_worker_extension import RSIWorkerExtension, _load_hot_hook_module


class VLLMHotSwapCounterRegressionTests(unittest.TestCase):
    def test_canonical_hot_hook_module_prevents_split_brain_counters(self):
        """Hot-swapping via `_hot_code_vllm` and reading via `get_stats`/`freeze_stats` must share one `_CALL_COUNTS` dict."""
        with tempfile.TemporaryDirectory() as tmp:
            # Simulate a dual-import environment where `sglang_hot_hook` was missing or loaded differently
            saved_bare = sys.modules.pop("sglang_hot_hook", None)
            try:
                fixture_mod = types.ModuleType("orsi_issue6_fixture")
                exec("def sample(x):\n    return x + 1\n", fixture_mod.__dict__)
                sys.modules["orsi_issue6_fixture"] = fixture_mod

                class DummyWorker(RSIWorkerExtension):
                    rank = 0
                    local_rank = 0
                    device = "cpu"
                    parallel_config = types.SimpleNamespace(
                        data_parallel_rank=0, tensor_parallel_size=1, data_parallel_size=1
                    )
                    model_config = types.SimpleNamespace(enforce_eager=True)
                    compilation_config = types.SimpleNamespace(cudagraph_mode="NONE", mode=0)
                    model_runner = types.SimpleNamespace(model=None)

                w = DummyWorker()
                with mock.patch.dict(os.environ, {"OPEN_RSI_V12_CMD_DIR": tmp, "OPEN_RSI_ENGINE_GENERATION": "g1"}):
                    hot_res = w.orsi_control(json.dumps({
                        "run_dir": tmp,
                        "generation": "g1",
                        "action": "hot_code",
                        "recapture_decode_graph": False,
                        "modules": [{
                            "module_name": "orsi_issue6_fixture",
                            "original_source": "def sample(x):\n    return x + 1\n",
                            "new_source": "def sample(x):\n    return x + 2\n",
                        }],
                    }))
                    self.assertTrue(hot_res["ok"])
                    self.assertEqual(fixture_mod.sample(10), 12)

                    stats = w.orsi_control(json.dumps({"run_dir": tmp, "generation": "g1", "action": "get_stats"}))
                    self.assertEqual(stats["call_counts"].get("orsi_issue6_fixture:sample"), 1)

                    frozen = w.orsi_control(json.dumps({"run_dir": tmp, "generation": "g1", "action": "freeze_stats"}))
                    self.assertEqual(frozen["call_counts"].get("orsi_issue6_fixture:sample"), 1)
                    self.assertIs(sys.modules["sglang_hot_hook"], _load_hot_hook_module())
                    self.assertIs(sys.modules["redrsi_serve.sglang_hot_hook"], sys.modules["sglang_hot_hook"])
            finally:
                sys.modules.pop("orsi_issue6_fixture", None)
                if saved_bare is not None:
                    sys.modules["sglang_hot_hook"] = saved_bare

    def test_freeze_stats_executes_after_fast_probe(self):
        """`freeze_stats` must detach counters AFTER `_run_probe_once` so FastProbe-only calls are recorded."""
        from redrsi_serve.runtime.hotswap import EngineHotSwapMixin
        import inspect

        src = inspect.getsource(EngineHotSwapMixin._apply_verify_and_commit_or_revert)
        probe_idx = src.index("self._run_probe_once()")
        freeze_idx = src.index('"action": "freeze_stats"')
        dead_gate_idx = src.index("# Gate 4B:")
        self.assertLess(probe_idx, freeze_idx, "freeze_stats must run AFTER _run_probe_once()")
        self.assertLess(freeze_idx, dead_gate_idx, "freeze_stats must complete BEFORE Gate 4B/4C")


if __name__ == "__main__":
    unittest.main()
