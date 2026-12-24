"""Unit tests for the Baidu Kunlunxin XPU (`P800` / `P800 OAM`) backend adaptation.

All tests are 0-GPU: they mock `xpu-smi` / environment and never touch real hardware.
"""

from __future__ import annotations

import json
import pathlib
import types
import unittest
from unittest import mock

from redrsi_serve.doctor import _build_recommended_commands, _detect_engine_state
from redrsi_serve.governance.roofline import HARDWARE_SPECS
from redrsi_serve.governance.sandbox import is_foreign_or_unused_file, verify_role_write_acl_and_hygiene
from redrsi_serve.board import FileEdit, PatchRequest
from redrsi_serve.native_environment import native_environment
from redrsi_serve.runtime.hardware import detect_accelerator_profile
from redrsi_serve.sglang_hot_hook import _recapture_decode_graph_cleanly

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

SAMPLE_XPU_SMI_OUTPUT = """+-----------------------------------------------------------------------------+
| XPU-SMI 2.0.0                     Driver Version: 4.0.28                    |
|-------------------------------+----------------------+----------------------+
| XPU  Name                     | Bus-Id               | XPU-Util  Memory-Usage|
|===============================+======================+======================|
|   0  P800 OAM                 | 0000:08:00.0         |   12W / 350W |   1024 MiB / 98304 MiB |      0% |
|   1  P800 OAM                 | 0000:18:00.0         |   12W / 350W |   1024 MiB / 98304 MiB |      0% |
|   2  P800 OAM                 | 0000:28:00.0         |   12W / 350W |   1024 MiB / 98304 MiB |      0% |
|   3  P800 OAM                 | 0000:38:00.0         |   12W / 350W |   1024 MiB / 98304 MiB |      0% |
|   4  P800 OAM                 | 0000:88:00.0         |   12W / 350W |   1024 MiB / 98304 MiB |      0% |
|   5  P800 OAM                 | 0000:98:00.0         |   12W / 350W |   1024 MiB / 98304 MiB |      0% |
|   6  P800 OAM                 | 0000:a8:00.0         |   12W / 350W |   1024 MiB / 98304 MiB |      0% |
|   7  P800 OAM                 | 0000:b8:00.0         |   12W / 350W |   1024 MiB / 98304 MiB |      0% |
+-------------------------------+----------------------+----------------------+
"""


class KunlunRuntimeDetectionTests(unittest.TestCase):
    def test_detect_kunlun_p800_via_xpu_smi(self):
        env = {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": "/usr/local/cuda/lib64"}

        def which(name, path=None):
            return "/usr/local/xpu/bin/xpu-smi" if name == "xpu-smi" else None

        with mock.patch("redrsi_serve.runtime.hardware.shutil.which", side_effect=which), \
             mock.patch("redrsi_serve.runtime.hardware.subprocess.run") as run:
            run.return_value = mock.Mock(returncode=0, stdout=SAMPLE_XPU_SMI_OUTPUT, stderr="")
            prof = detect_accelerator_profile(environment=env)
            called_env = run.call_args.kwargs.get("env", {})

        self.assertEqual(called_env.get("LD_LIBRARY_PATH"), "")
        self.assertEqual(prof["vendor"], "kunlun")
        self.assertEqual(prof["count"], 8)
        self.assertEqual(prof["mem_gb"], 96.0)
        self.assertIn("Kunlunxin P800", prof["name"])
        self.assertEqual(prof["arch"], "kl3_xpu")
        self.assertEqual(prof["visible_env"], "XPU_VISIBLE_DEVICES")
        self.assertEqual(prof["native_ext_backend"], "triton_xpu")

    def test_detect_kunlun_respects_xpu_visible_devices(self):
        env = {"XPU_VISIBLE_DEVICES": "0,1,2,3", "PATH": "/usr/bin"}
        with mock.patch("redrsi_serve.runtime.hardware.shutil.which", return_value=None), \
             mock.patch("redrsi_serve.runtime.hardware.pathlib.Path.is_file", return_value=False):
            prof = detect_accelerator_profile(environment=env)
        self.assertEqual(prof["vendor"], "kunlun")
        self.assertEqual(prof["count"], 4)
        self.assertEqual(prof["mem_gb"], 96.0)


class KunlunDoctorAndEnvTests(unittest.TestCase):
    def test_doctor_recommends_sglang_and_kunlun_prepare(self):
        state = _detect_engine_state(
            {"torch": True, "sglang": True, "vllm": False, "vllm_ascend": False},
            accel_vendor="kunlun", explicit_kind="auto",
        )
        self.assertEqual(state["recommended_engine_kind"], "sglang")
        self.assertTrue(state["ready"])
        cmds = _build_recommended_commands({"provided": True, "path": "/models/qwen"}, "sglang", "kunlun")
        self.assertIn("--backend kunlun", cmds["prepare_hotswap_engine"])
        self.assertIn("KunlunP800", cmds["ablation_3way"])

    def test_native_environment_restores_kunlun_bkcl_prefixes(self):
        pid1 = {"BKCL_RING_BUFFER_SIZE": "2097152", "XMLIR_HOME": "/opt/xmlir"}
        res = native_environment(
            {"XPU_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}, "sglang", REPO_ROOT,
            pid1_environment=pid1, ascend_present=False, ppu_present=False, kunlun_present=True,
        )
        self.assertEqual(res["BKCL_RING_BUFFER_SIZE"], "2097152")
        self.assertEqual(res["XMLIR_HOME"], "/opt/xmlir")


class KunlunSandboxRooflineAndHotHookTests(unittest.TestCase):
    def test_sandbox_allows_sglang_kunlun_and_blocks_foreign_vendors(self):
        self.assertTrue(is_foreign_or_unused_file("models/ascend/foo.py", vendor="kunlun"))
        self.assertTrue(is_foreign_or_unused_file("layers/flashinfer_attn.py", vendor="kunlun"))
        self.assertFalse(is_foreign_or_unused_file("python/sglang_kunlun/hooks/layers/attention/kunlun_backend.py", vendor="kunlun"))

    def test_roofline_and_matrix_have_p800_spec(self):
        self.assertIn("P800", HARDWARE_SPECS)
        self.assertIn("KUNLUNXIN P800", HARDWARE_SPECS)
        matrix = json.loads((REPO_ROOT / "references" / "hardware_backend_matrix.json").read_text(encoding="utf-8"))
        self.assertEqual(matrix["kunlun_profiles"]["kunlun_p800"]["vendor"], "kunlun")
        self.assertTrue((REPO_ROOT / "skills" / "kunlun-p800" / "SKILL.md").is_file())

    def test_kunlun_boot_decode_graph_preserved_during_hot_swap(self):
        mr = types.SimpleNamespace(
            decode_cuda_graph_runner=object(),
            eager_runner=object(),
            server_args=types.SimpleNamespace(attention_backend="kunlun"),
        )
        recaptured = _recapture_decode_graph_cleanly(mr)
        self.assertFalse(recaptured)


if __name__ == "__main__":
    unittest.main()
