"""Unit tests for the Alibaba Pingtouge PPU (PPU-ZW810E) backend adaptation.

All tests are 0-GPU: they mock `ppu-smi` / environment and never touch real hardware.
Covers accelerator detection, doctor engine-kind recommendation, backend registration,
native env restoration, sandbox vendor filtering, and roofline spec matching.
"""

from __future__ import annotations

import json
import pathlib
import unittest
from unittest import mock

from redrsi_serve.runtime.hardware import detect_accelerator_profile
from redrsi_serve.doctor import _detect_engine_state, _build_recommended_commands
from redrsi_serve.native_environment import native_environment
from redrsi_serve.governance.sandbox import is_foreign_or_unused_file
from redrsi_serve.governance.roofline import HARDWARE_SPECS
from redrsi_serve.runtime.workspace import cuda_extension_build_plan

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class PPURuntimeDetectionTests(unittest.TestCase):
    def test_detect_ppu_via_ppu_smi(self):
        env = {"PATH": "/usr/bin:/bin"}
        inv = "\n".join(f"PPU {i}: PPU-ZW810E (UUID: GPU-{i})" for i in range(16))
        def which(name, path=None):
            return "/usr/bin/ppu-smi" if name == "ppu-smi" else None
        with mock.patch("redrsi_serve.runtime.hardware.shutil.which", side_effect=which), \
             mock.patch("redrsi_serve.runtime.hardware.subprocess.run") as run:
            run.side_effect = [
                mock.Mock(returncode=0, stdout=inv, stderr=""),  # ppu-smi -L
                mock.Mock(returncode=0, stdout="96", stderr=""),  # memory query
            ]
            prof = detect_accelerator_profile(environment=env)
        self.assertEqual(prof["vendor"], "ppu")
        self.assertEqual(prof["count"], 16)
        self.assertEqual(prof["mem_gb"], 96.0)
        self.assertIn("810E", prof["name"])
        self.assertEqual(prof["visible_env"], "CUDA_VISIBLE_DEVICES")
        self.assertEqual(prof["native_ext_backend"], "nvcc_cuda")

    def test_detect_ppu_mib_memory_unit_and_ppu_visible_devices(self):
        env = {"PATH": "/usr/bin:/bin", "PPU_VISIBLE_DEVICES": "0,1,2,3"}
        inv = "\n".join(f"PPU {i}: PPU-ZW810E (UUID: GPU-{i})" for i in range(16))
        def which(name, path=None):
            return "/usr/bin/ppu-smi" if name == "ppu-smi" else None
        with mock.patch("redrsi_serve.runtime.hardware.shutil.which", side_effect=which), \
             mock.patch("redrsi_serve.runtime.hardware.subprocess.run") as run:
            run.side_effect = [
                mock.Mock(returncode=0, stdout=inv, stderr=""),
                mock.Mock(returncode=0, stdout="98304", stderr=""),  # MiB format
            ]
            prof = detect_accelerator_profile(environment=env)
        self.assertEqual(prof["vendor"], "ppu")
        self.assertEqual(prof["count"], 4)
        self.assertEqual(prof["mem_gb"], 96.0)

    def test_detect_ppu_via_env_without_ppu_smi(self):
        env = {"PPU_SDK": "/opt/pg1", "PPU_VERSION": "2.2.1", "PATH": "/usr/bin"}
        with mock.patch("redrsi_serve.runtime.hardware.shutil.which", return_value=None):
            prof = detect_accelerator_profile(environment=env)
        self.assertEqual(prof["vendor"], "ppu")
        self.assertEqual(prof["count"], 16)  # default when inventory unavailable
        self.assertEqual(prof["name"], "PPU-ZW810E")

    def test_ppu_takes_precedence_over_generic(self):
        # No nvidia/npu/rocm tools, only PPU env -> ppu (not generic).
        env = {"PPU_HOME": "/usr/local/PPU_SDK"}
        with mock.patch("redrsi_serve.runtime.hardware.shutil.which", return_value=None):
            prof = detect_accelerator_profile(environment=env)
        self.assertEqual(prof["vendor"], "ppu")
        self.assertNotEqual(prof["vendor"], "generic")


class PPUDoctorAndCLITests(unittest.TestCase):
    def test_doctor_recommends_sglang_for_ppu(self):
        state = _detect_engine_state(
            {"torch": True, "sglang": True, "vllm": False, "vllm_ascend": False},
            accel_vendor="ppu", explicit_kind="auto",
        )
        self.assertEqual(state["recommended_engine_kind"], "sglang")
        self.assertTrue(state["ready"])

    def test_recommended_commands_use_ppu_scenario(self):
        model_info = {"provided": True, "path": "/models/dsv4"}
        cmds = _build_recommended_commands(model_info, "sglang", "ppu")
        self.assertIn("PPU-ZW810E", cmds["ablation_3way"])

    def test_prepare_engine_slug_map_has_ppu(self):
        src = (REPO_ROOT / "redrsi_serve" / "run.py").read_text(encoding="utf-8")
        self.assertIn('"ppu": "ppu-sglang-hotswap"', src)
        self.assertIn('"vllm-ascend", "ppu"', src)


class PPUNativeEnvTests(unittest.TestCase):
    def test_restores_ppu_env_prefixes_and_lib_dirs(self):
        pid1 = {"PPU_SDK": "/opt/pg1", "PPU_VERSION": "2.2.1", "LD_LIBRARY_PATH": "/opt/pg1/lib"}
        result = native_environment(
            {"PPU_HOME": "/usr/local/PPU_SDK"}, "sglang", REPO_ROOT,
            pid1_environment=pid1, ascend_present=False, ppu_present=True,
        )
        self.assertEqual(result["PPU_VERSION"], "2.2.1")
        self.assertIn("/opt/pg1/lib", result["LD_LIBRARY_PATH"])

    def test_non_accel_environment_unchanged(self):
        env = {"PATH": "/usr/bin"}
        result = native_environment(env, "sglang", REPO_ROOT,
                                    pid1_environment={}, ascend_present=False, ppu_present=False)
        self.assertEqual(result, env)


class PPUSandboxAndRooflineTests(unittest.TestCase):
    def test_ppu_foreign_tokens(self):
        self.assertTrue(is_foreign_or_unused_file("models/ascend/foo.py", vendor="ppu"))
        self.assertTrue(is_foreign_or_unused_file("ops/_hip_float16.py", vendor="ppu"))
        self.assertFalse(is_foreign_or_unused_file("srt/models/deepseek_v4.py", vendor="ppu"))
        self.assertFalse(is_foreign_or_unused_file("srt/layers/flashinfer_attn.py", vendor="ppu"))

    def test_roofline_has_ppu_spec(self):
        self.assertIn("PPU-ZW810E", HARDWARE_SPECS)
        self.assertIn("ZW810E", HARDWARE_SPECS)


class PPURepoLayoutTests(unittest.TestCase):
    def test_ppu_skill_exists_with_frontmatter(self):
        skill = REPO_ROOT / "skills" / "ppu-810e" / "SKILL.md"
        self.assertTrue(skill.is_file())
        text = skill.read_text(encoding="utf-8")
        self.assertIn("name: ppu-810e", text)
        self.assertIn("PPU-ZW810E", text)

    def test_hardware_matrix_has_ppu_profile(self):
        matrix = json.loads((REPO_ROOT / "references" / "hardware_backend_matrix.json").read_text(encoding="utf-8"))
        ppu = matrix["ppu_profiles"]["ppu_zw810e"]
        self.assertEqual(ppu["vendor"], "ppu")
        self.assertEqual(ppu["engine_kind"], "sglang")


class NativeExtensionBuildPlanTests(unittest.TestCase):
    def test_ppu_compiles_cuda_like_nvidia(self):
        # Regression: PPU used to fall into the .cpp / no-fast-math branch.
        prof = {"vendor": "ppu", "native_ext_backend": "nvcc_cuda"}
        plan = cuda_extension_build_plan(prof)
        self.assertEqual(plan["cuda_suffix"], ".cu")
        self.assertTrue(plan["use_fast_math"])
        self.assertFalse(plan["set_cuda_arch"])  # PPU has no measured torch arch

    def test_nvidia_compiles_cuda_with_arch(self):
        prof = {"vendor": "nvidia", "native_ext_backend": "nvcc_cuda", "torch_cuda_arch": "9.0a"}
        plan = cuda_extension_build_plan(prof)
        self.assertEqual(plan["cuda_suffix"], ".cu")
        self.assertTrue(plan["use_fast_math"])
        self.assertTrue(plan["set_cuda_arch"])

    def test_rocm_uses_hip_without_fast_math(self):
        prof = {"vendor": "rocm", "native_ext_backend": "hip_rocm"}
        plan = cuda_extension_build_plan(prof)
        self.assertEqual(plan["cuda_suffix"], ".cu")
        self.assertFalse(plan["use_fast_math"])

    def test_ascend_uses_cpp(self):
        prof = {"vendor": "ascend", "native_ext_backend": "cpp_ascend"}
        plan = cuda_extension_build_plan(prof)
        self.assertEqual(plan["cuda_suffix"], ".cpp")
        self.assertFalse(plan["use_fast_math"])

    def test_legacy_profile_without_backend_falls_back_to_vendor(self):
        self.assertEqual(cuda_extension_build_plan({"vendor": "ppu"})["cuda_suffix"], ".cpp")
        self.assertEqual(cuda_extension_build_plan({"vendor": "nvidia"})["cuda_suffix"], ".cu")


if __name__ == "__main__":
    unittest.main()
