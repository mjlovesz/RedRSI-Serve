"""Workspace Isolation, Peer SSH Sync, Default Launch Derivation, and CPU Precompilation."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import glob
import gzip
import hashlib
import json
import math
import os
import pathlib
import random
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.agent_session_bench import MultiTurnAgentSessionSuite
from redrsi_serve.async_benchmark import run_requests
from redrsi_serve.board import (
    CudaExtensionSpec,
    PatchRequest,
    compute_roofline_bounds,
    introspect_model_and_engine,
)
from redrsi_serve.base_optimizations import apply_base_engine_optimizations
from redrsi_serve.diagnostics import summarize_log
from redrsi_serve.engine_taxonomy import (
    SGLANG_TIER0_HOT_FAST_KEYS,
    SGLANG_TIER1_HOT_GRAPH_KEYS,
    TIER_COLD_RESTART,
    TIER_HOT_FAST,
    TIER_HOT_GRAPH,
    classify_engine_modification,
    patch_sglang_source_for_hot_reload,
)
from redrsi_serve.measurement import require_complete_measurement
from redrsi_serve.native_environment import merge_paths, native_environment
from redrsi_serve.process_ownership import owned_processes, terminate_owned
from redrsi_serve.profile_trace import export_ascend_traces, hardware_hotspots
from redrsi_serve.reference_pack import load_pack, save_pack
from redrsi_serve.runtime.hardware import (
    _ADMIN_KEY,
    _DECODE_ONLY_KEYS,
    _NO_PROXY_OPENER,
    _PREFILL_ONLY_KEYS,
    HOT_GRAPH_SCHED_KEYS,
    HOT_SCHED_KEYS,
    _cuda_compat_needed,
    _detect_local_ip,
    _detect_rdma_ib_devices,
    _find_cuda_compat,
    _http_json,
    _http_json_url,
    _resolve_engine_hook,
    _resolve_serving_python,
    detect_accelerator_profile,
    detect_engine_kind,
    prefer_runtime_cuda_evidence,
)
from redrsi_serve.source_control import clone_independent
from redrsi_serve.workload_observation import observe_sglang_workers


def cuda_extension_build_plan(accelerator_profile: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Derive how a native CUDA extension source is compiled for this accelerator.

    The old logic keyed off `vendor in ("nvidia", "rocm")`, which made PPU
    (`vendor=ppu`, but `native_ext_backend=nvcc_cuda`) fall into the `.cpp`
    branch and skip `--use_fast_math`. PPU exposes CUDA-compat PyTorch and
    compiles `.cu`/fast-math through the nvcc-compatible toolchain just like
    NVIDIA (see skills/ppu-810e/SKILL.md). Key off `native_ext_backend` instead
    so every CUDA-toolchain vendor is treated consistently, with a vendor-based
    fallback for older profiles that lack the field.
    """
    profile = accelerator_profile or {}
    backend = str(profile.get("native_ext_backend") or "").strip().lower()
    vendor = str(profile.get("vendor") or "").strip().lower()
    if not backend:
        # Backward compatibility with profiles predating native_ext_backend.
        backend = "nvcc_cuda" if vendor in ("nvidia", "rocm") else "cpp_ascend"
    nvcc_like = backend in ("nvcc_cuda", "nvcc", "cuda")
    hip_like = backend in ("hip_rocm", "hip")
    return {
        # nvcc/hip toolchains compile CUDA/HIP sources as .cu; C++/Ascend use .cpp.
        "cuda_suffix": ".cu" if (nvcc_like or hip_like) else ".cpp",
        # --use_fast_math is an nvcc flag; HIP and plain C++ do not take it.
        "use_fast_math": nvcc_like,
        # TORCH_CUDA_ARCH_LIST is only useful when the profile measured a real
        # CUDA arch (NVIDIA). PPU's CUDA-compat layer does not expose one.
        "set_cuda_arch": nvcc_like and bool(str(profile.get("torch_cuda_arch") or "").strip()),
    }


class EngineWorkspaceMixin:
    """Manages isolated engine git worktrees, peer node sync, CLI schema, and CPU precompilation."""

    # ------------------------------------------------- Peer SSH Orchestration

    def _ssh_base_args_for(self, host: str) -> List[str]:
        ctl = f"/tmp/orsi-peer-{host}-{self.ssh_port}.sock"
        return [
            "ssh",
            "-p", str(self.ssh_port),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={ctl}",
            "-o", "ControlPersist=600",
            f"root@{host}",
        ]

    def _ssh_base_args(self) -> List[str]:
        return self._ssh_base_args_for(self.decode_host)

    def _run_peer_ssh(self, host: str, remote_cmd: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
        }
        return subprocess.run(
            [*self._ssh_base_args_for(host), remote_cmd],
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def _run_decode_ssh(self, remote_cmd: str, timeout: float = 60.0) -> subprocess.CompletedProcess[str]:
        return self._run_peer_ssh(self.decode_host, remote_cmd, timeout=timeout)

    def _sync_rel_paths_to_host(self, host: str, base_dir: pathlib.Path, rel_paths: List[str]) -> None:
        if not host or not rel_paths:
            return
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
        }
        tar_proc = subprocess.Popen(
            ["tar", "-cf", "-", *rel_paths],
            cwd=str(base_dir),
            stdout=subprocess.PIPE,
        )
        remote_cmd = f"mkdir -p {shlex.quote(str(base_dir))} && tar -xf - -C {shlex.quote(str(base_dir))}"
        ssh_proc = subprocess.Popen(
            [*self._ssh_base_args_for(host), remote_cmd],
            stdin=tar_proc.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=clean_env,
        )
        if tar_proc.stdout:
            tar_proc.stdout.close()
        _, err = ssh_proc.communicate(timeout=90.0)
        tar_proc.wait(timeout=10.0)
        if ssh_proc.returncode != 0:
            raise RuntimeError(f"Failed syncing files to peer node {host}: {err.decode('utf-8', errors='ignore')}")

    def _sync_rel_paths_to_decode(self, base_dir: pathlib.Path, rel_paths: List[str]) -> None:
        if self.decode_host and rel_paths:
            self._sync_rel_paths_to_host(self.decode_host, base_dir, rel_paths)

    def _sync_rel_paths_to_all_peers(self, base_dir: pathlib.Path, rel_paths: List[str]) -> None:
        targets = list(self.peer_hosts) if self.peer_hosts else ([self.decode_host] if self.decode_host else [])
        if not targets or not rel_paths:
            return
        if len(targets) == 1:
            self._sync_rel_paths_to_host(targets[0], base_dir, rel_paths)
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
            futs = [pool.submit(self._sync_rel_paths_to_host, h, base_dir, rel_paths) for h in targets]
            for f in futs:
                f.result()

    def _prepare_peer_nodes_workspace(self) -> None:
        targets = list(self.peer_hosts) if self.peer_hosts else ([self.decode_host] if self.decode_host else [])
        if not targets:
            return
        init_cmd = f"mkdir -p {shlex.quote(str(self.run_dir))} {shlex.quote(str(self.csrc_build_dir))} {shlex.quote(str(self.engine_dir))}"
        def _prep_one(h: str) -> None:
            r = self._run_peer_ssh(h, init_cmd, timeout=30.0)
            if r.returncode != 0:
                raise RuntimeError(f"Peer node workspace init failed on {h}: {r.stderr or r.stdout}")
            self._sync_rel_paths_to_host(h, self.run_dir, ["engine", "hook_site"])
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(targets)) as pool:
            for f in [pool.submit(_prep_one, h) for h in targets]:
                f.result()

    # ------------------------------------------------------------------ Setup

    def _resolve_clean_source_engine(self) -> Tuple[pathlib.Path, Optional[str]]:
        src = self.source_engine_dir
        cfg_file = self.model_path / "config.json"
        archs: List[str] = []
        if cfg_file.is_file():
            with contextlib.suppress(Exception):
                c = json.loads(cfg_file.read_text(encoding="utf-8"))
                tc = c.get("text_config") if isinstance(c.get("text_config"), dict) else {}
                archs = [str(a) for a in (list(c.get("architectures") or []) + list(tc.get("architectures") or [])) if a]

        def _repo_has_arch(repo_p: pathlib.Path) -> bool:
            if not archs:
                return True
            for mf in list(repo_p.glob("**/models/*.py")) + list(repo_p.glob("**/models/**/*.py")):
                with contextlib.suppress(OSError):
                    txt = mf.read_text(encoding="utf-8", errors="ignore")
                    if any(f"class {a}" in txt for a in archs):
                        return True
            return False

        if archs and not _repo_has_arch(src):
            for cand in sorted(self.run_dir.parent.glob("*/engine"), reverse=True):
                if (cand / ".git").exists() and _repo_has_arch(cand):
                    src = cand
                    break

        clean_ref: Optional[str] = None
        r_orsi = subprocess.run(
            ["git", "log", "--reverse", "--format=%H", "--", "orsi_accepted_launch.json"],
            cwd=src,
            capture_output=True,
            text=True,
        )
        orsi_commits = [ln.strip() for ln in (r_orsi.stdout or "").splitlines() if ln.strip()]
        if orsi_commits:
            r_parent = subprocess.run(
                ["git", "rev-parse", "--verify", f"{orsi_commits[0]}~1"],
                cwd=src,
                capture_output=True,
                text=True,
            )
            if r_parent.returncode == 0 and r_parent.stdout.strip():
                clean_ref = r_parent.stdout.strip()
        if not clean_ref:
            for ref in ("HEAD", "origin/main", "origin/master"):
                r = subprocess.run(["git", "rev-parse", "--verify", ref], cwd=src, capture_output=True, text=True)
                if r.returncode == 0 and r.stdout.strip():
                    clean_ref = r.stdout.strip()
                    break
        return src, clean_ref

    def _apply_run_spec_operating_point_defaults(self, cli_schema: Dict[str, Dict[str, Any]]) -> None:
        """Set the admission cap from RunSpec without overriding an explicit --launch-json value.

        The default derivation sets max_running_requests/max_num_seqs to the client concurrency;
        the frozen operating point declares the per-replica admission instead (§3.4).
        """
        spec = getattr(self, "run_spec", None)
        if not spec:
            return
        from redrsi_serve.run_spec import operating_point_declaration
        adm = operating_point_declaration(spec).get("admission_per_replica")
        if not isinstance(adm, (int, float)) or adm <= 0:
            return
        explicit = set((getattr(self, "initial_launch_overrides", {}) or {}).keys())
        for key in ("max_running_requests", "max_num_seqs"):
            if key in cli_schema and key not in explicit:
                self.launch_cfg[key] = int(adm)

    def _build_default_launch_cfg(self, cli_schema: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Construct clean baseline launch args dynamically filtered against the live engine's `--help` schema."""
        cfg_file = self.model_path / "config.json"
        m_cfg: Dict[str, Any] = {}
        if cfg_file.is_file():
            with contextlib.suppress(Exception):
                m_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        t_cfg = m_cfg.get("text_config") if isinstance(m_cfg.get("text_config"), dict) else m_cfg
        is_multimodal = bool(m_cfg.get("vision_config") or m_cfg.get("media_placeholder_token_id"))
        has_linear_attn = bool(t_cfg.get("linear_attn_config") or "mamba" in str(t_cfg.get("model_type") or "").lower())

        cfg: Dict[str, Any] = {}
        if self.engine_kind == "vllm":
            m_dump_low = json.dumps(m_cfg).lower() if m_cfg else ""
            has_engram = "engram" in m_dump_low
            heads = int(t_cfg.get("num_attention_heads") or m_cfg.get("num_attention_heads") or 0)
            moe_inter = int(t_cfg.get("moe_intermediate_size") or m_cfg.get("moe_intermediate_size") or 0)
            q_cfg = m_cfg.get("quantization_config") or t_cfg.get("quantization_config") or {}
            q_str_low = json.dumps(q_cfg).lower() if q_cfg else ""
            is_ascend_quant = (self.model_path / "quant_model_description.json").is_file()
            blk_n = 256 if (is_ascend_quant or "w4a8" in q_str_low or "mxfp" in q_str_low or "compressed-tensors" in q_str_low) else (128 if q_cfg else 0)
            max_tp_cap = min(8, self.gpu_count) if has_engram else self.gpu_count
            valid_tps = [
                tp for tp in range(max_tp_cap, 0, -1)
                if self.gpu_count % tp == 0 and (not heads or heads % tp == 0) and (not has_engram or tp in (1, 2, 4, 8))
            ]
            init_tp = valid_tps[0] if valid_tps else max(1, min(max_tp_cap, self.gpu_count))

            weight_bytes = sum(p.stat().st_size for p in self.model_path.glob("*.safetensors") if p.is_file())
            weight_gb = weight_bytes / (1024.0 ** 3)
            per_dev_gb = float(self.accelerator_profile.get("mem_gb") or 64.0)

            if self.minimal_baseline:
                # Minimal Vanilla Boot: choose the smallest valid TP_min that physically fits weights (`DP=1` on single-node; full node count on multi-node cluster)
                asc_tps = [
                    tp for tp in sorted(valid_tps)
                    if weight_gb <= 0 or weight_gb <= tp * per_dev_gb * (0.72 if tp == 1 else 0.88)
                ]
                if self.peer_hosts:
                    init_tp = self.gpu_count if self.gpu_count in valid_tps else (asc_tps[-1] if asc_tps else self.gpu_count)
                    init_dp = max(1, self.gpu_count // init_tp) * self.num_nodes
                else:
                    init_tp = asc_tps[0] if asc_tps else (valid_tps[0] if valid_tps else max(1, min(max_tp_cap, self.gpu_count)))
                    init_dp = (self.gpu_count // init_tp) if (init_tp < self.gpu_count and weight_gb > init_tp * per_dev_gb * 0.88) else 1
                candidates = [
                    ("model", str(self.model_path)),
                    ("trust_remote_code", True),
                    ("tensor_parallel_size", init_tp),
                ]
                if init_dp > 1:
                    candidates.append(("data_parallel_size", init_dp))
            else:
                init_tp = valid_tps[0] if valid_tps else max(1, min(max_tp_cap, self.gpu_count))
                if self.peer_hosts:
                    init_dp = max(1, self.gpu_count // init_tp) * self.num_nodes
                else:
                    init_dp = (self.gpu_count // init_tp) if (init_tp < self.gpu_count and weight_gb > init_tp * per_dev_gb * 0.72) else 1
                model_max_pos = int(t_cfg.get("max_position_embeddings") or m_cfg.get("max_position_embeddings") or 32768)
                safe_ctx = min(model_max_pos, max(32768, self.speed_input_len + self.speed_output_len + 2048))
                candidates = [
                    ("model", str(self.model_path)),
                    ("trust_remote_code", True),
                    ("tensor_parallel_size", init_tp),
                    ("gpu_memory_utilization", 0.85),
                    ("max_model_len", safe_ctx),
                    ("max_num_seqs", self.speed_concurrency),
                    ("max_num_batched_tokens", 8192),
                ]
                if init_dp > 1:
                    candidates.append(("data_parallel_size", init_dp))
            if moe_inter > 0 and blk_n > 0 and (init_tp * init_dp) > 1:
                if (moe_inter % (init_tp * blk_n)) != 0 and (moe_inter % blk_n) == 0:
                    candidates.append(("enable_expert_parallel", True))
            if (self.model_path / "quant_model_description.json").is_file():
                candidates.append(("quantization", "ascend"))
            if is_multimodal:
                candidates.append(("limit_mm_per_prompt", '{"image":0,"video":0}' if "video" in m_dump_low else '{"image":0}'))
                candidates.append(("skip_mm_profiling", True))
            candidates.append(("safetensors_load_strategy", "prefetch"))
            if has_engram:
                candidates.append(("engram_config", '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false}'))
            if self._vllm_control_enabled:
                candidates.extend([
                    ('worker_extension_cls','orsi_vllm_worker.RSIWorkerExtension'),
                    ('profiler_config',{'profiler':'torch','torch_profiler_dir':str(self.run_dir/'vllm_profiles'),
                                        'torch_profiler_with_stack':False,'torch_profiler_record_shapes':False,
                                        'ignore_frontend':True}),
                ])
        else:
            vram_gb = float(self.accelerator_profile.get("mem_gb") or 80.0)
            weight_bytes = sum(p.stat().st_size for p in self.model_path.glob("*.safetensors") if p.is_file())
            weight_gb = weight_bytes / (1024.0 ** 3)
            heads = int(t_cfg.get("num_attention_heads") or m_cfg.get("num_attention_heads") or 0)
            if self.minimal_baseline:
                if self.decode_host:
                    min_tp = self.gpu_count
                else:
                    valid_sgl_tps = [
                        tp for tp in sorted({1, 2, 4, 8, self.gpu_count})
                        if tp <= self.gpu_count and self.gpu_count % tp == 0 and (not heads or heads % tp == 0)
                    ]
                    fit_tps = [
                        tp for tp in valid_sgl_tps
                        if weight_gb <= 0 or weight_gb <= tp * vram_gb * (0.72 if tp == 1 else 0.85)
                    ]
                    min_tp = fit_tps[0] if fit_tps else (valid_sgl_tps[-1] if valid_sgl_tps else self.gpu_count)
                candidates = [
                    ("model_path", str(self.model_path)),
                    ("trust_remote_code", True),
                    ("tp_size", min_tp),
                    ("weight_loader_prefetch_checkpoints", True),
                    ("enable_metrics", True),
                ]
            else:
                vendor_name = str(self.accelerator_profile.get("vendor") or "")
                init_tp = self.gpu_count
                init_dp = 1
                if vendor_name == "kunlun" and not self.decode_host and weight_gb > 0:
                    valid_kl_tps = [
                        tp for tp in sorted({1, 2, 4, 8, self.gpu_count})
                        if tp <= self.gpu_count and self.gpu_count % tp == 0 and (not heads or heads % tp == 0)
                    ]
                    fit_kl_tps = [tp for tp in valid_kl_tps if weight_gb <= tp * vram_gb * 0.62]
                    if fit_kl_tps:
                        init_tp = fit_kl_tps[0]
                        init_dp = max(1, self.gpu_count // init_tp)
                min_tp = init_tp
                init_chunk = 32768 if vram_gb >= 200.0 else (16384 if vram_gb >= 120.0 else 8192)
                bs_ladder = (1, 4, 8, 16, 32, 64) if vendor_name == "kunlun" else (1, 2, 4, 8, 16, 32, 64)
                compact_bs = [b for b in bs_ladder if b <= max(64, self.speed_concurrency)]
                mem_frac = 0.82 if vendor_name == "kunlun" else 0.85
                candidates = [
                    ("model_path", str(self.model_path)),
                    ("trust_remote_code", True),
                    ("tp_size", init_tp),
                    ("mem_fraction_static", mem_frac),
                    ("weight_loader_prefetch_checkpoints", True),
                    ("cuda_graph_backend_prefill", "disabled"),
                    ("chunked_prefill_size", init_chunk),
                    ("max_prefill_tokens", init_chunk),
                    ("max_running_requests", self.speed_concurrency),
                    ("cuda_graph_max_bs_decode", self.speed_concurrency),
                    ("cuda_graph_bs", compact_bs),
                    ("enable_metrics", True),
                ]
                if init_dp > 1:
                    candidates.append(("dp_size", init_dp))
            if is_multimodal and self.decode_host:
                candidates.append(("language_only", True))
            if self.accelerator_profile.get("vendor") == "kunlun":
                candidates.append(("attention_backend", "kunlun"))
                if not self.minimal_baseline:
                    candidates.append(("num_continuous_decode_steps", 8))
            if self.accelerator_profile.get("vendor") in ("kunlun", "ppu"):
                candidates.append(("sampling_backend", "pytorch"))
                candidates.append(("disable_overlap_schedule", True))
                candidates.append(("disable_prefill_cuda_graph", True))
            if has_linear_attn and not self.minimal_baseline:
                candidates.append(("mamba_ssm_dtype", "bfloat16"))
                if self.accelerator_profile.get("vendor") == "kunlun" and dict(candidates).get("dp_size", 1) > 1:
                    candidates.append(("disable_radix_cache", True))
                else:
                    candidates.append(("mamba_radix_cache_strategy", "extra_buffer"))
            if "engram" in (json.dumps(m_cfg).lower() if m_cfg else ""):
                candidates.append(("engram_config", '{"cpu_offload":true,"dp_shared_memory":false,"embedding_across_dp":false}'))
            moe_inter = int(t_cfg.get("moe_intermediate_size") or m_cfg.get("moe_intermediate_size") or 0)
            q_cfg = m_cfg.get("quantization_config") or t_cfg.get("quantization_config") or {}
            w_blk = q_cfg.get("weight_block_size")
            blk_n = int(w_blk[0]) if (isinstance(w_blk, list) and w_blk and isinstance(w_blk[0], int)) else (128 if q_cfg else 0)
            if moe_inter > 0 and blk_n > 0 and min_tp > 1:
                if (moe_inter % (min_tp * blk_n)) != 0 and (moe_inter % blk_n) == 0:
                    candidates.append(("ep_size", min_tp))
            q_algo = str(q_cfg.get("quant_algo") or q_cfg.get("quant_method") or "").lower()
            if ("nvfp4" in q_algo or q_cfg.get("format") == "nvfp4-pack-quantized") and "moe_runner_backend" in cli_schema:
                candidates.append(("moe_runner_backend", "flashinfer_cutlass"))
        for k, v in candidates:
            if not cli_schema or k in cli_schema or k in ("model_path", "model"):
                cfg[k] = v
        cfg.update(self.initial_launch_overrides)
        return cfg

    def _install_hot_hook_shim(self) -> None:
        self.hook_dir.mkdir(parents=True, exist_ok=True)
        self.csrc_build_dir.mkdir(parents=True, exist_ok=True)
        if getattr(self, "disable_hot_runtime", False):
            self._hook_supported = False
            self._vllm_control_enabled = False
            for stale_name in ("sitecustomize.py", "sglang_hot_hook.py", "orsi_operator_probe.py", "orsi_vllm_entrypoint.py", "orsi_vllm_worker.py"):
                (self.hook_dir / stale_name).unlink(missing_ok=True)
            return
        pkg_dir = pathlib.Path(__file__).resolve().parents[1]
        shutil.copy2(pkg_dir / "operator_probe.py", self.hook_dir / "orsi_operator_probe.py")
        shim_source = (
            "import importlib.util, os, sys\n"
            "_hd = os.path.dirname(os.path.abspath(__file__))\n"
            "if _hd not in sys.path:\n"
            "    sys.path.insert(0, _hd)\n"
            "try:\n"
            "    from sglang_hot_hook import install_sglang_hot_hook\n"
            "    install_sglang_hot_hook()\n"
            "except Exception:\n"
            "    pass\n"
            "# Chain-load any downstream OOT platform sitecustomize.py (e.g., sglang-kunlun)\n"
            "for _p in list(sys.path):\n"
            "    if not _p or os.path.abspath(_p) == _hd:\n"
            "        continue\n"
            "    _cand = os.path.join(_p, 'sitecustomize.py')\n"
            "    if os.path.isfile(_cand):\n"
            "        try:\n"
            "            _sp = importlib.util.spec_from_file_location('_orsi_chained_sitecustomize', _cand)\n"
            "            if _sp and _sp.loader:\n"
            "                _mod = importlib.util.module_from_spec(_sp)\n"
            "                _sp.loader.exec_module(_mod)\n"
            "        except Exception:\n"
            "            pass\n"
            "        break\n"
        )
        if self.engine_kind == "vllm":
            shutil.copy2(pkg_dir / "sglang_hot_hook.py", self.hook_dir / "sglang_hot_hook.py")
            if not self.custom_launch_cmd:
                for name, destination in (
                    ("vllm_entrypoint.py", "orsi_vllm_entrypoint.py"),
                    ("vllm_worker_extension.py", "orsi_vllm_worker.py"),
                ):
                    shutil.copy2(pkg_dir / name, self.hook_dir / destination)
                self._vllm_control_enabled = True
            # Native vLLM control uses its entrypoint/worker extension. An
            # unrelated sitecustomize would shadow the deployment's own hooks.
            old = self.hook_dir / "sitecustomize.py"
            if old.is_file() and old.read_text() == shim_source:
                old.unlink()
            return
        # SGLang workers use an import hook, including remote Decode workers.
        shutil.copy2(pkg_dir / "sglang_hot_hook.py", self.hook_dir / "sglang_hot_hook.py")
        (self.hook_dir / "sitecustomize.py").write_text(shim_source, encoding="utf-8")

    def _bootstrap_engine_from_installed_packages(self, target_dir: pathlib.Path) -> bool:
        """Materialize a clean git repo from the active Python environment's installed engine (`sglang` or `vllm`)."""
        probe = (
            "import importlib.util, json, pathlib\n"
            "out = {}\n"
            "for pkg in ('sglang', 'sglang_kunlun', 'vllm', 'vllm_ascend', 'vllm_kunlun'):\n"
            "    try:\n"
            "        sp = importlib.util.find_spec(pkg)\n"
            "        if sp and sp.origin:\n"
            "            p = pathlib.Path(sp.origin).resolve().parent\n"
            "            if p.is_dir(): out[pkg] = str(p)\n"
            "    except Exception: pass\n"
            "print(json.dumps(out))\n"
        )
        r = subprocess.run([self.python_bin, "-c", probe], capture_output=True, text=True, timeout=45, check=False)
        lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip().startswith("{")]
        if not lines:
            return False
        pkg_map: Dict[str, str] = json.loads(lines[-1])
        if not pkg_map:
            return False
        py_root = target_dir / "python"
        py_root.mkdir(parents=True, exist_ok=True)
        for pkg_name, src_p in pkg_map.items():
            shutil.copytree(
                src_p,
                py_root / pkg_name,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )
        subprocess.run(["git", "init", "-b", "orsi/v12-main"], cwd=target_dir, check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "RedRSI-Serve"], cwd=target_dir, check=True)
        subprocess.run(["git", "config", "user.email", "orsi@local"], cwd=target_dir, check=True)
        subprocess.run(["git", "config", "gc.auto", "0"], cwd=target_dir, check=True)
        subprocess.run(["git", "add", "-A"], cwd=target_dir, check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "baseline: active container engine snapshot"], cwd=target_dir, check=True, capture_output=True)
        return True

    def _prepare_decode_node_workspace(self, clean_ref: Optional[str]) -> None:
        if not self.decode_host:
            return
        init_cmd = f"mkdir -p {shlex.quote(str(self.run_dir))} {shlex.quote(str(self.csrc_build_dir))} {shlex.quote(str(self.engine_dir))}"
        r = self._run_decode_ssh(init_cmd, timeout=30.0)
        if r.returncode != 0:
            raise RuntimeError(f"Decode node workspace init failed on {self.decode_host}: {r.stderr or r.stdout}")
        # Sync exact `engine` & `hook_site` from master so both P and D run 100% byte-identical engine code!
        self._sync_rel_paths_to_decode(self.run_dir, ["engine", "hook_site"])

    def prepare_workspace(self) -> Dict[str, Any]:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        clean_ref: Optional[str] = None
        if not (self.engine_dir / ".git").exists():
            use_installed = self.source_engine_spec in ("", "auto") or not (self.source_engine_dir / ".git").exists()
            if not use_installed:
                src_repo, clean_ref = self._resolve_clean_source_engine()
                clone_independent(src_repo,self.engine_dir)
                subprocess.run(["git", "config", "user.name", "RedRSI-Serve"], cwd=self.engine_dir, check=True)
                subprocess.run(["git", "config", "user.email", "orsi@local"], cwd=self.engine_dir, check=True)
                if clean_ref:
                    subprocess.run(["git", "checkout", "-B", "orsi/v12-main", clean_ref], cwd=self.engine_dir, check=True)
                # Verify cloned source imports cleanly under the container's installed dependencies; if stale, use installed package!
                test_schema = self.extract_cli_schema()
                if not test_schema:
                    shutil.rmtree(self.engine_dir, ignore_errors=True)
                    use_installed = True
            if use_installed:
                if not self._bootstrap_engine_from_installed_packages(self.engine_dir):
                    raise RuntimeError("Could not locate git engine repo or installed `sglang`/`vllm` Python package")

        self.engine_kind = detect_engine_kind(self.engine_dir, self._explicit_engine_kind)
        if self.engine_kind == "sglang" and not getattr(self, "disable_hot_runtime", False):
            sr_patch = patch_sglang_source_for_hot_reload(self.engine_dir)
            if sr_patch.get("patched_files") and (self.engine_dir / ".git").exists():
                subprocess.run(["git", "add", "--", *sr_patch["patched_files"]], cwd=self.engine_dir, check=True, capture_output=True)
                subprocess.run(
                    ["git", "commit", "-m", "openrsi: enable native SGLang ReqToTokenPool in-place hot scaling"],
                    cwd=self.engine_dir,
                    check=False,
                    capture_output=True,
                )
        if not self.minimal_baseline and not getattr(self, "disable_hot_runtime", False):
            base_opt = apply_base_engine_optimizations(
                self.engine_dir,
                engine_kind=self.engine_kind,
                vendor=str(self.accelerator_profile.get("vendor") or "auto"),
            )
            if base_opt.get("patched_files") and (self.engine_dir / ".git").exists():
                subprocess.run(["git", "add", "--", *base_opt["patched_files"]], cwd=self.engine_dir, check=True, capture_output=True)
                subprocess.run(
                    ["git", "commit", "-m", "openrsi: apply verified lossless base-engine optimizations"],
                    cwd=self.engine_dir,
                    check=False,
                    capture_output=True,
                )
        self._install_hot_hook_shim()
        if self.decode_host or self.peer_hosts:
            self._prepare_peer_nodes_workspace()

        cli_schema = self.extract_cli_schema()
        self._cli_schema_cache = dict(cli_schema)
        self.launch_cfg = self._build_default_launch_cfg(cli_schema)
        self._apply_run_spec_operating_point_defaults(cli_schema)
        self._start_async_checkpoint_page_cache_prewarm()
        self.model_introspection = introspect_model_and_engine(
            self.model_path,
            self.engine_dir,
            vendor=str(self.accelerator_profile.get("vendor") or ""),
            language_only=bool(self.launch_cfg.get("language_only", True)),
        )

        self._build_deterministic_inputs()
        return cli_schema

    def setup_workspace_and_start(self, *, collect_profile: bool = True,
                                  calibrate_performance: bool = True) -> Dict[str, Any]:
        if getattr(self, "skip_runtime_profiling", False):
            collect_profile = False
        if collect_profile and not calibrate_performance:
            raise ValueError('Independent validation must disable profiling when skipping search calibration')
        run_dir_disp = getattr(self, "run_dir", ".")
        print(f"[RedRSI-Serve {time.strftime('%H:%M:%S')}] [Init 1/5] Preparing isolated engine workspace & CLI schema...", flush=True)
        cli_schema = self.prepare_workspace()
        print(f"[RedRSI-Serve {time.strftime('%H:%M:%S')}] [Init 2/5] Starting weight-resident serving workers & capturing device graphs (watch {run_dir_disp}/engine-*.log)...", flush=True)
        self.start_or_restart_server()
        print(f"[RedRSI-Serve {time.strftime('%H:%M:%S')}] [Init 3/5] Locking frozen golden numerical fidelity reference pack...", flush=True)
        self._lock_verified_golden_reference()
        self.refresh_accepted_runtime_launch()

        base_ms=base_tok_s=e2e_p50_ms=None
        baseline_stream: Dict[str, Any] = {}
        if calibrate_performance:
            print(f"[RedRSI-Serve {time.strftime('%H:%M:%S')}] [Init 4/5] Running warmup + matched FastProbe & Full-Batch 1.00x baseline calibration...", flush=True)
            # Persist every reference sample. Warm the exact full workload,
            # not only the short diagnostic shapes, before measuring it.
            baseline_measurements={}
            def sample(label,call):
                result=call();baseline_measurements[label]=result
                (self.run_dir/'baseline_measurements.json').write_text(json.dumps(baseline_measurements,indent=2))
                return require_complete_measurement(result,label)
            sample('untimed_warmup',lambda:self._run_speed_subset(self.golden_probe_inputs[:8],concurrency=8,max_tokens_override=32))
            p1 = sample('probe_1',self._run_probe_once)
            p2 = sample('probe_2',self._run_probe_once)
            self.best_probe_ms = round((p1["latency_ms"] + p2["latency_ms"]) / 2.0, 2)
            sample('full_untimed_warmup',self._run_speed_once)
            if getattr(self, "golden_speed_inputs", None) and not getattr(self, "disable_hot_runtime", False):
                w1 = sample('wave_1', self._run_matched_wave_screen)
                w2 = sample('wave_2', self._run_matched_wave_screen)
                self.best_wave_ms = round((w1["latency_ms"] + w2["latency_ms"]) / 2.0, 2)
            m1 = sample('full_1',self._run_speed_once)
            m2 = sample('full_2',self._run_speed_once)
            m3 = sample('full_3', self._run_speed_once) if getattr(self, 'run_spec', None) else None
            base_ms = round((m1["latency_ms"] + m2["latency_ms"]) / 2.0, 2)
            base_tok_s = round((m1["output_tok_s"] + m2["output_tok_s"]) / 2.0, 2)
            e2e_p50_ms=round((m1["e2e_p50_ms"]+m2["e2e_p50_ms"])/2,1)
            baseline_stream = {}
            if m3 is not None:
                from redrsi_serve.async_benchmark import _input_digests
                from redrsi_serve.run_spec import derive_slo_targets, instrument_self_check
                targets = derive_slo_targets(self.run_spec)
                decl, workload = targets["operating_point"], targets["workload"]
                expected = {
                    "requests": decl.get("requests") or self.speed_requests,
                    "expected_serving_width": decl.get("expected_serving_width") or self._current_serving_width(),
                    "expected_isl": workload.get("isl"), "expected_osl": workload.get("osl"),
                    "cache_policy": workload.get("cache_policy", "no_cache"),
                    "effective_slo": targets["effective_slo"],
                    "input_order_digest": _input_digests(self.golden_speed_inputs)[0],
                }
                for index, window in enumerate((m1, m2, m3), 1):
                    check = instrument_self_check(window, expected)
                    if check["decision"]:
                        raise ValueError(f"{check['decision']} baseline window {index}: " + "; ".join(check["reasons"]))
                import statistics as _stats
                def _med3(key):
                    vals = [m.get(key) for m in (m1, m2, m3)]
                    vals = [float(v) for v in vals if isinstance(v, (int, float))]
                    return round(_stats.median(vals), 4) if vals else None
                base_ms, base_tok_s = _med3("latency_ms"), _med3("output_tok_s")
                req_samples = (m1.get('client_telemetry') or {}).get('request_samples') or []
                baseline_stream = {
                    'baseline_p50_ttft_ms': _med3('p50_ttft_ms'),
                    'baseline_avg_itl_ms': _med3('avg_itl_ms'),
                    'baseline_avg_tpot_ms': _med3('avg_tpot_ms'),
                    'baseline_p95_ttft_ms': _med3('p95_ttft_ms'),
                    'baseline_p95_tpot_ms': _med3('p95_tpot_ms'),
                    'baseline_request_latencies_ms': [
                        float(s.get('e2e_ms')) for s in req_samples if s.get('ok') and isinstance(s.get('e2e_ms'), (int, float))
                    ],
                    'baseline_run_drains_ms': [float(m['latency_ms']) for m in (m1, m2, m3) if isinstance(m.get('latency_ms'), (int, float))],
                    'baseline_samples_path': m1.get('samples_path') or '',
                    'baseline_stream_metrics_available': bool(m1.get('stream_metrics_available')),
                    'baseline_input_order_digest': m1.get('input_order_digest') or '',
                }
                tier_names = sorted(set().union(*[set((m.get('tier_goodput') or {}).keys()) for m in (m1, m2, m3)]))
                if tier_names:
                    tier_med = {}
                    for tier_name in tier_names:
                        vals = [float(m['tier_goodput'][tier_name]) for m in (m1, m2, m3)
                                if isinstance((m.get('tier_goodput') or {}).get(tier_name), (int, float))]
                        tier_med[tier_name] = round(_stats.median(vals), 4) if vals else None
                    baseline_stream['baseline_tier_goodput'] = tier_med
                    baseline_stream['baseline_tier_pass_count'] = dict(m1.get('tier_pass_count') or {})

        if collect_profile:
            print(f"[RedRSI-Serve {time.strftime('%H:%M:%S')}] [Init 5/5] Capturing hardware kernel hotspots & stage waterfall...", flush=True)
        prof_data = (self.collect_fast_profile_detailed(full_batch_ms=base_ms) if collect_profile else
                     {'hotspots':[],'live_python_hotpaths':[],
                      'scope':'Independent validation: no profiler injected before measured/quality windows'})
        self.profiler_report = prof_data
        hotspots = prof_data["hotspots"]
        eff_tp = getattr(self, "total_accelerators", self.gpu_count * (2 if getattr(self, "decode_host", "") else 1))
        max_run = int(
            self.launch_cfg.get("max_running_requests")
            or self.launch_cfg.get("max_num_seqs")
            or self.speed_concurrency
        )
        roofline = _resolve_engine_hook('compute_roofline_bounds', compute_roofline_bounds)(
            model_dir=self.model_path,
            gpu_name=self.gpu_name,
            tp_size=eff_tp,
            prefill_tokens_total=self.total_prefill_tokens,
            decode_tokens_total=self.speed_requests * self.speed_output_len,
            active_decode_bs=min(self.speed_concurrency, max_run),
            spec_accept_len=1.0,
            accelerator_profile=getattr(self, "accelerator_profile", None),
        )
        return {
            "commit": self.current_git_head(),
            "engine_kind": self.engine_kind,
            "topology_summary": self.topology_summary,
            "accelerator_profile": dict(self.accelerator_profile),
            "model_introspection": dict(self.model_introspection),
            "profiler_report": dict(self.profiler_report),
            "baseline_ms": base_ms,
            "baseline_tok_s": base_tok_s,
            "probe_ms": self.best_probe_ms,
            "e2e_p50_ms": e2e_p50_ms,
            "performance_calibrated":calibrate_performance,
            **baseline_stream,
            "slo_contract": dict(self.slo_contract),
            "cli_schema": cli_schema,
            "golden_sha256": hashlib.sha256(self.golden_acc_bytes).hexdigest()[:16],
            "hotspots": hotspots,
            "roofline": roofline,
            "launch": dict(self.launch_cfg),
        }

    def resume_workspace_and_start(self, saved_launch: Dict[str, Any], saved_probe_ms: float = 0.0) -> Dict[str, Dict[str, Any]]:
        self.engine_kind = detect_engine_kind(self.engine_dir, self._explicit_engine_kind)
        if self.engine_kind == "sglang" and not getattr(self, "disable_hot_runtime", False):
            sr_patch = patch_sglang_source_for_hot_reload(self.engine_dir)
            if sr_patch.get("patched_files") and (self.engine_dir / ".git").exists():
                subprocess.run(["git", "add", "--", *sr_patch["patched_files"]], cwd=self.engine_dir, check=True, capture_output=True)
                subprocess.run(
                    ["git", "commit", "-m", "openrsi: enable native SGLang ReqToTokenPool in-place hot scaling"],
                    cwd=self.engine_dir,
                    check=False,
                    capture_output=True,
                )
        if not self.minimal_baseline and not getattr(self, "disable_hot_runtime", False):
            base_opt = apply_base_engine_optimizations(
                self.engine_dir,
                engine_kind=self.engine_kind,
                vendor=str(self.accelerator_profile.get("vendor") or "auto"),
            )
            if base_opt.get("patched_files") and (self.engine_dir / ".git").exists():
                subprocess.run(["git", "add", "--", *base_opt["patched_files"]], cwd=self.engine_dir, check=True, capture_output=True)
                subprocess.run(
                    ["git", "commit", "-m", "openrsi: apply verified lossless base-engine optimizations"],
                    cwd=self.engine_dir,
                    check=False,
                    capture_output=True,
                )
        self._install_hot_hook_shim()
        if self.decode_host or self.peer_hosts:
            self._prepare_peer_nodes_workspace()
        cli_schema = self.extract_cli_schema()
        self._cli_schema_cache = dict(cli_schema)
        self.launch_cfg = self._build_default_launch_cfg(cli_schema)
        self._start_async_checkpoint_page_cache_prewarm()
        if saved_launch:
            self.launch_cfg.update({k: v for k, v in saved_launch.items() if not str(k).startswith("_")})
        acc_snap = self.engine_dir / "orsi_accepted_launch.json"
        if acc_snap.is_file():
            loaded_acc = json.loads(acc_snap.read_text(encoding="utf-8"))
            self.launch_cfg.update({k: v for k, v in loaded_acc.items() if not str(k).startswith("_")})
        # The old resident generation stored its worker shim in the launch snapshot.
        # Cold-only mode deliberately does not install that shim. Leave user extensions alone.
        if (getattr(self, "disable_hot_runtime", False)
                and self.launch_cfg.get("worker_extension_cls") == "orsi_vllm_worker.RSIWorkerExtension"):
            self.launch_cfg.pop("worker_extension_cls")
        stage_snap = self.engine_dir / "orsi_accepted_stage_overrides.json"
        if stage_snap.is_file():
            st_obj = json.loads(stage_snap.read_text(encoding="utf-8"))
            self.prefill_overrides = dict(st_obj.get("prefill") or {})
            self.decode_overrides = dict(st_obj.get("decode") or {})
            self.env_overrides = {str(k): str(v) for k, v in (st_obj.get("env") or {}).items()}
        self.model_introspection = introspect_model_and_engine(
            self.model_path,
            self.engine_dir,
            vendor=str(self.accelerator_profile.get("vendor") or ""),
            language_only=bool(self.launch_cfg.get("language_only", True)),
        )
        self._build_deterministic_inputs()
        self.start_or_restart_server()
        self._lock_verified_golden_reference()
        if saved_probe_ms > 0:
            self.best_probe_ms = saved_probe_ms
        else:
            self.best_probe_ms = self._run_probe_once()["latency_ms"]
        self.refresh_accepted_runtime_launch()
        self.profiler_report = self.collect_fast_profile_detailed()
        return cli_schema

    def _launch_module_args(self) -> List[str]:
        if self.custom_launch_cmd:
            return shlex.split(self.custom_launch_cmd)
        if self.engine_kind == "vllm":
            if self._vllm_control_enabled:
                return [self.python_bin,'-m','orsi_vllm_entrypoint']
            return [self.python_bin, "-m", "vllm.entrypoints.openai.api_server"]
        return [self.python_bin, "-m", "sglang.launch_server"]

    def extract_cli_schema(self) -> Dict[str, Dict[str, Any]]:
        try:
            r = subprocess.run(
                [*self._launch_module_args(), "--help"],
                cwd=str(self.engine_dir),
                env=self.build_env(),
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            help_txt = (r.stdout or "") + "\n" + (r.stderr or "")
        except Exception:
            return {}

        schema: Dict[str, Dict[str, Any]] = {}
        for m in re.finditer(r"--([a-z0-9][a-z0-9-]*)(?:\s+\{([^}]+)\}|\s+([A-Z0-9_]+))?", help_txt):
            key = m.group(1).replace("-", "_")
            choices_raw = m.group(2)
            metavar = m.group(3)
            choices = [c.strip() for c in choices_raw.split(",") if c.strip()] if choices_raw else None
            is_bool = (choices is None) and (metavar is None)
            prev = schema.get(key)
            if prev is None or (choices and not prev.get("choices")) or (not is_bool and prev.get("is_bool")):
                schema[key] = {"is_bool": is_bool, "choices": choices}
        # Retain installed-engine documentation, including hardware constraints.
        # A bare enum list does not establish that every backend is usable here.
        lines = help_txt.splitlines()
        for i, line in enumerate(lines):
            m = re.match(r"^\s{0,4}--([a-z0-9][a-z0-9-]*)", line)
            if not m:
                continue
            key = m.group(1).replace('-', '_')
            if key not in schema:
                continue
            block = [line.strip()]
            for following in lines[i+1:i+12]:
                if re.match(r"^\s{0,4}--", following) or not following.strip():
                    break
                block.append(following.strip())
            schema[key]['help'] = ' '.join(block)[:1400]
        return schema

    def precompile_cuda_extension_on_cpu(self, ext: CudaExtensionSpec) -> Tuple[bool, str]:
        self.csrc_build_dir.mkdir(parents=True, exist_ok=True)
        ext_dir = self.csrc_build_dir / f"build_{ext.ext_name}"
        ext_dir.mkdir(parents=True, exist_ok=True)

        plan = cuda_extension_build_plan(self.accelerator_profile)
        sources: List[str] = []
        if (ext.cuda_source or "").strip():
            src_p = ext_dir / f"{ext.ext_name}_kernel{plan['cuda_suffix']}"
            src_p.write_text(ext.cuda_source, encoding="utf-8")
            sources.append(str(src_p))
        if (ext.cpp_source or "").strip():
            cpp_p = ext_dir / f"{ext.ext_name}_bind.cpp"
            cpp_p.write_text(ext.cpp_source, encoding="utf-8")
            sources.append(str(cpp_p))

        cflags = ["-O3"] + (["--use_fast_math"] if plan["use_fast_math"] else []) + [str(f) for f in (ext.extra_cuda_cflags or [])]
        compile_script = (
            "import torch.utils.cpp_extension as ce\n"
            f"ce.load(name={ext.ext_name!r}, sources={sources!r}, "
            f"extra_cflags=['-O3'], extra_cuda_cflags={cflags!r}, "
            f"build_directory={str(self.csrc_build_dir)!r}, verbose=False)\n"
        )
        env = self.build_env()
        vis_key = str(self.accelerator_profile.get("visible_env") or "CUDA_VISIBLE_DEVICES")
        env[vis_key] = ""
        env.pop('OPEN_RSI_V12_CMD_DIR',None)
        env['OPEN_RSI_V12_HOT_HOOK']='0'
        detected_cuda_arch = str(self.accelerator_profile.get("torch_cuda_arch") or "").strip()
        if plan["set_cuda_arch"] and detected_cuda_arch:
            env.setdefault("TORCH_CUDA_ARCH_LIST", detected_cuda_arch)
        env.setdefault("MAX_JOBS", "8")

        res = subprocess.run(
            [self.python_bin, "-c", compile_script],
            cwd=str(self.csrc_build_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
        if res.returncode != 0:
            combined = (res.stderr or "") + "\n" + (res.stdout or "")
            err_lines = [
                ln for ln in combined.splitlines()
                if any(k in ln.lower() for k in ("error:", "undefined", "no matching", "expected", "fatal"))
            ]
            diag = "\n".join(err_lines[-10:]) if err_lines else combined[-600:]
            return False, f"CPU native extension compilation failed for `{ext.ext_name}`:\n{diag.strip()}"

        if self.decode_host or self.peer_hosts:
            self._sync_rel_paths_to_all_peers(self.run_dir, ["csrc_ext"])
        return True, "ok"

