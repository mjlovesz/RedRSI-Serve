"""Universal Weight-Resident RSI Serving Engine (`redrsi_serve.engine`).

Composes `ResidentSGLangEngine` from five cohesive runtime mixins under
`redrsi_serve.runtime` (`workspace`, `lifecycle`, `evaluation`, `hotswap`,
`profiling`) alongside hardware/environment probes (`redrsi_serve.runtime.hardware`).
All legacy module-level symbols are re-exported for full backward compatibility.
"""

from __future__ import annotations

import os
import pathlib
import secrets
import shutil
import subprocess
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.agent_session_bench import MultiTurnAgentSessionSuite
from redrsi_serve.board import compute_roofline_bounds
from redrsi_serve.native_environment import native_environment
from redrsi_serve.runtime.evaluation import EngineEvaluationMixin
from redrsi_serve.runtime.hardware import (
    _ADMIN_KEY,
    _CUDA_COMPAT_CACHE,
    _CUDA_COMPAT_LOCK,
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
    _resolve_serving_python,
    detect_accelerator_profile,
    detect_engine_kind,
    prefer_runtime_cuda_evidence,
)
from redrsi_serve.runtime.hotswap import EngineHotSwapMixin
from redrsi_serve.runtime.lifecycle import EngineLifecycleMixin
from redrsi_serve.runtime.profiling import EngineProfilingMixin
from redrsi_serve.runtime.workspace import EngineWorkspaceMixin


class ResidentSGLangEngine(
    EngineWorkspaceMixin,
    EngineLifecycleMixin,
    EngineEvaluationMixin,
    EngineHotSwapMixin,
    EngineProfilingMixin,
):
    """Manages clean engine git repo(s), single-node or 1P1D/multi-node weight-resident workers, and Sub-20s FastProbe evaluation."""

    peer_hosts: List[str] = []
    decode_host: str = ""

    def __init__(
        self,
        run_dir: pathlib.Path,
        model_path: pathlib.Path,
        source_engine_dir: pathlib.Path,
        python_bin: str = "/opt/sglang/bin/python",
        port: int = 30000,
        speed_requests: int = 48,
        speed_concurrency: int = 48,
        speed_input_len: int = 3840,
        speed_output_len: int = 192,
        engine_kind: str = "auto",
        custom_launch_cmd: str = "",
        initial_launch_overrides: Optional[Dict[str, Any]] = None,
        decode_host: str = "",
        peer_hosts: str = "",
        ssh_port: int = 2345,
        reference_pack: str = "",
        strict_measurement: bool = False,
        resident_prefill_capacity: int = 0,
        profile_python_stacks: bool = False,
        workload_mode: str = "online",
        weight_resident_only: bool = False,
        minimal_baseline: bool = False,
        shared_prefix_tokens: int = 0,
        input_len_buckets: str = "",
        agent_session_spec: str = "",
        public_accuracy_dataset: str = "",
        public_accuracy_limit: int = 200,
        public_accuracy_max_drop_pct: float = 1.0,
        disable_hot_runtime: bool = False,
        skip_runtime_profiling: bool = False,
        profile_mode: str = "full_shape",
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.model_path = model_path.resolve()
        self.source_engine_spec = str(source_engine_dir)
        self.source_engine_dir = source_engine_dir.resolve() if str(source_engine_dir) not in ("", "auto") else run_dir.resolve()
        self.python_bin = _resolve_serving_python(python_bin)
        self.port = port
        self.decode_host = decode_host.strip()
        self.peer_hosts: List[str] = [
            h.strip() for h in str(peer_hosts or "").split(",") if h.strip()
        ]
        self.ssh_port = ssh_port
        self.reference_pack = reference_pack
        self.reference_pack_sha256 = ""
        self.strict_measurement = strict_measurement
        self.resident_prefill_capacity = max(0, int(resident_prefill_capacity))
        self.profile_python_stacks = profile_python_stacks
        self.workload_mode = "offline" if str(workload_mode).strip().lower() == "offline" else "online"
        self.ignore_eos: bool = True
        self.run_spec: Optional[Dict[str, Any]] = None
        self.slo_targets: Dict[str, Any] = {}
        self.operating_point: Optional[Dict[str, Any]] = None
        self.minimal_baseline = bool(minimal_baseline)
        self.shared_prefix_tokens = max(0, int(shared_prefix_tokens))
        self.input_len_buckets: Tuple[int, ...] = tuple(
            int(x.strip()) for x in str(input_len_buckets or "").split(",") if x.strip().isdigit() and int(x.strip()) > 0
        )
        self.agent_session_spec: str = str(agent_session_spec or "").strip()
        self.agent_session_suite: Optional[MultiTurnAgentSessionSuite] = (
            MultiTurnAgentSessionSuite(self.run_dir, self.agent_session_spec) if self.agent_session_spec else None
        )
        self.public_accuracy_dataset: str = str(public_accuracy_dataset or "").strip()
        self.public_accuracy_limit: int = int(public_accuracy_limit)
        self.public_accuracy_max_drop_pct: float = float(public_accuracy_max_drop_pct)
        self.public_accuracy_reference: Dict[str, Any] = {}
        self.agent_session_golden_turn2_ref: str = ""
        self.latest_agent_session_breakdown: Optional[Dict[str, Any]] = None
        self.master_ip = _detect_local_ip()
        self.prefill_port = 9988
        self.bootstrap_port = 8998
        self.decode_port = 9999

        self.engine_dir = self.run_dir / "engine"
        self.hook_dir = self.run_dir / "hook_site"
        self.csrc_build_dir = self.run_dir / "csrc_ext"
        self.proc: Optional[subprocess.Popen[Any]] = None
        self.router_proc: Optional[subprocess.Popen[Any]] = None
        self._weight_cache_procs: List[subprocess.Popen[Any]] = []
        self._weight_cache_sig: Optional[Tuple[Any, ...]] = None
        self._cli_schema_cache: Dict[str, Dict[str, Any]] = {}
        self._page_cache_warmed: bool = False
        self._server_dirty: bool = False
        self._hook_supported: bool = False
        self._vllm_control_enabled = False
        self._vllm_control_token = secrets.token_hex(32)
        self._generation_id = ''
        self._stop_requested = threading.Event()

        self.engine_kind = detect_engine_kind(self.source_engine_dir, engine_kind)
        self._native_environment=native_environment(os.environ,self.engine_kind,self.source_engine_dir)
        self.accelerator_profile = detect_accelerator_profile(self.python_bin,self._native_environment)
        self.gpu_count: int = int(self.accelerator_profile["count"])
        self.gpu_name: str = str(self.accelerator_profile["name"])
        self.num_nodes: int = (1 + len(self.peer_hosts)) if self.peer_hosts else (2 if self.decode_host else 1)
        self.total_accelerators: int = self.gpu_count * self.num_nodes
        self.topology_summary = (
            f"{self.total_accelerators}x {self.gpu_name} ({self.num_nodes} nodes x {self.gpu_count})"
            if self.peer_hosts
            else (
                f"1P1D ({self.gpu_count}x {self.gpu_name} Prefill + {self.gpu_count}x Decode)"
                if self.decode_host
                else f"{self.gpu_count}x {self.gpu_name}"
            )
        )
        self._explicit_engine_kind = engine_kind
        self.engine_kind = detect_engine_kind(self.source_engine_dir, engine_kind)
        self.custom_launch_cmd = custom_launch_cmd.strip()
        self.initial_launch_overrides = dict(initial_launch_overrides or {})

        self.speed_requests = speed_requests
        self.speed_concurrency = max(speed_concurrency, speed_requests) if self.workload_mode == "offline" else speed_concurrency
        self.speed_input_len = speed_input_len
        self.speed_output_len = speed_output_len
        self.total_prefill_tokens = speed_requests * speed_input_len

        self.slo_contract: Dict[str, Any] = {
            "mode": (
                "online_agent_session_multiturn_ttft_slo"
                if self.agent_session_suite is not None
                else ("offline_batch_drain_zero_error" if self.workload_mode == "offline" else "online_serving_zero_error_slo")
            ),
            "workload_mode": self.workload_mode,
            "primary_metric": "agent_ttft_p90_ms" if self.agent_session_suite is not None else "output_tok_s",
            "requests": self.speed_requests,
            "concurrency": self.speed_concurrency,
            "input_len_profile": (
                f"multiturn_multimodal_agent_session({self.agent_session_spec})"
                if self.agent_session_suite is not None
                else (
                f"rag_shared_prefix({self.shared_prefix_tokens})+query({max(64, speed_input_len - self.shared_prefix_tokens)})"
                if self.shared_prefix_tokens > 0
                else (
                    f"custom_buckets{list(self.input_len_buckets)}"
                    if self.input_len_buckets
                    else (
                        "offline_mixed[512,1024,2048,4096,8192]"
                        if (self.workload_mode == "offline" and speed_input_len in (3840, 4096))
                        else ("mixed[1024,2048,3072,9216] (mean=3840)" if speed_input_len == 3840 else str(speed_input_len))
                    )
                )
                )
            ),
            "output_tokens": self.speed_output_len,
            "max_error_rate": 0.0,
        }

        self.launch_cfg: Dict[str, Any] = {}
        self.env_overrides: Dict[str, str] = {}
        self.prefill_overrides: Dict[str, Any] = {}
        self.decode_overrides: Dict[str, Any] = {}
        self.model_introspection: Dict[str, Any] = {}
        self.profiler_report: Dict[str, Any] = {}
        self.best_probe_ms: float = 0.0
        self.accepted_runtime_launch: Dict[str, Any] = {}
        self.accepted_runtime_capabilities: Dict[str, Any] = {}
        self.baseline_startup_sec: float = 0.0
        self.disable_hot_runtime: bool = bool(disable_hot_runtime)
        self.skip_runtime_profiling: bool = bool(skip_runtime_profiling)
        self.profile_mode: str = str(profile_mode or "full_shape").strip().lower()
        self.weight_resident_only: bool = False if self.disable_hot_runtime else bool(weight_resident_only)

        self.golden_acc_inputs: List[Tuple[List[int], int]] = []
        self.golden_acc_tokens: List[List[int]] = []
        self.golden_first_lps: List[float] = []
        self.golden_tf_lps: List[List[float]] = []
        self.golden_acc_bytes: bytes = b""
        self.tol_mean_p_diff: float = 0.025
        self.tol_p95_p_diff: float = 0.095
        self.tol_w_kl: float = 0.025
        self.golden_probe_inputs: List[List[int]] = []
        self.golden_speed_inputs: List[List[int]] = []
        self.best_wave_ms: float = 0.0
