"""Runtime Stage Waterfall Measurement and Hardware Profiler Trace Attribution."""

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


PROFILE_MODE_FULL_SHAPE = "full_shape"
PROFILE_MODE_FAST = "fast"
PROFILE_MODES = (PROFILE_MODE_FULL_SHAPE, PROFILE_MODE_FAST)


class EngineProfilingMixin:
    """Collects per-stage latency waterfalls and device-side kernel hotspot profiles."""


    def _resolve_profile_mode(self, profile_mode: Optional[str] = None) -> str:
        mode = str(profile_mode if profile_mode is not None
                   else getattr(self, "profile_mode", PROFILE_MODE_FULL_SHAPE)).strip().lower()
        if mode not in PROFILE_MODES:
            raise ValueError(f"Unsupported profile_mode: {mode!r}; expected one of {PROFILE_MODES}")
        return mode

    def _profile_full_inputs(self, limit: int) -> List[List[int]]:
        """Sample full-shaped inputs from the frozen speed workload (no truncation)."""
        source = list(getattr(self, "golden_speed_inputs", None) or [])
        if not source:
            return []
        count = max(1, int(limit))
        if len(source) <= count:
            return [list(x) for x in source]
        if count == 1:
            idx = [0]
        else:
            idx = sorted({int(round(i * (len(source) - 1) / (count - 1))) for i in range(count)})
        return [list(source[i]) for i in idx]

    def _profile_basis_fields(self, mode: str, input_tokens: List[int], output_tokens: int) -> Dict[str, Any]:
        full_shape = mode == PROFILE_MODE_FULL_SHAPE
        return {
            "profile_basis": mode,
            "profile_requests": len(input_tokens),
            "profile_input_tokens": [int(x) for x in input_tokens],
            "profile_output_tokens": int(output_tokens),
            "profile_workload_scope": (
                "full-shape diagnostic; uses frozen input/output shape; not a timed benchmark window"
                if full_shape else
                "short diagnostic pulse; not full-shape; use only as pretriage, not as bottleneck evidence"
            ),
        }

    def _measure_full_shape_waterfall(self, full_batch_ms: float = 0.0) -> Dict[str, Any]:
        """Full-shape single-request waterfall; the sampling inputs and decode length are not truncated."""
        out_len = int(getattr(self, "speed_output_len", 0) or 0)
        sample_inp = list(self.golden_speed_inputs[0]) if getattr(self, "golden_speed_inputs", None) else []
        ttft_ms = 0.0
        tpot_ms = 0.0
        decode_ms = 0.0
        e2e_ms = 0.0
        error = ""
        try:
            if not sample_inp:
                raise ValueError("golden_speed_inputs is empty")
            if out_len < 2:
                raise ValueError("full-shape TPOT needs speed_output_len >= 2")
            measured = self._run_speed_subset([sample_inp], concurrency=1, max_tokens_override=out_len)
            if measured.get("errors") or measured.get("error_rate"):
                raise RuntimeError(f"full-shape waterfall request had errors={measured.get('errors')}")
            if measured.get("stream_metrics_available") is not True:
                raise RuntimeError("full-shape waterfall has no streaming TTFT/TPOT metrics")
            ttft_ms = round(float(measured["p50_ttft_ms"]), 2)
            tpot_ms = round(float(measured["avg_tpot_ms"]), 2)
            e2e_ms = round(float(measured.get("latency_ms") or 0.0), 2)
            decode_ms = round(max(0.0, tpot_ms * max(0, out_len - 1)), 2)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        out_wf: Dict[str, Any] = {
            "profile_basis": PROFILE_MODE_FULL_SHAPE,
            "single_req_input_tokens": len(sample_inp),
            "single_req_output_tokens": out_len,
            "single_req_ttft_ms": ttft_ms,
            "single_req_tpot_ms": tpot_ms,
            "single_req_decode_ms": decode_ms,
            "single_req_e2e_ms": e2e_ms,
        }
        if error:
            out_wf["profile_error"] = error
            return out_wf

        chunk_sz = int(self.launch_cfg.get("chunked_prefill_size") or 8192)
        num_chunks_est = max(1.0, float(self.total_prefill_tokens) / max(512, chunk_sz))
        est_prefill_total_ms = round(ttft_ms * (num_chunks_est / max(1.0, len(sample_inp) / max(512, chunk_sz))), 1)
        est_decode_solo_ms = round(tpot_ms * float(out_len), 1)
        ref_total = full_batch_ms if full_batch_ms > 0 else max(1.0, est_prefill_total_ms + est_decode_solo_ms)
        prefill_share = round(min(95.0, max(5.0, (est_prefill_total_ms / max(1.0, est_prefill_total_ms + est_decode_solo_ms)) * 100.0)), 1)
        out_wf.update({
            "full_batch_e2e_ms": round(ref_total, 1),
            "estimated_prefill_share_pct": prefill_share,
            "estimated_decode_share_pct": round(100.0 - prefill_share, 1),
            "primary_bottleneck_stage": "prefill" if prefill_share >= 58.0 else ("decode" if prefill_share <= 42.0 else "balanced_prefill_and_decode"),
        })
        ag_bd = getattr(self, "latest_agent_session_breakdown", None)
        if isinstance(ag_bd, dict) and ag_bd.get("agent_ttft_p90_ms"):
            out_wf["primary_objective"] = "minimize_agent_ttft_p90_ms (sum_{i=1..K-1} turn_E2E_i + final_turn_TTFT_K)"
            out_wf["agent_session_metrics"] = {
                "agent_ttft_p90_ms": ag_bd.get("agent_ttft_p90_ms"),
                "agent_ttft_mean_ms": ag_bd.get("agent_ttft_mean_ms"),
                "agent_ttft_p50_ms": ag_bd.get("agent_ttft_p50_ms"),
                "turn_ttft_mean_ms": ag_bd.get("turn_ttft_mean_ms"),
                "turn_ttft_p90_ms": ag_bd.get("turn_ttft_p90_ms"),
                "turn_tpot_mean_ms": ag_bd.get("tpot_est_ms"),
                "turn_tpot_p90_ms": ag_bd.get("turn_tpot_p90_ms"),
                "turn_itl_p99_ms_prefill_collision": ag_bd.get("turn_itl_p99_ms"),
            }
            out_wf["primary_bottleneck_stage"] = "balanced_prefill_and_decode"
        return out_wf

    def _measure_stage_waterfall(self, full_batch_ms: float = 0.0,
                                 profile_mode: Optional[str] = None) -> Dict[str, Any]:
        """Measure single-request TTFT vs decode TPOT for the selected profile mode."""
        mode = self._resolve_profile_mode(profile_mode)
        if mode == PROFILE_MODE_FULL_SHAPE:
            return self._measure_full_shape_waterfall(full_batch_ms=full_batch_ms)

        sample_inp = (self.golden_speed_inputs[0] if self.golden_speed_inputs else [100] * 1024)[:4096]
        ttft_ms = 0.0
        tpot_ms = 0.0
        decode_64_ms = 0.0
        try:
            self._flush_cache()
            t0 = time.perf_counter()
            self._infer_one(input_ids=sample_inp, max_new_tokens=1, return_logprob=False, timeout=60.0)
            ttft_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            self._flush_cache()
            t1 = time.perf_counter()
            self._infer_one(input_ids=sample_inp, max_new_tokens=65, return_logprob=False, timeout=90.0)
            e2e_65 = (time.perf_counter() - t1) * 1000.0
            decode_64_ms = round(max(1.0, e2e_65 - ttft_ms), 2)
            tpot_ms = round(decode_64_ms / 64.0, 2)
        except Exception:
            pass

        chunk_sz = int(self.launch_cfg.get("chunked_prefill_size") or 8192)
        num_chunks_est = max(1.0, float(self.total_prefill_tokens) / max(512, chunk_sz))
        est_prefill_total_ms = round(ttft_ms * (num_chunks_est / max(1.0, len(sample_inp) / max(512, chunk_sz))), 1)
        est_decode_solo_ms = round(tpot_ms * float(self.speed_output_len), 1)
        ref_total = full_batch_ms if full_batch_ms > 0 else max(1.0, est_prefill_total_ms + est_decode_solo_ms)
        prefill_share = round(min(95.0, max(5.0, (est_prefill_total_ms / max(1.0, est_prefill_total_ms + est_decode_solo_ms)) * 100.0)), 1)
        out_wf: Dict[str, Any] = {
            "profile_basis": PROFILE_MODE_FAST,
            "single_req_input_tokens": len(sample_inp),
            "single_req_ttft_ms": ttft_ms,
            "single_req_decode_64tok_ms": decode_64_ms,
            "single_req_tpot_ms": tpot_ms,
            "full_batch_e2e_ms": round(ref_total, 1),
            "estimated_prefill_share_pct": prefill_share,
            "estimated_decode_share_pct": round(100.0 - prefill_share, 1),
            "primary_bottleneck_stage": "prefill" if prefill_share >= 58.0 else ("decode" if prefill_share <= 42.0 else "balanced_prefill_and_decode"),
        }
        ag_bd = getattr(self, "latest_agent_session_breakdown", None)
        if isinstance(ag_bd, dict) and ag_bd.get("agent_ttft_p90_ms"):
            out_wf["primary_objective"] = "minimize_agent_ttft_p90_ms (sum_{i=1..K-1} turn_E2E_i + final_turn_TTFT_K)"
            out_wf["agent_session_metrics"] = {
                "agent_ttft_p90_ms": ag_bd.get("agent_ttft_p90_ms"),
                "agent_ttft_mean_ms": ag_bd.get("agent_ttft_mean_ms"),
                "agent_ttft_p50_ms": ag_bd.get("agent_ttft_p50_ms"),
                "turn_ttft_mean_ms": ag_bd.get("turn_ttft_mean_ms"),
                "turn_ttft_p90_ms": ag_bd.get("turn_ttft_p90_ms"),
                "turn_tpot_mean_ms": ag_bd.get("tpot_est_ms"),
                "turn_tpot_p90_ms": ag_bd.get("turn_tpot_p90_ms"),
                "turn_itl_p99_ms_prefill_collision": ag_bd.get("turn_itl_p99_ms"),
            }
            out_wf["primary_bottleneck_stage"] = "balanced_prefill_and_decode"
        return out_wf

    def _quiesce_after_sglang_profile(self, report, *, stop_needed: bool = False):
        """Native all-DP cache acknowledgement is a post-profiler barrier.

        A completed/failed HTTP stop response can precede other DP ranks'
        synchronous trace export. Never begin a timing window in that state.
        """
        started=time.monotonic()
        targets=([(self.prefill_port,'127.0.0.1'),(self.decode_port,self.decode_host)] if self.decode_host
                 else [(self.port,'127.0.0.1')])
        try:
            for port,host in targets:
                if stop_needed:
                    with contextlib.suppress(Exception):
                        _resolve_engine_hook('_http_json', _http_json)(port,'/stop_profile',{},timeout=30,admin=True,host=host)
                result=_resolve_engine_hook('_http_json', _http_json)(port,'/flush_cache',{},timeout=90,admin=True,host=host)
                if result is False or (isinstance(result,dict) and (result.get('success') is False or result.get('ok') is False)):
                    raise RuntimeError(f'Post-profile barrier refused by {host}:{port}')
            report['profile_cleanup']='all_endpoints_quiescent'
        except Exception as exc:
            report['profile_cleanup_error']=f'{type(exc).__name__}: {exc}'
            self._server_dirty=True
            self.start_or_restart_server()
            ok,reason,*_=self._run_golden_accuracy(record_reference=False)
            if not ok:
                self._server_dirty=True
                raise RuntimeError('Post-profile service recovery failed numerical gate: '+reason)
            report['profile_cleanup']='restarted_and_numerically_checked'
        finally:
            report['profile_cleanup_sec']=round(time.monotonic()-started,3)

    def collect_fast_profile_detailed(self, full_batch_ms: float = 0.0,
                                      profile_mode: Optional[str] = None) -> Dict[str, Any]:
        """Collect a profile; full_shape is the default and fast is explicit pretriage only."""
        mode = self._resolve_profile_mode(profile_mode)
        full_shape = mode == PROFILE_MODE_FULL_SHAPE
        profile_concurrency = max(1, min(
            int(getattr(self, "speed_concurrency", 1) or 1),
            len(getattr(self, "golden_speed_inputs", None) or []) or 1,
        ))
        try:
            source_commit = str(self.current_git_head() or "")
        except Exception:
            source_commit = ""
        waterfall = self._measure_stage_waterfall(full_batch_ms=full_batch_ms, profile_mode=mode)
        workload_observation=getattr(self,'latest_full_workload_observation',None)
        if self.engine_kind=='vllm' and self._vllm_control_enabled:
            started=time.time();trace_root=self.run_dir/'vllm_profiles'
            profile_prefix=f'orsi_{time.time_ns()}'
            trace_inputs = (self._profile_full_inputs(profile_concurrency)
                            if full_shape else self.golden_probe_inputs[:4])
            trace_payloads = trace_inputs if full_shape else [ids[:512] for ids in trace_inputs]
            trace_output_len = int(self.speed_output_len) if full_shape else 8
            report={'hotspots':[],'live_python_hotpaths':[],'stage_waterfall':waterfall,
                    'full_workload_observation':workload_observation,
                    'source_commit':source_commit,
                    **self._profile_basis_fields(mode, [len(x) for x in trace_payloads], trace_output_len)}
            try:
                self._vllm_control('profile_start',profile_prefix=profile_prefix)
                with concurrent.futures.ThreadPoolExecutor(
                        max_workers=profile_concurrency if full_shape else 4) as pool:
                    list(pool.map(lambda ids:self._infer_one(input_ids=ids,max_new_tokens=trace_output_len,timeout=90),
                                  trace_payloads))
            except Exception as exc:
                report['profile_error']=f'{type(exc).__name__}: {exc}'
            finally:
                try:
                    self._vllm_control('profile_stop',timeout=120)
                except Exception as exc:
                    report['profile_stop_error']=f'{type(exc).__name__}: {exc}'
            try:
                report['native_trace_export']=export_ascend_traces(trace_root,profile_prefix,self.python_bin,self.build_env())
            except Exception as exc:
                report['profile_export_error']=f'{type(exc).__name__}: {exc}'
            paths=[p for p in trace_root.rglob('*') if p.is_file() and
                   (p.name.endswith('.json') or p.name.endswith('.json.gz')) and p.stat().st_mtime>=started-1]
            report.update(hardware_hotspots(paths))
            report['capture_status']='device_events_available' if report['hotspots'] else 'no_device_events'
            if not report['hotspots']:
                report.setdefault('profile_error','No device events exported; latency waterfall is not a hardware profile')
            report['profile_wall_sec']=round(time.time()-started,3)
            (self.run_dir/f'profile_report_{int(started)}.json').write_text(json.dumps(report,indent=2))
            return report
        if self.engine_kind != "sglang":
            return {"hotspots": [], "live_python_hotpaths": [], "stage_waterfall": waterfall,
                    "source_commit": source_commit,
                    **self._profile_basis_fields(mode, [int(waterfall.get("single_req_input_tokens") or 0)],
                                                  int(waterfall.get("single_req_output_tokens") or 65))}

        trace_dir = self.run_dir / f"prof_{int(time.time())}"
        dec_sub = trace_dir / "decode_node"
        stack_dir = trace_dir / "stack_pass"
        trace_dir.mkdir(parents=True, exist_ok=True)
        dec_sub.mkdir(parents=True, exist_ok=True)
        stack_dir.mkdir(parents=True, exist_ok=True)
        py_frame_re = re.compile(r"([^\s:()]+\.py)\((\d+)\):\s*([A-Za-z_][A-Za-z0-9_<>.]*)")

        def _map_to_engine_rel(raw_path: str) -> Optional[str]:
            norm = raw_path.replace("\\", "/")
            eng_str = str(self.engine_dir).replace("\\", "/").rstrip("/") + "/"
            if norm.startswith(eng_str):
                rel = norm[len(eng_str):]
                return rel if (self.engine_dir / rel).is_file() else None
            for pkg_anchor in ("sglang/", "vllm/", "vllm_ascend/", "rtp_llm/"):
                idx = norm.find(pkg_anchor)
                if idx >= 0:
                    sub = norm[idx:]
                    for cand in (f"python/{sub}", sub):
                        if (self.engine_dir / cand).is_file():
                            return cand
            return None

        hotspots: List[Dict[str, Any]] = []
        live_py_list: List[Dict[str, Any]] = []
        trace_inputs = (self._profile_full_inputs(profile_concurrency)
                        if full_shape else self.golden_probe_inputs[:8])
        trace_payloads = trace_inputs if full_shape else [ids[:1024] for ids in trace_inputs]
        trace_output_len = int(self.speed_output_len) if full_shape else 16
        report={'hotspots':hotspots,'live_python_hotpaths':live_py_list,'stage_waterfall':waterfall,
                'trace_dir':str(trace_dir),'python_stack_capture_requested':getattr(self,'profile_python_stacks',False),
                'full_workload_observation':workload_observation,
                'source_commit':source_commit,
                **self._profile_basis_fields(mode, [len(x) for x in trace_payloads], trace_output_len)}
        acts = ["CPU", "GPU", "NPU"] if self.accelerator_profile.get("vendor") == "ascend" else ["CPU", "GPU"]
        valid_cats = ("kernel", "gpu_memcpy", "gpu_memset", "ascend hardware", "npu", "op")

        profile_active = False
        try:
            # Hardware tracing is separate from timed performance windows.
            prof_req_a = {
                "output_dir": str(trace_dir),
                "num_steps": 4,
                "activities": acts,
                "profile_by_stage": True,
                "with_stack": False,
                "record_shapes": False,
            }
            profile_active = True
            if self.decode_host:
                self._run_decode_ssh(f"mkdir -p {shlex.quote(str(trace_dir))}", timeout=10.0)
                with contextlib.suppress(Exception):
                    _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/start_profile", prof_req_a, timeout=20.0, admin=True, host="127.0.0.1")
                with contextlib.suppress(Exception):
                    _resolve_engine_hook('_http_json', _http_json)(self.decode_port, "/start_profile", prof_req_a, timeout=20.0, admin=True, host=self.decode_host)
            else:
                _resolve_engine_hook('_http_json', _http_json)(self.port, "/start_profile", prof_req_a, timeout=20.0, admin=True)

            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=profile_concurrency if full_shape else 8) as pool:
                list(pool.map(lambda ids: self._infer_one(input_ids=ids, max_new_tokens=trace_output_len, timeout=60.0),
                              trace_payloads))

            if self.decode_host:
                with contextlib.suppress(Exception):
                    _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/stop_profile", {}, timeout=30.0, admin=True, host="127.0.0.1")
                with contextlib.suppress(Exception):
                    _resolve_engine_hook('_http_json', _http_json)(self.decode_port, "/stop_profile", {}, timeout=30.0, admin=True, host=self.decode_host)
                profile_active = False
                time.sleep(0.8)
                with contextlib.suppress(Exception):
                    subprocess.run(
                        f"{' '.join(self._ssh_base_args())} 'tar -cf - -C {shlex.quote(str(trace_dir))} --wildcards \"*TP-0*\" \"*.json*\" 2>/dev/null' | tar -xf - -C {shlex.quote(str(dec_sub))}",
                        shell=True, timeout=20.0, check=False,
                    )
            else:
                with contextlib.suppress(Exception):
                    _resolve_engine_hook('_http_json', _http_json)(self.port, "/stop_profile", {}, timeout=30.0, admin=True)
                profile_active = False

            time.sleep(0.8)
            totals: Dict[str, float] = {}
            calls: Dict[str, int] = {}
            local_traces = [(fp, ("decode" if "DECODE" in fp.name.upper() else "prefill")) for fp in (sorted(trace_dir.glob("*TP-0*.json*")) or sorted(trace_dir.glob("*.json*")))[:4]]
            remote_traces = [(fp, "decode") for fp in (sorted(dec_sub.glob("*TP-0*.json*")) or sorted(dec_sub.glob("*.json*")))[:2]]

            for fp, stage in (local_traces + remote_traces):
                try:
                    with (gzip.open(fp, "rt", encoding="utf-8") if fp.suffix == ".gz" else fp.open(encoding="utf-8")) as f:
                        data = json.load(f)
                except Exception:
                    continue
                for ev in data.get("traceEvents", []):
                    if ev.get("ph") == "X" and str(ev.get("cat", "")).lower() in valid_cats:
                        dur_ms = float(ev.get("dur", 0.0)) / 1000.0
                        key = f"[{stage}] {str(ev.get('name', ''))[:90]}"
                        totals[key] = totals.get(key, 0.0) + dur_ms
                        calls[key] = calls.get(key, 0) + 1

            grand = max(0.001, sum(totals.values()))
            sorted_all = sorted(totals.items(), key=lambda x: -x[1])
            prefill_top = [x for x in sorted_all if x[0].startswith("[prefill]")][:10]
            decode_top = [x for x in sorted_all if x[0].startswith("[decode]")][:6]
            merged_k: Dict[str, float] = {k: ms for k, ms in (prefill_top + decode_top)}
            hotspots = [
                {"kernel": k, "self_ms": round(ms, 2), "share_pct": round((ms / grand) * 100.0, 2), "calls": calls[k]}
                for k, ms in sorted(merged_k.items(), key=lambda x: -x[1])[:16]
            ]

            # CPU stack tracing can export large traces even for a single step.
            # Hardware evidence is the default; stack attribution is opt-in.
            if getattr(self,'profile_python_stacks',False):
                prof_req_b = {
                    "output_dir": str(stack_dir),
                    "num_steps": 1,
                    "activities": ["CPU"],
                    "profile_by_stage": False,
                    "with_stack": True,
                    "record_shapes": False,
                }
                profile_active = True
                if self.decode_host:
                    _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/start_profile", prof_req_b, timeout=20.0, admin=True, host="127.0.0.1")
                else:
                    _resolve_engine_hook('_http_json', _http_json)(self.port, "/start_profile", prof_req_b, timeout=20.0, admin=True)
                stack_input = self.golden_speed_inputs[0] if full_shape else self.golden_probe_inputs[0][:256]
                self._infer_one(input_ids=stack_input,
                                max_new_tokens=int(self.speed_output_len) if full_shape else 2,
                                timeout=30.0)
                if self.decode_host:
                    _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/stop_profile", {}, timeout=45.0, admin=True, host="127.0.0.1")
                else:
                    _resolve_engine_hook('_http_json', _http_json)(self.port, "/stop_profile", {}, timeout=45.0, admin=True)
                profile_active = False
                time.sleep(0.8)
                py_dur: Dict[Tuple[str, str, str], float] = {}
                py_calls: Dict[Tuple[str, str, str], int] = {}
                s_files = (sorted(stack_dir.glob("*TP-0*.json*")) or sorted(stack_dir.glob("*.json*")))[:2]
                for fp in s_files:
                    if fp.stat().st_size > 120 * 1024 * 1024:
                        continue
                    with (gzip.open(fp, "rt", encoding="utf-8") if fp.suffix == ".gz" else fp.open(encoding="utf-8")) as f:
                        s_data = json.load(f)
                    for ev in s_data.get("traceEvents", []):
                        if ev.get("ph") == "X" and "python" in str(ev.get("cat", "")).lower():
                            dur_ms = float(ev.get("dur", 0.0)) / 1000.0
                            if dur_ms < 0.01:
                                continue
                            m = py_frame_re.search(str(ev.get("name", "")))
                            if m:
                                rel_f = _map_to_engine_rel(m.group(1))
                                if rel_f and not rel_f.endswith("__init__.py"):
                                    pk = (rel_f, m.group(3), "runtime")
                                    py_dur[pk] = py_dur.get(pk, 0.0) + dur_ms
                                    py_calls[pk] = py_calls.get(pk, 0) + 1
                live_py_list = [
                    {
                        "file_path": rel_f,
                        "symbol": sym,
                        "stage": stg,
                        "calls": py_calls[(rel_f, sym, stg)],
                        "inclusive_cpu_ms": round(ms, 2),
                    }
                    for (rel_f, sym, stg), ms in sorted(py_dur.items(), key=lambda x: -x[1])[:45]
                ]

            report.update(hotspots=hotspots,live_python_hotpaths=live_py_list)
            return report
        except Exception as exc:
            report.update(hotspots=hotspots,live_python_hotpaths=live_py_list,profile_error=f'{type(exc).__name__}: {exc}')
            return report
        finally:
            # Preserve traces, including failed exports. Removing a directory
            # while another DP worker still writes it can corrupt diagnostics.
            report['capture_status']='device_events_available' if hotspots else 'no_device_events'
            try:
                self._quiesce_after_sglang_profile(report, stop_needed=profile_active)
            finally:
                (trace_dir/'report.json').write_text(json.dumps(report,indent=2))

    def collect_fast_profile(self) -> List[Dict[str, Any]]:
        rep = self.collect_fast_profile_detailed()
        self.profiler_report = rep
        return rep["hotspots"]
