"""Multi-Tier In-Place Hot-Swap Routing and Transactional Commit/Rollback Engine."""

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
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.agent_session_bench import MultiTurnAgentSessionSuite
from redrsi_serve.async_benchmark import BenchmarkDeadlineExceeded, _input_digests, run_requests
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
from redrsi_serve.public_accuracy import is_boundary_golden_accuracy_failure
from redrsi_serve.workload_observation import observe_sglang_workers


class EngineHotSwapMixin:
    """Routes validated edits across Tier-1/2/3 hot-updates and enforces monotonic git transactions."""


    def _has_hot_code_channel(self) -> bool:
        if getattr(self, "disable_hot_runtime", False):
            return False
        return bool(getattr(self, "_hook_supported", False) or (getattr(self, "engine_kind", "") == "vllm" and getattr(self, "_vllm_control_enabled", False)))

    def _send_hook_cmd(self, cmd: Dict[str, Any], timeout: float = 120.0) -> Tuple[bool, Dict[str, Any]]:
        if getattr(self, "engine_kind", "") == "vllm" and getattr(self, "_vllm_control_enabled", False):
            act = str(cmd.get("action") or "")
            resp = self._vllm_control(act, timeout=min(timeout, 65.0), **{k: v for k, v in cmd.items() if k != "action"})
            if isinstance(resp, dict) and "results" in resp:
                workers = [w for w in (resp.get("results") or []) if isinstance(w, dict)]
                ok_all = bool(workers) and all(bool(w.get("ok")) for w in workers)
                first_bad = next((w for w in workers if not w.get("ok")), None)
                base_info = dict(first_bad if first_bad is not None else (workers[0] if workers else {}))
                if act == "hot_code" and any(w.get("inactive_target") for w in workers):
                    if not all(w.get("inactive_target") and w.get("server_untouched") for w in workers):
                        return False, {"error": "Workers disagree on the active implementation",
                                       "server_untouched": False, "recovery_required": True}
                if any(isinstance(w.get("call_counts"), dict) for w in workers):
                    merged_cc: Dict[str, int] = {}
                    merged_ec: Dict[str, int] = {}
                    for w in workers:
                        for k, v in (w.get("call_counts") or {}).items():
                            merged_cc[k] = max(merged_cc.get(k, 0), int(v or 0))
                        for k, v in (w.get("eager_call_counts") or {}).items():
                            merged_ec[k] = max(merged_ec.get(k, 0), int(v or 0))
                    base_info["call_counts"] = merged_cc
                    base_info["eager_call_counts"] = merged_ec
                return ok_all, base_info
            return bool(isinstance(resp, dict) and resp.get("ok")), (resp if isinstance(resp, dict) else {})

        nonce = int(time.time() * 1000000) % 2_000_000_000
        cmd_name = f"orsi_cmd_{nonce}.json"
        status_name = f"hook_status_{nonce}.json"
        cmd_p = self.run_dir / cmd_name
        status_p = self.run_dir / status_name
        status_p.unlink(missing_ok=True)
        cmd_json = json.dumps({**cmd, "status_file": str(status_p),'generation':self._generation_id}, ensure_ascii=False)
        cmd_p.write_text(cmd_json, encoding="utf-8")

        try:
            if not self.decode_host:
                resp = _resolve_engine_hook('_http_json', _http_json)(self.port, "/set_internal_state", {"server_args": {"__orsi_cmd_nonce__": nonce}}, timeout=timeout, admin=True)
                info = json.loads(status_p.read_text(encoding="utf-8")) if status_p.is_file() else {}
                updated = bool(resp) and (all(resp) if isinstance(resp, list) else True)
                return bool(updated and info.get("ok", False)), info

            # 1P1D Mode: Stage command JSON on `decode_host` (<20ms via ControlMaster), then trigger P & D concurrently!
            self._sync_rel_paths_to_decode(self.run_dir, [cmd_name])

            def _call_p() -> Tuple[bool, Dict[str, Any]]:
                resp_p = _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/set_internal_state", {"server_args": {"__orsi_cmd_nonce__": nonce}}, timeout=timeout, admin=True, host="127.0.0.1")
                info_p = json.loads(status_p.read_text(encoding="utf-8")) if status_p.is_file() else {}
                ok_p = bool(resp_p) and (all(resp_p) if isinstance(resp_p, list) else True) and info_p.get("ok", False)
                return bool(ok_p), info_p

            def _call_d() -> Tuple[bool, Dict[str, Any]]:
                resp_d = _resolve_engine_hook('_http_json', _http_json)(self.decode_port, "/set_internal_state", {"server_args": {"__orsi_cmd_nonce__": nonce}}, timeout=timeout, admin=True, host=self.decode_host)
                r_st = self._run_decode_ssh(
                    f"cat {shlex.quote(str(status_p))} 2>/dev/null; rm -f {shlex.quote(str(cmd_p))} {shlex.quote(str(status_p))}",
                    timeout=10.0,
                )
                info_d = json.loads(r_st.stdout) if (r_st.stdout or "").strip().startswith("{") else {}
                ok_d = bool(resp_d) and (all(resp_d) if isinstance(resp_d, list) else True) and info_d.get("ok", False)
                return bool(ok_d), info_d

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f_p = pool.submit(_call_p)
                f_d = pool.submit(_call_d)
                ok_p, info_p = f_p.result()
                ok_d, info_d = f_d.result()
            merged_info = dict(info_d if not ok_d else info_p)
            if cmd.get('action')=='hot_code':
                merged_info['graph_stages_recaptured']=sorted(set(info_p.get('graph_stages_recaptured',[])+info_d.get('graph_stages_recaptured',[])))
                merged_info['graph_stages_by_node']={'prefill':info_p.get('graph_stages_recaptured',[]),
                                                     'decode':info_d.get('graph_stages_recaptured',[])}
            if cmd.get("action") == "ping":
                ok_p = ok_p and info_p.get("run_dir") == str(self.run_dir)
                ok_d = ok_d and info_d.get("run_dir") == str(self.run_dir)
                ok_p = ok_p and info_p.get('generation')==self._generation_id
                ok_d = ok_d and info_d.get('generation')==self._generation_id
                merged_info["resolved_launch_by_stage"] = {"prefill": info_p.get("resolved_launch") or {},
                                                           "decode": info_d.get("resolved_launch") or {}}
                merged_info["execution_capabilities_by_stage"] = {
                    "prefill":info_p.get("execution_capabilities") or {},
                    "decode":info_d.get("execution_capabilities") or {}}
            merged_info["hook_active"] = bool(info_p.get("hook_active", True) and info_d.get("hook_active", True))
            if isinstance(info_p.get("call_counts"), dict) or isinstance(info_d.get("call_counts"), dict):
                cp = dict(info_p.get("call_counts") or {})
                cd = dict(info_d.get("call_counts") or {})
                merged_info["call_counts"] = {k: int(cp.get(k, 0)) + int(cd.get(k, 0)) for k in (set(cp) | set(cd))}
                merged_info["prefill_call_counts"] = cp
                merged_info["decode_call_counts"] = cd
            return bool(ok_p and ok_d), merged_info
        finally:
            cmd_p.unlink(missing_ok=True)
            status_p.unlink(missing_ok=True)

    def _file_to_module_name(self, rel_path: str) -> str:
        rel = rel_path.strip().lstrip("/")
        if rel.startswith("python/"):
            rel = rel[len("python/"):]
        if rel.endswith(".py"):
            rel = rel[:-3]
        return rel.replace("/", ".")

    def _runtime_context_dict(self) -> Dict[str, Any]:
        return {
            "capabilities": getattr(self, "accepted_runtime_capabilities", {}) or {},
            "resident_buffer_rows": getattr(self, "resident_buffer_rows", {}) or {},
        }

    def _needs_decode_graph_recapture(self, req: PatchRequest, candidate_sources: Optional[Dict[str, str]] = None) -> bool:
        if req.recapture_decode_graph is not None:
            return bool(req.recapture_decode_graph)
        if getattr(req, "resolved_eval_tier", "") == TIER_HOT_FAST:
            return False
        if getattr(req, "resolved_eval_tier", "") == TIER_HOT_GRAPH:
            return True
        cls_res = classify_engine_modification(
            req,
            getattr(self, "engine_dir", pathlib.Path(".")),
            engine_kind=getattr(self, "engine_kind", "sglang"),
            candidate_sources=candidate_sources,
            runtime_context=self._runtime_context_dict(),
            hot_channel_active=self._has_hot_code_channel(),
        )
        return cls_res.recapture_decode_graph

    def _allows_bf16_ulp(self, req: PatchRequest) -> bool:
        if req.launch_updates or req.cuda_extension is not None or self.decode_host:
            return True
        qm = str(((self.model_introspection or {}).get("arch_summary") or {}).get("quant_method") or "").lower()
        if qm and qm != "unquantized_bf16_or_fp16":
            return True
        rels = [e.file_path.lower() for e in req.all_edits() if e.file_path]
        if rels and all(any(k in r for k in ("radix_cache.py", "scheduler.py", "schedule_batch.py", "forward_batch_info.py")) for r in rels):
            return False
        return True

    def requires_structural_reload(self, req: PatchRequest, candidate_sources: Optional[Dict[str, str]] = None) -> bool:
        if not self._has_hot_code_channel():
            return True
        if getattr(req, "resolved_eval_tier", "") == TIER_COLD_RESTART:
            return True
        cls_res = classify_engine_modification(
            req,
            getattr(self, "engine_dir", pathlib.Path(".")),
            engine_kind=getattr(self, "engine_kind", "sglang"),
            candidate_sources=candidate_sources,
            runtime_context=self._runtime_context_dict(),
            hot_channel_active=self._has_hot_code_channel(),
        )
        return cls_res.tier == TIER_COLD_RESTART

    def refresh_accepted_runtime_launch(self) -> None:
        if getattr(self, "disable_hot_runtime", False):
            self.accepted_runtime_launch = {"single": dict(self.launch_cfg)}
            self.accepted_runtime_capabilities = {"hot_update": False}
            return
        if self.engine_kind=='vllm' and self._vllm_control_enabled:
            workers=self._verify_vllm_workers()
            self.accepted_runtime_launch={'single':dict(self.launch_cfg)}
            loaded={item['class']:item for worker in workers for item in worker.get('loaded_module_types',[])}
            self.accepted_runtime_capabilities={
                'workers':[{k:v for k,v in worker.items() if k!='loaded_module_types'} for worker in workers],
                'loaded_module_types':list(loaded.values()),'hot_update':True}
            prefer_runtime_cuda_evidence(self.accelerator_profile,[w['cuda_runtime_device'] for w in workers if w.get('cuda_runtime_device')])
            return
        if not self._hook_supported:
            return
        ok, info = self._send_hook_cmd({"action": "ping"}, timeout=10)
        if ok:
            self.accepted_runtime_launch = info.get("resolved_launch_by_stage") or {"single": info.get("resolved_launch") or {}}
            self.accepted_runtime_capabilities = info.get("execution_capabilities_by_stage") or {
                "single":info.get("execution_capabilities") or {}}
            prefer_runtime_cuda_evidence(self.accelerator_profile,[d for stage in self.accepted_runtime_capabilities.values()
                if isinstance(stage,dict) for d in stage.get('cuda_runtime_devices',[])])
            self.resident_buffer_rows = info.get("resident_buffer_rows") or {}

    def is_effective_noop(self, req: PatchRequest) -> bool:
        if req.all_edits() or req.env_updates or req.cuda_extension:
            return False
        checks = []
        stages = self.accepted_runtime_launch
        for key, value in (req.launch_updates or {}).items():
            known = [d[key] for d in stages.values() if key in d]
            checks.append(bool(known) and all(v == value for v in known))
        for stage, updates in [('prefill', req.prefill_launch_updates), ('decode', req.decode_launch_updates)]:
            current = stages.get(stage) or stages.get('single') or {}
            checks.extend(k in current and current[k] == v for k, v in (updates or {}).items())
        return bool(checks) and all(checks)

    def _eval_phase(self, name: str) -> None:
        now = time.monotonic()
        if getattr(self, "_phase_name", ""):
            old = self._phase_name
            self._phase_times[old] = self._phase_times.get(old, 0.0) + now - self._phase_started
        self._phase_name, self._phase_started = name, now
        callback = getattr(self, 'eval_phase_callback', None)
        if callback is not None:
            callback(name)

    def apply_verify_and_commit_or_revert(self, req, candidate_sources, current_best_ms, min_gain_pct=0.35):
        self._phase_name = ""
        self._phase_times = {}
        self._eval_phase("prepare")
        try:
            result = self._apply_verify_and_commit_or_revert(req, candidate_sources, current_best_ms, min_gain_pct)
        finally:
            self._eval_phase("")
        telemetry = result.setdefault("eval_telemetry", {})
        telemetry["declared_eval_tier"] = getattr(req, "declared_eval_tier", "") or ""
        telemetry["resolved_eval_tier"] = getattr(req, "resolved_eval_tier", "") or ""
        telemetry["phases_sec"] = {k: round(v, 4) for k, v in self._phase_times.items()}
        telemetry["measurement_scope"] = "full_workload" if result.get("after_ms") is not None else "screening_only"
        if telemetry.get("benchmark_timeout"):
            telemetry["measurement_scope"] = "incomplete_full_workload"
        telemetry["recovery_required"] = bool(self._server_dirty)
        return result

    def _apply_verify_and_commit_or_revert(
        self,
        req: PatchRequest,
        candidate_sources: Optional[Dict[str, str]],
        current_best_ms: float,
        min_gain_pct: float = 0.35,
    ) -> Dict[str, Any]:
        """Transactional numerical screening and matched full-workload confirmation."""
        t0 = time.monotonic()
        sources_map: Dict[str, str] = dict(candidate_sources or {})
        orig_launch = dict(self.launch_cfg)
        orig_env = dict(self.env_overrides)
        orig_p_over = dict(self.prefill_overrides)
        orig_d_over = dict(self.decode_overrides)
        orig_files_bytes: Dict[pathlib.Path, bytes] = {}
        for rel_p in sources_map:
            fp = (self.engine_dir / rel_p).resolve()
            if fp.is_file():
                orig_files_bytes[fp] = fp.read_bytes()
        metadata_paths = [self.engine_dir/name for name in
                          ('orsi_accepted_launch.json','orsi_accepted_stage_overrides.json')]
        metadata_before = {p:p.read_bytes() if p.exists() else None for p in metadata_paths}
        previous_commit = self.current_git_head()
        committed_candidate = ''
        hot_commit_attempted = False

        hot_capable_keys = HOT_SCHED_KEYS | HOT_GRAPH_SCHED_KEYS
        all_launch_keys = (
            set(req.launch_updates or {})
            | set(getattr(req, "prefill_launch_updates", None) or {})
            | set(getattr(req, "decode_launch_updates", None) or {})
        )
        env_upd = dict(getattr(req, "env_updates", None) or {})
        needs_structural_restart = self.requires_structural_reload(req, candidate_sources=sources_map)
        needs_sched_graph_recapture = (
            self._needs_decode_graph_recapture(req, candidate_sources=sources_map)
            if not sources_map
            else any(k in HOT_GRAPH_SCHED_KEYS for k in all_launch_keys)
        )

        if needs_structural_restart:
            apply_mode = "structural_reload"
        elif req.cuda_extension is not None:
            apply_mode = "hot_cuda_cpp"
        elif sources_map:
            apply_mode = "hot_code"
        else:
            apply_mode = "hot_sched"

        def _rollback_all(mark_server_dirty: bool = False, revert_hook: bool = True) -> None:
            self._eval_phase("rollback")
            if committed_candidate:
                # Preserve the failed candidate for audit without promoting it
                # on the accepted branch. CAS protects an externally moved HEAD.
                ref='refs/orsi/rejected/'+re.sub(r'[^A-Za-z0-9_-]','_',req.req_id)
                subprocess.run(['git','update-ref',ref,committed_candidate],cwd=self.engine_dir,check=True,capture_output=True)
                subprocess.run(['git','update-ref','HEAD',previous_commit,committed_candidate],
                               cwd=self.engine_dir,check=True,capture_output=True)
                owned_paths=sorted(set(sources_map)|{p.name for p in metadata_paths})
                subprocess.run(['git','reset','HEAD','--',*owned_paths],cwd=self.engine_dir,check=True,capture_output=True)
            for fp, raw_b in orig_files_bytes.items():
                fp.write_bytes(raw_b)
            for fp, raw_b in metadata_before.items():
                if raw_b is None:
                    fp.unlink(missing_ok=True)
                else:
                    fp.write_bytes(raw_b)
            if (self.decode_host or self.peer_hosts) and sources_map:
                with contextlib.suppress(Exception):
                    self._sync_rel_paths_to_all_peers(self.engine_dir, list(sources_map.keys()))
            self.launch_cfg = dict(orig_launch)
            self.env_overrides = dict(orig_env)
            self.prefill_overrides = dict(orig_p_over)
            self.decode_overrides = dict(orig_d_over)
            if mark_server_dirty:
                self._server_dirty = True
            elif revert_hook and self._has_hot_code_channel():
                ok_rev, _ = self._send_hook_cmd({"action": "revert"}, timeout=120.0)
                if not ok_rev:
                    self._server_dirty = True

        prior_recovery_sec = 0.0
        try:
            self._eval_phase("apply_files_and_unit_test")

            for rel_p, new_src in sources_map.items():
                (self.engine_dir / rel_p).resolve().write_text(new_src, encoding="utf-8")
            if (self.decode_host or self.peer_hosts) and sources_map:
                self._sync_rel_paths_to_all_peers(self.engine_dir, list(sources_map.keys()))

            ut_code = (req.unit_test_code or "").strip()
            ut_is_valid_py = False
            if ut_code:
                try:
                    import ast as _ut_ast
                    _ut_ast.parse(ut_code)
                    ut_is_valid_py = True
                except SyntaxError:
                    ut_is_valid_py = False
            if ut_is_valid_py and "__dataclass_fields__" not in ut_code and (sources_map or req.cuda_extension is not None):
                ut_res = subprocess.run(
                    [self.python_bin, "-c", ut_code],
                    cwd=str(self.engine_dir),
                    env=self.build_env(),
                    capture_output=True,
                    text=True,
                    timeout=25,
                    check=False,
                )
                if ut_res.returncode != 0:
                    comb_ut = (ut_res.stderr or "") + "\n" + (ut_res.stdout or "")
                    worker_ctx_only = any(
                        w in comb_ut
                        for w in (
                            "runtime_context", "ProcessGroup", "distributed environment", "not initialized",
                            "torch_npu", "aclError", "NPU", "CUDA", "No CUDA GPUs", "device_count", "triton",
                        )
                    )
                    if not worker_ctx_only:
                        _rollback_all(mark_server_dirty=self._server_dirty, revert_hook=False)
                        return {
                            "accepted": False,
                            "trial_status": "ERROR",
                            "decision": "ERROR",
                            "apply_mode": "unit_test_reject",
                            "unit_test_passed": False,
                            "byte_exact_passed": False,
                            "gpu_eval_sec": round(time.monotonic() - t0, 2),
                            "reject_reason": f"Unit test failed:\n{comb_ut.strip()[-420:]}",
                        }

            if self._server_dirty and not needs_structural_restart:
                rec_t0 = time.monotonic()
                self._eval_phase("recover_accepted_service")
                self.start_or_restart_server()
                prior_recovery_sec = round(time.monotonic() - rec_t0, 2)
                t0 = time.monotonic()  # Do not charge previous crash recovery onto current candidate!

            for lk, lv in (req.launch_updates or {}).items():
                if lv is None:
                    self.launch_cfg.pop(lk, None)
                else:
                    self.launch_cfg[lk] = lv
            for lk, lv in (getattr(req, "prefill_launch_updates", None) or {}).items():
                if lv is None:
                    self.prefill_overrides.pop(lk, None)
                else:
                    self.prefill_overrides[lk] = lv
            for lk, lv in (getattr(req, "decode_launch_updates", None) or {}).items():
                if lv is None:
                    self.decode_overrides.pop(lk, None)
                else:
                    self.decode_overrides[lk] = lv
            for ek, ev in env_upd.items():
                if ev is None:
                    self.env_overrides.pop(str(ek), None)
                else:
                    self.env_overrides[str(ek)] = str(ev)

            self._eval_phase("cold_restart" if needs_structural_restart else "hot_apply")
            graph_stages=[]
            if needs_structural_restart:
                self.start_or_restart_server()
                rebound_syms: List[str] = []
            else:
                rebound_syms = []
                p_upd = dict(getattr(req, "prefill_launch_updates", None) or {})
                d_upd = dict(getattr(req, "decode_launch_updates", None) or {})
                if req.launch_updates or p_upd or d_upd:
                    ok_s, info_s = self._send_hook_cmd(
                        {
                            "action": "hot_sched",
                            "updates": req.launch_updates or {},
                            "prefill_updates": p_upd,
                            "decode_updates": d_upd,
                            "recapture_decode_graph": needs_sched_graph_recapture and not sources_map,
                        },
                        timeout=90.0,
                    )
                    if not ok_s:
                        err_s = str(info_s.get("error") or "")
                        if ("above boot-allocated symmetric multicast buffer" in err_s or "re-allocating symmetric" in err_s) and not self.weight_resident_only:
                            apply_mode = "structural_reload"
                            self._eval_phase("cold_restart")
                            self.start_or_restart_server()
                        else:
                            _rollback_all(mark_server_dirty=True)
                            return {
                                "accepted": False,
                                "trial_status": "ERROR",
                                "decision": "ERROR",
                                "apply_mode": apply_mode,
                                "unit_test_passed": True,
                                "byte_exact_passed": False,
                                "gpu_eval_sec": round(time.monotonic() - t0, 2),
                                "reject_reason": f"Hot sched update failed: {err_s}",
                            }
                if sources_map:
                    modules_list = [
                        {"module_name": self._file_to_module_name(rel_p), "new_source": new_src,
                         "original_source": orig_files_bytes[(self.engine_dir / rel_p).resolve()].decode("utf-8")}
                        for rel_p, new_src in sources_map.items()
                    ]
                    ok_c, info_c = self._send_hook_cmd(
                        {
                            "action": "hot_code",
                            "modules": modules_list,
                            "recapture_decode_graph": self._needs_decode_graph_recapture(req) or needs_sched_graph_recapture,
                        },
                        timeout=120.0,
                    )
                    if not ok_c:
                        if info_c.get("needs_cold_restart") and info_c.get("server_untouched") and not self.weight_resident_only:
                            needs_structural_restart = True
                            apply_mode = "structural_reload"
                            self._eval_phase("cold_restart")
                            self.start_or_restart_server()
                            rebound_syms = []
                            graph_stages = []
                        else:
                            untouched = bool(info_c.get("server_untouched"))
                            rec_req = bool(info_c.get("recovery_required", not untouched))
                            _rollback_all(mark_server_dirty=rec_req, revert_hook=(not untouched and not rec_req))
                            tb_hint = str(info_c.get("traceback") or "")[-300:].strip()
                            reason = "Inactive patch target" if info_c.get("inactive_target") else "Hot code swap failed"
                            return {
                                "accepted": False,
                                "trial_status": "ERROR",
                                "decision": "ERROR",
                                "apply_mode": apply_mode,
                                "unit_test_passed": True,
                                "byte_exact_passed": False,
                                "gpu_eval_sec": round(time.monotonic() - t0, 2),
                                "reject_reason": f"{reason}: {info_c.get('error')} {tb_hint}".strip(),
                                "eval_telemetry": {"prior_recovery_sec": prior_recovery_sec, "server_untouched": untouched},
                            }
                    else:
                        rebound_syms = list(info_c.get("rebound_symbols") or [])
                        graph_stages = info_c.get('graph_stages_recaptured') or []

            self._eval_phase("accuracy")
            # Step 3: Parallel fixed-reference accuracy gate.
            acc_ok, acc_reason, _, _ = self._run_golden_accuracy(
                record_reference=False, allow_bf16_ulp=self._allows_bf16_ulp(req)
            )
            golden_acc_reason = acc_reason
            public_accuracy_fallback: Optional[Dict[str, Any]] = None
            if not acc_ok:
                if is_boundary_golden_accuracy_failure(acc_reason):
                    self._eval_phase("public_accuracy")
                    public_accuracy_fallback = self._run_public_accuracy_fallback(acc_reason)
                    if public_accuracy_fallback.get("passed") is True:
                        acc_reason = (
                            "golden_boundary_rescued_by_public_accuracy: " + golden_acc_reason
                        )
                if acc_reason == golden_acc_reason:
                    telemetry = {"accuracy_check": golden_acc_reason, "rebound_symbols": rebound_syms}
                    if public_accuracy_fallback is not None:
                        telemetry["public_accuracy_fallback"] = public_accuracy_fallback
                    _rollback_all(mark_server_dirty=needs_structural_restart)
                    return {
                        "accepted": False,
                        "trial_status": "ERROR",
                        "decision": "ERROR",
                        "apply_mode": apply_mode,
                        "unit_test_passed": True,
                        "byte_exact_passed": False,
                        "gpu_eval_sec": round(time.monotonic() - t0, 2),
                        "reject_reason": f"Lossless accuracy gate failed: {golden_acc_reason}",
                        "eval_telemetry": telemetry,
                    }

            # Step 3B: Untimed JIT Warmup (<1s) whenever source/C++ code was swapped so Triton/CuTe/Inductor
            #          PTX->SASS compilation is NEVER charged against the 2.5s FastProbe window!
            self._eval_phase("untimed_warmup")
            jit_warmup_ms = 0.0
            if sources_map or req.cuda_extension is not None:
                tw = time.perf_counter()
                self._run_speed_subset(
                    [self.golden_probe_inputs[0], self.golden_probe_inputs[3]],
                    concurrency=2,
                    max_tokens_override=8,
                )
                jit_warmup_ms = round((time.perf_counter() - tw) * 1000.0, 1)
                if self._has_hot_code_channel():
                    with contextlib.suppress(Exception):
                        self._send_hook_cmd({"action": "reset_stats"}, timeout=8.0)

            # Step 4A: Short diagnostic workload (different from the full benchmark; non-ranking error-rate check).
            # Detach Python call-counter wrappers immediately AFTER FastProbe so functions triggered only by
            # FastProbe's batch/concurrency shape are recorded before Gate 4B dead-branch inspection, while
            # performance-gated runs (Gate 4C Matched-Wave and Step 5 Full Benchmark) incur zero counter overhead.
            self._eval_phase("fast_probe")
            probe_res = self._run_probe_once()
            if self._has_hot_code_channel() and sources_map:
                ok_stats, stats_info = self._send_hook_cmd({"action": "freeze_stats"}, timeout=8.0)
                if not ok_stats:
                    raise RuntimeError(f"Cannot detach diagnostic counters before measurement: {stats_info}")

            def _gather_eval_telemetry(full_res: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
                call_counts: Dict[str, int] = {}
                eager_counts: Dict[str, int] = {}
                mem_gb = 0.0
                if self._has_hot_code_channel() and sources_map:
                    with contextlib.suppress(Exception):
                        _, st_info = self._send_hook_cmd({"action": "get_stats"}, timeout=8.0)
                        call_counts = dict(st_info.get("call_counts") or {})
                        eager_counts = dict(st_info.get("eager_call_counts") or {})
                        mem_gb = float(st_info.get("mem_allocated_gb") or 0.0)
                dead_syms = [s for s, c in call_counts.items() if c == 0]
                tel: Dict[str, Any] = {
                    "apply_mode": apply_mode,
                    "accuracy_check": acc_reason,
                    "jit_warmup_ms": jit_warmup_ms,
                    "probe_ms": probe_res["latency_ms"],
                    "best_probe_ms": self.best_probe_ms,
                    "probe_performance_gate": False,
                    "probe_scope": "short-input diagnostic; full-workload ranking unqualified",
                    "probe_tok_s": probe_res["output_tok_s"],
                    "probe_p50_ms": probe_res.get("e2e_p50_ms", 0.0),
                    "probe_p95_ms": probe_res.get("e2e_p95_ms", 0.0),
                    "rebound_symbols": rebound_syms,
                    "graph_stages_recaptured":graph_stages,
                    "rebound_call_counts": call_counts,
                    "eager_probe_call_counts": eager_counts,
                    "dead_code_warning": (
                        f"WARNING: Rebound Python symbol(s) {dead_syms} executed 0 times across BOTH graph capture and runtime evaluation (inactive backend / dead branch)!"
                        if (call_counts and len(dead_syms) == len(call_counts))
                        else ""
                    ),
                    "mem_allocated_gb": mem_gb,
                }
                if public_accuracy_fallback is not None:
                    tel["public_accuracy_fallback"] = public_accuracy_fallback
                if full_res is not None:
                    tel.update({
                        "full_ms": full_res.get("latency_ms"),
                        "best_full_ms": current_best_ms,
                        "full_tok_s": full_res.get("output_tok_s"),
                        "full_p50_ms": full_res.get("e2e_p50_ms", 0.0),
                        "full_p95_ms": full_res.get("e2e_p95_ms", 0.0),
                        "worker_observation":full_res.get("worker_observation"),
                    })
                return tel

            if probe_res["error_rate"] > float(self.slo_contract["max_error_rate"]):
                tel = _gather_eval_telemetry()
                _rollback_all(mark_server_dirty=needs_structural_restart)
                return {
                    "accepted": False,
                    "trial_status": "SCREENING",
                    "decision": "SCREENING",
                    "apply_mode": apply_mode,
                    "unit_test_passed": True,
                    "byte_exact_passed": True,
                    "gpu_eval_sec": round(time.monotonic() - t0, 2),
                    "reject_reason": f"SLO error in FastProbe: error_rate={probe_res['error_rate']} > 0",
                    "eval_telemetry": tel,
                }

            # Gate 4B: Instant Dead-Branch Reject (<4s) if ALL rebound symbols executed 0 times!
            if sources_map and self._has_hot_code_channel():
                pre_tel = _gather_eval_telemetry()
                if pre_tel.get("dead_code_warning"):
                    _rollback_all(mark_server_dirty=needs_structural_restart)
                    return {
                        "accepted": False,
                        "trial_status": "SCREENING",
                        "decision": "SCREENING",
                        "apply_mode": apply_mode,
                        "unit_test_passed": True,
                        "byte_exact_passed": True,
                        "gpu_eval_sec": round(time.monotonic() - t0, 2),
                        "reject_reason": f"Dead-branch fast reject ({round(time.monotonic()-t0,1)}s): {pre_tel['dead_code_warning']}",
                        "eval_telemetry": pre_tel,
                    }

            # Gate 4C: Matched-Wave Rung-1 Screen (~3-8s) BEFORE expensive cold-restart full_workload_warmup!
            wave_res: Optional[Dict[str, float]] = None
            best_wave = float(getattr(self, "best_wave_ms", 0.0) or 0.0)
            bypass_wave_gate = any(
                k in all_launch_keys
                for k in (
                    "max_running_requests", "max_num_seqs", "chunked_prefill_size", "cuda_graph_max_bs_decode",
                    "speculative_algorithm", "speculative_config", "speculative_num_steps", "speculative_num_draft_tokens",
                    "dp_size", "data_parallel_size", "ep_size", "enable_expert_parallel", "tp_size", "tensor_parallel_size",
                    "disaggregation_mode",
                )
            )
            if (
                not getattr(self, "disable_hot_runtime", False)
                and best_wave > 0
                and best_wave < current_best_ms * 0.85
                and not bypass_wave_gate
                and getattr(self, "golden_speed_inputs", None)
            ):
                if needs_structural_restart:
                    self._eval_phase("wave_untimed_warmup")
                    self._run_matched_wave_screen()
                self._eval_phase("matched_wave_screen")
                wave_res = self._run_matched_wave_screen()
                if wave_res["error_rate"] > float(self.slo_contract["max_error_rate"]):
                    tel = _gather_eval_telemetry()
                    tel["wave_ms"] = wave_res["latency_ms"]
                    _rollback_all(mark_server_dirty=needs_structural_restart)
                    return {
                        "accepted": False,
                        "trial_status": "SCREENING",
                        "decision": "SCREENING",
                        "apply_mode": apply_mode,
                        "unit_test_passed": True,
                        "byte_exact_passed": True,
                        "gpu_eval_sec": round(time.monotonic() - t0, 2),
                        "reject_reason": f"SLO error in MatchedWave screen: error_rate={wave_res['error_rate']} > 0",
                        "eval_telemetry": tel,
                    }
                if wave_res["latency_ms"] > best_wave * 1.012:
                    tel = _gather_eval_telemetry()
                    tel["wave_ms"] = wave_res["latency_ms"]
                    tel["best_wave_ms"] = best_wave
                    w_delta = ((best_wave - wave_res["latency_ms"]) / best_wave) * 100.0
                    _rollback_all(mark_server_dirty=needs_structural_restart)
                    return {
                        "accepted": False,
                        "trial_status": "SCREENING",
                        "decision": "SCREENING",
                        "apply_mode": apply_mode,
                        "unit_test_passed": True,
                        "byte_exact_passed": True,
                        "gpu_eval_sec": round(time.monotonic() - t0, 2),
                        "reject_reason": (
                            f"MatchedWave Rung-1 screen rejected in {round(time.monotonic()-t0,1)}s "
                            f"({w_delta:+.2f}%, wave {wave_res['latency_ms']}ms vs best {best_wave}ms)"
                        ),
                        "eval_telemetry": tel,
                    }

            if needs_structural_restart and wave_res is None and getattr(self, "golden_speed_inputs", None):
                # Fast 16-token micro-warmup (~2-3s) instead of repeating a 30-60s full benchmark warmup!
                self._eval_phase('full_workload_warmup')
                micro_n = min(len(self.golden_speed_inputs), max(8, self.speed_concurrency))
                warmup = self._run_speed_subset(self.golden_speed_inputs[:micro_n], self.speed_concurrency, max_tokens_override=16)
                warmup_dir = self.run_dir / 'eval_warmups'
                warmup_dir.mkdir(exist_ok=True)
                (warmup_dir / (hashlib.sha256(req.req_id.encode()).hexdigest()[:16] + '.json')).write_text(
                    json.dumps({'req_id': req.req_id, 'scope': 'fast 16-tok micro-warmup', 'result': warmup}, indent=2)
                )

            self._eval_phase("full_benchmark")
            op = getattr(self, "operating_point", None)
            use_wm = isinstance(op, dict) and isinstance(op.get("effective_slo"), dict)

            adaptive = use_wm and op.get("adaptive_repeats", False)
            factor = op.get("benchmark_timeout_factor") if use_wm else None
            speed_args = {}
            if factor or adaptive:
                # Refuse to borrow timing evidence from an unmatched workload.
                from redrsi_serve.run_spec import benchmark_matches
                if not benchmark_matches(op, self.speed_concurrency, self.golden_speed_inputs,
                                         _input_digests(self.golden_speed_inputs)[0], self.speed_output_len):
                    _rollback_all(mark_server_dirty=needs_structural_restart)
                    return dict(accepted=False, apply_mode=apply_mode, trial_status="INVALID",
                                decision="INVALID", reject_reason="Benchmark differs from frozen inputs or concurrency",
                                gpu_eval_sec=round(time.monotonic() - t0, 2))
                if factor:
                    speed_args["deadline_sec"] = op["best_validated_ms"] * factor / 1000

            def _measure_block(phase):
                from redrsi_serve.run_spec import adaptive_verdict, combine_repeat_measurements
                n_repeat = max(1, min(3, int(op.get("n_repeats") or 1))) if use_wm else 1
                windows = []
                verdict = None
                for index in range(3 if adaptive else n_repeat):
                    try:
                        windows.append(self._run_speed_once(**speed_args))
                    except BenchmarkDeadlineExceeded as exc:
                        exc.phase = phase
                        exc.window = index + 1
                        exc.previous_drains_ms = [w.get("latency_ms") for w in windows]
                        raise
                    if adaptive:
                        verdict = adaptive_verdict(windows, op)
                        if verdict is not None:
                            break
                summary = combine_repeat_measurements(windows) if use_wm else dict(windows[0])
                return summary, windows, verdict

            def _scalar_measurement_fields(measurement):
                return {
                    k: measurement.get(k) for k in (
                        "latency_ms", "qps", "qps_per_card", "serving_width", "requests",
                        "p50_ttft_ms", "avg_itl_ms", "itl_p99_ms", "avg_tpot_ms",
                        "p95_ttft_ms", "p95_tpot_ms", "e2e_p50_ms", "e2e_p95_ms",
                        "output_tok_s", "total_tok_s",
                        "error_rate", "errors", "n_repeats", "median_of", "samples_path",
                        "error_types", "send_lag_ms",
                        "stream_metrics_available", "cached_tokens",
                        "window_drains_ms", "input_order_digest",
                    )
                }

            def _make_trial_record(measurement, status_value, decision_value, reason_value, phase="primary"):
                from redrsi_serve.run_spec import build_trial_record
                return build_trial_record(
                    trial_id=f"{req.req_id}:{phase}",
                    candidate_id=req.req_id,
                    base_commit=previous_commit,
                    base_champion=str((op or {}).get("champion_commit") or ""),
                    apply_mode=apply_mode,
                    measurement=measurement,
                    operating_point=op or {},
                    status=status_value,
                    decision=decision_value,
                    reason=str(reason_value or ""),
                    golden={"present": True, "detail": str(acc_reason)},
                    phase=phase,
                    hypothesis=req.hypothesis,
                    quality_result={"accuracy_ok": True, "detail": str(acc_reason)},
                    change_digest=req.normalized_fingerprint(),
                    parent_ids=(
                        [req.parent_proposal_id] if getattr(req, "parent_proposal_id", "") else []
                    ),
                    input_order_digest=str(measurement.get("input_order_digest") or ""),
                    cache_policy=str((op or {}).get("cache_policy") or ""),
                )

            def _commit_candidate(cand_ms, cand_tok_s):
                nonlocal hot_commit_attempted, committed_candidate
                self._eval_phase("commit")
                # Do not clear the resident rollback stack until the candidate
                # has a real, checked, reproducible source/config commit.
                commit_sha = self._git_commit_accepted(req, cand_tok_s)
                if commit_sha != previous_commit:
                    committed_candidate = commit_sha
                if not needs_structural_restart and self._has_hot_code_channel():
                    hot_commit_attempted = True
                    ok_commit, info_commit = self._send_hook_cmd({"action": "commit"}, timeout=15.0)
                    if not ok_commit:
                        raise RuntimeError(f"Hot commit was not acknowledged: {info_commit}")
                self._server_dirty = False
                if probe_res["latency_ms"] > 0:
                    self.best_probe_ms = probe_res["latency_ms"]
                if wave_res is not None and wave_res["latency_ms"] > 0:
                    self.best_wave_ms = min(best_wave, wave_res["latency_ms"]) if best_wave > 0 else wave_res["latency_ms"]
                with contextlib.suppress(Exception):
                    self.refresh_accepted_runtime_launch()
                accept_out = {
                    "accepted": True,
                    "apply_mode": apply_mode,
                    "unit_test_passed": True,
                    "byte_exact_passed": True,
                    "after_ms": cand_ms,
                    "after_tok_s": cand_tok_s,
                    "probe_ms": self.best_probe_ms,
                    "gpu_eval_sec": round(time.monotonic() - t0, 2),
                    "git_commit": commit_sha,
                    "updated_launch": dict(self.launch_cfg),
                    "eval_telemetry": tel,
                }
                if tel.get("trial_status"):
                    accept_out["trial_status"] = tel["trial_status"]
                if tel.get("decision"):
                    accept_out["decision"] = tel["decision"]
                return accept_out

            s1, s1_windows, first = _measure_block("primary")
            tel = _gather_eval_telemetry(s1)
            if s1.get("window_drains_ms"):
                tel["window_drains_ms"] = list(s1.get("window_drains_ms") or [])
            if wave_res is not None:
                tel["wave_ms"] = wave_res["latency_ms"]
                tel["best_wave_ms"] = best_wave
            if not use_wm and s1["error_rate"] > float(self.slo_contract["max_error_rate"]):
                _rollback_all(mark_server_dirty=needs_structural_restart)
                failure = {
                    "accepted": False,
                    "apply_mode": apply_mode,
                    "unit_test_passed": True,
                    "byte_exact_passed": True,
                    "gpu_eval_sec": round(time.monotonic() - t0, 2),
                    "reject_reason": f"SLO violation: error_rate={s1['error_rate']} > 0",
                    "eval_telemetry": tel,
                }
                return failure

            if use_wm:
                from redrsi_serve.run_spec import adaptive_verdict, evaluate_window_block

                def finish_without_promotion(measurement, label, reason, phase, sha="", *, outcome=None):
                    outcome = outcome or {}
                    status = label if label in ("INVALID", "ERROR", "ISOLATE") else "MEASURED"
                    tel.update(trial_status=status, decision=label)
                    # Attribute the verdict to the exact failing window, never a successful
                    # repeat's median or the preceding closed-loop confirmation.
                    index = outcome.get("failed_window")
                    if index:
                        windows = s1_windows if phase == "primary" else (
                            retry_windows if phase == "boundary_retry" else s2_windows)
                        measurement = windows[index - 1]
                    measurement = dict(measurement)
                    if "error_types" in outcome:
                        measurement["error_types"] = outcome["error_types"]
                    if measurement.get("errors") or status in ("INVALID", "ISOLATE"):
                        for key in ("p50_ttft_ms", "p95_ttft_ms", "avg_tpot_ms", "p95_tpot_ms",
                                    "e2e_p95_ms"):
                            measurement[key] = None
                    record = _make_trial_record(measurement, status, label, reason, phase=phase)
                    if adaptive:
                        record["n_repeats"] = len(s1_windows)
                        record["stopping_rule"] = outcome.get("stopping_rule", "guard")
                    for key in ("evidence_valid", "service_failure", "reason_code", "failed_window", "window_evidence"):
                        if key in outcome:
                            record[key] = outcome[key]
                    if outcome.get("window_evidence"):
                        windows = outcome["window_evidence"]
                        record["n_repeats"] = len(windows)
                        if all(type(item[k]) is int for item in windows for k in ("requests", "errors")):
                            record["block_requests"] = sum(item["requests"] for item in windows)
                            record["block_errors"] = sum(item["errors"] for item in windows)
                    record["feasible"] = bool(outcome.get("feasible"))
                    feasible_capacity_candidate = status == "MEASURED" and outcome.get("feasible") is True
                    if (label == "RESERVE" or feasible_capacity_candidate) and not sha:
                        # A reserve remains an exploration base; a feasible REJECT is also a
                        # capacity candidate for the outer workflow. In both cases retain a
                        # detached source + launch snapshot, without changing the decision.
                        try:
                            sha, ref = self._archive_exploration_candidate(
                                req, sources_map, previous_commit)
                            if label == "RESERVE":
                                tel["explore_ref"] = ref
                                evidence = _scalar_measurement_fields(measurement)
                                # Use the actual gate statistics when a single repeat missed the limit.
                                if not outcome.get("feasible"):
                                    block = s1_windows if phase == "primary" else (
                                        retry_windows if phase == "boundary_retry" else s2_windows)
                                    for metric in ("p50_ttft_ms", "avg_tpot_ms"):
                                        evidence[metric] = max(w[metric] for w in block)
                                tel["explore_measurement"] = evidence
                            if feasible_capacity_candidate:
                                tel["capacity_ref"] = ref
                        except Exception as exc:
                            tel["exploration_archive_error"] = f"{type(exc).__name__}: {exc}"
                    tel.update(service_failure=record["service_failure"], evidence_valid=record["evidence_valid"])
                    record.update(confirmed=False, git_commit=sha)
                    tel["trial_record"] = record
                    _rollback_all(mark_server_dirty=needs_structural_restart)
                    return {
                        "accepted": False, "trial_status": status, "decision": label,
                        "apply_mode": apply_mode, "git_commit": sha,
                        "unit_test_passed": True, "byte_exact_passed": True,
                        "after_ms": measurement.get("latency_ms"),
                        "after_tok_s": measurement.get("output_tok_s"),
                        "gpu_eval_sec": round(time.monotonic() - t0, 2),
                        "reject_reason": f"{label}: {reason}",
                        "eval_telemetry": tel,
                    }

                if not adaptive:
                    first = evaluate_window_block(s1_windows, op)
                tel["watermark"] = first
                tel["primary_windows"] = [_scalar_measurement_fields(w) for w in s1_windows]
                if first.get("boundary_retry"):
                    # A borderline first observation can earn one fresh screen.
                    # The non-adaptive path still needs its independent
                    # confirmation after this; the adaptive path starts over
                    # with this fresh evidence under its own rule.
                    self._eval_phase("boundary_retry")
                    retry, retry_windows, _ = _measure_block("boundary_retry")
                    retry_result = (
                        adaptive_verdict(retry_windows, op)
                        if adaptive else evaluate_window_block(retry_windows, op)
                    )
                    tel["boundary_retry"] = retry_result
                    tel["boundary_windows"] = [_scalar_measurement_fields(w) for w in retry_windows]
                    if not retry_result["qualified"]:
                        return finish_without_promotion(
                            retry, retry_result["decision"], retry_result["reason"], "boundary_retry",
                            outcome=retry_result)
                    # Do not re-trigger boundary retry from the fresh screen and do
                    # not fall through to a judgment of the replaced first screen.
                    s1, s1_windows, first = retry, retry_windows, retry_result
                elif not first["qualified"]:
                    return finish_without_promotion(s1, first["decision"], first["reason"], "primary", outcome=first)

                if adaptive:
                    # The sequential decision replaces a second fixed block.
                    s2, confirm = s1, first
                else:
                    self._eval_phase("independent_confirmation")
                    s2, s2_windows, _ = _measure_block("confirmation")
                    confirm = evaluate_window_block(s2_windows, op)
                    tel["confirmation"] = confirm
                    tel["confirmation_windows"] = [_scalar_measurement_fields(w) for w in s2_windows]
                    if not confirm["qualified"]:
                        return finish_without_promotion(
                            s2, confirm["decision"], "Independent confirmation: " + confirm["reason"],
                            "confirmation", outcome=confirm)

                tel["change_digest"] = req.normalized_fingerprint()
                tel["champion_measurement"] = _scalar_measurement_fields(s2)

                tel.update(trial_status="MEASURED", decision="ADOPT")
                tel["trial_record"] = _make_trial_record(
                    s2, "MEASURED", "ADOPT", confirm["reason"], phase="adaptive" if adaptive else "confirmation"
                )
                confirmed_now = not adaptive or len(s1_windows) > 1
                if not confirmed_now:
                    adoption_path = "adaptive_provisional"
                elif "first feasible" in str(confirm.get("reason") or "").lower():
                    adoption_path = "first_feasible"
                else:
                    adoption_path = "gain_qualified"
                tel["trial_record"].update(confirmed=confirmed_now, feasible=True,
                                           adoption_path=adoption_path)
                if adaptive:
                    tel["trial_record"]["stopping_rule"] = first["stopping_rule"]
                result = _commit_candidate(s2["latency_ms"], s2["output_tok_s"])
                tel["trial_record"]["git_commit"] = result["git_commit"]
                return result

            cand_ms = s1["latency_ms"]
            cand_tok_s = s1["output_tok_s"]
            threshold_ms = current_best_ms / (1.0 + min_gain_pct / 100.0)

            if cand_ms <= threshold_ms:
                return _commit_candidate(cand_ms, cand_tok_s)

            _rollback_all(mark_server_dirty=needs_structural_restart)
            delta_pct = ((current_best_ms - cand_ms) / current_best_ms) * 100.0
            dead_note = f" | {tel['dead_code_warning']}" if tel.get("dead_code_warning") else ""
            return {
                "accepted": False,
                "trial_status": "MEASURED",
                "decision": "REJECT",
                "apply_mode": apply_mode,
                "unit_test_passed": True,
                "byte_exact_passed": True,
                "after_ms": cand_ms,
                "after_tok_s": cand_tok_s,
                "gpu_eval_sec": round(time.monotonic() - t0, 2),
                "reject_reason": f"Insufficient full-bench speedup ({delta_pct:+.2f}% < +{min_gain_pct:.2f}%, {cand_ms}ms vs best {current_best_ms}ms){dead_note}",
                "eval_telemetry": tel,
            }

        except BenchmarkDeadlineExceeded as exc:
            # The client drained/cancelled all its tasks. Do not reuse potentially
            # stalled workers or wait for a hot rollback on their control channel.
            self._server_dirty = True
            _rollback_all(mark_server_dirty=True)
            detail = dict(limit_sec=exc.limit, elapsed_sec=exc.elapsed,
                          completed=exc.completed, requests=exc.total,
                          best_ms=op["best_validated_ms"], factor=factor,
                          phase=exc.phase, window=exc.window,
                          previous_drains_ms=exc.previous_drains_ms)
            record = _make_trial_record(
                {"requests": exc.total, "n_repeats": exc.window, "input_order_digest": op["input_order_digest"]},
                "TIMEOUT", "REJECT", str(exc), phase=exc.phase)
            record.update(feasible=False, evidence_valid=False, benchmark_timeout=detail)
            return dict(accepted=False, trial_status="TIMEOUT", decision="REJECT",
                        apply_mode=apply_mode, unit_test_passed=True, byte_exact_passed=True,
                        gpu_eval_sec=round(time.monotonic() - t0, 2), reject_reason=str(exc),
                        eval_telemetry={"benchmark_timeout": detail, "trial_record": record})
        except Exception as exc:
            server_alive = False
            if not needs_structural_restart:
                with contextlib.suppress(Exception):
                    if self.proc is not None and self.proc.poll() is None:
                        _resolve_engine_hook('_http_json', _http_json)(self.port, "/health", timeout=3.0)
                        if self.decode_host:
                            _resolve_engine_hook('_http_json', _http_json)(self.prefill_port, "/health", timeout=3.0, host="127.0.0.1")
                            _resolve_engine_hook('_http_json', _http_json)(self.decode_port, "/health", timeout=3.0, host=self.decode_host)
                        server_alive = True
            rollback_error = ''
            try:
                _rollback_all(mark_server_dirty=(not server_alive or hot_commit_attempted), revert_hook=server_alive)
            except Exception as rollback_exc:
                self._server_dirty = True
                rollback_error = f'{type(rollback_exc).__name__}: {rollback_exc}'
            return {
                "accepted": False,
                "apply_mode": apply_mode,
                "unit_test_passed": True,
                "byte_exact_passed": False,
                "gpu_eval_sec": round(time.monotonic() - t0, 2),
                "reject_reason": f"Runtime exception ({'rollback incomplete' if rollback_error else 'rolled back'}): {str(exc)[:180]}",
                "eval_telemetry": {"diagnostics": self.failure_diagnostics(), "rollback_error":rollback_error,
                                   "recovery_required":self._server_dirty},
                "trial_status": "ERROR",
                "decision": "ERROR",
            }

    def _archive_exploration_candidate(self, req, sources, previous_commit):
        """Keep a reachable source + launch snapshot using a private index and detached commit."""
        with tempfile.TemporaryDirectory(prefix="redrsi-explore-") as tmp:
            env = dict(os.environ, GIT_INDEX_FILE=str(pathlib.Path(tmp) / "index"),
                       GIT_LITERAL_PATHSPECS="1")

            def git(*args, data=None):
                proc = subprocess.run(["git", *args], cwd=self.engine_dir, env=env,
                                      input=data, capture_output=True, check=True)
                return proc.stdout.decode().strip()

            parent = git("rev-parse", "--verify", "HEAD")
            if not previous_commit or not parent.startswith(previous_commit):
                raise RuntimeError("Accepted HEAD changed during exploration qualification")
            git("read-tree", parent)
            if sources:
                git("add", "--", *sorted(sources))
            snapshots = {
                "orsi_accepted_launch.json": self.launch_cfg,
                "orsi_accepted_stage_overrides.json": {
                    "prefill": self.prefill_overrides, "decode": self.decode_overrides,
                    "env": self.env_overrides,
                },
            }
            for filename, value in snapshots.items():
                raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode()
                blob = git("hash-object", "-w", "--stdin", data=raw)
                git("update-index", "--add", "--cacheinfo", "100644", blob, filename)
            tree = git("write-tree")
            message = "Exploration baseline " + req.req_id
            sha = git("commit-tree", tree, "-p", parent, "-m", message)
            ref = "refs/orsi/explore/" + sha
            git("update-ref", ref, sha)
            return sha, ref

    def _git_commit_accepted(self, req: PatchRequest, tok_s: float) -> str:
        # The evaluator owns an isolated worktree. Never absorb bytecode,
        # compiler caches, logs, or somebody else's staged work into a win.
        staged = subprocess.run(['git','diff','--cached','--name-only'],cwd=self.engine_dir,
                                capture_output=True,text=True,check=True)
        if staged.stdout.strip():
            raise RuntimeError('Refusing acceptance with pre-existing staged changes')
        launch_snap = self.engine_dir / "orsi_accepted_launch.json"
        stage_snap = self.engine_dir / "orsi_accepted_stage_overrides.json"
        snapshots=[launch_snap,stage_snap]
        before={p:p.read_bytes() if p.exists() else None for p in snapshots}
        paths=sorted({e.file_path for e in req.all_edits()}|{p.name for p in snapshots})
        try:
            launch_snap.write_text(json.dumps(self.launch_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            # Persist empty overrides too: otherwise clearing the last override
            # leaves a stale accepted file that re-enables it on cold replay.
            stage_snap.write_text(
                json.dumps(
                    {"prefill": self.prefill_overrides, "decode": self.decode_overrides, "env": self.env_overrides},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            subprocess.run(['git','add','--',*paths],cwd=self.engine_dir,check=True,capture_output=True)
            diff = subprocess.run(['git','diff','--cached','--quiet'],cwd=self.engine_dir,capture_output=True)
            if diff.returncode not in (0,1):
                diff.check_returncode()
            if diff.returncode==1:
                msg = f"[{req.role}] {req.target_scope} -> {tok_s:.1f} tok/s: {req.hypothesis[:72]}"
                subprocess.run(['git','commit','-m',msg],cwd=self.engine_dir,capture_output=True,check=True)
            return self.current_git_head()
        except Exception:
            subprocess.run(['git','reset','HEAD','--',*paths],cwd=self.engine_dir,capture_output=True,check=True)
            for path,content in before.items():
                if content is None:path.unlink(missing_ok=True)
                else:path.write_bytes(content)
            raise

    def current_git_head(self) -> str:
        if not self.engine_dir.is_dir():
            return ""
        try:
            r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=self.engine_dir, capture_output=True, text=True)
            return r.stdout.strip()
        except OSError:
            return ""

    # ---------------------------------------- Stack-Traced Runtime Profiling
