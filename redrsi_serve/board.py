"""Thread-Safe Shared Optimization Kanban Board (`redrsi_serve.board`).

Governance primitives (data contracts, zero-trust role write-ACLs, model/engine
introspection, and hardware roofline bounds) live under `redrsi_serve.governance`
and are re-exported here for full backward compatibility.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.governance.contracts import (
    ActiveClaim,
    AttemptRecord,
    CudaExtensionSpec,
    FileEdit,
    PatchRequest,
)
from redrsi_serve.governance.roofline import (
    HARDWARE_SPECS,
    _clean_hypothesis_text,
    _infer_bytes_per_weight,
    compute_roofline_bounds,
)
from redrsi_serve.governance.sandbox import (
    FROZEN_CORE_PATTERNS,
    HOT_RESIDENT_KEY_NAMES,
    IMMUTABLE_LAUNCH_KEYS,
    ROLE_WRITE_ACLS,
    _glob_matches,
    allowed_launch_keys_for_role,
    classify_file_to_role,
    introspect_model_and_engine,
    is_foreign_or_unused_file,
    verify_role_write_acl_and_hygiene,
)


# ---------------------------------------------------------------------------
# Shared Optimization Kanban Board (Thread-Safe Single Source of Truth)
# ---------------------------------------------------------------------------

class SharedOptimizationBoard:
    def __init__(
        self,
        run_dir: pathlib.Path,
        model_name: str,
        gpu_name: str,
        tp_size: int,
        sol_stop_ratio: float = 0.88,
        max_consecutive_no_gain: int = 25,
    ) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.board_file = self.run_dir / "shared_board.json"
        self._lock = threading.RLock()

        self.model_name = model_name
        self.gpu_name = gpu_name
        self.tp_size = tp_size
        self.sol_stop_ratio = sol_stop_ratio
        self.max_consecutive_no_gain = max_consecutive_no_gain

        self.started_at = time.time()
        self.status = "initializing"
        self.stop_reason = ""
        self.base_commit = ""
        self.current_commit = ""

        self.baseline_ms = 0.0
        self.baseline_tok_s = 0.0
        self.current_best_ms = 0.0
        self.current_best_tok_s = 0.0
        self.best_probe_ms = 0.0
        self.topology_summary = f"{tp_size}x {gpu_name}"
        self.current_launch: Dict[str, Any] = {}
        self.roofline: Dict[str, Any] = {}
        self.hotspots: List[Dict[str, Any]] = []
        self.cli_schema: Dict[str, Dict[str, Any]] = {}
        self.accelerator_profile: Dict[str, Any] = {}
        self.model_introspection: Dict[str, Any] = {}
        self.profiler_report: Dict[str, Any] = {}
        self.fleet_events: List[Dict[str, Any]] = []
        self.weight_resident_only: bool = False
        self.engine_internal_only: bool = False
        self.runtime_context: Dict[str, Any] = {}
        self.workflow_evolution: Dict[str, Any] = {}

        self._seq = 0
        self.consecutive_gpu_no_gain = 0
        self.in_flight_claims: Dict[str, ActiveClaim] = {}
        self.accepted_ledger: List[AttemptRecord] = []
        self.rejected_ledger: List[AttemptRecord] = []
        self._seen_fingerprints: Dict[str, str] = {}
        # Priority statistics need the unbounded append-only history.  The
        # public ledgers above are intentionally kept small for prompts/UI.
        self.priority_attempt_history: List[AttemptRecord] = []
        self.priority_history_complete: bool = True
        self.restored_service_costs: Dict[str, float] = {}
        self.restored_service_cost_samples: Dict[str, int] = {}

        # 红藤 3.0 frozen RunSpec + derived OperatingPoint, and split outcome ledgers.
        self.run_spec: Optional[Dict[str, Any]] = None
        self.slo: Optional[Dict[str, Any]] = None
        self.gates: Optional[Dict[str, Any]] = None
        self.operating_point: Optional[Dict[str, Any]] = None
        self.stage_report: Optional[Dict[str, Any]] = None
        self.isolated_ledger: List[AttemptRecord] = []
        self.invalid_ledger: List[AttemptRecord] = []
        self.invalid_retries: Dict[str, int] = {}
        self.reserve_ledger: List[AttemptRecord] = []
        self.reserve_count: int = 0
        self.error_count: int = 0
        self.drift_pct_record: List[Dict[str, Any]] = []
        self.drift_alarm: bool = False
        self.drift_retest_requested: str = ""
        self.promotion_blocked: bool = False
        self.frozen_launch_keys: List[str] = []
        self._drift_backstop_counter: int = 0

        self.agent_live: Dict[str, Dict[str, Any]] = {}
        self.deepseek_live: Dict[str, Any] = {
            "model": "",
            "api_base": "",
            "accelerator": "",
            "running_reqs": 0,
            "waiting_reqs": 0,
            "max_running_reqs": 32,
            "server_gen_tok_s": 0.0,
            "kv_usage_pct": 0.0,
            "spec_accept_len": 0.0,
            "total_calls": 0,
            "avg_client_tok_s": 0.0,
        }
        self.gpu_lock_live: Dict[str, Any] = {
            "locked": False,
            "holder": "",
            "stage": "idle",
            "target_scope": "",
            "since_ts": 0.0,
            "ready_queue_depth": 0,
            "gpu_busy_total_s": 0.0,
        }
        if not self.board_file.is_file():
            self._persist_unlocked()

    def restore_from_existing(self) -> bool:
        if not self.board_file.is_file():
            return False
        with self._lock:
            d = json.loads(self.board_file.read_text(encoding="utf-8"))
            self.started_at = time.time() - float(d.get("wall_sec") or 0.0)
            self.status = "running"
            self.stop_reason = ""
            self.base_commit = str(d.get("base_commit") or "")
            self.current_commit = str(d.get("current_commit") or "")
            self.baseline_ms = float(d.get("baseline_ms") or 0.0)
            self.baseline_tok_s = float(d.get("baseline_tok_s") or 0.0)
            self.current_best_ms = float(d.get("current_best_ms") or self.baseline_ms)
            self.current_best_tok_s = float(d.get("current_best_tok_s") or self.baseline_tok_s)
            self.best_probe_ms = float(d.get("best_probe_ms") or 0.0)
            self.topology_summary = str(d.get("topology_summary") or self.topology_summary)
            self.current_launch = dict(d.get("current_launch") or {})
            self.roofline = dict(d.get("roofline") or {})
            self.hotspots = list(d.get("hotspots") or [])
            self.profiler_report = dict(d.get("profiler_report") or {})
            self.runtime_context = dict(d.get("runtime_context") or {})
            self.consecutive_gpu_no_gain = int(d.get("consecutive_gpu_no_gain") or 0)
            self.gpu_lock_live["gpu_busy_total_s"] = float((d.get("gpu_lock") or {}).get("gpu_busy_total_s") or 0.0)
            previous_scheduler = (d.get("gpu_lock") or {}).get("scheduler") or {}
            if isinstance(previous_scheduler, dict):
                self.restored_service_costs = {
                    str(k): v for k, v in (previous_scheduler.get("observed_service_sec") or {}).items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
                self.restored_service_cost_samples = {
                    str(k): int(v) for k, v in (previous_scheduler.get("observed_service_sample_n") or {}).items()
                    if isinstance(v, int) and not isinstance(v, bool) and v >= 0
                }
            self.accepted_ledger = [AttemptRecord(**a) for a in (d.get("accepted_ledger") or [])]
            self.rejected_ledger = [AttemptRecord(**r) for r in (d.get("rejected_recent") or [])]
            all_seqs = [x.seq_id for x in self.accepted_ledger + self.rejected_ledger]
            self._seq = max(all_seqs) if all_seqs else 0
            for a in self.accepted_ledger:
                self._seen_fingerprints[a.fingerprint] = f"already accepted in #{a.seq_id}"
            for r in self.rejected_ledger:
                if not any(x in r.reject_reason for x in ("Cold-restart rate gate", "Connection refused", "timed out", "System stopped:", "Scheduler error:")):
                    self._seen_fingerprints[r.fingerprint] = f"already rejected in #{r.seq_id}: {r.reject_reason[:80]}"
            for ag in (d.get("agents") or []):
                aid = str(ag.get("agent_id") or "")
                if aid:
                    self.agent_live[aid] = dict(ag)
            self.run_spec = d.get("run_spec") or None
            self.slo = d.get("slo") if d.get("slo") is not None else (self.run_spec or {}).get("slo")
            self.gates = d.get("gates") if d.get("gates") is not None else (self.run_spec or {}).get("gates")
            self.operating_point = d.get("operating_point") or None
            self.stage_report = d.get("stage_report") or None
            self.invalid_ledger = [AttemptRecord(**x) for x in (d.get("invalid_ledger") or [])]
            self.invalid_retries = {str(k): int(v) for k, v in (d.get("invalid_retries") or {}).items()}
            self.reserve_ledger = [AttemptRecord(**x) for x in (d.get("reserve_ledger") or [])]
            self.reserve_count = int(d.get("reserve_count") or len(self.reserve_ledger))
            self.isolated_ledger = [AttemptRecord(**x) for x in (d.get("isolated_ledger") or [])]
            for item in self.isolated_ledger:
                self._seen_fingerprints[item.fingerprint] = f"pending diagnosis in #{item.seq_id}"
            for item in self.isolated_ledger + self.invalid_ledger + self.reserve_ledger:
                self._seq = max(self._seq, item.seq_id)
            # Older shadow builds put PriorityRecord into eval_telemetry.  Scrub
            # it from restored in-memory ledgers so it cannot re-enter prompts.
            for ledger in (self.accepted_ledger, self.rejected_ledger, self.reserve_ledger,
                           self.invalid_ledger, self.isolated_ledger):
                for record in ledger:
                    telemetry = record.eval_telemetry
                    if not isinstance(telemetry, dict):
                        continue
                    telemetry.pop("priority_record", None)
                    trial_record = telemetry.get("trial_record")
                    if isinstance(trial_record, dict):
                        trial_record.pop("priority_record", None)
            self._restore_priority_attempt_history()
            self.error_count = int(d.get("error_count") or 0)
            self.drift_pct_record = list(d.get("drift_pct_record") or [])
            self.drift_alarm = bool(d.get("drift_alarm"))
            self.promotion_blocked = bool(d.get("promotion_blocked"))
            self.frozen_launch_keys = list(d.get("frozen_launch_keys") or [])
            self._drift_backstop_counter = int(d.get("drift_backstop_counter") or 0)
            self._persist_unlocked()
            return self.baseline_tok_s > 0

    def _restore_priority_attempt_history(self) -> None:
        """Rebuild the complete priority sample from the append-only journal.

        shared_board.json keeps only recent display windows, so using it for
        probability estimates would change scores after every restart.  Read
        every attempt record instead, deduplicated by seq_id.  If the journal is
        missing or malformed, mark the history incomplete rather than silently
        mixing a partial window with calibration data.
        """
        fallback = {}
        for name in ("accepted_ledger", "rejected_ledger", "reserve_ledger",
                     "invalid_ledger", "isolated_ledger"):
            for record in getattr(self, name, []) or []:
                fallback[record.seq_id] = record
        path = self.run_dir / "attempts.jsonl"
        if not path.is_file():
            self.priority_attempt_history = [fallback[k] for k in sorted(fallback)]
            self.priority_history_complete = not bool(fallback)
            return
        seen = {}
        complete = True
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    payload = row.get("attempt") if isinstance(row, dict) else None
                    if not isinstance(payload, dict):
                        complete = False
                        continue
                    record = AttemptRecord(**payload)
                except (ValueError, TypeError):
                    complete = False
                    continue
                seen[record.seq_id] = record
        except OSError:
            complete = False
        for seq_id, record in fallback.items():
            if seq_id not in seen:
                complete = False
                seen[seq_id] = record
        self.priority_attempt_history = [seen[k] for k in sorted(seen)]
        self.priority_history_complete = complete
        if seen:
            self._seq = max(self._seq, max(seen))

    def set_environment_metadata(
        self,
        cli_schema: Dict[str, Dict[str, Any]],
        accelerator_profile: Dict[str, Any],
        model_introspection: Dict[str, Any],
        weight_resident_only: bool = False,
        profiler_report: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            self.cli_schema = dict(cli_schema or {})
            self.accelerator_profile = dict(accelerator_profile or {})
            self.model_introspection = dict(model_introspection or {})
            self.weight_resident_only = bool(weight_resident_only)
            if profiler_report is not None:
                self.profiler_report = dict(profiler_report)

    # ------------------------------------------------------------------
    # 红藤 3.0 frozen RunSpec / OperatingPoint / stage state
    # ------------------------------------------------------------------

    def set_run_spec(self, spec: Dict[str, Any]) -> None:
        """Validate and freeze the RunSpec.  There is deliberately no agent-facing mutator."""
        from redrsi_serve.run_spec import validate_run_spec
        validate_run_spec(spec)
        with self._lock:
            self.run_spec = copy.deepcopy(spec)
            self.slo = copy.deepcopy(spec.get("slo"))
            self.gates = copy.deepcopy(spec.get("gates"))
            try:
                (self.run_dir / "run_spec.json").write_text(
                    json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except OSError:
                pass
            self._persist_unlocked()

    def set_operating_point(self, operating_point: Optional[Dict[str, Any]]) -> None:
        with self._lock:
            self.operating_point = copy.deepcopy(operating_point) if operating_point else None
            if self.operating_point is not None:
                if self.operating_point.get("created_ts") is None:
                    self.operating_point["created_ts"] = round(time.time(), 2)
                # Keep native speed probes, display and the gate on the same calibrated revision.
                if (self.operating_point.get("last_drift_retest_ts")
                        and self.operating_point.get("champion_commit") == self.current_commit):
                    snapshot = self.operating_point["champion_snapshot"]
                    self.current_best_ms = round(snapshot["drain_ms"], 2)
                    if snapshot.get("output_tok_s") is not None:
                        self.current_best_tok_s = round(snapshot["output_tok_s"], 2)
                self._write_operating_point_unlocked()
            self._persist_unlocked()

    def _write_operating_point_unlocked(self) -> None:
        path = self.run_dir / "operating_point.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.operating_point, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    def set_stage_report(self, report: Optional[Dict[str, Any]]) -> None:
        with self._lock:
            self.stage_report = copy.deepcopy(report) if report else None
            if report:
                path = self.run_dir / "stage_report.json"
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp.replace(path)
            self._persist_unlocked()

    def request_drift_retest(self, reason: str) -> None:
        with self._lock:
            if not self.drift_retest_requested:
                self.drift_retest_requested = str(reason or "drift_retest")[:160]

    def consume_drift_retest_request(self) -> str:
        with self._lock:
            reason = self.drift_retest_requested
            self.drift_retest_requested = ""
            return reason

    def record_drift_retest(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self.drift_pct_record.append(copy.deepcopy(record))
            try:
                if record.get("drift_pct") is not None and record.get("drift_threshold") is not None:
                    if float(record["drift_pct"]) > float(record["drift_threshold"]):
                        self.drift_alarm = True
                if record.get("verdict") in ("calibrated", "alarm", "invalid"):
                    self.drift_alarm = self.drift_alarm or record.get("verdict") == "alarm"
            except (TypeError, ValueError):
                pass
            self._persist_unlocked()

    def _advance_drift_backstop_counter(self, step: int = 1) -> int:
        with self._lock:
            self._drift_backstop_counter += max(0, int(step))
            return self._drift_backstop_counter

    def reset_drift_backstop_counter(self) -> None:
        with self._lock:
            self._drift_backstop_counter = 0

    def operating_point_summary(self) -> Dict[str, Any]:
        """The EvidencePack view (viol / drain_target_ms / watermark margin)."""
        op = self.operating_point or {}
        champ = op.get("champion_snapshot") or {}
        try:
            from redrsi_serve.run_spec import compute_watermark
            wm = compute_watermark(champ, op.get("effective_slo") or {})
        except Exception:
            wm = {}
        return {
            "viol": op.get("champion_viol"),
            "drain_target_ms": op.get("drain_target_ms"),
            "watermark_margin_pct": wm.get("watermark_margin_pct"),
            "violations": wm.get("violations") or [],
            "effective_slo": copy.deepcopy(op.get("effective_slo") or {}),
            "g": op.get("g"), "eps": op.get("eps"),
            **{k: op[k] for k in ("adaptive_repeats", "noise_band_pct", "benchmark_timeout_factor",
                                  "best_validated_ms") if k in op},
            "drift_threshold": op.get("drift_threshold"), "n_repeats": op.get("n_repeats"),
            "cv_req": op.get("cv_req"), "cv_run": op.get("cv_run"),
            "client_concurrency": op.get("client_concurrency"),
            "admission_per_replica": op.get("admission_per_replica"),
            "requests": op.get("requests"),
            "serving_width": op.get("serving_width"),
            "baseline_qps_per_card": op.get("baseline_qps_per_card"),
            "qps_per_card_min": (op.get("effective_slo") or {}).get("qps_per_card_min"),
            "champion_snapshot": copy.deepcopy(champ),
            "champion_all_feasible": op.get("champion_all_feasible"),
            "champion_commit": op.get("champion_commit"),
            "champion_confirmed": bool(op.get("champion_confirmed", True)),
            "explore_best": copy.deepcopy(op.get("explore_best")),
            "recent_reserves": [
                {"scope": r.target_scope, "reason": r.reject_reason[:160],
                 "git_ref": (r.eval_telemetry or {}).get("explore_ref")}
                for r in self.reserve_ledger[-3:]
            ],
        }

    def update_profiler_report(self, profiler_report: Dict[str, Any]) -> None:

        with self._lock:
            self.profiler_report = dict(profiler_report or {})
            if profiler_report.get("hotspots"):
                self.hotspots = list(profiler_report["hotspots"])
            self._persist_unlocked()

    def update_runtime_context(self, effective_launch: Dict[str, Any], cold_start_sec: float, resident_buffer_rows=None, execution_capabilities=None) -> None:
        with self._lock:
            self.runtime_context = {"effective_launch": effective_launch, "observed_cold_start_sec": cold_start_sec,
                                    "resident_buffer_rows": resident_buffer_rows or {},
                                    "execution_capabilities":execution_capabilities or {}}
            self._persist_unlocked()

    def record_fleet_event(self, op: str, agent_id: str, role: str, reason: str = "") -> None:
        with self._lock:
            self.fleet_events.append({
                "ts": round(time.time(), 2),
                "op": op,
                "agent_id": agent_id,
                "role": role,
                "reason": reason[:160],
            })
            if op == "remove":
                self.agent_live.pop(agent_id, None)
                stale_claims = [k for k, c in self.in_flight_claims.items() if c.agent_id == agent_id]
                for k in stale_claims:
                    self.in_flight_claims.pop(k, None)
            self._persist_unlocked()

    def set_cli_schema(self, schema: Dict[str, Dict[str, Any]]) -> None:
        with self._lock:
            self.cli_schema = dict(schema)

    def set_baseline(
        self,
        commit_sha: str,
        latency_ms: float,
        output_tok_s: float,
        launch_cfg: Dict[str, Any],
        roofline_info: Dict[str, Any],
        hotspots: Optional[List[Dict[str, Any]]] = None,
        probe_ms: float = 0.0,
        topology_summary: str = "",
    ) -> None:
        with self._lock:
            self.base_commit = commit_sha
            self.current_commit = commit_sha
            self.baseline_ms = round(latency_ms, 2)
            self.baseline_tok_s = round(output_tok_s, 2)
            self.current_best_ms = round(latency_ms, 2)
            self.current_best_tok_s = round(output_tok_s, 2)
            if probe_ms > 0:
                self.best_probe_ms = round(probe_ms, 2)
            if topology_summary:
                self.topology_summary = topology_summary
            self.current_launch = dict(launch_cfg)
            self.roofline = dict(roofline_info)
            if hotspots is not None:
                self.hotspots = list(hotspots)
            self.status = "running"
            self._persist_unlocked()

    def update_hotspots_and_roofline(
        self,
        hotspots: List[Dict[str, Any]],
        roofline_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._lock:
            if hotspots:
                self.hotspots = list(hotspots)
            if roofline_info:
                self.roofline = dict(roofline_info)
            self._persist_unlocked()

    def update_deepseek_telemetry(self, info: Dict[str, Any]) -> None:
        with self._lock:
            self.deepseek_live.update(info)
            self._persist_unlocked()

    def update_agent_status(
        self,
        agent_id: str,
        role: str,
        state: str,
        detail: str = "",
        target: str = "",
        llm_tok_s: Optional[float] = None,
        think_sec: Optional[float] = None,
        skills: Optional[List[str]] = None,
        kb_hits: Optional[int] = None,
        hot_plugged: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if getattr(self,'_shutdown_complete',False):
                state='stopped'
                detail=self.stop_reason or 'Controller shutdown completed'
                target=''
            prev = self.agent_live.get(agent_id) or {"submissions": 0, "accepts": 0}
            think_cnt = int(prev.get("think_count") or 0)
            avg_t = float(prev.get("avg_think_sec") or 0.0)
            if think_sec is not None and think_sec > 0:
                think_cnt += 1
                avg_t = round(((avg_t * (think_cnt - 1)) + think_sec) / think_cnt, 2)
            self.agent_live[agent_id] = {
                **prev,
                "agent_id": agent_id,
                "role": role,
                "state": state,
                "detail": detail[:160],
                "target": target,
                "updated_ts": round(time.time(), 2),
                "submissions": int(prev.get("submissions") or 0),
                "accepts": int(prev.get("accepts") or 0),
                "llm_tok_s": round(llm_tok_s, 1) if llm_tok_s is not None else float(prev.get("llm_tok_s") or 0.0),
                "last_think_sec": round(think_sec, 2) if think_sec is not None else float(prev.get("last_think_sec") or 0.0),
                "avg_think_sec": avg_t,
                "think_count": think_cnt,
                "skills": skills if skills is not None else list(prev.get("skills") or []),
                "kb_hits": kb_hits if kb_hits is not None else int(prev.get("kb_hits") or 0),
                "hot_plugged": hot_plugged if hot_plugged is not None else bool(prev.get("hot_plugged", False)),
            }
            self._persist_unlocked()

    def record_agent_token_usage(self, agent_id: str, prompt_tokens: int, completion_tokens: int) -> None:
        if not agent_id:
            return
        with self._lock:
            ag = self.agent_live.setdefault(agent_id, {"agent_id": agent_id})
            ag["prompt_tokens"] = int(ag.get("prompt_tokens") or 0) + int(prompt_tokens or 0)
            ag["completion_tokens"] = int(ag.get("completion_tokens") or 0) + int(completion_tokens or 0)
            ag["total_tokens"] = ag["prompt_tokens"] + ag["completion_tokens"]
            ag["llm_calls"] = int(ag.get("llm_calls") or 0) + 1

    def set_gpu_lock_state(
        self,
        locked: bool,
        holder: str = "",
        stage: str = "idle",
        target_scope: str = "",
        ready_queue_depth: Optional[int] = None,
        add_busy_s: float = 0.0,
    ) -> None:
        with self._lock:
            same_owner = bool(locked and self.gpu_lock_live.get("locked") and self.gpu_lock_live.get("holder") == holder)
            self.gpu_lock_live["locked"] = locked
            self.gpu_lock_live["holder"] = holder
            self.gpu_lock_live["stage"] = stage
            self.gpu_lock_live["target_scope"] = target_scope
            if not same_owner:
                self.gpu_lock_live["since_ts"] = round(time.time(), 2) if locked else 0.0
            if ready_queue_depth is not None:
                self.gpu_lock_live["ready_queue_depth"] = int(ready_queue_depth)
            if add_busy_s > 0:
                self.gpu_lock_live["gpu_busy_total_s"] = round(
                    float(self.gpu_lock_live.get("gpu_busy_total_s") or 0.0) + add_busy_s, 2
                )
            self._persist_unlocked()

    def update_scheduler_state(self, state: Dict[str, Any]) -> None:
        """Queue telemetry must not overwrite the active transaction's lock owner."""
        with self._lock:
            self.gpu_lock_live['scheduler'] = dict(state)
            self.gpu_lock_live['ready_queue_depth'] = len(state.get('ready', []))
            self._persist_unlocked()

    def try_claim(self, agent_id: str, role: str, target_scope: str, hypothesis: str = "", ttl_s: float = 240.0) -> bool:
        now = time.time()
        with self._lock:
            expired = [k for k, c in self.in_flight_claims.items() if c.expires_at <= now]
            for k in expired:
                self.in_flight_claims.pop(k, None)
            existing = self.in_flight_claims.get(target_scope)
            if existing and existing.agent_id != agent_id:
                return False
            self.in_flight_claims[target_scope] = ActiveClaim(
                agent_id=agent_id,
                role=role,
                target_scope=target_scope,
                hypothesis=hypothesis[:140],
                claimed_at=now,
                expires_at=now + ttl_s,
            )
            self._persist_unlocked()
            return True

    def release_claim(self, agent_id: str, target_scope: str) -> None:
        with self._lock:
            cur = self.in_flight_claims.get(target_scope)
            if cur and cur.agent_id == agent_id:
                self.in_flight_claims.pop(target_scope, None)
                self._persist_unlocked()

    def check_duplicate(self, req: PatchRequest) -> Optional[str]:
        fp = req.normalized_fingerprint()
        with self._lock:
            return self._seen_fingerprints.get(fp)

    def record_attempt(
        self,
        req: PatchRequest,
        *,
        accepted: bool,
        apply_mode: str,
        after_ms: Optional[float] = None,
        after_tok_s: Optional[float] = None,
        byte_exact_passed: bool = False,
        unit_test_passed: bool = True,
        gpu_eval_sec: float = 0.0,
        reject_reason: str = "",
        git_commit: str = "",
        updated_launch: Optional[Dict[str, Any]] = None,
        eval_telemetry: Optional[Dict[str, Any]] = None,
        trial_status: Optional[str] = None,
        decision: Optional[str] = None,
        trial_record: Optional[Dict[str, Any]] = None,
    ) -> AttemptRecord:
        with self._lock:
            # Keep manual replay and the scheduler on the same instrumentation ledger.
            status = trial_status or (eval_telemetry or {}).get("trial_status")
            if status == "INVALID":
                tel = dict(eval_telemetry or {})
                if trial_record is not None:
                    tel["trial_record"] = trial_record
                return self.record_invalid_attempt(req, apply_mode=apply_mode, reject_reason=reject_reason,
                                                   eval_telemetry=tel, gpu_eval_sec=gpu_eval_sec)
            self._seq += 1
            before_ms = self.current_best_ms
            before_tok = self.current_best_tok_s
            speedup_pct = 0.0
            if after_tok_s and before_tok > 0:
                speedup_pct = round(((after_tok_s - before_tok) / before_tok) * 100.0, 2)
            elif after_ms and after_ms > 0 and before_ms > 0:
                speedup_pct = round(((before_ms - after_ms) / before_ms) * 100.0, 2)

            fp = req.normalized_fingerprint()
            tel_dict = dict(eval_telemetry or {})
            resolved_status = str(trial_status or tel_dict.get("trial_status") or "")
            resolved_decision = str(decision or tel_dict.get("decision") or "")
            rec = AttemptRecord(
                seq_id=self._seq,
                req_id=req.req_id,
                agent_id=req.agent_id,
                role=req.role,
                target_scope=req.target_scope,
                fingerprint=fp,
                hypothesis=_clean_hypothesis_text(req.hypothesis, max_chars=1200),
                accepted=accepted,
                apply_mode=apply_mode,
                before_ms=before_ms,
                after_ms=round(after_ms, 2) if after_ms is not None else None,
                before_tok_s=before_tok,
                after_tok_s=round(after_tok_s, 2) if after_tok_s is not None else None,
                speedup_pct=speedup_pct,
                byte_exact_passed=byte_exact_passed,
                unit_test_passed=unit_test_passed,
                gpu_eval_sec=round(gpu_eval_sec, 2),
                reject_reason=reject_reason[:260],
                git_commit=git_commit,
                eval_telemetry=tel_dict,
                status=resolved_status,
                decision=resolved_decision,
                trial_id=str(tel_dict.get("trial_id") or f"trial-{self._seq}"),
            )
            ag_info = self.agent_live.setdefault(
                req.agent_id,
                {
                    "agent_id": req.agent_id,
                    "role": req.role,
                    "state": "idle",
                    "detail": "",
                    "target": "",
                    "submissions": 0,
                    "gpu_evals": 0,
                    "accepts": 0,
                    "consecutive_rejects": 0,
                    "dead_path_hits": 0,
                },
            )
            is_transient = (not accepted) and (
                any(
                    tok in rec.reject_reason
                    for tok in (
                        "Cold-restart rate gate",
                        "unrecognized arguments: ----",
                        "System stopped:",
                        "Scheduler error:",
                    )
                )
                or (
                    apply_mode == "precheck_reject"
                    and any(tok in rec.reject_reason for tok in ("Connection refused", "timed out"))
                )
            )
            if not is_transient and resolved_status != "ISOLATE":
                ag_info["submissions"] = int(ag_info.get("submissions") or 0) + 1
                if apply_mode != "precheck_reject":
                    ag_info["gpu_evals"] = int(ag_info.get("gpu_evals") or 0) + 1
            if tel_dict.get("dead_code_warning"):
                ag_info["dead_path_hits"] = int(ag_info.get("dead_path_hits") or 0) + 1

            reserve = (not accepted) and resolved_decision.upper() == "RESERVE"
            # ERROR is candidate-attributable and excluded from the no-adopt stopping count;
            # only a valid, complete, comparable no-improvement counts toward max_no_adopt.
            if resolved_status:
                # New-design statuses: a completed, valid, comparable MEASURED no-gain
                # (including an exploration reserve) or a matched TIMEOUT budget
                # rejection counts toward max_no_adopt.  Screening-only / ERROR /
                # INVALID / ISOLATE never do.
                measured_no_gain = (
                    resolved_status.upper() == "MEASURED"
                    and resolved_decision.upper() in ("REJECT", "RESERVE")
                )
                # A matched full-window TIMEOUT is a policy rejection: it did
                # not reproduce within the frozen time budget and is already
                # recorded in the rejected ledger.  It is not an INVALID retry
                # (no complete evidence to retry) or an instrument ERROR.
                timeout_reject = (
                    resolved_status.upper() == "TIMEOUT"
                    and resolved_decision.upper() == "REJECT"
                )
                counts_no_gain = (
                    (measured_no_gain or timeout_reject)
                    and apply_mode != "precheck_reject"
                    and not is_transient
                )
            else:
                # Legacy flow without a RunSpec/TrialRecord: preserve original counting.
                counts_no_gain = apply_mode != "precheck_reject" and not is_transient
            if accepted and after_ms is not None and after_tok_s is not None:
                self.current_best_ms = round(after_ms, 2)
                self.current_best_tok_s = round(after_tok_s, 2)
                if git_commit:
                    self.current_commit = git_commit
                if updated_launch is not None:
                    self.current_launch = dict(updated_launch)
                self.accepted_ledger.append(rec)
                self._seen_fingerprints[fp] = f"already accepted in #{rec.seq_id}"
                self.consecutive_gpu_no_gain = 0
                ag_info["accepts"] = int(ag_info.get("accepts") or 0) + 1
                ag_info["consecutive_rejects"] = 0
                # Champion follows every ADOPT (§4.4.7); preserve its evidence
                # tier so a provisional adaptive result is not mistaken for a
                # fully confirmed adoption. The entry snapshot stays untouched.
                if self.operating_point is not None and isinstance(tel_dict.get("champion_measurement"), dict):
                    from redrsi_serve.run_spec import update_champion
                    trial_record = tel_dict.get("trial_record") or {}
                    update_champion(
                        self.operating_point,
                        tel_dict["champion_measurement"],
                        commit=git_commit,
                        confirmed=bool(trial_record.get("confirmed", True)),
                    )
                    self._write_operating_point_unlocked()
            elif resolved_status == "ISOLATE":
                # Hold this fingerprint for diagnosis without penalizing the expert,
                # spending an INVALID retry, or blocking unrelated work.
                self.isolated_ledger.append(rec)
                self._seen_fingerprints[fp] = f"pending diagnosis in #{rec.seq_id}"
            elif reserve:
                self.reserve_ledger.append(rec)
                self.reserve_count += 1
                if not is_transient and apply_mode != "precheck_reject":
                    ag_info["reserves"] = int(ag_info.get("reserves") or 0) + 1
                if (self.operating_point is not None and git_commit
                        and isinstance(tel_dict.get("explore_measurement"), dict)
                        and tel_dict.get("explore_ref")):
                    from redrsi_serve.run_spec import update_exploration_best
                    update_exploration_best(
                        self.operating_point, tel_dict["explore_measurement"], commit=git_commit,
                        change_digest=fp, git_ref=tel_dict["explore_ref"],
                    )
                    self._write_operating_point_unlocked()
                # A reserve costs a completed trial but carries no negative agent feedback.
                if counts_no_gain:
                    self.consecutive_gpu_no_gain += 1
            else:
                self.rejected_ledger.append(rec)
                if resolved_status.upper() == "ERROR":
                    self.error_count += 1
                if not is_transient:
                    self._seen_fingerprints[fp] = f"already rejected in #{rec.seq_id}: {rec.reject_reason[:80]}"
                if counts_no_gain:
                    self.consecutive_gpu_no_gain += 1
                    ag_info["consecutive_rejects"] = int(ag_info.get("consecutive_rejects") or 0) + 1
            scored = int(ag_info.get("gpu_evals") or ag_info.get("submissions") or 0)
            scored -= int(ag_info.get("reserves") or 0)
            ag_info["win_rate_pct"] = round(100.0 * int(ag_info.get("accepts") or 0) / max(1, scored), 1)

            # Preserve every outcome, including failures beyond the TUI's last-30 window.
            with (self.run_dir / "attempts.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps({"attempt": dataclasses.asdict(rec), "request": dataclasses.asdict(req)}, ensure_ascii=False) + "\n")
            self.priority_attempt_history.append(rec)
            self._append_trial_record_unlocked(rec, trial_record or tel_dict.get("trial_record"))

            self._evaluate_stopping_unlocked()
            self._persist_unlocked()
            return rec

    def _append_trial_record_unlocked(self, rec: AttemptRecord, trial_record: Optional[Dict[str, Any]]) -> None:
        """Append the Appendix A.3 TrialRecord view next to the attempt journal."""
        if not isinstance(trial_record, dict):
            return
        try:
            row = dict(trial_record)
            if self.operating_point and "benchmark_policy" in self.operating_point:
                row["benchmark_policy"] = self.operating_point["benchmark_policy"]
            row.setdefault("seq_id", rec.seq_id)
            row.setdefault("trial_id", rec.trial_id or f"trial-{rec.seq_id}")
            row.setdefault("decision", rec.decision)
            row.setdefault("accepted", rec.accepted)
            with (self.run_dir / "trial_records.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def record_invalid_attempt(
        self,
        req: PatchRequest,
        *,
        apply_mode: str,
        reject_reason: str,
        eval_telemetry: Optional[Dict[str, Any]] = None,
        gpu_eval_sec: float = 0.0,
        retry_key: str = "",
    ) -> AttemptRecord:
        """Record an INVALID (instrument-side) measurement.

        It never enters rejected_ledger / no_adopt / expert negative feedback and never earns
        a gain; it consumes only the per-candidate-and-work-point INVALID retry budget (§4.4.5).
        """
        with self._lock:
            self._seq += 1
            tel_dict = dict(eval_telemetry or {})
            tel_dict.setdefault("trial_status", "INVALID")
            tel_dict.setdefault("decision", "INVALID")
            rec = AttemptRecord(
                seq_id=self._seq, req_id=req.req_id, agent_id=req.agent_id, role=req.role,
                target_scope=req.target_scope, fingerprint=req.normalized_fingerprint(),
                hypothesis=_clean_hypothesis_text(req.hypothesis, max_chars=1200),
                accepted=False, apply_mode=apply_mode,
                before_ms=self.current_best_ms, after_ms=None,
                before_tok_s=self.current_best_tok_s, after_tok_s=None,
                speedup_pct=0.0, byte_exact_passed=False, unit_test_passed=True,
                gpu_eval_sec=round(gpu_eval_sec, 2), reject_reason=reject_reason[:260],
                eval_telemetry=tel_dict, status="INVALID", decision="INVALID",
                trial_id=str(tel_dict.get("trial_id") or f"trial-{self._seq}"),
            )
            self.invalid_ledger.append(rec)
            op = self.operating_point or {}
            key = retry_key or (
                f"{rec.fingerprint}|c={op.get('client_concurrency')}|w={op.get('serving_width')}"
            )
            retry_count = int(self.invalid_retries.get(key) or 0) + 1
            self.invalid_retries[key] = retry_count
            rec.eval_telemetry["retry_count"] = retry_count
            budget = int(((self.run_spec or {}).get("budget") or {}).get("max_invalid_retries", 2))
            if retry_count > budget:
                self.promotion_blocked = True
                self.status = "stopped_invalid_budget"
                self.stop_reason = (
                    f"INVALID retry budget exhausted for candidate {rec.fingerprint} at this operating point "
                    f"({retry_count - 1} retries): {reject_reason[:200]} | checkpoint={self.run_dir / 'shared_board.json'}"
                )
            with (self.run_dir / "attempts.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps({"attempt": dataclasses.asdict(rec), "request": dataclasses.asdict(req)}, ensure_ascii=False) + "\n")
            self.priority_attempt_history.append(rec)
            self._append_trial_record_unlocked(rec, tel_dict.get("trial_record"))
            self._persist_unlocked()
            return rec

    def current_sol_ratio(self) -> float:
        with self._lock:
            sol_ms = float(self.roofline.get("total_sol_ms") or 0.0)
            if sol_ms <= 0 or self.current_best_ms <= 0:
                return 0.0
            return min(0.999, round(sol_ms / self.current_best_ms, 4))

    def should_stop(self) -> Tuple[bool, str]:
        with self._lock:
            if self.status.startswith("stopped_"):
                return True, self.stop_reason
            return False, ""

    def request_budget_stop(self, reason: str = "Budget exhausted") -> None:
        """Wall-clock budget exhaustion is its own stop class and never implies convergence."""
        with self._lock:
            self.status = "stopped_budget"
            self.stop_reason = f"budget_exhausted: {reason}" if not str(reason).startswith("budget_exhausted") else str(reason)
            self._persist_unlocked()

    def request_manual_stop(self, reason: str = "Manual stop requested") -> None:
        with self._lock:
            self.status = "stopped_manual"
            self.stop_reason = reason
            self._persist_unlocked()

    def request_failure(self, reason: str) -> None:
        with self._lock:
            self.status = "stopped_error"
            self.stop_reason = reason
            self._persist_unlocked()

    def finalize_shutdown(self) -> None:
        """Late agent replies must not make a stopped controller look active."""
        with self._lock:
            self._shutdown_complete=True
            for agent in self.agent_live.values():
                agent.update(state='stopped',detail=self.stop_reason or 'Controller shutdown completed',
                             target='',updated_ts=round(time.time(),2))
            self._persist_unlocked()

    def _evaluate_stopping_unlocked(self) -> None:
        if self.status != "running":
            return
        sol_ms = float(self.roofline.get("total_sol_ms") or 0.0)
        raw_sol_ratio = (sol_ms / self.current_best_ms) if (sol_ms > 0 and self.current_best_ms > 0) else 0.0
        sol_ratio = self.current_sol_ratio()
        # Do not auto-stop on `stopped_roofline` if multi-replica DP or speculative decoding
        # shifted throughput >15% past the initial static single-stream SOL estimate (`raw_sol_ratio > 1.15`).
        if self.sol_stop_ratio > 0 and sol_ratio >= self.sol_stop_ratio and raw_sol_ratio <= 1.15 and len(self.accepted_ledger) >= 1:
            self.status = "stopped_roofline"
            self.stop_reason = (
                f"Reached {sol_ratio * 100:.1f}% of Hardware Speed-of-Light Roofline "
                f"(best={self.current_best_ms:.1f}ms vs SOL={self.roofline.get('total_sol_ms')}ms)"
            )
            return
        if self.max_consecutive_no_gain > 0 and self.consecutive_gpu_no_gain >= self.max_consecutive_no_gain:
            self.status = "stopped_converged"
            self.stop_reason = (
                f"Marginal gain converged across all specialized layers after {self.consecutive_gpu_no_gain} "
                f"consecutive accelerator evaluations (SOL={sol_ratio * 100:.1f}%)"
            )

    def bare_snapshot_for_direct_goal(self, engine_dir: pathlib.Path) -> Dict[str, Any]:
        """Zero-leakage snapshot for Direct-Goal baseline: strictly excludes RedRSI-Serve profiling,
        stage waterfall, roofline/SOL bounds, hotspots, Python hotpaths, CLI schema whitelists, and hot-resident keys.
        """
        with self._lock:
            out: Dict[str, Any] = {
                "model_name": self.model_name,
                "gpu_name": self.gpu_name,
                "topology_summary": self.topology_summary,
                "engine_dir": str(engine_dir),
                "current_launch": dict(self.current_launch),
                "baseline_tok_s": self.baseline_tok_s,
                "current_best_tok_s": self.current_best_tok_s,
            }
            protocol = self.run_dir / "search_protocol.json"
            if protocol.is_file():
                try:
                    p = json.loads(protocol.read_text(encoding="utf-8"))
                    out["search_elapsed_sec"] = round(max(0.0, time.time() - float(p.get("search_started_ts") or time.time())), 1)
                    out["search_budget_minutes"] = p.get("search_budget_minutes")
                except Exception:
                    pass
            return out

    def snapshot_for_agent(self, requesting_role: str) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            expired = [k for k, c in self.in_flight_claims.items() if c.expires_at <= now]
            for k in expired:
                self.in_flight_claims.pop(k, None)
            total_gain = (
                round(((self.current_best_tok_s - self.baseline_tok_s) / self.baseline_tok_s) * 100.0, 2)
                if self.baseline_tok_s > 0
                else 0.0
            )
            allowed_keys = allowed_launch_keys_for_role(
                requesting_role,
                self.cli_schema,
                weight_resident_only=self.weight_resident_only,
                engine_internal_only=self.engine_internal_only,
            )
            hot_keys = [k for k in allowed_keys if k in HOT_RESIDENT_KEY_NAMES]
            if self.runtime_context.get("execution_capabilities", {}).get("hot_update") is False:
                hot_keys = []
            cold_keys = [k for k in allowed_keys if k not in hot_keys]
            all_py_hot = list((self.profiler_report or {}).get("live_python_hotpaths") or [])
            if requesting_role == "global_coordinator":
                role_py_hot = all_py_hot[:24]
            else:
                role_py_hot = [
                    hp for hp in all_py_hot
                    if any(_glob_matches(str(hp.get("file_path") or ""), g) for g in (ROLE_WRITE_ACLS.get(requesting_role, {}).get("allowed_file_globs") or []))
                ][:14]
            snap_out: Dict[str, Any] = {
                "model_name": self.model_name,
                "gpu_name": self.gpu_name,
                "tp_size": self.tp_size,
                "topology_summary": self.topology_summary,
                "is_disaggregated_1p1d": "1P1D" in self.topology_summary,
                "accelerator_profile": dict(self.accelerator_profile),
                "model_arch_summary": dict(self.model_introspection.get("arch_summary") or {}),
                "base_commit": self.base_commit,
                "current_commit": self.current_commit,
                "baseline_ms": self.baseline_ms,
                "baseline_tok_s": self.baseline_tok_s,
                "current_best_ms": self.current_best_ms,
                "current_best_tok_s": self.current_best_tok_s,
                "best_probe_ms": self.best_probe_ms,
                "cumulative_speedup_pct": total_gain,
                "sol_ratio_pct": round(self.current_sol_ratio() * 100.0, 2),
                "roofline": dict(self.roofline),
                "stage_waterfall": dict((self.profiler_report or {}).get("stage_waterfall") or {}),
                "current_launch": dict(self.current_launch),
                "runtime_context": {
                    "effective_launch": {stage: {k:v for k,v in values.items() if k in allowed_keys}
                                         for stage,values in self.runtime_context.get("effective_launch", {}).items()},
                    "observed_cold_start_sec": self.runtime_context.get("observed_cold_start_sec"),
                    "resident_buffer_rows": self.runtime_context.get("resident_buffer_rows", {}),
                    "execution_capabilities":self.runtime_context.get("execution_capabilities", {}),
                    "gpu_queue": dict(self.gpu_lock_live),
                    "hardware_utilization": self.hardware_utilization_snapshot(),
                },
                "hotspots": list(self.hotspots[:16]),
                "workload_observation":self.profiler_report.get("full_workload_observation"),
                "profile_status":{key:self.profiler_report.get(key) for key in
                    ('capture_status','profile_error','profile_cleanup','profile_cleanup_error','scope','source_commit',
                     'profile_basis','profile_requests','profile_input_tokens','profile_output_tokens','profile_workload_scope')
                    if key in self.profiler_report},
                "profile_evidence_ready": bool(
                    (self.profiler_report or {}).get("profile_basis") == "full_shape"
                    and not (self.profiler_report or {}).get("profile_error")
                    and (self.profiler_report or {}).get("capture_status") != "no_device_events"
                    and not (self.profiler_report or {}).get("profile_stop_error")
                    and not (self.profiler_report or {}).get("profile_export_error")
                    and not ((self.profiler_report or {}).get("stage_waterfall") or {}).get("profile_error")
                    and (self.profiler_report or {}).get("source_commit")
                    and str((self.profiler_report or {}).get("source_commit")) == self.current_commit
                ),
                "profiler_verified_python_hotpaths": role_py_hot,
                "in_flight_claims": [dataclasses.asdict(c) for c in self.in_flight_claims.values()],
                "accepted_optimizations": [dataclasses.asdict(a) for a in self.accepted_ledger[-15:]],
                "rejected_blacklist": [
                    {
                        "seq_id": r.seq_id,
                        "role": r.role,
                        "target_scope": r.target_scope,
                        "hypothesis": r.hypothesis,
                        "reject_reason": r.reject_reason,
                        "rebound_call_counts": (r.eval_telemetry or {}).get("rebound_call_counts"),
                    }
                    for r in self.rejected_ledger[-35:]
                    if "Cold-restart rate gate" not in r.reject_reason
                    and "unrecognized arguments: ----" not in r.reject_reason
                ][-25:],
                "your_allowed_acl": {
                    "engine_internal_only": self.engine_internal_only,
                    "allow_cuda_cpp_extension": bool(ROLE_WRITE_ACLS.get(requesting_role, {}).get("allow_cuda_ext", False)),
                    "allowed_launch_keys": allowed_keys,
                    "hot_resident_launch_keys": hot_keys,
                    "cold_restart_launch_keys": cold_keys,
                    "supports_1p1d_stage_launch_updates": "1P1D" in self.topology_summary,
                    "valid_launch_flags_schema": {
                        k: self.cli_schema[k] for k in allowed_keys if k in self.cli_schema
                    },
                    "allowed_file_globs": ROLE_WRITE_ACLS.get(requesting_role, {}).get("allowed_file_globs") or [],
                },
                "workflow_evolution": dict(self.workflow_evolution),
            }
            if self.operating_point is not None:
                snap_out["operating_point"] = self.operating_point_summary()
            if self.run_spec is not None:
                snap_out["run_spec"] = copy.deepcopy(self.run_spec)
                snap_out["slo"] = copy.deepcopy(self.slo)
                snap_out["gates"] = copy.deepcopy(self.gates)
            if requesting_role == "global_coordinator":
                snap_out["fleet_health_summary"] = [
                    {
                        "agent_id": ag.get("agent_id"),
                        "role": ag.get("role"),
                        "state": ag.get("state"),
                        "submissions": int(ag.get("submissions") or 0),
                        "gpu_evals": int(ag.get("gpu_evals") or 0),
                        "accepts": int(ag.get("accepts") or 0),
                        "win_rate_pct": float(ag.get("win_rate_pct") or 0.0),
                        "consecutive_rejects": int(ag.get("consecutive_rejects") or 0),
                        "dead_path_hits": int(ag.get("dead_path_hits") or 0),
                        "target": ag.get("target"),
                    }
                    for ag in self.agent_live.values()
                ]
                snap_out["available_specialist_roles"] = [r for r in ROLE_WRITE_ACLS if r != "global_coordinator"]
                snap_out["recent_fleet_events"] = list(self.fleet_events[-10:])
            return snap_out

    def hardware_utilization_snapshot(self) -> Dict[str, Any]:
        try:
            data = json.loads((self.run_dir/'hardware_utilization.json').read_text())
            age = max(0.0, time.time()-float(data['ts']))
            devices = (data.get('latest') or {}).get('devices') or []
            return {'available': age <= 20 and bool(devices), 'sample_age_sec': round(age, 2),
                    'mean_sampled_gpu_busy_pct': data.get('mean_sm_util_pct'),
                    'idle_device_sample_fraction': data.get('idle_device_sample_fraction'),
                    'latest_devices': devices, 'measurement': data.get('measurement'),
                    'scope': 'sampled device busy time, not achieved kernel occupancy or useful throughput'}
        except (OSError, ValueError, KeyError, TypeError):
            return {'available': False, 'scope': 'hardware observer missing; lock occupancy is not GPU utilization'}

    def full_dict(self) -> Dict[str, Any]:
        with self._lock:
            wall_s = max(0.1, time.time() - self.started_at)
            gpu_busy_s = float(self.gpu_lock_live.get("gpu_busy_total_s") or 0.0)
            if self.gpu_lock_live.get("locked") and self.gpu_lock_live.get("since_ts"):
                gpu_busy_s += max(0.0, time.time() - float(self.gpu_lock_live["since_ts"]))
            total_gain = (
                round(((self.current_best_tok_s - self.baseline_tok_s) / self.baseline_tok_s) * 100.0, 2)
                if self.baseline_tok_s > 0
                else 0.0
            )
            return {
                "version": "12.4.0",
                "status": self.status,
                "stop_reason": self.stop_reason,
                "started_ts": round(self.started_at, 2),
                "wall_sec": round(wall_s, 1),
                "model_name": self.model_name,
                "gpu_name": self.gpu_name,
                "tp_size": self.tp_size,
                "topology_summary": self.topology_summary,
                "accelerator_profile": self.accelerator_profile,
                "base_commit": self.base_commit,
                "current_commit": self.current_commit,
                "baseline_ms": self.baseline_ms,
                "baseline_tok_s": self.baseline_tok_s,
                "current_best_ms": self.current_best_ms,
                "current_best_tok_s": self.current_best_tok_s,
                "best_probe_ms": self.best_probe_ms,
                "cumulative_speedup_pct": total_gain,
                "sol_ratio_pct": round(self.current_sol_ratio() * 100.0, 2),
                "sol_stop_target_pct": round(self.sol_stop_ratio * 100.0, 1),
                "consecutive_gpu_no_gain": self.consecutive_gpu_no_gain,
                "roofline": self.roofline,
                "stage_waterfall": (self.profiler_report or {}).get("stage_waterfall") or {},
                "profiler_report":self.profiler_report,
                "runtime_context":self.runtime_context,
                "current_launch": self.current_launch,
                "hotspots": self.hotspots[:16],
                "fleet_events": self.fleet_events[-20:],
                "workflow_evolution": dict(self.workflow_evolution),
                "deepseek_telemetry": dict(self.deepseek_live),
                "hardware_utilization": self.hardware_utilization_snapshot(),
                "gpu_lock": {
                    **self.gpu_lock_live,
                    "gpu_busy_ratio_pct": round(min(100.0, (gpu_busy_s / wall_s) * 100.0), 1),
                },
                "agents": list(self.agent_live.values()),
                "in_flight_claims": [dataclasses.asdict(c) for c in self.in_flight_claims.values()],
                "accepted_count": len(self.accepted_ledger),
                "rejected_count": len(self.rejected_ledger),
                "accepted_ledger": [dataclasses.asdict(a) for a in self.accepted_ledger],
                "rejected_recent": [dataclasses.asdict(r) for r in self.rejected_ledger[-30:]],
                "run_spec": self.run_spec,
                "slo": self.slo,
                "gates": self.gates,
                "operating_point": self.operating_point,
                "watermark": self.operating_point_summary() if self.operating_point is not None else None,
                "stage_report": self.stage_report,
                "isolated_count": len(self.isolated_ledger),
                "isolated_ledger": [dataclasses.asdict(a) for a in self.isolated_ledger],
                "invalid_count": len(self.invalid_ledger),
                "invalid_ledger": [dataclasses.asdict(a) for a in self.invalid_ledger[-30:]],
                "invalid_retries": dict(self.invalid_retries),
                "reserve_count": self.reserve_count,
                "reserve_ledger": [dataclasses.asdict(a) for a in self.reserve_ledger[-30:]],
                "error_count": self.error_count,
                "drift_pct_record": list(self.drift_pct_record),
                "drift_alarm": self.drift_alarm,
                "promotion_blocked": self.promotion_blocked,
                "frozen_launch_keys": list(self.frozen_launch_keys),
                "drift_backstop_counter": self._drift_backstop_counter,
            }

    def _persist_unlocked(self) -> None:
        if not self.run_dir.is_dir():
            return
        tmp = self.board_file.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(self.full_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.board_file)
        except OSError:
            pass
