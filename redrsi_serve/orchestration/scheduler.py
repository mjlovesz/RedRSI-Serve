"""Duration-Aware SJF Verification Task Scheduler with Linear Aging and CPU Precheck Pool."""

from __future__ import annotations

import concurrent.futures
import json
import pathlib
import queue
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.board import (
    HOT_RESIDENT_KEY_NAMES,
    AttemptRecord,
    PatchRequest,
    SharedOptimizationBoard,
    compute_roofline_bounds,
    verify_role_write_acl_and_hygiene,
)
from redrsi_serve.engine import ResidentSGLangEngine


def _resolve_acl_verifier():
    facade = sys.modules.get("redrsi_serve.scheduler_and_agents")
    if facade is not None and hasattr(facade, "verify_role_write_acl_and_hygiene"):
        return facade.verify_role_write_acl_and_hygiene
    return verify_role_write_acl_and_hygiene


# ---------------------------------------------------------------------------
# Central Accelerator Scheduler (CPU Precheck/Compile Pool -> FIFO ReadyQueue -> Single Lock)
# ---------------------------------------------------------------------------

@dataclass(order=True)
class _QueuedItem:
    priority: int
    seq: int
    req: PatchRequest = field(compare=False)
    fut: concurrent.futures.Future[AttemptRecord] = field(compare=False)
    queued_at: float = field(default_factory=time.monotonic, compare=False)
    cpu_precheck_sec: float = field(default=0.0, compare=False)
    kind: str = field(default='candidate',compare=False)
    probe_spec: Optional[Dict[str,Any]] = field(default=None,compare=False)
    source_commit: str = field(default='', compare=False)


class CentralGPUScheduler:
    """Single controller owning engine mutations, accelerator mutex lock, lossless check, and benchmark."""

    def __init__(
        self,
        engine: ResidentSGLangEngine,
        board: SharedOptimizationBoard,
        min_gain_pct: float = 0.35,
        evolver: Optional[Any] = None,
        priority_mode: str = "off",
    ) -> None:
        self.engine = engine
        self.board = board
        self.min_gain_pct = min_gain_pct
        self.evolver = evolver
        from redrsi_serve.candidate_priority import PRIORITY_MODES
        if priority_mode not in PRIORITY_MODES:
            raise ValueError(f"Unknown candidate priority mode: {priority_mode!r}")
        self.priority_mode = priority_mode
        self.team_mgr_ref: Optional[Any] = None
        from redrsi_serve.launch_preflight import NativeLaunchPreflight
        self._native_preflight = NativeLaunchPreflight(engine, board)

        self._cpu_pool = concurrent.futures.ThreadPoolExecutor(max_workers=5, thread_name_prefix="cpu-acl")
        self._ready_q: queue.PriorityQueue[_QueuedItem] = queue.PriorityQueue()
        self._pending_fingerprints: set[str] = set()
        self._pending_futures: Dict[str, concurrent.futures.Future] = {}
        self._seq_lock = threading.Lock()
        self._seq = 0
        self._cold_in_flight = 0
        self._cold_evals_total = 0
        self._hot_evals_since_cold = 99
        self._gpu_mutex = threading.Lock()
        self._stop_ev = threading.Event()
        self._gpu_thread = threading.Thread(target=self._supervise_gpu_consumer, name="accel-scheduler", daemon=True)
        self._active_item = None
        self.max_pending_requests = 64
        self._pending_profile = None
        self._last_profile_finished = None
        self.profile_min_interval_sec = 60.0
        self.profile_max_age_sec = 180.0
        self.profile_idle_grace_sec = 2.0
        self.profile_no_gain_streak = 4
        self._profile_retry_after = 0.0
        self._service_costs = {}
        self._service_cost_samples = {}
        restored_costs = getattr(board, "restored_service_costs", None) or {}
        if isinstance(restored_costs, dict):
            for key, value in restored_costs.items():
                number = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
                if number is not None and number > 0:
                    self._service_costs[str(key)] = number
        restored_cost_samples = getattr(board, "restored_service_cost_samples", None) or {}
        if isinstance(restored_cost_samples, dict):
            for key, value in restored_cost_samples.items():
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    self._service_cost_samples[str(key)] = value
        self._last_dispatch_finished = time.monotonic()
        self._scheduler_error = ''
        self._priority_shadow_error = ''
        self._journal_lock = threading.Lock()
        self._idle_started = None
        self._no_ready_total_sec = 0.0
        self._priority_outcome_records = self._load_priority_outcome_records()
        self.engine.eval_phase_callback = self._publish_eval_phase

    def _publish_eval_phase(self, phase):
        item = self._active_item
        if item is not None and phase:
            self.board.set_gpu_lock_state(True, holder=item.req.agent_id, stage=phase,
                target_scope=item.req.target_scope, ready_queue_depth=self._ready_q.qsize())

    @staticmethod
    def _cost_key(item):
        return 'operator_probe' if item.kind == 'operator_probe' else ('cold' if item.priority == 2 else 'code' if item.priority == 1 else 'schedule')

    def _estimated_seconds(self, item):
        key = self._cost_key(item)
        default = {'operator_probe': 1.0, 'schedule': 15.0, 'code': 25.0,
                   'cold': max(60.0, float(getattr(self.engine, 'baseline_startup_sec', 120) or 120)) + 30.0}
        return self._service_costs.get(key, default[key])

    def _event(self, event, item=None, **extra):
        if self._stop_ev.is_set():
            return
        record = {'ts': time.time(), 'event': event, **extra}
        if item is not None:
            record.update(req_id=item.req.req_id, agent_id=item.req.agent_id, kind=item.kind,
                          source_commit=item.source_commit)
        try:
            with self._journal_lock, (self.board.run_dir/'scheduler_events.jsonl').open('a') as log:
                log.write(json.dumps(record) + '\n')
        except OSError as exc:
            self._scheduler_error = 'Scheduler journal: ' + str(exc)

    def _load_priority_outcome_records(self):
        """Read the shadow-only outcome index after a restart."""
        path = self.board.run_dir / "priority_outcomes.jsonl"
        rows = []
        try:
            if path.is_file():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        if isinstance(row, dict):
                            rows.append(row)
        except (OSError, ValueError) as exc:
            self._priority_shadow_error = 'Priority outcome journal: ' + str(exc)
        return rows

    def _write_priority_sidecar(self, filename, payload):
        """Append shadow-only audit data; a journal failure never blocks a trial."""
        try:
            with self._journal_lock, (self.board.run_dir / filename).open("a", encoding="utf-8") as log:
                log.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._priority_shadow_error = f"Priority shadow journal {filename}: {exc}"

    def _record_priority_outcome(self, future, record):
        """Join a shadow decision to its real outcome without touching prompt data."""
        try:
            if future.cancelled():
                return
            rec = future.result()
            from redrsi_serve.candidate_priority import classify_priority_observation
            classified = classify_priority_observation(rec)
            outcome = {
                "record_kind": "outcome",
                "decision_id": record.get("decision_id", ""),
                "req_id": record.get("req_id", ""),
                "proposal_id": record.get("proposal_id", ""),
                "trial_id": getattr(rec, "trial_id", ""),
                "seq_id": getattr(rec, "seq_id", None),
                "fingerprint": getattr(rec, "fingerprint", ""),
                "semantic_key": record.get("semantic_key", ""),
                "evidence_version": record.get("evidence_version", ""),
                "status": getattr(rec, "status", ""),
                "decision": getattr(rec, "decision", ""),
                "accepted": bool(getattr(rec, "accepted", False)),
                "apply_mode": getattr(rec, "apply_mode", ""),
                "speedup_pct": getattr(rec, "speedup_pct", None),
                "confirmed": classified["confirmed"],
                "adoption_path": classified["adoption_path"],
                "eligible_for_observation": classified["eligible_for_observation"],
                "success": classified["success"],
                "outcome_label": classified["outcome_label"],
                "exclusion_reason": classified["exclusion_reason"],
                "outcome_ts": time.time(),
            }
            self._priority_outcome_records.append(outcome)
            self._write_priority_sidecar("priority_outcomes.jsonl", outcome)
        except Exception as exc:
            self._priority_shadow_error = f"Priority outcome shadow: {exc}"

    def _shadow_reorder_context(self, items, chosen, now):
        """Return (comparable_hot_pool, fixed_reason, aging_override)."""
        hot_items = [x for x in items if x.priority < 2]
        cold_items = [x for x in items if x.priority == 2]
        aged_hot = [x for x in hot_items if now - x.queued_at >= 60.0]
        aged_cold = [x for x in cold_items
                     if now - x.queued_at >= 60.0 and self._hot_evals_since_cold >= 3]
        aging_override = bool(aged_hot or aged_cold)
        if aged_hot:
            return [], "aging_hot", aging_override
        if aged_cold:
            return [], "aging_cold", aging_override
        if any(x.kind == "operator_probe" for x in items) or chosen.kind == "operator_probe":
            return [], "operator_probe", aging_override
        if chosen.priority >= 2:
            return [], "non_hot_native_path", aging_override
        pool = sorted(
            [x for x in hot_items if x.kind != "operator_probe"],
            key=lambda x: (self._estimated_seconds(x), x.seq),
        )
        if len(pool) < 2:
            return [], "insufficient_comparable_candidates", aging_override
        return pool, "", aging_override

    def _publish_queue(self):
        if self._stop_ev.is_set():
            return
        with self._ready_q.mutex:
            items = [x for x in self._ready_q.queue if not x.fut.done()]
        with self._seq_lock:
            pending = len(self._pending_futures)
        now = time.monotonic()
        active = bool(self._active_item is not None and not self._active_item.fut.done())
        idle_sec = now-self._idle_started if self._idle_started is not None else 0.0
        state = {'policy': 'observed service time with 60s aging; exclusive model validation',
                 'ready': [{'req_id': x.req.req_id, 'agent_id': x.req.agent_id, 'kind': x.kind,
                            'class': self._cost_key(x), 'wait_sec': round(now-x.queued_at, 3),
                            'estimated_service_sec': round(self._estimated_seconds(x), 3)}
                           for x in sorted(items)],
                 'pending_requests': pending, 'observed_service_sec': dict(self._service_costs),
                 'observed_service_sample_n': dict(self._service_cost_samples),
                 'cpu_prechecks_pending': max(0, pending-len(items)-int(active)),
                 'no_ready_streak_sec': round(idle_sec, 3),
                 'no_ready_total_sec': round(self._no_ready_total_sec+idle_sec, 3),
                 'profile': dict(self._pending_profile or {'state': 'current'}),
                 'error': self._scheduler_error, 'updated_ts': time.time()}
        self.board.update_scheduler_state(state)

    def _completed_dispatch(self, item, started, measured_eval_sec: Optional[float] = None):
        wall_duration = time.monotonic() - started
        svc_duration = float(measured_eval_sec) if (measured_eval_sec is not None and measured_eval_sec > 0) else wall_duration
        key = self._cost_key(item)
        self._service_cost_samples[key] = int(self._service_cost_samples.get(key) or 0) + 1
        self._service_costs[key] = round(.7*self._service_costs.get(key, svc_duration)+.3*svc_duration, 4)
        self._last_dispatch_finished = time.monotonic()
        self._event('finished', item, service_sec=svc_duration, wall_sec=wall_duration)
        self._publish_queue()

    def _schedule_profile(self):
        old = self._pending_profile or {}
        self._pending_profile = {'state': 'pending', 'source_commit': self.board.current_commit,
                                 'since': old.get('since', time.monotonic()),
                                 'coalesced_accepts': old.get('coalesced_accepts', 0)+1}

    def request_profile_refresh(self, reason: str = "manual") -> None:
        """Ask for a full-shape profile without counting it as a coalesced accept."""
        if self._pending_profile is not None:
            return
        self._pending_profile = {
            'state': 'pending',
            'source_commit': self.board.current_commit,
            'since': time.monotonic(),
            'coalesced_accepts': 0,
            'reason': str(reason or "manual"),
        }

    def _profile_refresh_due(self, rec: AttemptRecord) -> bool:
        """Schedule periodic full-shape refreshes after consecutive valid no-gain trials."""
        if getattr(rec, "accepted", False):
            return False
        if str(getattr(rec, "status", "") or "") != "MEASURED":
            return False
        if str(getattr(rec, "decision", "") or "") not in ("REJECT", "RESERVE"):
            return False
        try:
            count = int(getattr(self.board, "consecutive_gpu_no_gain", 0) or 0)
            streak = max(1, int(self.profile_no_gain_streak))
        except (TypeError, ValueError):
            return False
        return count > 0 and count % streak == 0

    def _maybe_profile(self):
        if getattr(self.engine, "skip_runtime_profiling", False) or getattr(self.team_mgr_ref, "agent_mode", "parallel") == "direct":
            self._pending_profile = None
            return
        pending = self._pending_profile
        now = time.monotonic()
        if not pending or self._stop_ev.is_set() or now < self._profile_retry_after:
            return
        if self._last_profile_finished is not None and now-self._last_profile_finished < self.profile_min_interval_sec:
            return
        with self._ready_q.mutex:
            has_hot_waiting = any(not x.fut.done() and x.priority < 2 for x in self._ready_q.queue)
        if has_hot_waiting:
            return
        if now-pending['since'] < self.profile_max_age_sec:
            if not self._ready_q.empty() or now-self._last_dispatch_finished < self.profile_idle_grace_sec:
                return
        # This runs only in the GPU consumer, never alongside validation. Several
        # accepted candidates share one fresh profile of the latest accepted head.
        with self._gpu_mutex:
            started = time.monotonic()
            if self._idle_started is not None:
                self._no_ready_total_sec += started-self._idle_started
                self._idle_started = None
            self.board.set_gpu_lock_state(locked=True, holder='scheduler', stage='refresh_profile',
                                          ready_queue_depth=self._ready_q.qsize())
            self._event('profile_started', source_commit=self.board.current_commit,
                        coalesced_accepts=pending['coalesced_accepts'])
            try:
                if hasattr(self.engine, 'ensure_accepted_service'):
                    self.engine.ensure_accepted_service()
                if hasattr(self.engine, 'collect_fast_profile_detailed'):
                    report = self.engine.collect_fast_profile_detailed(full_batch_ms=self.board.current_best_ms)
                    hotspots = report.get('hotspots') or []
                    report['source_commit'] = self.board.current_commit
                    self.board.update_profiler_report(report)
                else:
                    hotspots = self.engine.collect_fast_profile()
                spec_active = bool(self.engine.launch_cfg.get('speculative_algorithm') or self.engine.launch_cfg.get('speculative_config'))
                concurrency = int(getattr(self.engine, 'speed_concurrency', 64))
                max_run = int(self.engine.launch_cfg.get('max_running_requests') or self.engine.launch_cfg.get('max_num_seqs') or concurrency)
                roofline = compute_roofline_bounds(
                    model_dir=self.engine.model_path, gpu_name=self.engine.gpu_name,
                    tp_size=self.engine.gpu_count*(2 if getattr(self.engine, 'decode_host', '') else 1),
                    prefill_tokens_total=int(getattr(self.engine, 'total_prefill_tokens', self.engine.speed_requests*self.engine.speed_input_len)),
                    decode_tokens_total=self.engine.speed_requests*self.engine.speed_output_len,
                    active_decode_bs=min(concurrency, max_run), spec_accept_len=2.2 if spec_active else 1.0)
                self.board.update_hotspots_and_roofline(hotspots, roofline)
                self._pending_profile = None
                self._event('profile_finished', source_commit=self.board.current_commit,
                            service_sec=time.monotonic()-started)
            except Exception as exc:
                self._profile_retry_after = time.monotonic()+self.profile_min_interval_sec
                pending.update(state='retry_pending', error=f'{type(exc).__name__}: {exc}')
                self._event('profile_failed', error=str(exc))
            finally:
                self._last_profile_finished = time.monotonic()
                self.board.set_gpu_lock_state(locked=False, ready_queue_depth=self._ready_q.qsize(),
                                              add_busy_s=time.monotonic()-started)
                self._publish_queue()

    # ------------------------------------------------------------------
    # Champion drift retest (§4.4.8②): runs between dispatches under the same lock
    # ------------------------------------------------------------------

    def _drift_retest_trigger(self) -> str:
        op = self.board.operating_point
        if not op or not self.board.run_spec:
            return ""
        requested = self.board.consume_drift_retest_request()
        if requested:
            return requested
        from redrsi_serve.benchmark_policy import DEFAULT_POLICY
        policy = op.get("benchmark_policy", self.board.run_spec.get("gates") or {})
        backstop = int(policy.get("drift_backstop_trials", DEFAULT_POLICY["drift_backstop_trials"]))
        if backstop > 0 and int(getattr(self.board, "_drift_backstop_counter", 0)) >= backstop:
            return f"backstop:{backstop}_trials"
        return ""

    def _maybe_drift_retest(self) -> None:
        """Triggered three-window full retest of the frozen champion; never counted as ADOPT."""
        if self._stop_ev.is_set():
            return
        op = self.board.operating_point
        if not op or self.board.promotion_blocked:
            return
        trigger = self._drift_retest_trigger()
        if not trigger:
            return
        from redrsi_serve.run_spec import compute_watermark, snapshot_from_measurement
        with self._gpu_mutex:
            started = time.monotonic()
            if self._idle_started is not None:
                self._no_ready_total_sec += started - self._idle_started
                self._idle_started = None
            self.board.set_gpu_lock_state(
                locked=True, holder="scheduler", stage="drift_retest",
                ready_queue_depth=self._ready_q.qsize(),
            )
            champion_commit = str(self.board.current_commit or "")
            champion_snapshot = dict(op.get("champion_snapshot") or {})
            champion_drain = champion_snapshot.get("drain_ms")
            windows: List[Dict[str, Any]] = []
            failure = ""
            try:
                for i in range(3):
                    windows.append(self.engine._run_speed_once())
            except Exception as exc:
                failure = f"{type(exc).__name__}: {exc}"
            finally:
                self.board.set_gpu_lock_state(
                    locked=False, holder="", stage="idle", target_scope="",
                    ready_queue_depth=self._ready_q.qsize(),
                    add_busy_s=time.monotonic() - started,
                )
            record: Dict[str, Any] = {
                "ts": round(time.time(), 2),
                "trigger": trigger,
                "n_windows": len(windows),
                "window_drains_ms": [w.get("latency_ms") for w in windows],
                "drift_threshold": op.get("drift_threshold"),
                "champion_commit": champion_commit,
                "champion_drain_ms": champion_drain,
            }
            if failure or len(windows) != 3 or str(self.board.current_commit or "") != champion_commit:
                record.update(verdict="invalid", reason=failure or "version changed during retest; discarded and requeued")
                if not failure and str(self.board.current_commit or "") != champion_commit:
                    self.board.request_drift_retest("version_changed_during_retest")
                self.board.promotion_blocked = True
                self.board.record_drift_retest(record)
                return
            from redrsi_serve.run_spec import inspect_window_failures
            failure = inspect_window_failures(windows, dict(op, n_repeats=3))
            if failure:
                verdict = {"INVALID": "invalid", "ISOLATE": "isolate", "REJECT": "alarm"}[failure["decision"]]
                record.update(verdict=verdict, reason=failure["reason"], window_evidence=failure["window_evidence"])
                self.board.promotion_blocked = True
                self.board.record_drift_retest(record)
                return
            window_wms = [compute_watermark(w, op["effective_slo"]) for w in windows]
            record["window_viols"] = [wm.get("viol") for wm in window_wms]
            from redrsi_serve.run_spec import combine_repeat_measurements
            median_window = combine_repeat_measurements(windows)
            median_drain = median_window.get("latency_ms")
            drift_pct: Optional[float] = None
            if isinstance(champion_drain, (int, float)) and champion_drain > 0 and isinstance(median_drain, (int, float)):
                drift_pct = round((float(median_drain) - float(champion_drain)) / float(champion_drain) * 100.0, 4)
            record["median_drain_ms"] = median_drain
            record["drift_pct"] = drift_pct
            wm_med = compute_watermark(median_window, op.get("effective_slo") or {})
            record["viol"] = wm_med.get("viol")
            threshold = float(op.get("drift_threshold", 3.0))
            failed_window_idx = [i for i, wm in enumerate(window_wms) if not wm.get("feasible")]
            hard_fail = (not bool(wm_med.get("feasible"))) or bool(failed_window_idx)
            if (drift_pct is not None and abs(drift_pct) > threshold) or hard_fail:
                reason = (
                    "champion drift exceeds drift_threshold" if drift_pct is not None and abs(drift_pct) > threshold
                    else f"champion hard constraint failed in retest window(s) {failed_window_idx or 'median'}"
                )
                record.update(verdict="alarm", reason=reason)
                self.board.promotion_blocked = True
                self.board.record_drift_retest(record)
                return
            # No drift: atomically refresh champion snapshot with the median of the three windows.
            # This is calibration, not an ADOPT: the champion commit is unchanged.
            from redrsi_serve.run_spec import refresh_champion_from_retest
            op = dict(op)  # Publish the new snapshot under the Board lock.
            refresh_champion_from_retest(op, median_window)
            op["last_drift_retest_ts"] = record["ts"]
            op["champion_confirmed"] = True
            op["champion_watermark_after_retest"] = snapshot_from_measurement(median_window)
            record.update(verdict="calibrated", reason="median of three full windows refreshed champion metrics")
            self.board.set_operating_point(op)
            self.engine.operating_point = self.board.operating_point
            self.board.reset_drift_backstop_counter()
            self.board.record_drift_retest(record)

    def start(self) -> None:
        self._gpu_thread.start()

    def _supervise_gpu_consumer(self):
        failures = 0
        while not self._stop_ev.is_set():
            try:
                self._gpu_consumer_loop()
                return
            except Exception as exc:
                # A telemetry/dispatcher failure must not leave every agent
                # waiting forever on a Future whose only consumer has died.
                failures += 1
                self._scheduler_error = f'{type(exc).__name__}: {exc}'
                item = self._active_item
                if item is not None and not item.fut.done():
                    item.fut.set_exception(RuntimeError('GPU dispatcher recovered after: '+self._scheduler_error))
                self.engine._server_dirty = True
                self._event('dispatcher_recovery', item, error=self._scheduler_error, failures=failures)
                self._stop_ev.wait(min(30.0, 2.0**min(failures-1, 5)))

    def stop(self, wait: bool = False) -> None:
        self._stop_ev.set()
        with self._seq_lock:
            pending = list(self._pending_futures.values())
        # GPU transactions have already marked their futures RUNNING, so
        # cancel() leaves those intact while settling CPU/queued waiters.
        for future in pending:
            future.cancel()
        # A None sentinel cannot be compared with priority-queue entries.
        while True:
            try:
                self._ready_q.get_nowait().fut.cancel()
            except queue.Empty:
                break
        self._cpu_pool.shutdown(wait=wait, cancel_futures=True)
        if wait and self._gpu_thread.is_alive() and threading.current_thread() is not self._gpu_thread:
            self._gpu_thread.join()

    def submit(self, req: PatchRequest) -> concurrent.futures.Future[AttemptRecord]:
        fut: concurrent.futures.Future[AttemptRecord] = concurrent.futures.Future()
        fp = req.normalized_fingerprint()
        with self._seq_lock:
            if self._stop_ev.is_set():
                fut.cancel()
                return fut
            if fp in self._pending_fingerprints:
                fut.set_exception(RuntimeError("Candidate already pending; wait for its GPU result"))
                return fut
            if len(self._pending_futures) >= self.max_pending_requests:
                fut.set_exception(RuntimeError('GPU queue capacity reached; wait for pending results before submitting more work'))
                return fut
            self._pending_fingerprints.add(fp)
            self._pending_futures[fp] = fut
        def release(_future):
            with self._seq_lock:
                self._pending_fingerprints.discard(fp)
                self._pending_futures.pop(fp, None)
        fut.add_done_callback(release)
        def validate():
            try:
                self._validate_on_cpu_and_enqueue(req, fut)
            except Exception as exc:
                # Always settle the caller's future, including compiler/precheck crashes.
                if not fut.done():
                    fut.set_exception(exc)
        try:
            self._cpu_pool.submit(validate)
        except Exception as exc:
            fut.set_exception(exc)
        return fut

    def submit_probe(self, agent_id, role, spec):
        from redrsi_serve.operator_probe import validate_spec
        future=concurrent.futures.Future()
        try:
            identity=validate_spec(spec)
        except Exception as exc:
            future.set_exception(exc);return future
        req=PatchRequest(req_id='probe-'+uuid.uuid4().hex[:10],agent_id=agent_id,role=role,
                         target_scope=spec['reference_module']+'::'+spec['reference_symbol'],
                         hypothesis=str(spec.get('description') or 'operator graph comparison'))
        key='probe:'+identity['spec_sha256']
        with self._seq_lock:
            if self._stop_ev.is_set():future.cancel();return future
            if key in self._pending_futures:
                future.set_exception(RuntimeError('Identical operator probe already pending'));return future
            if len(self._pending_futures) >= self.max_pending_requests:
                future.set_exception(RuntimeError('GPU queue capacity reached; wait for pending results'));return future
            self._pending_futures[key]=future;self._seq+=1
            item=_QueuedItem(0,self._seq,req,future,kind='operator_probe',probe_spec=spec)
        def release(_future):
            with self._seq_lock:self._pending_futures.pop(key,None)
        future.add_done_callback(release)
        self._ready_q.put(item)
        self._event('enqueued', item)
        self._publish_queue()
        self.board.update_agent_status(agent_id,role,'queued_operator_probe',req.hypothesis,req.target_scope)
        return future

    def _execute_probe(self,item):
        req,future=item.req,item.fut
        with self._gpu_mutex:
            started=time.monotonic()
            self.board.set_gpu_lock_state(locked=True,holder=req.agent_id,stage='operator_probe',target_scope=req.target_scope,
                                          ready_queue_depth=self._ready_q.qsize())
            self.board.update_agent_status(req.agent_id,req.role,'testing_operator_probe',req.hypothesis,req.target_scope)
            try:
                result=self.engine.run_operator_probe(item.probe_spec)
            except Exception as exc:
                result={'ok':False,'error':f'{type(exc).__name__}: {exc}'}
            result.update(req_id=req.req_id,agent_id=req.agent_id,base_commit=self.board.current_commit,
                          queue_wait_sec=round(started-item.queued_at,4),gpu_lock_sec=round(time.monotonic()-started,4),
                          finished_ts=time.time(),acceptance_scope='diagnostic only; no engine commit')
            try:
                with (self.board.run_dir/'operator_probes.jsonl').open('a') as handle:
                    handle.write(json.dumps({'request':item.probe_spec,'result':result})+'\n')
            except OSError as exc:
                result['logging_error']=str(exc)
            finally:
                self.board.set_gpu_lock_state(locked=False,holder='',stage='idle',target_scope='',
                    ready_queue_depth=self._ready_q.qsize(),add_busy_s=time.monotonic()-started)
            future.set_result(result)

    def _observe_priority_shadow(self, items, chosen: _QueuedItem, now: float) -> None:
        """Record the design §4.4.9 shadow preference; never alter the choice."""
        if self.priority_mode != "shadow":
            return
        try:
            from redrsi_serve.candidate_priority import build_priority_record, rank_shadow_records
            decision_id = "pd-" + uuid.uuid4().hex[:16]
            decision_ts = time.time()
            pool, fixed_reason, aging_override = self._shadow_reorder_context(items, chosen, now)
            reorder_opportunity = bool(pool)
            original_rank = {id(item): rank for rank, item in enumerate(pool, 1)}
            records = []
            for item in items:
                if item.kind == "operator_probe":
                    continue
                cost_key = self._cost_key(item)
                record = build_priority_record(
                    item.req, self.board, self._estimated_seconds(item),
                    prior_outcomes=self._priority_outcome_records,
                    cost_source=(
                        "scheduler_service_costs_ewma"
                        if cost_key in self._service_costs else "scheduler_default"
                    ),
                    cost_sample_n=int(self._service_cost_samples.get(cost_key) or 0),
                )
                record.update(
                    req_id=item.req.req_id,
                    decision_id=decision_id,
                    decision_ts=round(decision_ts, 3),
                    queue_seq=item.seq,
                    wait_sec=round(max(0.0, now - item.queued_at), 3),
                    eligible_for_shadow=bool(reorder_opportunity and id(item) in original_rank),
                    actual_choice=bool(item is chosen),
                )
                if id(item) in original_rank:
                    record["original_rank"] = original_rank[id(item)]
                records.append(record)
            ranked = rank_shadow_records(records) if reorder_opportunity else []
            shadow_choice_req_id = chosen.req.req_id
            if reorder_opportunity:
                top = next((r for r in ranked if int(r.get("shadow_rank") or 0) == 1), None)
                if top is not None:
                    shadow_choice_req_id = str(top.get("req_id") or "")
            shadow_top1_changed = bool(
                reorder_opportunity and shadow_choice_req_id != chosen.req.req_id
            )
            decision_fields = {
                "decision_id": decision_id,
                "decision_ts": round(decision_ts, 3),
                "original_choice_req_id": chosen.req.req_id,
                "shadow_choice_req_id": shadow_choice_req_id,
                "shadow_preferred_req_id": shadow_choice_req_id,
                "actual_choice_req_id": chosen.req.req_id,
                "reorder_opportunity": reorder_opportunity,
                "eligible_count": len(pool) if reorder_opportunity else 0,
                "fixed_reason": fixed_reason,
                "aging_override": aging_override,
                "shadow_top1_changed": shadow_top1_changed,
            }
            for record in records:
                record.update(decision_fields)
            chosen_record = next((r for r in records if r.get("actual_choice")), None)
            if chosen_record is not None:
                chosen.priority_record = chosen_record
                future = getattr(chosen, "fut", None)
                if future is not None and hasattr(future, "add_done_callback"):
                    future.add_done_callback(
                        lambda done_future, saved=chosen_record:
                        self._record_priority_outcome(done_future, saved)
                    )
            for record in records:
                self._write_priority_sidecar("priority_records.jsonl", record)
            self._event(
                "priority_shadow",
                **decision_fields,
                candidates=records,
            )
        except Exception as exc:  # shadow is observational and must fail open
            self._event("priority_shadow_error", error=f"{type(exc).__name__}: {exc}")

    def _next_ready_item(self) -> _QueuedItem:
        items = [self._ready_q.get(timeout=1.0)]
        while True:
            try:
                items.append(self._ready_q.get_nowait())
            except queue.Empty:
                break
        items_all = items
        items = [x for x in items_all if not x.fut.done()]
        dropped_cold = sum(1 for x in items_all if x.fut.done() and x.priority == 2)
        if dropped_cold:
            with self._seq_lock:
                self._cold_in_flight = max(0, self._cold_in_flight - dropped_cold)
        if not items:
            raise queue.Empty
        now = time.monotonic()
        # Strict Fast-First SJF: Weight-resident hot work (<35s, priority < 2) ALWAYS runs ahead of
        # multi-minute cold restarts (priority == 2) unless a cold item has waited > max(900s, 3x cold cost).
        hot_items = [x for x in items if x.priority < 2]
        cold_items = [x for x in items if x.priority == 2]
        aged_hot = [x for x in hot_items if now - x.queued_at >= 60.0]
        aged_cold = [x for x in cold_items if now - x.queued_at >= 60.0 and self._hot_evals_since_cold >= 3]
        aged = aged_hot + aged_cold
        if aged:
            chosen = min(aged, key=lambda x: x.seq)
        elif hot_items:
            chosen = min(hot_items, key=lambda x: (self._estimated_seconds(x), x.seq))
        elif getattr(self.engine, "_server_dirty", False) and cold_items:
            chosen = min(cold_items, key=lambda x: x.seq)
        else:
            chosen = min(items, key=lambda x: (self._estimated_seconds(x), x.seq))
        self._observe_priority_shadow(items, chosen, now)
        for item in items:
            if item is not chosen:
                self._ready_q.put(item)
        return chosen

    def _validate_on_cpu_and_enqueue(
        self,
        req: PatchRequest,
        fut: concurrent.futures.Future[AttemptRecord],
    ) -> None:
        cpu_started = time.monotonic()
        if fut.cancelled():
            return
        stop_now, stop_why = self.board.should_stop()
        if stop_now or self._stop_ev.is_set():
            rec = self.board.record_attempt(
                req, accepted=False, apply_mode="precheck_reject", reject_reason=f"System stopped: {stop_why}"
            )
            fut.set_result(rec)
            return

        dup_info = self.board.check_duplicate(req)
        if dup_info:
            rec = self.board.record_attempt(
                req, accepted=False, apply_mode="precheck_reject", reject_reason=f"Duplicate patch ({dup_info})"
            )
            fut.set_result(rec)
            return

        if hasattr(self.engine, "is_effective_noop") and self.engine.is_effective_noop(req):
            rec = self.board.record_attempt(req, accepted=False, apply_mode="precheck_reject",
                                            reject_reason="No effective runtime change: requested values already match the accepted workers")
            fut.set_result(rec)
            return

        is_direct_mode = getattr(self.team_mgr_ref, "agent_mode", "parallel") == "direct"
        cold_only_rt = bool(getattr(self.engine, "disable_hot_runtime", False))
        ok, err_reason, cand_sources = _resolve_acl_verifier()(
            req,
            self.engine.engine_dir,
            cli_schema=None if is_direct_mode else self.board.cli_schema,
            weight_resident_only=False if cold_only_rt else self.board.weight_resident_only,
            engine_internal_only=self.board.engine_internal_only,
            bare_direct_mode=is_direct_mode,
            cold_only_runtime=cold_only_rt,
        )
        if not ok:
            rec = self.board.record_attempt(
                req, accepted=False, apply_mode="precheck_reject", reject_reason=err_reason
            )
            fut.set_result(rec)
            return

        from redrsi_serve.engine_taxonomy import (
            TIER_COLD_RESTART,
            TIER_HOT_FAST,
            classify_engine_modification,
            verify_submission_eval_tier_contract,
        )

        all_l_keys = (
            set(req.launch_updates or {})
            | set(req.prefill_launch_updates or {})
            | set(req.decode_launch_updates or {})
        )
        hot_channel_ready = not cold_only_rt and bool(getattr(self.engine, "_hook_supported", False) or getattr(self.engine, "_vllm_control_enabled", False))
        if hasattr(self.engine, "requires_structural_reload"):
            cls_res = classify_engine_modification(
                req,
                self.engine.engine_dir,
                engine_kind=str(getattr(self.engine, "engine_kind", "sglang") or "sglang"),
                candidate_sources=cand_sources,
                runtime_context=self.board.runtime_context,
                hot_channel_active=hot_channel_ready,
            )
            ok_tier, tier_err = verify_submission_eval_tier_contract(
                req, cls_res, require_explicit_declaration=False, cold_only_runtime=cold_only_rt
            )
            if not ok_tier:
                rec = self.board.record_attempt(
                    req, accepted=False, apply_mode="precheck_reject", reject_reason=tier_err
                )
                fut.set_result(rec)
                return
            req.resolved_eval_tier = cls_res.tier
            if req.recapture_decode_graph is None and cls_res.is_hot:
                req.recapture_decode_graph = cls_res.recapture_decode_graph
            is_cold = cls_res.tier == TIER_COLD_RESTART
        else:
            is_cold = bool(req.env_updates) or any(k not in HOT_RESIDENT_KEY_NAMES for k in all_l_keys)
            req.resolved_eval_tier = TIER_COLD_RESTART if is_cold else TIER_HOT_FAST
        boot_sec = float(getattr(self.engine, "baseline_startup_sec", 0.0) or 0.0)
        is_parallel_mode = getattr(self.team_mgr_ref, "agent_mode", "parallel") == "parallel"

        # Fast-Eval Rule 1: Operator & Model specialists must NEVER trigger multi-minute cold restarts; Comm & Graph source-only edits must also be hot-swappable!
        if is_cold and is_parallel_mode and hot_channel_ready and (
            req.role in ("kernel_attn", "kernel_moe", "kernel_norm", "model_layer")
            or (req.role in ("comm_compile", "spec_graph") and not all_l_keys)
        ):
            rec = self.board.record_attempt(
                req,
                accepted=False,
                apply_mode="precheck_reject",
                reject_reason=(
                    f"Fast-Eval Enforcement: Role '{req.role}' source/kernel edits MUST execute as weight-resident Worker hot-swaps "
                    "(`hot_fast` <0.2s or `hot_graph` ~5-18s; do NOT edit `__init__`/`load_weights`/non-worker files or set `env_updates`). "
                    "Cold restarts are reserved exclusively for high-leverage macro topology/MTP/graph launch flags."
                ),
            )
            fut.set_result(rec)
            return

        # Fast-Eval Rule 2: On large models (startup >= 45s), restrict cold restarts strictly to high-leverage macro topology/speculative/graph launch keys!
        HIGH_LEVERAGE_MACRO_KEYS = {
            "tp_size", "dp_size", "ep_size", "pp_size", "attn_dp_size", "enable_dp_attention", "enable_dp_lm_head",
            "tensor_parallel_size", "data_parallel_size", "data_parallel_size_local", "pipeline_parallel_size", "enable_expert_parallel",
            "speculative_algorithm", "speculative_config", "speculative_num_steps", "speculative_num_draft_tokens", "speculative_eagle_topk",
            "speculative_draft_model_path", "speculative_dfly_block_size", "speculative_dspark_block_size",
            "speculative_attention_mode", "speculative_moe_runner_backend",
            "speculative_use_rejection_sampling", "speculative_accept_threshold_single", "speculative_accept_threshold_acc",
            "enable_nccl_nvls", "enable_torch_symm_mem", "enable_symm_mem", "allreduce_fusion",
            "enable_flashinfer_allreduce_fusion", "flashinfer_allreduce_fusion_backend",
            "mem_fraction_static", "gpu_memory_utilization", "max_model_len", "context_length",
            "max_running_requests", "max_num_seqs", "max_num_batched_tokens",
            "chunked_prefill_size", "max_prefill_tokens", "enable_mixed_chunk",
            "enable_prefix_caching", "enable_chunked_prefill", "long_prefill_token_threshold",
            "load_balance_method", "schedule_policy", "disaggregation_decode_enable_radix_cache", "disaggregation_mode",
            "disable_cuda_graph", "disable_decode_cuda_graph", "disable_prefill_cuda_graph", "disable_cuda_graph_padding",
            "cuda_graph_backend_decode", "cuda_graph_backend_prefill",
            "cuda_graph_max_bs", "cuda_graph_max_bs_decode", "cuda_graph_max_bs_prefill",
            "cuda_graph_bs", "cuda_graph_bs_decode", "cuda_graph_bs_prefill",
            "cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size",
            "compilation_config", "additional_config", "async_scheduling", "performance_mode",
            "max_num_scheduled_tokens", "long_prefill_token_threshold_adaptive", "no_scheduler_reserve_full_isl",
            "attention_backend", "prefill_attention_backend", "decode_attention_backend",
            "dsa_topk_backend", "linear_attn_verify_backend",
            "moe_runner_backend", "fp8_gemm_runner_backend", "kv_cache_dtype", "enforce_eager",
        }
        if is_cold and hot_channel_ready and boot_sec >= 45.0:
            non_macro = [k for k in all_l_keys if k not in HIGH_LEVERAGE_MACRO_KEYS and not k.startswith("speculative_")]
            is_cold_source_or_env_only = not all_l_keys and bool(req.env_updates or req.all_edits())
            if non_macro or is_cold_source_or_env_only:
                rec = self.board.record_attempt(
                    req,
                    accepted=False,
                    apply_mode="precheck_reject",
                    reject_reason=(
                        f"Fast-Eval Enforcement (model boot={int(boot_sec)}s): Cold restart blocked for "
                        f"{non_macro or list((req.env_updates or {}).keys()) or [e.file_path for e in req.all_edits()[:2]]}; "
                        "refactor into hot-swappable Worker runtime methods (`hot_fast` <0.2s / `hot_graph` ~5s) instead of `__init__` / non-worker files / env!"
                    ),
                )
                fut.set_result(rec)
                return

        if is_cold and is_parallel_mode and hot_channel_ready:
            is_breakthrough_macro = bool(
                {
                    "speculative_algorithm", "speculative_config",
                    "dp_size", "enable_dp_attention", "data_parallel_size",
                    "max_running_requests", "max_num_seqs", "max_num_batched_tokens",
                    "chunked_prefill_size", "async_scheduling", "performance_mode",
                    "gpu_memory_utilization", "mem_fraction_static", "additional_config",
                }
                & set(all_l_keys)
            )
            with self._seq_lock:
                with self._ready_q.mutex:
                    hot_waiting = sum(1 for x in self._ready_q.queue if not x.fut.done() and x.priority < 2)
                gpu_or_hot_busy = bool(self.board.gpu_lock_live.get("locked")) or (hot_waiting > 0)
                macro_phase = (self._cold_evals_total < 2) and (boot_sec < 120.0)
                max_cold_q = 1
                min_hot_between_cold = 3 if boot_sec >= 75.0 else 2
                if is_breakthrough_macro:
                    block_cold = self._cold_in_flight >= max_cold_q
                else:
                    block_cold = (
                        self._cold_in_flight >= max_cold_q
                        or hot_waiting > 0
                        or ((not macro_phase) and gpu_or_hot_busy and self._hot_evals_since_cold < min_hot_between_cold)
                    )
                if not block_cold:
                    self._cold_in_flight += 1
            if block_cold:
                rec = self.board.record_attempt(
                    req,
                    accepted=False,
                    apply_mode="precheck_reject",
                    reject_reason=(
                        "Cold-restart rate gate: GPU queue is prioritizing fast (<30s) weight-resident `hot_code`/`hot_sched` "
                        "evaluations (max 1 cold reload when no hot tasks wait); propose an in-engine source edit or hot schedule update instead."
                    ),
                )
                fut.set_result(rec)
                return
        if is_cold and hasattr(self.engine, 'engine_kind') and not is_direct_mode:
            self.board.update_agent_status(req.agent_id,req.role,'native_config_preflight',
                                           'Checking installed engine configuration on CPU',req.target_scope)
            try:
                native = self._native_preflight.check(req)
            except Exception as exc:
                native = {'status':'unavailable','reason':f'{type(exc).__name__}: {exc}'}
            if native['status']=='invalid':
                if is_cold:
                    with self._seq_lock:
                        self._cold_in_flight = max(0, self._cold_in_flight - 1)
                rec=self.board.record_attempt(req,accepted=False,apply_mode='precheck_reject',
                    reject_reason='Native CPU configuration validation: '+native['reason'],
                    eval_telemetry={'native_preflight':native,'cpu_precheck_sec':round(time.monotonic()-cpu_started,4)})
                fut.set_result(rec)
                return
        if req.cuda_extension is not None:
            self.board.update_agent_status(
                req.agent_id,
                req.role,
                "compiling_on_cpu",
                f"Precompiling {req.cuda_extension.ext_name} on CPU",
                req.target_scope,
            )
            c_ok, c_err = self.engine.precompile_cuda_extension_on_cpu(req.cuda_extension)
            if not c_ok:
                if is_cold:
                    with self._seq_lock:
                        self._cold_in_flight = max(0, self._cold_in_flight - 1)
                rec = self.board.record_attempt(
                    req, accepted=False, apply_mode="compile_reject", reject_reason=c_err
                )
                fut.set_result(rec)
                return

        # Priority: 0 = hot_fast (<0.2s apply, 0s graph recapture), 1 = hot_graph (~4s graph recapture), 2 = cold_restart
        prio = 2 if is_cold else (0 if getattr(req, "resolved_eval_tier", "") == "hot_fast" else 1)
        with self._seq_lock:
            self._seq += 1
            item = _QueuedItem(priority=prio, seq=self._seq, req=req, fut=fut, cpu_precheck_sec=time.monotonic() - cpu_started, source_commit=self.board.current_commit)
        if self._stop_ev.is_set() or fut.cancelled():
            if is_cold:
                with self._seq_lock:
                    self._cold_in_flight = max(0, self._cold_in_flight - 1)
            fut.cancel()
            return
        self._ready_q.put(item)
        self._event('enqueued', item)
        self._publish_queue()

    def _gpu_consumer_loop(self) -> None:
        while not self._stop_ev.is_set():
            self._active_item = None
            stop_now, _ = self.board.should_stop()
            if stop_now:
                break
            self._maybe_profile()
            self._maybe_drift_retest()
            ready_wait_started = time.monotonic()
            try:
                item = self._next_ready_item()
            except queue.Empty:
                if self._idle_started is None:
                    self._idle_started = ready_wait_started
                self._publish_queue()
                continue
            if self._idle_started is not None:
                self._no_ready_total_sec += time.monotonic()-self._idle_started
                self._idle_started = None
            req, fut = item.req, item.fut
            if not fut.set_running_or_notify_cancel():
                if item.priority == 2:
                    with self._seq_lock:
                        self._cold_in_flight = max(0, self._cold_in_flight - 1)
                continue
            self._active_item = item
            dispatch_started = time.monotonic()
            self._event('started', item, queue_wait_sec=dispatch_started-item.queued_at)
            if self.board.promotion_blocked and item.kind != 'operator_probe':
                rec = self.board.record_attempt(
                    req, accepted=False, apply_mode="precheck_reject",
                    reject_reason=(
                        "Promotion blocked: drift alarm / INVALID retry checkpoint is active; "
                        "recalibrate the champion before any further ADOPT"
                    ),
                )
                fut.set_result(rec)
                if item.priority == 2:
                    with self._seq_lock:
                        self._cold_in_flight = max(0, self._cold_in_flight - 1)
                self._completed_dispatch(item, dispatch_started)
                continue
            if item.kind=='operator_probe':
                try:
                    self._execute_probe(item)
                except Exception as exc:
                    if not fut.done():fut.set_exception(exc)
                finally:
                    self._completed_dispatch(item, dispatch_started)
                continue
            queue_wait_sec = time.monotonic() - item.queued_at
            all_l_keys = (
                set(req.launch_updates or {})
                | set(req.prefill_launch_updates or {})
                | set(req.decode_launch_updates or {})
            )
            is_cold = item.priority == 2
            measured_eval_s: Optional[float] = None
            try:
                is_cold = (self.engine.requires_structural_reload(req) if hasattr(self.engine, 'requires_structural_reload')
                           else bool(req.env_updates) or any(k not in HOT_RESIDENT_KEY_NAMES for k in all_l_keys))
                # CPU filtering is advisory; never bypass rebase/accuracy/full
                # measurement. A queued no-op must not consume a timing window.
                if hasattr(self.engine, 'is_effective_noop') and self.engine.is_effective_noop(req):
                    rec = self.board.record_attempt(req, accepted=False, apply_mode='precheck_reject',
                                                    reject_reason='No effective runtime change after queued rebase')
                    fut.set_result(rec)
                    continue
                ok, err_reason, cand_sources = _resolve_acl_verifier()(
                    req,
                    self.engine.engine_dir,
                    cli_schema=self.board.cli_schema,
                    weight_resident_only=self.board.weight_resident_only,
                    engine_internal_only=self.board.engine_internal_only,
                    cold_only_runtime=bool(getattr(self.engine, "disable_hot_runtime", False)),
                )
                if not ok:
                    rec = self.board.record_attempt(
                        req, accepted=False, apply_mode="precheck_reject", reject_reason=f"Rebase check: {err_reason}"
                    )
                    fut.set_result(rec)
                    continue
                if hasattr(self.engine, "requires_structural_reload"):
                    is_cold = self.engine.requires_structural_reload(req, candidate_sources=cand_sources)

                with self._gpu_mutex:
                    lock_started = time.monotonic()
                    # The engine reads the canonical board objects for the watermark gate.
                    self.engine.operating_point = self.board.operating_point
                    if getattr(self.engine, "run_spec", None) is None and self.board.run_spec is not None:
                        self.engine.run_spec = self.board.run_spec
                    if not getattr(self.engine, "slo_targets", None) and self.board.run_spec is not None:
                        from redrsi_serve.run_spec import derive_slo_targets
                        self.engine.slo_targets = derive_slo_targets(self.board.run_spec)
                    self.board.update_agent_status(req.agent_id, req.role, "testing_on_gpu", req.hypothesis, req.target_scope)
                    self.board.set_gpu_lock_state(
                        locked=True,
                        holder=req.agent_id,
                        stage="fast_probe_and_verify",
                        target_scope=req.target_scope,
                        ready_queue_depth=self._ready_q.qsize(),
                    )
                    res = self.engine.apply_verify_and_commit_or_revert(
                        req=req,
                        candidate_sources=cand_sources,
                        current_best_ms=self.board.current_best_ms,
                        min_gain_pct=self.min_gain_pct,
                    )
                    tel = res.setdefault("eval_telemetry", {})
                    tel.update(queue_wait_sec=round(queue_wait_sec, 3), cpu_precheck_sec=round(item.cpu_precheck_sec, 3))
                    if res.get("accepted") and res.get("probe_ms"):
                        self.board.best_probe_ms = float(res["probe_ms"])
                    measured_eval_s = float(res.get("gpu_eval_sec") or 0.0)
                    trial_status = str(res.get("trial_status") or tel.get("trial_status") or "")
                    decision_label = str(res.get("decision") or tel.get("decision") or "")
                    if trial_status == "INVALID":
                        # §4.4.5: instrument-side failure.  Not a reject, no negative KB,
                        # no no-adopt count; only the per-candidate retry budget is charged.
                        rec = self.board.record_invalid_attempt(
                            req,
                            apply_mode=str(res["apply_mode"]),
                            reject_reason=str(res.get("reject_reason") or "INVALID measurement"),
                            eval_telemetry=tel,
                            gpu_eval_sec=measured_eval_s,
                        )
                    else:
                        rec = self.board.record_attempt(
                            req,
                            accepted=bool(res["accepted"]),
                            apply_mode=str(res["apply_mode"]),
                            after_ms=res.get("after_ms"),
                            after_tok_s=res.get("after_tok_s"),
                            byte_exact_passed=bool(res.get("byte_exact_passed")),
                            unit_test_passed=bool(res.get("unit_test_passed", True)),
                            gpu_eval_sec=measured_eval_s,
                            reject_reason=str(res.get("reject_reason") or ""),
                            git_commit=str(res.get("git_commit") or ""),
                            updated_launch=res.get("updated_launch"),
                            eval_telemetry=res.get("eval_telemetry"),
                            trial_status=trial_status or None,
                            decision=decision_label or None,
                            trial_record=tel.get("trial_record"),
                        )
                    if rec.status not in ("INVALID", "ISOLATE"):
                        self.board._advance_drift_backstop_counter()
                    od = self.board.operating_point or {}
                    wdrains = tel.get("window_drains_ms") or []
                    if (rec.status not in ("INVALID", "ISOLATE") and not tel.get("service_failure")
                            and od and len(wdrains) >= 2 and od.get("cv_run") is not None):
                        from redrsi_serve.run_spec import coefficient_of_variation_pct
                        w_cv = coefficient_of_variation_pct(wdrains)
                        if w_cv is not None and float(od.get("cv_run") or 0) > 0 and w_cv > 2.0 * float(od["cv_run"]):
                            self.board.request_drift_retest("cv_run_window_2x")
                    if rec.accepted:
                        print(
                            f"[RedRSI-Serve {time.strftime('%H:%M:%S')}] [Trial #{rec.seq_id} ACCEPTED] "
                            f"role={rec.role} mode={rec.apply_mode} ({rec.gpu_eval_sec:.1f}s) -> "
                            f"{rec.after_tok_s} tok/s ({rec.speedup_pct:+.2f}%) | scope={rec.target_scope}",
                            flush=True,
                        )
                    elif rec.decision == "RESERVE":
                        print(f"[RedRSI-Serve] [Trial #{rec.seq_id} RESERVE] {rec.reject_reason[:160]}", flush=True)
                    elif rec.status in ("INVALID", "ISOLATE"):
                        print(f"[RedRSI-Serve] [Trial #{rec.seq_id} {rec.status}] {rec.reject_reason[:160]}", flush=True)
                    else:
                        short_rej = str(rec.reject_reason or "").splitlines()[0][:120]
                        print(
                            f"[RedRSI-Serve {time.strftime('%H:%M:%S')}] [Trial #{rec.seq_id} REJECTED] "
                            f"role={rec.role} mode={rec.apply_mode} ({rec.gpu_eval_sec:.1f}s) | {short_rej}",
                            flush=True,
                        )
                    if (self.evolver is not None and rec.status not in ("INVALID", "ISOLATE")
                            and rec.decision != "RESERVE"):
                        try:
                            self.evolver.record_attempt_outcome(
                                agent_id=req.agent_id,
                                role=req.role,
                                target_scope=req.target_scope,
                                accepted=rec.accepted,
                                speedup_pct=rec.speedup_pct,
                                after_tok_s=rec.after_tok_s,
                                reject_reason=rec.reject_reason,
                                eval_telemetry=rec.eval_telemetry,
                                current_commit=self.board.current_commit,
                                stage_waterfall=(self.board.profiler_report or {}).get("stage_waterfall"),
                                operating_point=self.board.operating_point_summary() if self.board.operating_point else None,
                            )
                            self.board.workflow_evolution = self.evolver.summary_dict()
                        except Exception:
                            pass
                    if rec.accepted:
                        self.board.update_runtime_context(getattr(self.engine, "accepted_runtime_launch", {}),
                                                          float(getattr(self.engine, "baseline_startup_sec", 0)),
                                                          getattr(self.engine, "resident_buffer_rows", {}),
                                                          getattr(self.engine, "accepted_runtime_capabilities", {}))
                        try:
                            from redrsi_serve.deliverable import export_out_of_the_box_deliverable
                            export_out_of_the_box_deliverable(self.engine, self.board)
                        except Exception:
                            pass
                        self._schedule_profile()
                    elif self._profile_refresh_due(rec):
                        self.request_profile_refresh("consecutive_no_gain")

                    self.board.set_gpu_lock_state(
                        locked=False,
                        holder="",
                        stage="idle",
                        target_scope="",
                        ready_queue_depth=self._ready_q.qsize(),
                        add_busy_s=time.monotonic() - lock_started,
                    )
                fut.set_result(rec)
            except Exception as exc:
                self.board.set_gpu_lock_state(locked=False, ready_queue_depth=self._ready_q.qsize())
                rec = self.board.record_attempt(
                    req, accepted=False, apply_mode="runtime_error", reject_reason=f"Scheduler error: {exc}"
                )
                if not fut.done():
                    fut.set_result(rec)
            finally:
                self._completed_dispatch(item, dispatch_started, measured_eval_sec=measured_eval_s)
                if self.evolver is not None and self.team_mgr_ref is not None and getattr(self.team_mgr_ref, "agent_mode", "parallel") == "parallel":
                    try:
                        self.evolver.autoscale_fleet(team_mgr=self.team_mgr_ref, board=self.board, scheduler=self)
                        self.board.workflow_evolution = self.evolver.summary_dict()
                    except Exception:
                        pass
                self._append_evolution_telemetry_row()
                with self._seq_lock:
                    if is_cold:
                        self._cold_in_flight = max(0, self._cold_in_flight - 1)
                        self._cold_evals_total += 1
                        self._hot_evals_since_cold = 0
                    else:
                        self._hot_evals_since_cold += 1

    def _append_evolution_telemetry_row(self) -> None:
        """Persist fine-grained Static vs Dynamic Workflow & Tier telemetry (`evolution_telemetry.jsonl`) for paper ablation plots."""
        if getattr(self, "_stop_ev", None) is not None and self._stop_ev.is_set():
            return
        try:
            b_dict = self.board.full_dict()
            acc = list(b_dict.get("accepted_ledger") or [])
            rej = list(b_dict.get("rejected_ledger") or [])
            gpu_rej = [
                r for r in rej
                if str(r.get("apply_mode") or "") not in ("precheck_reject", "unit_test_reject", "syntax_reject")
                and float(r.get("gpu_eval_sec") or 0.0) > 0.05
            ]
            total_gpu = len(acc) + len(gpu_rej)
            wasted_pct = round(100.0 * len(gpu_rej) / max(1, total_gpu), 2)

            tier_counts = {"hot_fast": 0, "hot_graph": 0, "cold_restart": 0}
            for item in acc + gpu_rej:
                am = str(item.get("apply_mode") or "")
                rt = str((item.get("eval_telemetry") or {}).get("resolved_eval_tier") or "")
                if rt == "hot_fast" or am == "hot_sched":
                    tier_counts["hot_fast"] += 1
                elif rt == "cold_restart" or am == "structural_reload":
                    tier_counts["cold_restart"] += 1
                else:
                    tier_counts["hot_graph"] += 1

            active_roles: List[str] = []
            if self.team_mgr_ref is not None:
                with self.team_mgr_ref._lock:
                    active_roles = sorted(
                        w.role for w in self.team_mgr_ref.workers.values()
                        if w.role != "global_coordinator"
                    )

            hotspots = list(b_dict.get("hotspots") or (b_dict.get("profiler_report") or {}).get("hotspots") or [])
            k_pct = c_pct = sg_pct = 0.0
            for hs in hotspots:
                nm = str(hs.get("name") or hs.get("kernel") or "").lower()
                sh = float(hs.get("pct") or hs.get("gpu_pct") or 0.0)
                if any(t in nm for t in ("nccl", "allreduce", "all_reduce", "allgather", "alltoall", "cross_device", "hccl", "multicast")):
                    c_pct += sh
                elif any(t in nm for t in ("copy", "cat", "index", "radix", "sample", "topk", "verify", "spec", "draft")):
                    sg_pct += sh
                else:
                    k_pct += sh
            tot_sh = k_pct + c_pct + sg_pct
            if tot_sh > 0:
                k_pct, c_pct, sg_pct = round(100.0 * k_pct / tot_sh, 1), round(100.0 * c_pct / tot_sh, 1), round(100.0 * sg_pct / tot_sh, 1)

            base_tps = float(b_dict.get("baseline_tok_s") or 0.0)
            best_tps = float(b_dict.get("current_best_tok_s") or base_tps)
            ev_meta = b_dict.get("workflow_evolution") or {}
            row = {
                "ts": round(time.time(), 2),
                "wall_min": round(float(b_dict.get("wall_sec") or 0.0) / 60.0, 2),
                "workflow_mode": "dynamic" if self.evolver is not None else "static",
                "generation": int(ev_meta.get("generation") or 1),
                "synth_mode": str(ev_meta.get("default_mode") or "fixed_two_call"),
                "baseline_tok_s": round(base_tps, 2),
                "best_tok_s": round(best_tps, 2),
                "speedup_mult": round(best_tps / base_tps, 4) if base_tps > 0 else 1.0,
                "active_specialist_roles": active_roles,
                "bottleneck_shares": {"kernel_pct": k_pct, "comm_pct": c_pct, "sched_graph_pct": sg_pct},
                "total_gpu_trials": total_gpu,
                "accepted_trials": len(acc),
                "zero_gain_gpu_trials": len(gpu_rej),
                "wasted_trial_pct": wasted_pct,
                "tier_counts": tier_counts,
            }
            tel_fp = self.board.run_dir / "evolution_telemetry.jsonl"
            with tel_fp.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass
