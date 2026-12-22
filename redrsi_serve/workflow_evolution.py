"""Online Workflow Self-Evolution & Dynamic Multi-Agent Fleet Autoscaler (`workflow_evolution.py`).

Implements closed-loop system + workflow co-evolution strictly within each scenario run
(zero cross-scenario hardcoded leakage):
1. Bounded Dynamic Fleet Autoscaling (`min_agents <= active_specialists <= max_agents`):
   - Deterministic + Coordinator-assisted pruning of inapplicable, redundant, or ineffective agents.
   - Automatic Profiler-driven backfilling of missing bottleneck specialists & GPU-starvation scale-up.
   - Strict rejection of non-optimizing "read-only / capture verbatim" pseudo-worker spawns.
2. Online Workflow Self-Evolution & Experience Iteration:
   - Adaptive execution mode selection (`turbo_fused` single-pass Analyze+Implement vs `precision_split` wide-AST mode)
     driven by live GPU queue starvation (`no_ready_streak_sec`) and per-agent failure taxonomy.
   - Instant cross-agent Dead-Symbol Blacklist (`rebound_call_counts == 0` -> 0ms CPU preflight block).
   - Post-commit bottleneck shift & synergy lesson distillation persisted to `workflow_evolution_state.json`.
"""

from __future__ import annotations

import json
import pathlib
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


READONLY_SPAWN_PATTERNS: Tuple[str, ...] = (
    "do not edit",
    "capture verbatim",
    "extract and return",
    "read-only",
    "only inspect",
    "just read",
)


class WorkflowAndFleetEvolver:
    """Thread-safe controller for dynamic specialist scaling and online workflow self-evolution."""

    def __init__(
        self,
        run_dir: pathlib.Path,
        *,
        min_agents: int = 3,
        max_agents: int = 8,
        enable_turbo_fusion: bool = True,
    ) -> None:
        self.run_dir = run_dir
        self.min_agents = max(1, int(min_agents))
        self.max_agents = max(self.min_agents, int(max_agents))
        self.enable_turbo_fusion = bool(enable_turbo_fusion)
        self.state_file = run_dir / "workflow_evolution_state.json"
        self._lock = threading.Lock()

        self.generation: int = 1
        self.dead_symbols: Dict[str, str] = {}  # symbol_tag -> reason
        self.evolved_guardrails: List[str] = []
        self.synergy_clues: List[str] = []
        self.agent_stats: Dict[str, Dict[str, Any]] = {}
        self.retired_roles: Dict[str, Dict[str, Any]] = {}  # role -> {ts, commit, reason}
        self.evolution_events: List[Dict[str, Any]] = []
        self._last_autoscale_ts: float = 0.0
        # 红藤 3.0 §5.1: the current OperatingPoint is an additional fleet-evolution input.
        self.last_operating_point: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Persistence & Snapshot
    # ------------------------------------------------------------------

    def summary_dict(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "generation": self.generation,
                "bounds": {"min_agents": self.min_agents, "max_agents": self.max_agents},
                "enable_turbo_fusion": self.enable_turbo_fusion,
                "dead_symbols_count": len(self.dead_symbols),
                "dead_symbols": dict(list(self.dead_symbols.items())[-20:]),
                "evolved_guardrails": list(self.evolved_guardrails[-12:]),
                "synergy_clues": list(self.synergy_clues[-10:]),
                "retired_roles": dict(self.retired_roles),
                "recent_events": list(self.evolution_events[-20:]),
                "operating_point_context": dict(self.last_operating_point or {}) if self.last_operating_point else None,
            }

    def _persist_unlocked(self) -> None:
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_suffix(".tmp")
            tmp.write_text(json.dumps({
                "generation": self.generation,
                "bounds": {"min_agents": self.min_agents, "max_agents": self.max_agents},
                "dead_symbols": self.dead_symbols,
                "evolved_guardrails": self.evolved_guardrails,
                "synergy_clues": self.synergy_clues,
                "agent_stats": self.agent_stats,
                "retired_roles": self.retired_roles,
                "evolution_events": self.evolution_events[-60:],
                "updated_ts": round(time.time(), 2),
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.state_file)
        except OSError:
            pass

    def _record_event_unlocked(self, kind: str, detail: str, meta: Optional[Dict[str, Any]] = None) -> None:
        self.evolution_events.append({
            "ts": round(time.time(), 2),
            "generation": self.generation,
            "kind": kind,
            "detail": detail[:240],
            **(meta or {}),
        })

    # ------------------------------------------------------------------
    # Per-Agent Workflow Policy & Online Self-Evolution
    # ------------------------------------------------------------------

    def get_agent_workflow_config(
        self,
        agent_id: str,
        role: str,
        *,
        agent_mode: str = "parallel",
        ready_q_depth: int = 0,
        no_ready_streak_sec: float = 0.0,
    ) -> Dict[str, Any]:
        """Return evolved per-round workflow parameters for `agent_id`."""
        with self._lock:
            st = self.agent_stats.get(agent_id) or {}
            precision_rounds_left = int(st.get("precision_rounds_left") or 0)
            dead_syms = sorted(self.dead_symbols.keys())[-16:]
            guardrails = list(self.evolved_guardrails[-8:])
            clues = list(self.synergy_clues[-6:])
            gen = self.generation

        if precision_rounds_left > 0:
            return {
                "generation": gen,
                "execution_mode": "precision_split",
                "inv_soft_steps": 1,
                "inv_hard_steps": 2,
                "inv_soft_sec": 35.0,
                "inv_hard_sec": 70.0,
                "fuse_analyze_implement": False,
                "source_window_per_item": 8500,
                "source_window_total": 26000,
                "impl_temperature": 0.12,
                "dead_symbols": dead_syms,
                "evolved_guardrails": guardrails,
                "synergy_clues": clues,
            }

        # In parallel RSI mode (or under GPU queue starvation), fuse Analyze+Implement once target spans are resolved
        starving = (ready_q_depth == 0 and no_ready_streak_sec >= 15.0)
        use_turbo = self.enable_turbo_fusion and (agent_mode == "parallel" or starving)
        return {
            "generation": gen,
            "execution_mode": "turbo_fused" if use_turbo else "standard_6step",
            "inv_soft_steps": 1,
            "inv_hard_steps": 2 if use_turbo else 3,
            "inv_soft_sec": 30.0,
            "inv_hard_sec": 65.0,
            "fuse_analyze_implement": use_turbo,
            "source_window_per_item": 6500,
            "source_window_total": 20000,
            "impl_temperature": 0.22,
            "dead_symbols": dead_syms,
            "evolved_guardrails": guardrails,
            "synergy_clues": clues,
        }

    def check_dead_symbol_preflight(self, edits: List[Any]) -> Optional[str]:
        """0ms CPU block if EVERY edited `module:symbol` was already proven to have 0 runtime calls."""
        if not edits:
            return None
        with self._lock:
            if not self.dead_symbols:
                return None
            matched: List[str] = []
            for e in edits:
                fp = str(getattr(e, "file_path", "") or "").strip()
                sym = str(getattr(e, "symbol_name", "") or "").strip()
                if not fp or not sym:
                    return None
                mod_short = pathlib.Path(fp).stem
                key1 = f"{mod_short}:{sym}"
                key2 = f"{fp}::{sym}"
                if key1 in self.dead_symbols:
                    matched.append(key1)
                elif key2 in self.dead_symbols:
                    matched.append(key2)
                else:
                    return None
            if matched:
                return (
                    f"Evolved Dead-Symbol Guardrail blocked `{matched}` in 0ms: prior profiler/hook telemetry proved "
                    "0 runtime & graph-capture calls on this symbol. Target a live symbol in `profiler_verified_python_hotpaths`!"
                )
        return None

    def record_abstain(self, agent_id: str, role: str) -> None:
        """Escalate an abstaining agent to wide-AST `precision_split` mode so it inspects deeper method bodies instead of repeating empty turbo loops."""
        with self._lock:
            st = self.agent_stats.setdefault(agent_id, {"role": role})
            st["abstains"] = int(st.get("abstains") or 0) + 1
            st["precision_rounds_left"] = 2
            self._persist_unlocked()

    def record_preflight_block(self, agent_id: str, role: str, error_text: str) -> None:
        with self._lock:
            st = self.agent_stats.setdefault(agent_id, {"role": role})
            st["preflight_blocks"] = int(st.get("preflight_blocks") or 0) + 1
            st["consecutive_preflight_blocks"] = int(st.get("consecutive_preflight_blocks") or 0) + 1
            if "not found verbatim" in error_text or "SyntaxError" in error_text:
                st["precision_rounds_left"] = 2
                self.generation += 1
                self._record_event_unlocked(
                    "workflow_precision_escalation",
                    f"Escalated `{agent_id}` to wide-AST `precision_split` mode (temp=0.12) after verbatim/syntax preflight miss.",
                    {"agent_id": agent_id, "role": role},
                )
            if "Cannot set `chunked_prefill_size" in error_text or "Native CPU configuration validation:" in error_text:
                rule = error_text.strip().splitlines()[-1][:200]
                if rule and rule not in self.evolved_guardrails:
                    self.evolved_guardrails.append(f" Coupled/Native Config Guard: {rule}")
                    self.generation += 1
                    self._record_event_unlocked("guardrail_distilled", rule, {"agent_id": agent_id})
            self._persist_unlocked()

    def record_attempt_outcome(
        self,
        *,
        agent_id: str,
        role: str,
        target_scope: str,
        accepted: bool,
        speedup_pct: float,
        after_tok_s: Optional[float],
        reject_reason: str,
        eval_telemetry: Optional[Dict[str, Any]],
        current_commit: str,
        stage_waterfall: Optional[Dict[str, Any]] = None,
        operating_point: Optional[Dict[str, Any]] = None,
    ) -> None:
        tel = eval_telemetry or {}
        with self._lock:
            if operating_point:
                self.last_operating_point = dict(operating_point)
            st = self.agent_stats.setdefault(agent_id, {"role": role})
            st["consecutive_preflight_blocks"] = 0
            if int(st.get("precision_rounds_left") or 0) > 0:
                st["precision_rounds_left"] = max(0, int(st["precision_rounds_left"]) - 1)

            if accepted:
                st["accepts"] = int(st.get("accepts") or 0) + 1
                st["consecutive_rejects"] = 0
                st["dead_hits"] = 0
                # Clear role retirement cooldowns because the accepted head shifted runtime behavior!
                self.retired_roles.clear()
                self.generation += 1
                wf_str = ""
                if isinstance(stage_waterfall, dict) and stage_waterfall:
                    p_pct = stage_waterfall.get("prefill_share_pct") or stage_waterfall.get("prefill_pct")
                    d_pct = stage_waterfall.get("decode_share_pct") or stage_waterfall.get("decode_pct")
                    if p_pct is not None and d_pct is not None:
                        wf_str = f" (Current waterfall: Prefill={p_pct}%, Decode={d_pct}%)"
                clue = (
                    f"[Gen {self.generation}] `{role}` landed `{target_scope}` ({speedup_pct:+.2f}% -> {after_tok_s} tok/s){wf_str}. "
                    "Re-evaluate orthogonal bottlenecks on top of this new baseline!"
                )
                self.synergy_clues.append(clue)
                self._record_event_unlocked(
                    "milestone_synergy_evolved",
                    clue,
                    {"agent_id": agent_id, "role": role, "speedup_pct": speedup_pct, "commit": current_commit},
                )
            else:
                is_transient = any(
                    k in (reject_reason or "")
                    for k in ("Cold-restart rate gate", "Duplicate patch", "No effective runtime change")
                )
                if not is_transient:
                    st["consecutive_rejects"] = int(st.get("consecutive_rejects") or 0) + 1

                # Harvest 0-call dead symbols so NO agent repeats them!
                call_counts = tel.get("rebound_call_counts") or {}
                if isinstance(call_counts, dict) and call_counts:
                    dead_now = [sym for sym, cnt in call_counts.items() if int(cnt or 0) == 0]
                    if dead_now and len(dead_now) == len(call_counts):
                        st["dead_hits"] = int(st.get("dead_hits") or 0) + 1
                        added = []
                        for ds in dead_now:
                            if ds not in self.dead_symbols:
                                self.dead_symbols[ds] = f"0 runtime calls in #{target_scope}"
                                added.append(ds)
                        if added:
                            self.generation += 1
                            msg = f"Blacklisted dead symbol(s) {added} (0 runtime/capture calls) across all agents."
                            self.evolved_guardrails.append(f"Dead-Branch Ban: Never edit {added} (verified 0 runtime calls).")
                            self._record_event_unlocked("dead_symbol_blacklisted", msg, {"symbols": added, "agent_id": agent_id})

                if "Hot module deletion/replacement" in (reject_reason or "") or "Hot code swap failed" in (reject_reason or ""):
                    rule = "Hot-Swap Rule: Keep existing top-level class/function definitions intact; add helpers or mutate methods in-place."
                    if rule not in self.evolved_guardrails:
                        self.evolved_guardrails.append(rule)
                        self.generation += 1
                        self._record_event_unlocked("hot_swap_guardrail_added", rule, {"agent_id": agent_id})

            self._persist_unlocked()

    # ------------------------------------------------------------------
    # Dynamic Specialist Demand Scoring & Bounded Fleet Autoscaling
    # ------------------------------------------------------------------

    def validate_spawn_request(self, payload: Dict[str, Any]) -> Tuple[bool, str]:
        mission = str(payload.get("mission") or payload.get("reason") or "").lower()
        for pat in READONLY_SPAWN_PATTERNS:
            if pat in mission:
                return False, f"Blocked read-only pseudo-worker spawn matching {pat!r}; specialists must propose executable optimizations."
        return True, "ok"

    def compute_bottleneck_role_demand(self, board_dict: Dict[str, Any]) -> List[Tuple[str, float, str]]:
        """Score specialist roles strictly from live Profiler hotspots, waterfall, and topology."""
        topo = str(board_dict.get("topology_summary") or "")
        is_1p1d = "1P1D" in topo
        hotspots = board_dict.get("hotspots") or []
        wf = board_dict.get("stage_waterfall") or {}
        prof_rep = board_dict.get("profiler_report") or {}
        py_hot = prof_rep.get("live_python_hotpaths") or []
        arch_info = ((prof_rep.get("model_introspection") or {}).get("arch_summary") or {})
        n_experts = int(arch_info.get("n_routed_experts") or 1)  # default non-zero unless explicitly 0
        if "n_routed_experts" in arch_info and arch_info.get("n_routed_experts") == 0:
            n_experts = 0

        scores: Dict[str, float] = {
            "schedule": 26.0,
            "spec_graph": 22.0,
            "comm_compile": 20.0,
            "model_layer": 20.0,
            "kernel_attn": 20.0,
            "kernel_moe": 20.0 if n_experts > 0 else 0.0,
            "kernel_norm": 16.0,
            "pd_kv_transport": 28.0 if is_1p1d else 0.0,
        }
        reasons: Dict[str, str] = {r: f"Optimize active {r} bottlenecks from live profiler" for r in scores}

        for h in hotspots[:12]:
            kname = str(h.get("name") or h.get("kernel") or "").lower()
            share = float(h.get("share_pct") or h.get("cuda_time_pct") or h.get("device_time_pct") or 5.0)
            if any(w in kname for w in ("allreduce", "all_reduce", "nccl", "hccl", "rccl", "allgather", "a2a", "all_to_all", "cross_device")):
                scores["comm_compile"] += share * 1.4
                reasons["comm_compile"] = f"Target collective hotspot `{kname[:48]}` ({share:.1f}% device share)"
            if any(w in kname for w in ("attn", "flash", "mla", "kda", "mamba", "fla", "rope", "rotary", "page", "kv")):
                scores["kernel_attn"] += share * 1.3
                reasons["kernel_attn"] = f"Target attention/sequence kernel `{kname[:48]}` ({share:.1f}% device share)"
            if n_experts > 0 and any(w in kname for w in ("moe", "topk", "expert", "cutlass", "gemm", "marlin", "fp8", "w4a8", "grouped")):
                scores["kernel_moe"] += share * 1.3
                reasons["kernel_moe"] = f"Target MoE/GEMM hotspot `{kname[:48]}` ({share:.1f}% device share)"
            if any(w in kname for w in ("norm", "rms", "silu", "act", "ihc", "engram", "residual", "elementwise", "quant")):
                scores["kernel_norm"] += share * 1.25
                reasons["kernel_norm"] = f"Target Norm/Activation/Prologue hotspot `{kname[:48]}` ({share:.1f}% device share)"

        prefill_pct = float(wf.get("prefill_share_pct") or wf.get("prefill_pct") or 50.0)
        decode_pct = float(wf.get("decode_share_pct") or wf.get("decode_pct") or 50.0)
        if prefill_pct >= 60.0:
            scores["schedule"] += 15.0
            reasons["schedule"] = f"Prefill dominates ({prefill_pct:.1f}%): optimize chunked_prefill_size, batching & KV/Radix admission"
        if decode_pct >= 45.0:
            scores["spec_graph"] += 16.0
            reasons["spec_graph"] = f"Decode share is {decode_pct:.1f}%: optimize speculative decoding (MTP/NEXTN/DFLY/EAGLE) & decode graph capture"
        if py_hot:
            scores["model_layer"] += 10.0

        # 红藤 3.0 §5.1: the operating point is an extra fleet-evolution input.  The mapping
        # from working-point context to roles is intentionally left to this evolver; it is
        # surfaced in every demand reason rather than hard-coded as a fixed policy.
        op_ctx = board_dict.get("operating_point") or {}
        if op_ctx:
            context_note = (
                f" | working point C={op_ctx.get('client_concurrency')} "
                f"W={op_ctx.get('serving_width')} mode={op_ctx.get('watermark_mode')} "
                f"viol={op_ctx.get('viol')} g={op_ctx.get('g')}%"
            )
            for role_name in reasons:
                reasons[role_name] = reasons[role_name] + context_note

        ranked = sorted(
            [(r, round(sc, 2), reasons[r]) for r, sc in scores.items() if sc > 0.0],
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked

    def autoscale_fleet(
        self,
        *,
        team_mgr: Any,
        board: Any,
        scheduler: Any,
        force: bool = False,
    ) -> List[str]:
        """Deterministic bounded autoscaling (`[min_agents, max_agents]`): prune ineffective/redundant, backfill missing."""
        now = time.time()
        if not force and (now - self._last_autoscale_ts) < 18.0:
            return []
        self._last_autoscale_ts = now

        actions_taken: List[str] = []
        full = board.full_dict()
        operating_point = full.get("operating_point") or {}
        if operating_point:
            self.last_operating_point = board.operating_point_summary() if hasattr(board, "operating_point_summary") else operating_point
        current_commit = str(full.get("current_commit") or "")
        is_1p1d = "1P1D" in str(full.get("topology_summary") or "")
        arch_summary = (((board.model_introspection or {}).get("arch_summary")) or {})
        has_arch = bool(arch_summary.get("architectures"))
        n_experts = int(arch_summary.get("n_routed_experts") or 0)

        gl = full.get("gpu_lock") or {}
        sched_info = gl.get("scheduler") or {}
        ready_q = int(gl.get("ready_queue_depth") or 0)
        no_ready_streak = float(sched_info.get("no_ready_streak_sec") or 0.0)
        ds_tel = full.get("deepseek_telemetry") or {}
        ds_waiting = int(ds_tel.get("waiting_reqs") or 0)

        live_agents = {str(a.get("agent_id")): a for a in (full.get("agents") or [])}
        with team_mgr._lock:
            active_workers = {aid: w for aid, w in team_mgr.workers.items() if w.role != "global_coordinator"}

        role_counts: Dict[str, int] = {}
        for w in active_workers.values():
            role_counts[w.role] = role_counts.get(w.role, 0) + 1

        # 1. AUTO-PRUNE: Inapplicable, Redundant Clones, or Ineffective/Stalled Agents (respecting `min_agents`)
        prune_candidates: List[Tuple[int, str, str, str]] = []  # (priority, aid, role, reason)
        with self._lock:
            for aid, w in active_workers.items():
                role = w.role
                ag = live_agents.get(aid) or {}
                accepts = int(ag.get("accepts") or 0)
                cons_rej = int(ag.get("consecutive_rejects") or 0)
                dead_hits = int(ag.get("dead_path_hits") or 0)
                st_local = self.agent_stats.get(aid) or {}
                cons_pf = int(st_local.get("consecutive_preflight_blocks") or 0)

                if (role == "pd_kv_transport" and not is_1p1d) or (role == "kernel_moe" and has_arch and n_experts == 0):
                    prune_candidates.append((0, aid, role, f"auto_prune_inapplicable({role})"))
                    continue
                if role_counts.get(role, 0) > 1 and accepts == 0:
                    if cons_rej >= 2 or cons_pf >= 2 or (ready_q >= 3 and ds_waiting >= 3):
                        prune_candidates.append((1, aid, role, f"auto_prune_redundant_clone(rej={cons_rej},pf={cons_pf},rq={ready_q})"))
                        continue
                if accepts == 0 and (cons_rej >= 3 or dead_hits >= 2 or cons_pf >= 3):
                    prune_candidates.append((2, aid, role, f"auto_prune_ineffective(rej={cons_rej},dead={dead_hits},pf={cons_pf})"))

        ranked_demand = self.compute_bottleneck_role_demand(full)
        with self._lock:
            rotatable_missing = sum(
                1
                for r_cand, sc_cand, _ in ranked_demand
                if sc_cand >= 18.0
                and role_counts.get(r_cand, 0) == 0
                and not (
                    self.retired_roles.get(r_cand)
                    and self.retired_roles[r_cand].get("commit") == current_commit
                    and (now - float(self.retired_roles[r_cand].get("ts") or 0)) < 240.0
                )
            )

        prune_candidates.sort(key=lambda x: x[0])
        cur_cnt = len(active_workers)
        rotation_budget = rotatable_missing
        for prio, aid, role, why in prune_candidates:
            if prio > 0 and cur_cnt <= self.min_agents:
                if rotation_budget <= 0:
                    break
                rotation_budget -= 1
            res = team_mgr.remove_agent_online(aid, reason=why, force=True)
            if res.get("ok"):
                cur_cnt -= 1
                role_counts[role] = max(0, role_counts.get(role, 1) - 1)
                actions_taken.append(f"removed {aid} [{role}]: {why}")
                with self._lock:
                    if role_counts.get(role, 0) == 0:
                        self.retired_roles[role] = {"ts": now, "commit": current_commit, "reason": why}
                    self.generation += 1
                    self._record_event_unlocked("fleet_auto_prune", f"Pruned `{aid}` ({role}): {why}", {"agent_id": aid, "role": role})
                    self._persist_unlocked()

        # 2. AUTO-BACKFILL MISSING ROLES & GPU-STARVATION SCALE-UP (respecting `max_agents`)
        llm_overloaded = ds_waiting >= 6

        # 2A: Ensure `cur_cnt >= min_agents` and backfill high-demand missing roles (0 active workers)
        for role, score, mission_hint in ranked_demand:
            if cur_cnt >= self.max_agents:
                break
            if llm_overloaded and cur_cnt >= self.min_agents:
                break
            if role_counts.get(role, 0) > 0:
                continue
            with self._lock:
                ret = self.retired_roles.get(role)
            # Cooldown: if retired on this exact commit within the last 240s, wait unless below `min_agents`
            if ret and ret.get("commit") == current_commit and (now - float(ret.get("ts") or 0)) < 240.0 and cur_cnt >= self.min_agents:
                continue
            if score < 18.0 and cur_cnt >= self.min_agents:
                continue

            evolved_mission = (
                f"[Auto-Backfilled Gen {self.generation}] {mission_hint}. "
                "Strictly avoid prior rejected patches and dead symbols in `workflow_evolution`."
            )
            sp = team_mgr.spawn_agent_online(
                {"role": role, "agent_id": f"agent_{role}", "mission": evolved_mission},
                reason=f"auto_backfill_missing_role(score={score})",
            )
            if sp.get("ok"):
                cur_cnt += 1
                role_counts[role] = role_counts.get(role, 0) + 1
                actions_taken.append(f"backfilled {sp['agent_id']} [{role}] (score={score})")
                with self._lock:
                    self.retired_roles.pop(role, None)
                    self.generation += 1
                    self._record_event_unlocked(
                        "fleet_auto_backfill",
                        f"Backfilled missing role `{role}` (`{sp['agent_id']}`, demand={score})",
                        {"agent_id": sp["agent_id"], "role": role, "demand_score": score},
                    )
                    self._persist_unlocked()

        # 2B: Starvation Scale-Up — if GPU ReadyQ is empty for >=35s and LLM has headroom, add a focused worker on #1 bottleneck
        if (
            cur_cnt < self.max_agents
            and ready_q == 0
            and no_ready_streak >= 35.0
            and ds_waiting <= 2
            and ranked_demand
        ):
            for top_role, top_score, top_hint in ranked_demand[:3]:
                if role_counts.get(top_role, 0) < 2:
                    sp2 = team_mgr.spawn_agent_online(
                        {
                            "role": top_role,
                            "agent_id": f"agent_{top_role}_boost",
                            "mission": f"[GPU-Starvation Boost] Propose a fast orthogonal weight-resident optimization: {top_hint}",
                        },
                        reason=f"auto_scale_starvation(no_ready={no_ready_streak:.0f}s,score={top_score})",
                    )
                    if sp2.get("ok"):
                        cur_cnt += 1
                        actions_taken.append(f"boosted {sp2['agent_id']} [{top_role}]")
                        with self._lock:
                            self.generation += 1
                            self._record_event_unlocked(
                                "fleet_starvation_boost",
                                f"Spawned `{sp2['agent_id']}` on top bottleneck `{top_role}` (GPU idle {no_ready_streak:.0f}s)",
                                {"agent_id": sp2["agent_id"], "role": top_role},
                            )
                            self._persist_unlocked()
                    break

        return actions_taken
