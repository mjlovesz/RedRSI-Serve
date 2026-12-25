"""Closed-loop capacity-candidate frontier exported with StageReport.

This is selection evidence for the outer workflow, not a capacity verdict.  The
inner gate and RunSpec stay unchanged: a feasible candidate can enter this
frontier whether its decision was ADOPT, RESERVE, or a feasible REJECT.  The
outer workflow must re-deploy any selected candidate and confirm it with
open-arrival windows before using it as capacity evidence.

The frontier keeps the entry and champion references, plus a bounded number of
non-dominated measured candidates.  Dominance is evaluated on three smaller-is-
better objectives: drain_ms, p50_ttft_ms / its limit, and avg_tpot_ms / its limit.
Dominance reuses the frozen OperatingPoint g (drain) and eps (watermark ratios)
so a difference inside the inner noise tolerance is treated as a tie.  Final
choice among more non-dominated candidates than reserve slots is deterministic
and never changes an inner decision.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .run_spec import compute_watermark, drain_gain_ok


CAPACITY_FRONTIER_VERSION = "1.0"
OBJECTIVES = ("drain_ms", "ttft_ratio", "tpot_ratio")


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _field(item: Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _ratios(measurement: Mapping[str, Any], effective_slo: Mapping[str, Any]) -> Optional[Dict[str, float]]:
    try:
        wm = compute_watermark(dict(measurement), dict(effective_slo))
    except (TypeError, ValueError, KeyError):
        return None
    if not wm.get("available"):
        return None
    out: Dict[str, float] = {}
    for item in wm.get("violations") or []:
        metric = item.get("metric")
        ratio = _finite(item.get("ratio"))
        if metric in ("p50_ttft_ms", "avg_tpot_ms") and ratio is not None:
            out["ttft_ratio" if metric == "p50_ttft_ms" else "tpot_ratio"] = ratio
    if "ttft_ratio" not in out or "tpot_ratio" not in out:
        return None
    out["watermark_viol"] = float(wm.get("viol") or 0.0)
    out["watermark_feasible"] = bool(wm.get("feasible"))
    return out


def _candidate(
    *,
    candidate_id: str,
    slot: str,
    decision: str,
    snapshot_ref: str,
    commit: str,
    drain_ms: Any,
    p50_ttft_ms: Any,
    avg_tpot_ms: Any,
    ratios: Optional[Mapping[str, float]],
    watermark_feasible: bool,
    quality_passed: bool,
    reproducible: bool,
    target_scope: str = "",
    role: str = "",
) -> Optional[Dict[str, Any]]:
    drain = _finite(drain_ms)
    ttft = _finite(p50_ttft_ms)
    tpot = _finite(avg_tpot_ms)
    if drain is None or ttft is None or tpot is None or not ratios:
        return None
    return {
        "candidate_id": str(candidate_id),
        "slot": slot,
        "decision": str(decision),
        "snapshot_ref": str(snapshot_ref),
        "commit": str(commit),
        "target_scope": str(target_scope or ""),
        "role": str(role or ""),
        "drain_ms": drain,
        "p50_ttft_ms": ttft,
        "avg_tpot_ms": tpot,
        "ttft_ratio": float(ratios["ttft_ratio"]),
        "tpot_ratio": float(ratios["tpot_ratio"]),
        "watermark_viol": max(float(ratios["ttft_ratio"]), float(ratios["tpot_ratio"])),
        "watermark_feasible": bool(watermark_feasible),
        "quality_passed": bool(quality_passed),
        "reproducible": bool(reproducible),
    }


def _reference_candidate(
    snapshot: Mapping[str, Any], effective_slo: Mapping[str, Any], *, candidate_id: str,
    decision: str, commit: str, all_feasible: Optional[bool],
) -> Optional[Dict[str, Any]]:
    ratios = _ratios(snapshot, effective_slo)
    if ratios is None:
        return None
    ref = f"git:{commit}" if commit else ""
    feasible = bool(ratios["watermark_feasible"] and all_feasible is not False)
    return _candidate(
        candidate_id=candidate_id, slot=candidate_id, decision=decision,
        snapshot_ref=ref, commit=commit,
        drain_ms=snapshot.get("drain_ms"), p50_ttft_ms=snapshot.get("p50_ttft_ms"),
        avg_tpot_ms=snapshot.get("avg_tpot_ms"), ratios=ratios,
        watermark_feasible=feasible, quality_passed=True, reproducible=bool(ref),
    )


def candidate_from_attempt(record: Any, effective_slo: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Return frontier evidence for a completed, feasible, reproducible attempt.

    Screening-only records, INVALID/ISOLATE/ERROR records, infeasible outcomes,
    and records without a recoverable snapshot do not enter the frontier.
    """
    telemetry = _field(record, "eval_telemetry") or {}
    trial = telemetry.get("trial_record") if isinstance(telemetry, Mapping) else None
    if not isinstance(trial, Mapping):
        return None
    if trial.get("status") != "MEASURED" or trial.get("feasible") is not True:
        return None
    if trial.get("evidence_valid") is False:
        return None
    quality = trial.get("quality_result")
    if isinstance(quality, Mapping) and quality.get("accuracy_ok") is False:
        return None
    ratios = _ratios(trial, effective_slo)
    if ratios is None or not ratios["watermark_feasible"]:
        return None
    commit = str(_field(record, "git_commit") or trial.get("git_commit") or "")
    archived = str(telemetry.get("capacity_ref") or telemetry.get("explore_ref") or "")
    snapshot_ref = archived or (f"git:{commit}" if commit else "")
    if not snapshot_ref:
        return None
    seq = _field(record, "seq_id")
    candidate_id = str(trial.get("trial_id") or trial.get("candidate_id") or f"attempt-{seq}")
    return _candidate(
        candidate_id=candidate_id,
        slot="candidate",
        decision=str(trial.get("decision") or ""),
        snapshot_ref=snapshot_ref,
        commit=commit,
        drain_ms=trial.get("drain_ms"),
        p50_ttft_ms=trial.get("p50_ttft_ms"),
        avg_tpot_ms=trial.get("avg_tpot_ms"),
        ratios=ratios,
        watermark_feasible=True,
        quality_passed=True,
        reproducible=True,
        target_scope=str(_field(record, "target_scope") or ""),
        role=str(_field(record, "role") or ""),
    )


def _significantly_better(
    left: Mapping[str, Any], right: Mapping[str, Any], objective: str,
    *, g_pct: float, eps_pct: float,
) -> bool:
    left_value, right_value = float(left[objective]), float(right[objective])
    if objective == "drain_ms":
        # Reuse the inner drain-gain gate (percent units); a smaller drain only
        # wins if it clears g%.
        return drain_gain_ok(left_value, right_value, g_pct)
    # Reuse the inner watermark tolerance (percent units) for both ratios.
    return left_value < right_value * (1.0 - eps_pct / 100.0)


def _dominates(
    left: Mapping[str, Any], right: Mapping[str, Any], *,
    g_pct: float, eps_pct: float,
) -> bool:
    """Noise-aware Pareto dominance using the frozen inner g and eps."""
    better = [_significantly_better(left, right, obj, g_pct=g_pct, eps_pct=eps_pct)
              for obj in OBJECTIVES]
    worse = [_significantly_better(right, left, obj, g_pct=g_pct, eps_pct=eps_pct)
             for obj in OBJECTIVES]
    return any(better) and not any(worse)


def _objective_key(candidate: Mapping[str, Any]) -> tuple:
    return tuple(round(float(candidate[obj]), 12) for obj in OBJECTIVES)


def build_capacity_frontier(
    *,
    entry: Optional[Mapping[str, Any]],
    champion: Optional[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    reserve_slots: int = 2,
    g_pct: float = 0.0,
    eps_pct: float = 0.0,
) -> Dict[str, Any]:
    """Select a bounded frontier from already-normalized candidates.

    Entry and champion are always retained as references (their
    ``watermark_feasible`` flag still tells the outer workflow whether they can
    be a candidate at all).  Optional candidates must be feasible, quality
    passed and reproducible.  Only non-dominated ones are eligible for reserve
    slots; candidates beyond the slot count are ordered by worst watermark
    ratio and then drain.
    """
    slots = max(0, int(reserve_slots or 0))
    g_pct = max(0.0, _finite(g_pct) or 0.0)
    eps_pct = max(0.0, _finite(eps_pct) or 0.0)
    mandatory = [copy.deepcopy(c) for c in (entry, champion) if isinstance(c, Mapping)]
    mandatory_refs = {str(c.get("snapshot_ref") or "") for c in mandatory if c.get("snapshot_ref")}
    seen: set = set()
    seen_refs: set = set()
    seen_objectives = {
        _objective_key(c) for c in mandatory
        if c.get("watermark_feasible") and c.get("quality_passed") and c.get("reproducible")
        and all(_finite(c.get(obj)) is not None for obj in OBJECTIVES)
    }
    eligible: List[Dict[str, Any]] = []
    for raw in candidates:
        if not isinstance(raw, Mapping):
            continue
        c = copy.deepcopy(dict(raw))
        key = str(c.get("candidate_id") or "")
        ref = str(c.get("snapshot_ref") or "")
        if not key or key in seen or (ref and ref in mandatory_refs) or (ref and ref in seen_refs):
            continue
        seen.add(key)
        if ref:
            seen_refs.add(ref)
        if not (c.get("watermark_feasible") and c.get("quality_passed") and c.get("reproducible")):
            continue
        if any(_finite(c.get(obj)) is None for obj in OBJECTIVES):
            continue
        objective_key = _objective_key(c)
        if objective_key in seen_objectives:
            continue
        seen_objectives.add(objective_key)
        eligible.append(c)

    # Entry/champion that are themselves feasible are part of the dominance set,
    # but they never lose their mandatory reference slot.
    dominators = list(eligible)
    dominators.extend(copy.deepcopy(c) for c in mandatory
                      if c.get("watermark_feasible") and c.get("quality_passed") and c.get("reproducible"))
    non_dominated = [c for c in eligible if not any(
        _dominates(d, c, g_pct=g_pct, eps_pct=eps_pct) for d in dominators if d is not c
    )]

    # Deterministic and tie-friendly: better worst-metric margin first, then drain.
    non_dominated.sort(key=lambda c: (
        max(float(c["ttft_ratio"]), float(c["tpot_ratio"])),
        float(c["drain_ms"]),
        str(c.get("candidate_id") or ""),
    ))
    selected = []
    for c in non_dominated[:slots]:
        c = dict(c)
        c["slot"] = "reserve"
        selected.append(c)

    return {
        "schema_version": CAPACITY_FRONTIER_VERSION,
        "basis": "closed_loop_only",
        "objectives": list(OBJECTIVES),
        "noise_gates": {"drain_gain_pct": g_pct, "watermark_tolerance_pct": eps_pct},
        "reserve_slots": slots,
        "eligible_candidate_count": len(eligible),
        "non_dominated_count": len(non_dominated),
        "candidates": mandatory + selected,
    }


def build_capacity_frontier_from_board(board: Any, *, reserve_slots: int = 2) -> Dict[str, Any]:
    """Build the frontier from the current stage's Board state."""
    operating_point = _field(board, "operating_point") or {}
    effective_slo = operating_point.get("effective_slo") or {}
    candidates: List[Dict[str, Any]] = []
    for ledger_name in ("accepted_ledger", "reserve_ledger", "rejected_ledger"):
        for record in (_field(board, ledger_name) or []):
            c = candidate_from_attempt(record, effective_slo)
            if c is not None:
                candidates.append(c)
    entry = _reference_candidate(
        operating_point.get("entry_snapshot") or {}, effective_slo,
        candidate_id="entry", decision="entry",
        commit=str(_field(board, "base_commit") or ""),
        all_feasible=operating_point.get("baseline_all_feasible"),
    )
    champion = _reference_candidate(
        operating_point.get("champion_snapshot") or {}, effective_slo,
        candidate_id="champion", decision="champion",
        commit=str(operating_point.get("champion_commit") or _field(board, "current_commit") or ""),
        all_feasible=operating_point.get("champion_all_feasible"),
    )
    return build_capacity_frontier(
        entry=entry, champion=champion, candidates=candidates,
        reserve_slots=reserve_slots,
        g_pct=float(operating_point.get("g") or 0.0),
        eps_pct=float(operating_point.get("eps") or 0.0),
    )
