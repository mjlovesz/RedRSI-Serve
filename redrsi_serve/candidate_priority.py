"""Shadow candidate priority policy for design §4.4.9 (v1.23).

This module is deliberately pure and side-effect free.  The scheduler calls it
only to record what a priority-aware queue would prefer; it never creates or
changes a verdict.  The first implementation is shadow-only: scoring uses
historical attempt outcomes and the current frozen operating point, never an
Agent's self-reported gain.

Shadow records live in sidecar JSONL files and never enter the Agent prompt,
feedback, or TrialRecord.  Known first-version limits are recorded in every
PriorityRecord (for example ``success_estimator``): evidence strength is
represented by the ready-profile reference and the historical stratum, not by
a separately calibrated probability model.  Active scheduling and actual
duplicate blocking are left for the calibration phase described in the design.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from typing import Any, Dict, List, Mapping, Optional, Sequence


PRIORITY_POLICY_VERSION = "priority-v1.1-shadow"
PRIORITY_OBJECTIVE = "MAX_THROUGHPUT"
SUCCESS_EVENT = "ADOPT_MAX_THROUGHPUT"
PRIORITY_MODES = ("off", "shadow")
WILSON_Z = 1.645
PRIOR_STRENGTH = 4.0

_POINT_FIELDS = (
    "client_concurrency", "requests", "serving_width",
    "admission_per_replica", "expected_serving_width",
    "expected_isl", "expected_osl", "cache_policy",
    "input_order_digest", "input_group", "traffic_mode", "schedule_id",
    # Contract details that change what a measurement means.  Benchmark
    # policy became mutable at resume in PR #13, so it belongs here.
    "effective_slo", "track_regression_cap_pct", "benchmark_policy",
    "g", "eps", "drift_threshold", "n_repeats", "adaptive_repeats",
    "noise_band_pct", "benchmark_timeout_factor",
)
_PROFILE_FIELDS = (
    "source_commit", "profile_basis", "profile_input_tokens",
    "profile_output_tokens", "profile_requests", "profile_workload_scope",
    "stage_waterfall", "hotspots", "live_python_hotpaths",
    "workload_observation", "capture_status",
)
_LEDGERS = (
    "accepted_ledger", "rejected_ledger", "reserve_ledger",
    "invalid_ledger", "isolated_ledger",
)
_EXCLUDED_APPLY_MODES = frozenset({
    "precheck_reject", "compile_reject", "unit_test_reject", "pre_gpu_acl",
})


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def canonical_json(value: Any) -> str:
    """Stable JSON representation used by all evidence/priority digests."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def point_key(operating_point: Optional[Mapping[str, Any]]) -> str:
    """Identity of the frozen work point/load/timing and cache contract."""
    op = operating_point or {}
    return digest({key: _get(op, key) for key in _POINT_FIELDS})


def profile_evidence_ready(profiler_report: Optional[Mapping[str, Any]],
                           current_commit: str) -> bool:
    """Mirror the board's readiness predicate without trusting a stale profile."""
    profile = profiler_report or {}
    waterfall = profile.get("stage_waterfall") or {}
    return bool(
        profile.get("profile_basis") == "full_shape"
        and not profile.get("profile_error")
        and profile.get("capture_status") != "no_device_events"
        and not profile.get("profile_stop_error")
        and not profile.get("profile_export_error")
        and not waterfall.get("profile_error")
        and profile.get("source_commit")
        and str(profile.get("source_commit")) == str(current_commit)
    )


def profile_digest(profiler_report: Optional[Mapping[str, Any]]) -> str:
    """Digest only the stable, readable profile facts (no wall-clock fields)."""
    profile = profiler_report or {}
    return digest({key: profile.get(key) for key in _PROFILE_FIELDS if key in profile})


def profile_shape_matches_point(profiler_report: Optional[Mapping[str, Any]],
                                operating_point: Optional[Mapping[str, Any]]) -> bool:
    """Check the profile's declared shapes against the frozen work point.

    A full-shape profile from the same commit can still have been captured for
    a different input/output length or request scale.  Such a profile must not
    be used as current evidence.  Missing shape fields fail closed.
    """
    profile = profiler_report or {}
    op = operating_point or {}
    inputs = profile.get("profile_input_tokens")
    expected_isl = _number(op.get("expected_isl"))
    if expected_isl is not None and isinstance(inputs, (list, tuple)) and inputs:
        for value in inputs:
            observed = _number(value)
            if observed is None or int(observed) != int(expected_isl):
                return False
    output = _number(profile.get("profile_output_tokens"))
    expected_osl = _number(op.get("expected_osl"))
    if expected_osl is not None and output is not None and int(output) != int(expected_osl):
        return False
    profile_requests = _number(profile.get("profile_requests"))
    requests = _number(op.get("requests"))
    if profile_requests is not None and requests is not None:
        if profile_requests < 1 or profile_requests > requests:
            return False
    has_shape = bool(inputs) or output is not None or profile_requests is not None
    return has_shape


def champion_identity(operating_point: Optional[Mapping[str, Any]]) -> str:
    """Identity of the reference champion used for the conditional-gain target."""
    op = operating_point or {}
    return digest({
        "commit": _get(op, "champion_commit"),
        "snapshot": _get(op, "champion_snapshot") or {},
        "confirmed": _get(op, "champion_confirmed"),
    })


def semantic_key_for(request: Any) -> str:
    value = _get(request, "semantic_key", "")
    if value:
        return str(value)
    fn = _get(request, "normalized_fingerprint", None)
    if callable(fn):
        try:
            return str(fn() or "")
        except Exception:
            return ""
    return ""


def target_family(target_scope: Any) -> str:
    """Coarse candidate family used for small-sample historical smoothing."""
    scope = str(target_scope or "").strip()
    left = scope.split("::", 1)[0]
    if "/" in left:
        left = left.rsplit("/", 1)[-1]
    return left or "unknown"


def candidate_stratum(role: str, target_scope: str) -> str:
    return f"{str(role or '')}|{target_family(target_scope)}"


def all_attempts(board: Any) -> List[Any]:
    """All observations visible before the next decision, not a truncated window.

    SharedOptimizationBoard keeps a full append-only history loaded from
    attempts.jsonl for priority statistics; its public display ledgers are
    deliberately capped at recent windows.  Plain test doubles without that
    attribute keep the original ledger-based behaviour.
    """
    history = getattr(board, "priority_attempt_history", None)
    if history is not None:
        return list(history)
    records: List[Any] = []
    for name in _LEDGERS:
        records.extend(list(_get(board, name, []) or []))
    return records


def _adoption_path(record: Any, confirmed: Optional[bool]) -> str:
    """Describe which ADOPT path produced a success, without changing S."""
    telemetry = _get(record, "eval_telemetry", {}) or {}
    trial = _get(telemetry, "trial_record", {}) or {}
    explicit = _get(trial, "adoption_path", "") if isinstance(trial, Mapping) else ""
    if explicit:
        return str(explicit)
    if confirmed is False:
        return "adaptive_provisional"
    reason = str(_get(record, "reject_reason", "") or _get(trial, "reason", "") or "")
    if "first feasible" in reason.lower():
        return "first_feasible"
    if bool(_get(record, "accepted", False)):
        return "gain_qualified"
    return ""


def _confirmation_state(record: Any) -> Optional[bool]:
    telemetry = _get(record, "eval_telemetry", {}) or {}
    trial = _get(telemetry, "trial_record", {}) or {}
    value = _get(trial, "confirmed", None) if isinstance(trial, Mapping) else None
    return value if isinstance(value, bool) else None


def classify_priority_observation(record: Any) -> Dict[str, Any]:
    """Classify one history row for P(ADOPT | evidence) and its gain branch.

    ``S`` is the design's single success event: a valid end-to-end result that
    becomes ``ADOPT`` under the frozen contract.  INVALID / ISOLATE evidence,
    screening-only rows and pre-device implementation failures are not
    performance failures and are excluded.  A valid REJECT / RESERVE is a
    negative adoption observation; a candidate-caused ERROR or TIMEOUT is also
    counted as a failure.  RESERVE is therefore *not* removed from S.
    """
    status = str(_get(record, "status", "") or "").strip().upper()
    decision = str(_get(record, "decision", "") or "").strip().upper()
    apply_mode = str(_get(record, "apply_mode", "") or "").strip().lower()
    accepted = bool(_get(record, "accepted", False))
    confirmed = _confirmation_state(record)
    path = _adoption_path(record, confirmed) if accepted else ""

    def result(eligible: bool, success: bool, label: str, reason: str = "") -> Dict[str, Any]:
        return {
            "eligible_for_observation": eligible,
            "success": success,
            "outcome_label": label,
            "exclusion_reason": reason,
            "confirmed": confirmed,
            "adoption_path": path,
        }

    if accepted:
        return result(True, True, "ADOPT")
    if apply_mode in _EXCLUDED_APPLY_MODES:
        return result(False, False, "ENGINEERING_EXIT", f"pre_device:{apply_mode}")
    if status == "INVALID":
        return result(False, False, "INVALID", "invalid_measurement")
    if status == "ISOLATE":
        return result(False, False, "ISOLATE", "isolate_pending_attribution")
    if status == "SCREENING":
        return result(False, False, "SCREENING", "screening_only")
    if status == "TIMEOUT":
        if decision == "REJECT":
            return result(True, False, "TIMEOUT_REJECT")
        return result(False, False, "TIMEOUT_UNCLASSIFIED", "timeout_without_reject")
    if status == "ERROR":
        return result(True, False, "CANDIDATE_ERROR")
    if status == "MEASURED":
        if decision in ("REJECT", "RESERVE"):
            return result(True, False, decision)
        if decision == "ADOPT":
            return result(True, True, "ADOPT")
        return result(False, False, "UNCLASSIFIED", "measured_without_outcome")
    if not status and decision in ("REJECT", "RESERVE"):
        # Structured legacy records without status are still valid outcome labels.
        return result(True, False, decision)
    if not status and decision == "ADOPT":
        return result(True, True, "ADOPT")
    return result(False, False, "UNCLASSIFIED", "missing_structured_outcome")


def _success_observation(record: Any) -> bool:
    return bool(classify_priority_observation(record)["success"])


def _sample_summary(records: Sequence[Any]) -> Dict[str, Any]:
    reasons: Counter = Counter()
    eligible_n = 0
    for record in records:
        classified = classify_priority_observation(record)
        if classified["eligible_for_observation"]:
            eligible_n += 1
        else:
            reasons[str(classified.get("exclusion_reason") or "unclassified")] += 1
    return {
        "all_sample_n": len(records),
        "eligible_sample_n_global": eligible_n,
        "excluded_sample_n_global": len(records) - eligible_n,
        "exclusion_reasons_global": dict(sorted(reasons.items())),
    }


def _accepted_gains(records: Sequence[Any]) -> List[float]:
    gains: List[float] = []
    for record in records:
        if not _success_observation(record):
            continue
        value = _number(_get(record, "speedup_pct"))
        if value is not None:
            gains.append(value)
    return gains


def wilson_lower(successes: float, n: float, z: float = WILSON_Z) -> float:
    """One-sided Wilson lower bound (conservative, not an unbiased estimate)."""
    if n <= 0:
        return 0.0
    p = min(1.0, max(0.0, successes / n))
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    spread = z * math.sqrt(max(0.0, p * (1.0 - p) / n + z * z / (4.0 * n * n)))
    return max(0.0, (centre - spread) / denom)


def success_probability(records: Sequence[Any], stratum: str) -> Dict[str, Any]:
    """Shrunken binomial estimate for P(S | current evidence).

    The prior is the all-attempt success rate; the stratum is shrunk toward it
    with ``PRIOR_STRENGTH`` pseudo observations.  The reported ranking input is
    the one-sided Wilson lower bound, never the point estimate.
    """
    classified = [(r, classify_priority_observation(r)) for r in records]
    eligible = [r for r, c in classified if c["eligible_for_observation"]]
    total = len(eligible)
    global_successes = sum(1 for r in eligible if _success_observation(r))
    global_rate = (global_successes + 1.0) / (total + 2.0)
    matched = [r for r in eligible
               if candidate_stratum(str(_get(r, "role", "")),
                                    str(_get(r, "target_scope", ""))) == stratum]
    n = len(matched)
    successes = sum(1 for r in matched if _success_observation(r))
    effective_successes = successes + PRIOR_STRENGTH * global_rate
    effective_n = n + PRIOR_STRENGTH
    point = effective_successes / effective_n
    sample = _sample_summary(records)
    provisional = sum(1 for r in matched if _confirmation_state(r) is False and _success_observation(r))
    confirmed = sum(1 for r in matched if _confirmation_state(r) is True and _success_observation(r))
    return {
        **sample,
        "success_sample_n": n,
        "success_sample_successes": successes,
        "success_sample_confirmed": confirmed,
        "success_sample_provisional": provisional,
        "success_probability_point": round(point, 6),
        "success_probability_lower": round(wilson_lower(effective_successes, effective_n), 6),
        "success_event": SUCCESS_EVENT,
        "success_estimator": (
            f"wilson-lower(z={WILSON_Z}) over role/target-family stratum; "
            f"Laplace-global prior strength={PRIOR_STRENGTH}; "
            f"global_successes={global_successes}; global_eligible_attempts={total}; "
            f"exclusions={sample['excluded_sample_n_global']}"
        ),
    }


def conditional_gain(records: Sequence[Any], stratum: str) -> Dict[str, Any]:
    """Empirical E[G | accepted, current stratum], with a global fallback.

    The first shadow version has no candidate-specific counterfactual forecast;
    it deliberately uses only realised accepted end-to-end gains.  A missing
    estimate is recorded as null instead of treating a hypothesis as truth.
    """
    matched = [r for r in records
               if candidate_stratum(str(_get(r, "role", "")),
                                    str(_get(r, "target_scope", ""))) == stratum]
    matched_gains = _accepted_gains(matched)
    all_gains = _accepted_gains(records)
    if matched_gains:
        value = float(statistics.median(matched_gains))
        source = "stratum_accepted_median"
        sample_n = len(matched_gains)
    elif all_gains:
        value = float(statistics.median(all_gains))
        source = "global_accepted_median"
        sample_n = len(all_gains)
    else:
        value = None
        source = "missing_no_accepted_gain"
        sample_n = 0
    return {
        "gain_conditional_pct": round(value, 6) if value is not None else None,
        "gain_basis": "CONDITIONAL_PERCENT",
        "gain_source": source,
        "gain_sample_n": sample_n,
    }


def relevant_facts_digest(records: Sequence[Any], stratum: str,
                          semantic_key: str = "") -> str:
    """Digest of current-stratum facts, excluding the candidate's own outcome.

    Attempts sharing this candidate's semantic identity are not new evidence
    for a re-review of the same candidate; rotate them out of the fact digest.
    """
    facts = set()
    for record in records:
        if candidate_stratum(str(_get(record, "role", "")),
                             str(_get(record, "target_scope", ""))) != stratum:
            continue
        if semantic_key and str(_get(record, "fingerprint", "")) == semantic_key:
            continue
        classified = classify_priority_observation(record)
        if not classified["eligible_for_observation"]:
            continue
        fact = canonical_json({
            "fingerprint": str(_get(record, "fingerprint", "") or ""),
            "status": _get(record, "status"),
            "decision": _get(record, "decision"),
            "accepted": classified["success"],
            "speedup_pct": _get(record, "speedup_pct"),
            "apply_mode": _get(record, "apply_mode"),
            "confirmed": classified["confirmed"],
            "adoption_path": classified["adoption_path"],
        })
        facts.add(fact)
    return digest({"stratum": stratum, "facts": sorted(facts)})


def evidence_version_for(board: Any, request: Any) -> Dict[str, Any]:
    op = getattr(board, "operating_point", None) or {}
    current_commit = str(getattr(board, "current_commit", "") or "")
    profile = getattr(board, "profiler_report", None) or {}
    base_ready = profile_evidence_ready(profile, current_commit)
    shape_ok = profile_shape_matches_point(profile, op)
    has_op = bool(op)
    ready = bool(base_ready and shape_ok and has_op)
    pk = point_key(op)
    rg = profile_digest(profile) if ready else ""
    strat = candidate_stratum(str(_get(request, "role", "")),
                              str(_get(request, "target_scope", "")))
    relevant = relevant_facts_digest(all_attempts(board), strat,
                                     semantic_key_for(request))
    version = digest({
        "base_commit": current_commit,
        "base_champion": champion_identity(op),
        "point_key": pk,
        "ready_profile_digest": rg,
        "relevant_facts_digest": relevant,
        "operating_point_present": has_op,
        "profile_shape_matches_point": shape_ok,
    })
    return {
        "point_key": pk,
        "base_commit": current_commit,
        "base_champion": champion_identity(op),
        "ready_profile_digest": rg,
        "relevant_facts_digest": relevant,
        "evidence_version": version,
        "profile_evidence_ready": ready,
        "profile_base_ready": base_ready,
        "profile_shape_matches_point": shape_ok,
        "operating_point_present": has_op,
    }


def _embedded_priority_record(record: Any) -> Optional[Mapping[str, Any]]:
    """Read a legacy embedded PriorityRecord, including the nested fallback."""
    telemetry = _get(record, "eval_telemetry", {}) or {}
    if not isinstance(telemetry, Mapping):
        return None
    prior = telemetry.get("priority_record")
    if isinstance(prior, Mapping) and prior:
        return prior
    trial = telemetry.get("trial_record")
    if not isinstance(trial, Mapping):
        return None
    prior = trial.get("priority_record")
    return prior if isinstance(prior, Mapping) and prior else None


def shadow_duplicate(board: Any, request: Any, evidence_version: str,
                     prior_outcomes: Optional[Sequence[Mapping[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Return a prior same-patch terminal attempt in this evidence epoch, if known.

    This only records what an evidence-version-aware duplicate check would skip.
    It never blocks the request; actual blocking is calibration work.
    ``prior_outcomes`` is the shadow sidecar index; older attempts with an
    embedded PriorityRecord remain supported as an audit fallback.
    """
    semantic = semantic_key_for(request)
    if not semantic or not evidence_version:
        return None
    for outcome in prior_outcomes or []:
        if not isinstance(outcome, Mapping):
            continue
        eligible = outcome.get("eligible_for_observation")
        if eligible is not True:
            continue
        if outcome.get("evidence_version") != evidence_version:
            continue
        same_patch = (outcome.get("semantic_key") == semantic
                      or str(outcome.get("fingerprint") or "") == semantic)
        if same_patch:
            return {
                "duplicate_of": str(outcome.get("trial_id") or outcome.get("seq_id") or ""),
                "duplicate_evidence_version": evidence_version,
            }
    for record in all_attempts(board):
        if not classify_priority_observation(record)["eligible_for_observation"]:
            continue
        prior = _embedded_priority_record(record)
        if prior is None:
            continue
        same_evidence = prior.get("evidence_version") == evidence_version
        same_patch = (str(_get(record, "fingerprint", "")) == semantic
                      or prior.get("semantic_key") == semantic)
        if same_evidence and same_patch:
            return {
                "duplicate_of": str(_get(record, "trial_id", "") or _get(record, "seq_id", "")),
                "duplicate_evidence_version": evidence_version,
            }
    return None


def build_priority_record(
    request: Any, board: Any, cost_estimate_sec: float, *,
    prior_outcomes: Optional[Sequence[Mapping[str, Any]]] = None,
    cost_source: str = "caller_supplied", cost_sample_n: int = 0,
) -> Dict[str, Any]:
    """Return a complete, program-generated PriorityRecord for shadow use."""
    records = all_attempts(board)
    op = getattr(board, "operating_point", None) or {}
    role = str(_get(request, "role", "") or "")
    target_scope = str(_get(request, "target_scope", "") or "")
    stratum = candidate_stratum(role, target_scope)
    evidence = evidence_version_for(board, request)
    probability = success_probability(records, stratum)
    gain = conditional_gain(records, stratum)
    history_complete = bool(getattr(board, "priority_history_complete", True))
    cost = _number(cost_estimate_sec)
    if cost is None or cost <= 0:
        cost = None
    evidence_refs = []
    if evidence["profile_evidence_ready"]:
        evidence_refs.append({
            "kind": "profile", "source_commit": evidence["base_commit"],
            "digest": evidence["ready_profile_digest"],
        })
    score = None
    if (evidence["profile_evidence_ready"] and cost is not None
            and gain["gain_conditional_pct"] is not None and history_complete):
        score = (probability["success_probability_lower"]
                 * gain["gain_conditional_pct"] / max(1.0, cost))
    semantic = semantic_key_for(request)
    duplicate = shadow_duplicate(board, request, evidence["evidence_version"], prior_outcomes)
    return {
        "policy_version": PRIORITY_POLICY_VERSION,
        "objective_mode": PRIORITY_OBJECTIVE,
        "req_id": str(_get(request, "req_id", "") or ""),
        "proposal_id": str(_get(request, "proposal_id", "") or _get(request, "req_id", "") or ""),
        "parent_proposal_id": str(_get(request, "parent_proposal_id", "") or ""),
        "root_proposal_id": str(_get(request, "root_proposal_id", "") or ""),
        "origin": str(_get(request, "origin", "new") or "new"),
        "repair_count": int(_get(request, "repair_count", 0) or 0),
        "semantic_key": semantic,
        "change_digest": semantic,
        "semantic_key_basis": "normalized_fingerprint_proxy_v1",
        "change_digest_basis": "normalized_fingerprint_proxy_v1",
        "stratum": stratum,
        "evidence_version": evidence["evidence_version"],
        "evidence_refs": evidence_refs,
        **{k: evidence[k] for k in (
            "point_key", "base_commit", "base_champion", "ready_profile_digest",
            "relevant_facts_digest", "profile_evidence_ready",
            "profile_base_ready", "profile_shape_matches_point",
            "operating_point_present")},
        **probability,
        **gain,
        "cost_estimate_sec": round(cost, 3) if cost is not None else None,
        "cost_source": str(cost_source or "unknown"),
        "cost_sample_n": int(cost_sample_n or 0),
        "cost_model_version": "scheduler-ewma-v1",
        "history_complete": history_complete,
        "calibration_eligible": bool(score is not None and history_complete),
        "priority_score": round(score, 6) if score is not None else None,
        "missing_fields": [
            name for name, ok in (
                ("profile_evidence", evidence["profile_evidence_ready"]),
                ("profile_shape", evidence["profile_shape_matches_point"]),
                ("operating_point", evidence["operating_point_present"]),
                ("cost_estimate_sec", cost is not None),
                ("gain_conditional_pct", gain["gain_conditional_pct"] is not None),
                ("history_complete", history_complete),
            ) if not ok
        ],
        "would_skip": duplicate is not None,
        "duplicate_of": (duplicate or {}).get("duplicate_of", ""),
        "shadow_only": True,
    }


def rank_shadow_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Assign shadow ranks while missing-score records keep their native slot.

    Hypothetical order is applied only to scored candidates in the remaining
    slots.  It is never used by the active scheduler.
    """
    eligible = [r for r in records if r.get("eligible_for_shadow")]
    base = sorted(eligible, key=lambda r: (
        int(r.get("original_rank") or r.get("queue_seq") or 0),
        int(r.get("queue_seq") or 0),
    ))
    for record in eligible:
        record.pop("shadow_rank", None)
    scored = [r for r in base if r.get("priority_score") is not None]
    scored.sort(key=lambda r: (
        -float(r["priority_score"]),
        float(r.get("cost_estimate_sec") or 0.0),
        int(r.get("original_rank") or r.get("queue_seq") or 0),
    ))
    positions = [i for i, r in enumerate(base, 1) if r.get("priority_score") is not None]
    for position, record in zip(positions, scored):
        record["shadow_rank"] = position
    for position, record in enumerate(base, 1):
        record.setdefault("shadow_rank", position)
    return sorted(eligible, key=lambda r: int(r["shadow_rank"]))
