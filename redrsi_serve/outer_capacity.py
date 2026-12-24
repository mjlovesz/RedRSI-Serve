"""Outer-capacity evidence checks for 红藤.

This module is the outer capacity controller's pure logic.  It consumes a
``CapacityPlan``, already-collected open-arrival window summaries, and the
same inner watermark contract.  It never calls an inference server and never
writes inner RunSpec, OperatingPoint, Board, or champion state.

A window is a summary produced by an outer load generator.  The expected
fields are:

    window_id, samples_ref, stage, target_qps,
    planned, sent_count, succeeded, failed,
    sent_qps, p95_send_lag_ms, release_span_s,
    completed_qps, p50_ttft_ms, avg_tpot_ms, ttft_growth_ms,
    queue_growth_rps, kv_fallbacks, evidence_valid, contract_ok

``evidence_valid`` covers raw-request and timing consistency.  ``contract_ok``
covers input/output correctness, cache accounting, and the declared PD path.
Only final/confirmation windows should be passed to these checks; pilot
windows are screening data and do not confirm capacity.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .run_spec import compute_watermark


CAPACITY_PLAN_VERSION = "1.0"

# These are defaults/initial values from the design.  A plan may override them
# in ``stability`` after calibrating on the target deployment.
DEFAULT_STABILITY: Dict[str, Any] = {
    "min_release_span_s": 120.0,
    "independent_windows": 2,
    "max_send_rate_error_pct": 2.0,
    "max_p95_send_lag_ms": 50.0,
    "max_queue_growth_rps": 0.01,
    "max_ttft_growth_ms": 50.0,
    "min_completion_fraction": 0.95,
    "max_kv_fallbacks": 0,
}


class CapacityPlanError(ValueError):
    """Raised when a CapacityPlan or watermark cannot be evaluated."""


def _number(value: Any, path: str, *, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CapacityPlanError(f"{path} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise CapacityPlanError(f"{path} must be a finite number")
    if minimum is not None and number < minimum:
        raise CapacityPlanError(f"{path} must be >= {minimum}")
    return number


def _integer(value: Any, path: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CapacityPlanError(f"{path} must be an integer")
    number = float(value)
    if not math.isfinite(number) or number != int(number):
        raise CapacityPlanError(f"{path} must be an integer")
    if int(number) < minimum:
        raise CapacityPlanError(f"{path} must be >= {minimum}")
    return int(number)


def validate_capacity_plan(plan: Mapping[str, Any]) -> Mapping[str, Any]:
    """Validate only the fields needed to evaluate a capacity plan.

    Unknown/extra fields are permitted.  The returned object is the input
    object; no defaults are written into it.
    """
    if not isinstance(plan, dict):
        raise CapacityPlanError("CapacityPlan must be a JSON object")
    arrival = plan.get("arrival")
    if arrival is not None:
        if not isinstance(arrival, dict):
            raise CapacityPlanError("arrival must be an object")
        kind = arrival.get("kind", "constant")
        if kind != "constant":
            raise CapacityPlanError("only constant open-arrival plans are supported")

    search = plan.get("search")
    if not isinstance(search, dict):
        raise CapacityPlanError("search must be an object")
    minimum = _number(search.get("minimum"), "search.minimum", minimum=0.0)
    start = _number(search.get("start"), "search.start", minimum=0.0)
    maximum = _number(search.get("maximum"), "search.maximum", minimum=0.0)
    if minimum <= 0:
        raise CapacityPlanError("search.minimum must be > 0")
    if not (minimum <= start <= maximum):
        raise CapacityPlanError("search values must satisfy minimum <= start <= maximum")
    _number(search.get("step"), "search.step", minimum=0.0)
    _number(search.get("resolution"), "search.resolution", minimum=0.0)
    if float(search["step"]) <= 0 or float(search["resolution"]) <= 0:
        raise CapacityPlanError("search.step and search.resolution must be > 0")

    stages = plan.get("stages")
    if not isinstance(stages, dict):
        raise CapacityPlanError("stages must be an object")
    counts = [_integer(stages.get(k), f"stages.{k}") for k in ("pilot", "repeat", "final")]
    if not counts[0] < counts[1] < counts[2]:
        raise CapacityPlanError("stages must strictly increase: pilot < repeat < final")

    stability = plan.get("stability")
    if stability is not None:
        if not isinstance(stability, dict):
            raise CapacityPlanError("stability must be an object")
        merged = _stability(plan)
        _number(merged["min_release_span_s"], "stability.min_release_span_s", minimum=0.0)
        _integer(merged["independent_windows"], "stability.independent_windows", minimum=2)
        _number(merged["max_send_rate_error_pct"], "stability.max_send_rate_error_pct", minimum=0.0)
        _number(merged["max_p95_send_lag_ms"], "stability.max_p95_send_lag_ms", minimum=0.0)
        _number(merged["max_queue_growth_rps"], "stability.max_queue_growth_rps", minimum=0.0)
        _number(merged["max_ttft_growth_ms"], "stability.max_ttft_growth_ms", minimum=0.0)
        fraction = _number(merged["min_completion_fraction"], "stability.min_completion_fraction",
                           minimum=0.0)
        if not 0 < fraction <= 1:
            raise CapacityPlanError("stability.min_completion_fraction must be in (0, 1]")
        _integer(merged["max_kv_fallbacks"], "stability.max_kv_fallbacks", minimum=0)

    holdout = plan.get("holdout")
    if holdout is not None:
        if not isinstance(holdout, dict):
            raise CapacityPlanError("holdout must be an object")
        if "windows" in holdout:
            _integer(holdout["windows"], "holdout.windows", minimum=2)

    return plan


def _stability(plan: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(DEFAULT_STABILITY)
    out.update((plan.get("stability") or {}))
    return out


def _watermark_limits(watermark: Mapping[str, Any]) -> Dict[str, float]:
    if not isinstance(watermark, dict):
        raise CapacityPlanError("watermark must be an object")
    limits = {
        "p50_ttft_ms": _number(watermark.get("p50_ttft_ms"), "watermark.p50_ttft_ms", minimum=0.0),
        "avg_tpot_ms": _number(watermark.get("avg_tpot_ms"), "watermark.avg_tpot_ms", minimum=0.0),
    }
    if limits["p50_ttft_ms"] <= 0 or limits["avg_tpot_ms"] <= 0:
        raise CapacityPlanError("watermark limits must be > 0")
    return limits


def evaluate_capacity_window(
    window: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    watermark: Mapping[str, Any],
) -> Dict[str, Any]:
    """Evaluate one final open-arrival window against a CapacityPlan.

    Missing/inconsistent or sender-side evidence is ``INVALID``.  A complete,
    valid window that misses a capacity condition is ``FAIL``.  Only ``PASS``
    windows may participate in a two-window confirmation.
    """
    validate_capacity_plan(plan)
    limits = _watermark_limits(watermark)
    stability = _stability(plan)
    if not isinstance(window, dict):
        return {"eligible": False, "status": "INVALID", "reasons": ["window must be an object"]}

    invalid: List[str] = []
    failed: List[str] = []
    if window.get("evidence_valid") is not True:
        invalid.append("evidence_valid is not true")
    if window.get("contract_ok") is not True:
        failed.append("contract_ok is not true")

    numbers: Dict[str, float] = {}
    for key in ("target_qps", "sent_qps", "p95_send_lag_ms", "release_span_s",
                "completed_qps", "p50_ttft_ms", "avg_tpot_ms", "ttft_growth_ms",
                "queue_growth_rps"):
        try:
            numbers[key] = _number(window.get(key), f"window.{key}", minimum=0.0)
        except CapacityPlanError:
            invalid.append(f"missing or invalid window.{key}")
    if "target_qps" in numbers and numbers["target_qps"] <= 0:
        invalid.append("window.target_qps must be > 0")
    try:
        counts = {k: _integer(window.get(k), f"window.{k}", minimum=0)
                  for k in ("planned", "sent_count", "succeeded", "failed")}
    except CapacityPlanError:
        counts = {}
        invalid.append("missing or invalid request counts")
    try:
        kv_fallbacks = _integer(window.get("kv_fallbacks", 0), "window.kv_fallbacks", minimum=0)
    except CapacityPlanError:
        kv_fallbacks = 0
        invalid.append("invalid window.kv_fallbacks")

    if counts:
        expected = int(plan["stages"]["final"]) if window.get("stage", "final") == "final" else None
        if window.get("stage", "final") not in ("final",):
            invalid.append("only final windows can confirm capacity")
        elif expected is not None and counts["planned"] != expected:
            invalid.append("final window request count does not match stages.final")
        if not (counts["planned"] > 0 and counts["planned"] == counts["sent_count"] == counts["succeeded"]):
            failed.append("planned, sent, succeeded counts differ")
        if counts["failed"] != 0:
            failed.append("window has failed requests")
    if "target_qps" in numbers and "sent_qps" in numbers and numbers["target_qps"] > 0:
        error_pct = abs(numbers["sent_qps"] - numbers["target_qps"]) / numbers["target_qps"] * 100.0
        if error_pct > float(stability["max_send_rate_error_pct"]):
            invalid.append("send rate outside tolerance")
    if "p95_send_lag_ms" in numbers and numbers["p95_send_lag_ms"] > float(stability["max_p95_send_lag_ms"]):
        invalid.append("p95 send lag too high")

    if "release_span_s" in numbers and numbers["release_span_s"] < float(stability["min_release_span_s"]):
        failed.append("release span shorter than minimum")
    if "queue_growth_rps" in numbers and numbers["queue_growth_rps"] > float(stability["max_queue_growth_rps"]):
        failed.append("queue keeps growing")
    if "ttft_growth_ms" in numbers and numbers["ttft_growth_ms"] > float(stability["max_ttft_growth_ms"]):
        failed.append("TTFT trend exceeds limit")
    if "completed_qps" in numbers and "target_qps" in numbers:
        if numbers["completed_qps"] < numbers["target_qps"] * float(stability["min_completion_fraction"]):
            failed.append("completion fraction below minimum")
    if kv_fallbacks > int(stability["max_kv_fallbacks"]):
        failed.append("undeclared KV fallbacks")

    wm = compute_watermark(window, {"watermark": limits})
    if not wm.get("available"):
        invalid.append("contract watermark metrics missing: " + ", ".join(wm.get("missing_metrics") or []))
    elif not wm.get("feasible"):
        failed.append("window watermark exceeded")

    status = "INVALID" if invalid else ("FAIL" if failed else "PASS")
    result: Dict[str, Any] = {
        "eligible": status == "PASS",
        "status": status,
        "reasons": invalid + failed,
        "invalid_reasons": invalid,
        "failure_reasons": failed,
        "viol": wm.get("viol"),
    }
    for key, value in numbers.items():
        result[key] = value
    return result


def confirm_capacity_point(
    windows: Sequence[Mapping[str, Any]],
    *,
    plan: Mapping[str, Any],
    watermark: Mapping[str, Any],
) -> Dict[str, Any]:
    """Confirm one Q from independent, complete windows.

    Every supplied window must pass.  Window IDs and sample references must be
    distinct, and at least ``stability.independent_windows`` windows are
    required.  The result is the lower completed_qps; callers must not select
    a better pair afterwards.
    """
    validate_capacity_plan(plan)
    stability = _stability(plan)
    need = int(stability["independent_windows"])
    if not isinstance(windows, Sequence) or len(windows) < need:
        return {"eligible": False, "status": "INVALID",
                "reasons": [f"at least {need} independent windows are required"]}
    identities: List[str] = []
    window_ids: List[str] = []
    sample_refs: List[str] = []
    targets: List[float] = []
    for index, window in enumerate(windows):
        if not isinstance(window, dict):
            return {"eligible": False, "status": "INVALID", "reasons": [f"window {index} is not an object"]}
        wid, ref = window.get("window_id"), window.get("samples_ref")
        if not isinstance(wid, str) or not wid or not isinstance(ref, str) or not ref:
            return {"eligible": False, "status": "INVALID",
                    "reasons": ["window_id and samples_ref are required for independence"]}
        identities.append(wid + "\x00" + ref)
        window_ids.append(wid)
        sample_refs.append(ref)
        try:
            targets.append(_number(window.get("target_qps"), f"window[{index}].target_qps", minimum=0.0))
        except CapacityPlanError as exc:
            return {"eligible": False, "status": "INVALID", "reasons": [str(exc)]}
    if (len(set(identities)) != len(identities) or len(set(window_ids)) != len(window_ids)
            or len(set(sample_refs)) != len(sample_refs)):
        return {"eligible": False, "status": "INVALID", "reasons": ["duplicate window identity"]}
    if len(set(targets)) != 1:
        return {"eligible": False, "status": "INVALID", "reasons": ["windows have different target_qps"]}
    results = [evaluate_capacity_window(window, plan=plan, watermark=watermark) for window in windows]
    if any(result["status"] == "INVALID" for result in results):
        return {"eligible": False, "status": "INVALID",
                "reasons": ["one or more windows are INVALID"],
                "windows": results}
    if any(result["status"] != "PASS" for result in results):
        return {"eligible": False, "status": "FAIL",
                "reasons": ["one or more windows failed"],
                "windows": results}
    completed = min(float(result["completed_qps"]) for result in results)
    return {
        "eligible": True,
        "status": "PASS",
        "target_qps": targets[0],
        "completed_qps": completed,
        "windows": results,
    }


def next_capacity_probe(
    plan: Mapping[str, Any],
    observations: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Return the next Q to probe, or a stopping state.

    ``observations`` are confirmed-point verdicts with a numeric ``target_qps``
    and ``status`` PASS/FAIL/INVALID.  INVALID observations do not move a
    bound.  This is a small bracket search; it does not replace the outer
    orchestrator's budget, holdout, or deployment steps.
    """
    validate_capacity_plan(plan)
    search = plan["search"]
    minimum = float(search["minimum"])
    start = float(search["start"])
    maximum = float(search["maximum"])
    step = float(search["step"])
    resolution = float(search["resolution"])

    passed: List[float] = []
    failed: List[float] = []
    seen: set = set()
    for obs in observations:
        q = obs.get("target_qps") if isinstance(obs, dict) else None
        if not isinstance(q, (int, float)) or isinstance(q, bool) or not math.isfinite(float(q)):
            raise CapacityPlanError("observation.target_qps must be finite")
        status = str(obs.get("status") or "").upper()
        if status == "PASS":
            passed.append(float(q))
        elif status == "FAIL":
            failed.append(float(q))
        elif status == "INVALID":
            continue
        else:
            raise CapacityPlanError("observation.status must be PASS, FAIL or INVALID")
        seen.add(float(q))

    if not observations:
        return {"next_q": start, "state": "probe"}
    if not passed:
        lowest = min(failed) if failed else start
        candidate = max(minimum, lowest - step)
        if candidate in seen or candidate == lowest:
            return {"next_q": None, "state": "no_feasible_point"}
        return {"next_q": round(candidate, 12), "state": "probe"}

    highest = max(passed)
    if highest >= maximum:
        return {"next_q": None, "state": "lower_bound_only"}
    above = sorted(q for q in failed if q > highest)
    if above:
        upper = above[0]
        if upper - highest <= resolution:
            return {"next_q": None, "state": "confirmed"}
        candidate = (highest + upper) / 2.0
        if candidate in seen:
            candidate = round((candidate - minimum) / resolution) * resolution + minimum
        if candidate in seen or candidate <= highest or candidate >= upper:
            return {"next_q": None, "state": "inconclusive"}
        return {"next_q": round(candidate, 12), "state": "probe"}
    candidate = min(maximum, highest + step)
    if candidate <= highest or candidate in seen:
        return {"next_q": None, "state": "lower_bound_only"}
    return {"next_q": round(candidate, 12), "state": "probe"}


def build_capacity_report(
    plan: Mapping[str, Any],
    *,
    confirmed: Sequence[Mapping[str, Any]] = (),
    failed_qps: Sequence[float] = (),
    holdout: Optional[Mapping[str, Any]] = None,
    tested_points: Optional[Sequence[Any]] = None,
    limitations: Sequence[str] = (),
) -> Dict[str, Any]:
    """Assemble the outer report from confirmed point results.

    ``confirmed`` are results from :func:`confirm_capacity_point`; each must
    carry ``target_qps`` and ``completed_qps``.  ``holdout`` is the same kind
    of result for the held-out, two-window check.  Plan Q, tested completion
    QPS, and delivered QPS remain distinct.
    """
    validate_capacity_plan(plan)
    search = plan["search"]
    points = [dict(p) for p in confirmed]
    for p in points:
        _number(p.get("target_qps"), "confirmed.target_qps", minimum=0.0)
        _number(p.get("completed_qps"), "confirmed.completed_qps", minimum=0.0)
    highest = max((float(p["target_qps"]) for p in points), default=None)
    best = max((float(p["completed_qps"]) for p in points), default=None)
    failures = [float(q) for q in failed_qps]
    above = sorted(q for q in failures if highest is not None and q > highest)
    if highest is None:
        status = "no_feasible_point" if failures and min(failures) <= float(search["minimum"]) else "inconclusive"
    elif highest >= float(search["maximum"]):
        status = "lower_bound_only"
    elif above:
        status = "confirmed"
    else:
        status = "inconclusive"
    delivered = None
    if points and isinstance(holdout, dict) and holdout.get("eligible") is True:
        _number(holdout.get("completed_qps"), "holdout.completed_qps", minimum=0.0)
        delivered = float(holdout["completed_qps"])
    return {
        "plan_version": plan.get("plan_version", CAPACITY_PLAN_VERSION),
        "status": status,
        "highest_passed_q": highest,
        "best_stable_completed_qps": best,
        "delivered_qps": delivered,
        "verified_failure_q": above[0] if above else None,
        "tested_points": list(tested_points) if tested_points is not None else [
            {"target_qps": float(p["target_qps"]), "completed_qps": float(p["completed_qps"])}
            for p in points
        ],
        "resolution": float(search["resolution"]),
        "limitations": list(limitations),
        "confirmation_refs": [p.get("confirmation_ref") for p in points if p.get("confirmation_ref")],
        "holdout_refs": list(holdout.get("window_refs") or []) if isinstance(holdout, dict) else [],
    }
