"""Frozen run contracts, derived operating points and absolute watermark gating.

This module is the single home for the 红藤 3.0 (v1.1) control-plane objects:

* ``RunSpec``      - frozen policy (SLO, workload, gates, budget); never edited by agents.
* ``OperatingPoint`` - baseline-derived numbers + resolved gates + champion snapshot.
* ``TrialRecord``  - one measurement, including streaming latency and validity status.
* ``StageReport``  - stage-exit verdict and next-stage RunSpec material.

Only pure functions live here so the gate can be unit-tested without a GPU or a live engine.
The objects are persisted as plain JSON dicts on ``SharedOptimizationBoard``.
"""

from __future__ import annotations

import copy
from collections import Counter
import hashlib
import json
import math
import pathlib
import statistics
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


SPEC_VERSION = "1.1"
OBJECTIVES = ("capacity", "goodput")

# The working-point parameters that may not be moved inside a closed-loop stage.
DEFAULT_FROZEN_LAUNCH_KEYS: Tuple[str, ...] = (
    "max_num_seqs",
    "max_running_requests",
    "tp_size",
    "tensor_parallel_size",
    "dp_size",
    "data_parallel_size",
    "ep_size",
    "enable_expert_parallel",
    "pp_size",
    "pipeline_parallel_size",
)

DEFAULT_GATES: Dict[str, Any] = {
    "gain_multiplier": 2.0,
    "drift_floor_pct": 3.0,
    "track_regression_cap_pct": 25.0,
    "drift_backstop_trials": 100,
    "watermark_mode": "auto",
}

DEFAULT_BUDGET: Dict[str, Any] = {
    "wall_minutes": 0.0,
    "max_no_adopt": 0,
    "max_invalid_retries": 2,
}


class RunSpecError(ValueError):
    """Raised when a RunSpec is malformed or internally inconsistent."""


# ---------------------------------------------------------------------------
# numeric helpers
# ---------------------------------------------------------------------------

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _num(value: Any, path: str, *, minimum: Optional[float] = None, allow_zero: bool = True) -> float:
    if not _is_number(value):
        raise RunSpecError(f"{path} must be a finite number, got {value!r}")
    number = float(value)
    if not allow_zero and number == 0:
        raise RunSpecError(f"{path} must be non-zero")
    if minimum is not None and number < minimum:
        raise RunSpecError(f"{path} must be >= {minimum}, got {number}")
    return number


def _int(value: Any, path: str, *, minimum: Optional[int] = None) -> int:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or float(value) != int(value)):
        raise RunSpecError(f"{path} must be an integer, got {value!r}")
    number = int(value)
    if minimum is not None and number < minimum:
        raise RunSpecError(f"{path} must be >= {minimum}, got {number}")
    return number


# ---------------------------------------------------------------------------
# RunSpec validation / derivation
# ---------------------------------------------------------------------------

def validate_run_spec(spec: Any) -> Dict[str, Any]:
    """Validate a RunSpec in place-compatible fashion and return it unchanged.

    The function does NOT inject defaults into the stored object: board.slo and board.gates
    therefore stay field-for-field identical to the submitted file (design §4.2 acceptance).
    Defaults are only applied by the derivation helpers below.
    """
    if not isinstance(spec, dict):
        raise RunSpecError("RunSpec must be a JSON object")
    version = str(spec.get("spec_version") or "")
    if version not in ("1.0", "1.1"):
        raise RunSpecError(f"spec_version must be '1.1' (got {spec.get('spec_version')!r})")

    objective = str(spec.get("objective") or "capacity").lower()
    if objective not in OBJECTIVES:
        raise RunSpecError(f"objective must be one of {OBJECTIVES}, got {objective!r}")

    slo = spec.get("slo")
    if not isinstance(slo, dict):
        raise RunSpecError("slo must be an object")
    if objective == "capacity":
        _num(slo.get("p50_ttft_ms"), "slo.p50_ttft_ms", minimum=0.0, allow_zero=False)
        _num(slo.get("avg_tpot_ms"), "slo.avg_tpot_ms", minimum=0.0, allow_zero=False)
        if "qps_per_card_min" in slo:
            _num(slo.get("qps_per_card_min"), "slo.qps_per_card_min", minimum=0.0)
        uplift = slo.get("watermark_uplift_pct", 0)
        _num(uplift, "slo.watermark_uplift_pct", minimum=0.0)
        if "tiers_pct" in slo:
            raise RunSpecError("slo.tiers_pct is a goodput contract and cannot be combined with the capacity contract")
    else:
        _num(slo.get("p95_ttft_ms"), "slo.p95_ttft_ms", minimum=0.0, allow_zero=False)
        _num(slo.get("p95_tpot_ms"), "slo.p95_tpot_ms", minimum=0.0, allow_zero=False)
        tiers = slo.get("tiers_pct")
        if not isinstance(tiers, dict) or not tiers:
            raise RunSpecError("goodput contracts require non-empty slo.tiers_pct")
        for name, pct in tiers.items():
            _num(pct, f"slo.tiers_pct.{name}", minimum=0.0)
        primary = slo.get("primary_tier")
        if primary not in tiers:
            raise RunSpecError("slo.primary_tier must name one of slo.tiers_pct")
        uplift = slo.get("watermark_uplift_pct", 0)
        if _is_number(uplift) and float(uplift) != 0.0:
            raise RunSpecError("goodput contracts use slo.tiers_pct; watermark_uplift_pct cannot be stacked")

    workload = spec.get("workload")
    if workload is not None:
        if not isinstance(workload, dict):
            raise RunSpecError("workload must be an object")
        for k in ("isl", "osl"):
            if k in workload:
                _int(workload[k], f"workload.{k}", minimum=1)
        if "ignore_eos" in workload and not isinstance(workload["ignore_eos"], bool):
            raise RunSpecError("workload.ignore_eos must be boolean")

    operating_point = spec.get("operating_point")
    if operating_point is not None:
        if not isinstance(operating_point, dict):
            raise RunSpecError("operating_point must be an object")
        if "client_concurrency" in operating_point:
            _int(operating_point["client_concurrency"], "operating_point.client_concurrency", minimum=1)
        if "admission_per_replica" in operating_point:
            _int(operating_point["admission_per_replica"], "operating_point.admission_per_replica", minimum=1)
        if "requests" in operating_point:
            _int(operating_point["requests"], "operating_point.requests", minimum=1)
        if "expected_serving_width" in operating_point:
            _int(operating_point["expected_serving_width"], "operating_point.expected_serving_width", minimum=1)
        if "requests" in operating_point and "client_concurrency" in operating_point:
            expected = 5 * int(operating_point["client_concurrency"])
            if int(operating_point["requests"]) != expected:
                raise RunSpecError(
                    "operating_point.requests must equal 5 x client_concurrency "
                    f"({expected}), got {operating_point['requests']}"
                )

    gates = spec.get("gates")
    if gates is not None:
        if not isinstance(gates, dict):
            raise RunSpecError("gates must be an object")
        if "gain_multiplier" in gates:
            _num(gates["gain_multiplier"], "gates.gain_multiplier", minimum=0.0, allow_zero=False)
        for k in ("drift_floor_pct", "track_regression_cap_pct"):
            if k in gates:
                _num(gates[k], f"gates.{k}", minimum=0.0)
        if "drift_backstop_trials" in gates:
            _int(gates["drift_backstop_trials"], "gates.drift_backstop_trials", minimum=1)
        mode = str(gates.get("watermark_mode") or "auto")
        if mode not in ("auto", "track", "enforce"):
            raise RunSpecError("gates.watermark_mode must be auto, track or enforce")

    budget = spec.get("budget")
    if budget is not None:
        if not isinstance(budget, dict):
            raise RunSpecError("budget must be an object")
        if "wall_minutes" in budget:
            _num(budget["wall_minutes"], "budget.wall_minutes", minimum=0.0)
        if "max_no_adopt" in budget:
            _int(budget["max_no_adopt"], "budget.max_no_adopt", minimum=0)
        if "max_invalid_retries" in budget:
            _int(budget["max_invalid_retries"], "budget.max_invalid_retries", minimum=0)

    open_loop = spec.get("open_loop")
    if open_loop is not None:
        if not isinstance(open_loop, dict):
            raise RunSpecError("open_loop must be an object")
        required = open_loop.get("required_for_delivery", True)
        if not isinstance(required, bool):
            raise RunSpecError("open_loop.required_for_delivery must be boolean")
        if required and not {"initial_qps", "sample_counts"} <= open_loop.keys():
            raise RunSpecError("required open_loop needs initial_qps and sample_counts")
        if "initial_qps" in open_loop:
            _num(open_loop["initial_qps"], "open_loop.initial_qps", minimum=0.0, allow_zero=False)
        if "sample_counts" in open_loop:
            counts = open_loop["sample_counts"]
            if not isinstance(counts, list) or not counts:
                raise RunSpecError("open_loop.sample_counts must be a non-empty list")
            for i, n in enumerate(counts):
                _int(n, f"open_loop.sample_counts[{i}]", minimum=1)
        for k in ("admission_candidates",):
            if k in open_loop and not isinstance(open_loop[k], list):
                raise RunSpecError(f"open_loop.{k} must be a list")
        for k in ("min_duration_s", "max_queue_growth_rps"):
            if k in open_loop:
                _num(open_loop[k], f"open_loop.{k}", minimum=0.0)

    return spec


def load_run_spec(path: str) -> Dict[str, Any]:
    """Load, validate and return the frozen RunSpec JSON document."""
    fp = pathlib.Path(path)
    try:
        spec = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RunSpecError(f"Cannot read RunSpec {fp}: {exc}") from exc
    return validate_run_spec(spec)


def spec_gates(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(DEFAULT_GATES)
    out.update((spec or {}).get("gates") or {})
    return out


def spec_budget(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(DEFAULT_BUDGET)
    out.update((spec or {}).get("budget") or {})
    return out


def workload_from_spec(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    workload = dict((spec or {}).get("workload") or {})
    workload.setdefault("workload_mode", "online")
    workload.setdefault("ignore_eos", True)
    return workload


def operating_point_declaration(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    op = dict((spec or {}).get("operating_point") or {})
    client = op.get("client_concurrency")
    if op.get("requests") is None and isinstance(client, int) and client > 0:
        op["requests"] = 5 * client
    return op


def effective_slo_from_spec(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the contract limits with the frozen uplift applied (§3.1 / §4.4.6)."""
    slo = dict((spec or {}).get("slo") or {})
    objective = str((spec or {}).get("objective") or "capacity").lower()
    if objective == "capacity":
        uplift = float(slo.get("watermark_uplift_pct") or 0.0)
        factor = 1.0 + uplift / 100.0
        return {
            "objective": "capacity",
            "watermark_uplift_pct": uplift,
            "p50_ttft_ms": round(float(slo.get("p50_ttft_ms") or 0.0) * factor, 6),
            "avg_tpot_ms": round(float(slo.get("avg_tpot_ms") or 0.0) * factor, 6),
            "qps_per_card_min": float(slo.get("qps_per_card_min") or 0.0),
        }
    base_ttft = float(slo.get("p95_ttft_ms") or 0.0)
    base_tpot = float(slo.get("p95_tpot_ms") or 0.0)
    tiers: Dict[str, Dict[str, Any]] = {}
    for name, pct in (slo.get("tiers_pct") or {}).items():
        factor = 1.0 + float(pct) / 100.0
        tiers[str(name)] = {
            "uplift_pct": float(pct),
            "p95_ttft_ms": round(base_ttft * factor, 6),
            "p95_tpot_ms": round(base_tpot * factor, 6),
        }
    return {
        "objective": "goodput",
        "p95_ttft_ms": base_ttft,
        "p95_tpot_ms": base_tpot,
        "tiers_pct": dict(slo.get("tiers_pct") or {}),
        "primary_tier": slo.get("primary_tier"),
        "tiers": tiers,
    }


def derive_slo_targets(spec: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Derive the measurement-side view of a RunSpec (``engine.slo_targets``).

    The RunSpec stays the immutable policy; this dictionary is only a read model used by
    Measurement and the evidence snapshot.
    """
    spec = spec or {}
    workload = workload_from_spec(spec)
    return {
        "spec_version": str(spec.get("spec_version") or SPEC_VERSION),
        "objective": str(spec.get("objective") or "capacity").lower(),
        "raw_slo": copy.deepcopy(spec.get("slo") or {}),
        "effective_slo": effective_slo_from_spec(spec),
        "workload": workload,
        "workload_mode": workload.get("workload_mode"),
        "ignore_eos": bool(workload.get("ignore_eos", True)),
        "operating_point": operating_point_declaration(spec),
        "gates": spec_gates(spec),
        "budget": spec_budget(spec),
    }


def compute_tier_goodput(
    samples: Sequence[Dict[str, Any]],
    effective_slo: Dict[str, Any],
    duration_s: float,
) -> Dict[str, Any]:
    """Per-tier goodput for the goodput objective (nearest-rank p95 is reported separately)."""
    tiers = effective_slo.get("tiers") or {}
    out: Dict[str, Any] = {"tier_goodput": {}, "tier_pass_count": {}, "tier_pass_rate": {}, "tier_limits": {}}
    valid_samples = [s for s in samples if s.get("ok")]
    total = len(samples) or 1
    for name, tier_limits in tiers.items():
        ttft_limit = float(tier_limits.get("p95_ttft_ms") or 0.0)
        tpot_limit = float(tier_limits.get("p95_tpot_ms") or 0.0)
        passed = [
            s for s in valid_samples
            if _is_number(s.get("ttft_ms")) and _is_number(s.get("avg_tpot_ms"))
            and float(s["ttft_ms"]) <= ttft_limit and float(s["avg_tpot_ms"]) <= tpot_limit
        ]
        goodput = sum(int(s.get("tokens") or 0) for s in passed) / max(duration_s, 1e-9)
        out["tier_goodput"][str(name)] = round(goodput, 4)
        out["tier_pass_count"][str(name)] = len(passed)
        out["tier_pass_rate"][str(name)] = round(len(passed) / total, 6)
        out["tier_limits"][str(name)] = {"p95_ttft_ms": ttft_limit, "p95_tpot_ms": tpot_limit}
    return out


def effective_slo_limits(effective_slo: Dict[str, Any], tier: Optional[str] = None) -> Dict[str, float]:
    """The contract metrics actually compared for one tier/objective."""
    if str(effective_slo.get("objective") or "capacity") == "capacity":
        return {
            "p50_ttft_ms": float(effective_slo.get("p50_ttft_ms") or 0.0),
            "avg_tpot_ms": float(effective_slo.get("avg_tpot_ms") or 0.0),
        }
    tiers = effective_slo.get("tiers") or {}
    picked = tier or effective_slo.get("primary_tier")
    t = tiers.get(picked) or {}
    return {
        "p95_ttft_ms": float(t.get("p95_ttft_ms") or effective_slo.get("p95_ttft_ms") or 0.0),
        "p95_tpot_ms": float(t.get("p95_tpot_ms") or effective_slo.get("p95_tpot_ms") or 0.0),
    }


# ---------------------------------------------------------------------------
# Watermark arithmetic
# ---------------------------------------------------------------------------

def compute_watermark(
    measurement: Dict[str, Any],
    effective_slo: Dict[str, Any],
    *,
    tier: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute ``viol = max(measured / effective_limit)`` over the contract metrics.

    A missing contract metric is *not* a pass: callers must treat ``available=False`` as an
    instrument failure (INVALID).  The relative tolerance ``eps`` deliberately does not enter
    this comparison: it can only trigger a re-test, never relax a hard limit.
    """
    limits = effective_slo_limits(effective_slo, tier=tier)
    violations: List[Dict[str, Any]] = []
    missing: List[str] = []
    viol = 0.0
    for metric, limit in limits.items():
        value = measurement.get(metric)
        if not _is_number(value):
            missing.append(metric)
            continue
        if limit <= 0:
            missing.append(metric)
            continue
        ratio = float(value) / float(limit)
        viol = max(viol, ratio)
        violations.append({
            "metric": metric,
            "value": round(float(value), 4),
            "limit": round(float(limit), 4),
            "ratio": round(ratio, 6),
            "margin_pct": round((1.0 - ratio) * 100.0, 4),
        })
    available = not missing
    return {
        "available": available,
        "viol": round(viol, 6) if available else None,
        "violations": violations,
        "missing_metrics": missing,
        "feasible": bool(available and viol <= 1.0),
        "watermark_margin_pct": round((1.0 - viol) * 100.0, 4) if available else None,
    }


def watermark_margin_pct(measurement: Dict[str, Any], effective_slo: Dict[str, Any], *, tier: Optional[str] = None) -> Optional[float]:
    wm = compute_watermark(measurement, effective_slo, tier=tier)
    return wm.get("watermark_margin_pct")


def _finite_numbers(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for value in values:
        if _is_number(value):
            out.append(float(value))
    return out


def coefficient_of_variation_pct(values: Sequence[Any]) -> Optional[float]:
    """Population coefficient of variation in percent (single-request latency CV, cv_req)."""
    nums = _finite_numbers(values)
    if len(nums) < 2:
        return None
    mean = statistics.fmean(nums)
    if mean <= 0:
        return None
    variance = statistics.fmean([(x - mean) ** 2 for x in nums])
    return math.sqrt(variance) / mean * 100.0


def derive_noise_gates(
    *,
    cv_req_pct: Optional[float],
    cv_run_pct: Optional[float],
    n_requests: int,
    gates: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The only source of g / drift_threshold / eps / n_repeats (§4.3)."""
    gcfg = dict(DEFAULT_GATES)
    gcfg.update(gates or {})
    n = max(1, int(n_requests or 1))
    multiplier = float(gcfg.get("gain_multiplier") or 2.0)
    drift_floor = float(gcfg.get("drift_floor_pct") or 3.0)
    cv_req = float(cv_req_pct) if _is_number(cv_req_pct) else 0.0
    cv_run = float(cv_run_pct) if _is_number(cv_run_pct) else 0.0
    cv_eff = cv_req / math.sqrt(float(n))
    g = max(multiplier * cv_eff, drift_floor)
    drift_threshold = min(3.0, 0.75 * g)
    eps = max(multiplier * cv_eff, 2.0)
    n_repeats = 1 if cv_run <= (g / 3.0) else 3
    return {
        "cv_eff": round(cv_eff, 6),
        "g": round(g, 6),
        "drift_threshold": round(drift_threshold, 6),
        "eps": round(eps, 6),
        "n_repeats": n_repeats,
        "n_requests": n,
        "cv_req": cv_req if _is_number(cv_req_pct) else None,
        "cv_run": cv_run if _is_number(cv_run_pct) else None,
        "gain_multiplier": multiplier,
        "drift_floor_pct": drift_floor,
        "correlated_noise_ratio": (
            round(cv_run / cv_eff, 4) if cv_eff > 0 else None
        ),
    }


def initial_client_concurrency(
    *, qps_per_card_min: float, serving_width: int, p50_ttft_ms: float,
    avg_tpot_ms: float, osl: int,
) -> int:
    """Little-law starting point C* = Z x W x L_target (design §3.1).

    L_target = p50_ttft + avg_tpot x (OSL - 1), in seconds; the result is rounded up.
    It is a starting point for stage entry only, never a substitute for measured limits.
    """
    l_sec = float(p50_ttft_ms) / 1000.0 + float(avg_tpot_ms) / 1000.0 * max(0, int(osl) - 1)
    return int(math.ceil(float(qps_per_card_min) * max(1, int(serving_width)) * l_sec))


def drain_target_ms(n_requests: int, qps_per_card_min: float, serving_width: int) -> Optional[float]:
    """Exact closed-loop drain ceiling: 1000 * N / (Z * W) seconds→milliseconds (§3.2)."""
    if qps_per_card_min <= 0 or serving_width <= 0 or n_requests <= 0:
        return None
    return round(1000.0 * float(n_requests) / (float(qps_per_card_min) * float(serving_width)), 3)


# ---------------------------------------------------------------------------
# serving width (现场取，绝不使用 board.tp_size)
# ---------------------------------------------------------------------------

def _pool_param(cfg: Dict[str, Any], *names: str) -> int:
    for name in names:
        value = cfg.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return int(value)
    return 1


def serving_width_from_launch(
    launch_cfg: Dict[str, Any],
    *,
    decode_host: str = "",
    prefill_overrides: Optional[Dict[str, Any]] = None,
    decode_overrides: Optional[Dict[str, Any]] = None,
    node_count: int = 1,
) -> int:
    """Compute the actual card denominator from the live launch configuration.

    Single pool: ``tp × pp × dp × nodes``. PD (1P1D): ``cards_P + cards_D``, each pool
    computed with its own overrides.  This intentionally never reads ``board.tp_size``
    (which is the physical card count and is never updated after boot).
    """
    node_count = max(1, int(node_count or 1))
    prefill_overrides = dict(prefill_overrides or {})
    decode_overrides = dict(decode_overrides or {})
    if decode_host:
        def _cards(cfg: Dict[str, Any]) -> int:
            tp = _pool_param(cfg, "tp_size", "tensor_parallel_size")
            pp = _pool_param(cfg, "pp_size", "pipeline_parallel_size")
            dp = _pool_param(cfg, "dp_size", "data_parallel_size_local", "data_parallel_size")
            return max(1, tp * pp * dp)
        p_cards = _cards({**launch_cfg, **prefill_overrides})
        d_cards = _cards({**launch_cfg, **decode_overrides})
        return p_cards + d_cards
    tp = _pool_param(launch_cfg, "tp_size", "tensor_parallel_size")
    pp = _pool_param(launch_cfg, "pp_size", "pipeline_parallel_size")
    dp = _pool_param(launch_cfg, "dp_size", "data_parallel_size_local", "data_parallel_size")
    if "dp_size" not in launch_cfg and "data_parallel_size" in launch_cfg and "data_parallel_size_local" in launch_cfg:
        # vLLM multi-node stores the world DP size in data_parallel_size and the local one separately.
        dp = _pool_param(launch_cfg, "data_parallel_size_local")
    return max(1, tp * pp * dp * node_count)


# ---------------------------------------------------------------------------
# OperatingPoint construction and champion maintenance
# ---------------------------------------------------------------------------

def score_from_measurement(measurement: Dict[str, Any], operating_point: Dict[str, Any]) -> Optional[float]:
    """Objective score: capacity uses per-card QPS, goodput uses the primary tier's goodput."""
    objective = str(operating_point.get("objective") or "capacity")
    if objective == "capacity":
        value = measurement.get("qps_per_card")
        if _is_number(value):
            return float(value)
        qps = measurement.get("qps")
        width = operating_point.get("serving_width")
        if _is_number(qps) and _is_number(width) and float(width) > 0:
            return float(qps) / float(width)
        return None
    tier = operating_point.get("primary_tier")
    goodput = measurement.get("tier_goodput")
    if isinstance(goodput, dict):
        value = goodput.get(tier)
    else:
        value = goodput
    return float(value) if _is_number(value) else None


def snapshot_from_measurement(measurement: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a measurement result dict into the TrialRecord/champion metric vocabulary."""
    out = {
        "drain_ms": measurement.get("latency_ms"),
        "qps": measurement.get("qps"),
        "qps_per_card": measurement.get("qps_per_card"),
        "p50_ttft_ms": measurement.get("p50_ttft_ms"),
        "avg_itl_ms": measurement.get("avg_itl_ms"),
        "itl_p99_ms": measurement.get("itl_p99_ms"),
        "avg_tpot_ms": measurement.get("avg_tpot_ms"),
        "p95_ttft_ms": measurement.get("p95_ttft_ms"),
        "p95_tpot_ms": measurement.get("p95_tpot_ms"),
        "e2e_p50_ms": measurement.get("e2e_p50_ms"),
        "e2e_p95_ms": measurement.get("e2e_p95_ms"),
        "output_tok_s": measurement.get("output_tok_s"),
        "total_tok_s": measurement.get("total_tok_s"),
        "tier_goodput": copy.deepcopy(measurement.get("tier_goodput")),
        "tier_pass_count": copy.deepcopy(measurement.get("tier_pass_count")),
    }
    for key in ("serving_width", "requests", "error_rate", "errors", "samples_path", "n_repeats"):
        if key in measurement:
            out[key] = measurement.get(key)
    return out


def _champion_metrics(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Map a champion snapshot back to the metric keys used by the watermark comparator."""
    return {
        "p50_ttft_ms": snapshot.get("p50_ttft_ms"),
        "avg_tpot_ms": snapshot.get("avg_tpot_ms"),
        "p95_ttft_ms": snapshot.get("p95_ttft_ms"),
        "p95_tpot_ms": snapshot.get("p95_tpot_ms"),
        "avg_itl_ms": snapshot.get("avg_itl_ms"),
        "drain_ms": snapshot.get("drain_ms"),
        "qps": snapshot.get("qps"),
        "qps_per_card": snapshot.get("qps_per_card"),
        "tier_goodput": snapshot.get("tier_goodput"),
    }


def build_operating_point(
    spec: Dict[str, Any],
    *,
    serving_width: int,
    baseline_measurement: Dict[str, Any],
    baseline_request_latencies_ms: Optional[Sequence[Any]] = None,
    baseline_run_drains_ms: Optional[Sequence[Any]] = None,
    watermark_mode: str = "track",
    offset: Optional[float] = None,
    calibration_id: str = "",
    calibration_state: str = "not_calibrated",
    entry_snapshot: Optional[Dict[str, Any]] = None,
    traffic_mode: str = "",
    input_group: str = "",
    offered_qps: Optional[float] = None,
    schedule_id: str = "",
    champion_commit: str = "",
    input_order_digest: str = "",
) -> Dict[str, Any]:
    """Derive the stage's immutable OperatingPoint after the baseline lock (§4.3)."""
    declaration = operating_point_declaration(spec)
    effective = effective_slo_from_spec(spec)
    baseline_measurement = dict(baseline_measurement)
    # Accept the baseline-initialization spelling as a convenience alias.
    if baseline_measurement.get("latency_ms") is None and baseline_measurement.get("baseline_ms") is not None:
        baseline_measurement["latency_ms"] = baseline_measurement.get("baseline_ms")
    snapshot = snapshot_from_measurement(baseline_measurement)
    snapshot["serving_width"] = int(serving_width)
    n_requests = int(declaration.get("requests") or baseline_measurement.get("requests") or 1)
    qps_min = float(effective.get("qps_per_card_min") or 0.0)
    widths = max(1, int(serving_width))
    baseline_qps = baseline_measurement.get("qps")
    if not _is_number(baseline_qps) and _is_number(baseline_measurement.get("latency_ms")):
        baseline_qps = (n_requests / (float(baseline_measurement["latency_ms"]) / 1000.0)) if float(baseline_measurement["latency_ms"]) > 0 else 0.0
    baseline_qps = float(baseline_qps or 0.0)
    baseline_qps_per_card = round(baseline_qps / widths, 6)

    cv_req = coefficient_of_variation_pct(baseline_request_latencies_ms or [])
    cv_run = coefficient_of_variation_pct(baseline_run_drains_ms or [])
    gates = derive_noise_gates(
        cv_req_pct=cv_req,
        cv_run_pct=cv_run,
        n_requests=n_requests,
        gates=spec.get("gates") or {},
    )

    if watermark_mode == "auto":
        watermark_mode = "track"
    if watermark_mode not in ("track", "enforce"):
        watermark_mode = "track"

    champion_snapshot = snapshot_from_measurement(baseline_measurement)
    champion_snapshot["serving_width"] = int(serving_width)
    champion_snapshot["qps_per_card"] = baseline_qps_per_card
    champion_wm = compute_watermark(_champion_metrics(champion_snapshot), effective)
    champion_viol = champion_wm.get("viol")
    entry = copy.deepcopy(entry_snapshot) if entry_snapshot else copy.deepcopy(champion_snapshot)
    if isinstance(entry, dict) and "serving_width" in entry and "qps_per_card" in entry:
        entry.setdefault("drain_ms", entry.get("drain_ms") or baseline_measurement.get("latency_ms"))

    op: Dict[str, Any] = {
        "stage_id": str(spec.get("stage_id") or ""),
        "objective": str(spec.get("objective") or "capacity").lower(),
        "primary_tier": (spec.get("slo") or {}).get("primary_tier"),
        "tiers_pct": dict((spec.get("slo") or {}).get("tiers_pct") or {}),
        "client_concurrency": declaration.get("client_concurrency"),
        "admission_per_replica": declaration.get("admission_per_replica"),
        "requests": n_requests,
        "serving_width": int(serving_width),
        "expected_serving_width": declaration.get("expected_serving_width"),
        "expected_isl": (spec.get("workload") or {}).get("isl"),
        "expected_osl": (spec.get("workload") or {}).get("osl"),
        "cache_policy": str((spec.get("workload") or {}).get("cache_policy") or "no_cache"),
        "input_order_digest": input_order_digest or baseline_measurement.get("input_order_digest") or "",
        "drain_target_ms": drain_target_ms(n_requests, qps_min, widths),
        "baseline_ms": snapshot.get("drain_ms"),
        "baseline_p50_ttft_ms": snapshot.get("p50_ttft_ms"),
        "baseline_avg_itl_ms": snapshot.get("avg_itl_ms"),
        "baseline_avg_tpot_ms": snapshot.get("avg_tpot_ms"),
        "baseline_qps_per_card": baseline_qps_per_card,
        "effective_slo": effective,
        "cv_req": gates["cv_req"],
        "cv_run": gates["cv_run"],
        "cv_eff": gates["cv_eff"],
        "g": gates["g"],
        "drift_threshold": gates["drift_threshold"],
        "eps": gates["eps"],
        "n_repeats": gates["n_repeats"],
        "watermark_mode": watermark_mode,
        "watermark_mode_requested": str((spec.get("gates") or {}).get("watermark_mode") or "auto"),
        "champion_snapshot": champion_snapshot,
        "champion_watermark_baseline": copy.deepcopy(champion_snapshot),
        "champion_p50_ttft_ms": snapshot.get("p50_ttft_ms"),
        "champion_avg_itl_ms": snapshot.get("avg_itl_ms"),
        "champion_avg_tpot_ms": snapshot.get("avg_tpot_ms"),
        "champion_viol": champion_viol,
        "champion_commit": champion_commit,
        "tier_bests": {},
        "open_loop": copy.deepcopy(spec.get("open_loop")),
        "traffic_mode": traffic_mode or str((spec.get("workload") or {}).get("workload_mode") or ""),
        "input_group": input_group,
        "offered_qps": offered_qps,
        "schedule_id": schedule_id,
        "offset": offset,
        "calibration_id": calibration_id,
        "calibration_state": calibration_state,
        "entry_snapshot": entry,
        "stage_entry_drain_ms": entry.get("drain_ms") if isinstance(entry, dict) else None,
        "created_ts": None,
    }
    # A measured feasible baseline is a score floor even while external calibration is pending.
    if op["objective"] == "goodput":
        update_tier_bests(op, baseline_measurement, (effective.get("tiers") or {}).keys(),
                          commit=champion_commit, origin="baseline")
    return op


def update_tier_bests(
    op: Dict[str, Any], measurement: Dict[str, Any], tiers: Iterable[str], *,
    commit: str, change_digest: str = "", git_ref: str = "", origin: str = "confirmed",
) -> None:
    """Persist only the named, independently qualified tiers. Never change the live champion."""
    effective = op["effective_slo"]
    bests = op.setdefault("tier_bests", {})
    snapshot = snapshot_from_measurement(measurement)
    snapshot["serving_width"] = op.get("serving_width")
    for name in tiers:
        if name not in (effective.get("tiers") or {}):
            continue
        wm = compute_watermark(measurement, effective, tier=name)
        score = (measurement.get("tier_goodput") or {}).get(name)
        old = (bests.get(name) or {}).get("score")
        if not wm["feasible"] or not _is_number(score) or score <= 0:
            continue
        if _is_number(old) and score <= old:
            continue
        bests[name] = {
            "commit": commit, "git_ref": git_ref, "change_digest": change_digest,
            "snapshot": copy.deepcopy(snapshot), "viol": wm["viol"],
            "score": score, "origin": origin, "ts": None,
        }


def update_champion(
    op: Dict[str, Any],
    measurement: Dict[str, Any],
    *,
    commit: str = "",
    change_digest: str = "",
    confirmed_tiers: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Update champion snapshot + watermark fields after a confirmed ADOPT (§4.4.7)."""
    snapshot = snapshot_from_measurement(measurement)
    snapshot["serving_width"] = op.get("serving_width")
    if _is_number(snapshot.get("qps")) and _is_number(op.get("serving_width")) and float(op["serving_width"]) > 0:
        snapshot["qps_per_card"] = round(float(snapshot["qps"]) / float(op["serving_width"]), 6)
    op["champion_snapshot"] = snapshot
    op["champion_p50_ttft_ms"] = snapshot.get("p50_ttft_ms")
    op["champion_avg_itl_ms"] = snapshot.get("avg_itl_ms")
    op["champion_avg_tpot_ms"] = snapshot.get("avg_tpot_ms")
    wm = compute_watermark(_champion_metrics(snapshot), op.get("effective_slo") or {})
    op["champion_viol"] = wm.get("viol")
    op["champion_commit"] = commit or op.get("champion_commit") or ""
    if op.get("watermark_mode") == "track" and wm.get("feasible"):
        # First independently-confirmed feasible version promotes the stage into enforce mode.
        op["watermark_mode"] = "enforce"
    tier_bests = op.setdefault("tier_bests", {})
    if str(op.get("objective") or "capacity") == "capacity":
        tier = op.get("primary_tier") or "capacity"
        tier_bests[tier] = {
            "commit": commit,
            "change_digest": change_digest,
            "snapshot": copy.deepcopy(snapshot),
            "viol": wm.get("viol"),
            "score": snapshot.get("qps_per_card"),
            "ts": None,
        }
    else:
        # A primary win does not imply that a secondary win reproduced.
        names = confirmed_tiers if confirmed_tiers is not None else [op.get("primary_tier")]
        update_tier_bests(op, measurement, names, commit=commit, change_digest=change_digest)
    return op


def refresh_champion_from_retest(op: Dict[str, Any], measurement: Dict[str, Any]) -> Dict[str, Any]:
    """Refresh champion metrics from a drift retest without any ADOPT side effects.

    Retargeting the champion snapshot is calibration, not an adoption: watermark_mode,
    tier_bests, commit and the frozen entry snapshot stay untouched (§4.4.8②).
    """
    snapshot = snapshot_from_measurement(measurement)
    snapshot["serving_width"] = op.get("serving_width")
    if _is_number(snapshot.get("qps")) and _is_number(op.get("serving_width")) and float(op["serving_width"]) > 0:
        snapshot["qps_per_card"] = round(float(snapshot["qps"]) / float(op["serving_width"]), 6)
    op["champion_snapshot"] = snapshot
    op["champion_p50_ttft_ms"] = snapshot.get("p50_ttft_ms")
    op["champion_avg_itl_ms"] = snapshot.get("avg_itl_ms")
    op["champion_avg_tpot_ms"] = snapshot.get("avg_tpot_ms")
    wm = compute_watermark(_champion_metrics(snapshot), op.get("effective_slo") or {})
    op["champion_viol"] = wm.get("viol")
    return op


def combine_repeat_measurements(windows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Median across repeated windows (all windows remain individually checkable).

    Non-numeric evidence follows the first window.  ``median_of`` records every window's
    drain so the comparison is never a hidden average of heterogeneous samples.
    """
    windows = [dict(w) for w in windows if isinstance(w, dict)]
    if not windows:
        return {}
    if len(windows) == 1:
        out = dict(windows[0])
        out.setdefault("n_repeats", 1)
        out.setdefault("median_of", [out.get("latency_ms")])
        return out
    out = dict(windows[0])
    numeric_keys = set()
    for w in windows:
        for k, v in w.items():
            if _is_number(v):
                numeric_keys.add(k)
    for key in numeric_keys:
        vals = sorted(float(w[key]) for w in windows if _is_number(w.get(key)))
        if vals:
            mid = len(vals) // 2
            out[key] = (vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0)
    # Never advertise a clean aggregate if a single window reported a request error.
    for key in ("errors", "error_rate"):
        values = [w.get(key) for w in windows]
        out[key] = max(values) if all(_is_number(v) for v in values) else None
    for key in ("tier_goodput", "tier_pass_count", "tier_pass_rate"):
        dict_windows = [w.get(key) for w in windows if isinstance(w.get(key), dict)]
        if dict_windows:
            merged: Dict[str, Any] = {}
            for tier_name in set().union(*[set(d.keys()) for d in dict_windows]):
                vals = sorted(float(d[tier_name]) for d in dict_windows if _is_number(d.get(tier_name)))
                if vals:
                    mid = len(vals) // 2
                    merged[tier_name] = (vals[mid] if len(vals) % 2 else (vals[mid - 1] + vals[mid]) / 2.0)
            out[key] = merged
    # Never publish a percentile or score obtained from only the successful repeats.
    if any(w.get("errors") or w.get("error_rate") for w in windows):
        for key in ("p50_ttft_ms", "avg_tpot_ms", "p95_ttft_ms", "p95_tpot_ms",
                    "e2e_p95_ms", "tier_goodput", "tier_pass_count", "tier_pass_rate"):
            out[key] = None
        out["stream_metrics_available"] = False
    out["n_repeats"] = len(windows)
    out["median_of"] = [w.get("latency_ms") for w in windows]
    out["window_drains_ms"] = [w.get("latency_ms") for w in windows]
    return out


# ---------------------------------------------------------------------------
# Gate decision (§4.4.6)
# ---------------------------------------------------------------------------

def _evaluate_tiers(
    measurement: Dict[str, Any],
    operating_point: Dict[str, Any],
    effective: Dict[str, Any],
    *,
    gain_multiplier_pct: float,
    stability_ok: bool,
) -> Dict[str, Any]:
    """Per-tier verdicts for multi-tier goodput contracts (§4.4.6 multi-tier records)."""
    out: Dict[str, Any] = {}
    tiers = effective.get("tiers") or {}
    if not tiers:
        return out
    primary = operating_point.get("primary_tier") or effective.get("primary_tier")
    champion = _champion_metrics(operating_point.get("champion_snapshot") or {})
    baseline = _champion_metrics(operating_point.get("champion_watermark_baseline") or champion)
    for name in tiers:
        wm = compute_watermark(measurement, effective, tier=name)
        tier_scores = measurement.get("tier_goodput")
        score = tier_scores.get(name) if isinstance(tier_scores, dict) else None
        best = (operating_point.get("tier_bests") or {}).get(name) or {}
        champion_score = best.get("score")
        # A primary-only win may have passed a secondary tier in just one window.
        # Never use that unconfirmed number as the next secondary tier's score floor.
        reference = champion if name == primary else baseline
        current = compute_watermark(reference, effective, tier=name)
        scores = reference.get("tier_goodput")
        current_score = scores.get(name) if isinstance(scores, dict) else None
        if current["feasible"] and _is_number(current_score):
            champion_score = max(current_score, champion_score) if _is_number(champion_score) else current_score
        feasible = bool(wm.get("feasible") and stability_ok)
        gain_pct = None
        gain_ok = False
        if _is_number(score) and _is_number(champion_score) and float(champion_score) > 0:
            gain_pct = round((float(score) / float(champion_score) - 1.0) * 100.0, 4)
            gain_ok = bool(
                float(score) >= float(champion_score) * (1.0 + gain_multiplier_pct / 100.0)
                and float(score) > float(champion_score)
            )
        first = champion_score is None and current["available"] and not current["feasible"]
        eligible = bool(feasible and _is_number(score) and score > 0 and (first or gain_ok))
        out[name] = {
            "limits": effective_slo_limits(effective, tier=name),
            "viol": wm.get("viol"),
            "feasible": feasible,
            "score": score,
            "champion_score": champion_score,
            "gain_pct": gain_pct,
            "gain_ok": gain_ok,
            "eligible": eligible,
            "watermark_margin_pct": wm.get("watermark_margin_pct"),
            "violations": wm.get("violations") or [],
            "missing_metrics": wm.get("missing_metrics") or [],
        }
    return out


def evaluate_watermark_decision(
    measurement: Dict[str, Any],
    operating_point: Dict[str, Any],
    *,
    quality_ok: bool = True,
    stability_ok: bool = True,
) -> Dict[str, Any]:
    """Pure watermark/Speed-gate decision for one complete measurement window.

    Returns one of ``VERIFY`` (candidate qualifies for the independent confirmation window),
    ``RESERVE`` (exploration reserve), ``REJECT``, ``INVALID`` (instrument/metric failure) or
    ``ERROR`` (candidate quality failure).  ``ADOPT`` is only produced after a VERIFY candidate
    reproduces its result in the independent confirmation window (see hotswap).
    """
    effective = operating_point.get("effective_slo") or {}
    tier = operating_point.get("primary_tier")
    wm = compute_watermark(measurement, effective, tier=tier)
    mode = str(operating_point.get("watermark_mode") or "track")
    eps = float(operating_point.get("eps") or 2.0)
    g = float(operating_point["g"]) if _is_number(operating_point.get("g")) else 3.0
    result: Dict[str, Any] = {
        "watermark_mode": mode,
        "viol": wm.get("viol"),
        "feasible": wm.get("feasible"),
        "watermark_margin_pct": wm.get("watermark_margin_pct"),
        "violations": wm.get("violations") or [],
        "missing_metrics": wm.get("missing_metrics") or [],
        "gain_pct": None,
        "gain_ok": False,
        "score": None,
        "champion_score": None,
    }

    if not quality_ok:
        result.update(decision="ERROR", reason="Candidate failed the quality gate")
        return result
    if not wm.get("available"):
        result.update(
            decision="INVALID",
            reason="Contract metrics unavailable: " + ", ".join(wm.get("missing_metrics") or []),
        )
        return result

    score = score_from_measurement(measurement, operating_point)
    champion_score = score_from_measurement(
        _champion_metrics(operating_point.get("champion_snapshot") or {}), operating_point
    )
    if champion_score is None or champion_score <= 0:
        champion_score = float(operating_point.get("baseline_qps_per_card") or 0.0) if str(operating_point.get("objective") or "capacity") == "capacity" else None
    result["score"] = score
    if score is None or score < 0:
        result.update(decision="INVALID", reason="Missing or invalid objective score")
        return result

    feasible = bool(wm.get("feasible") and stability_ok)
    result["feasible"] = feasible
    champion_wm = compute_watermark(
        _champion_metrics(operating_point.get("champion_snapshot") or {}), effective, tier=tier
    )
    champion_viol = champion_wm.get("viol")
    result["tiers"] = _evaluate_tiers(
        measurement, operating_point, effective,
        gain_multiplier_pct=g, stability_ok=stability_ok,
    )

    # Track describes calibration, not permission to replace an already feasible result.
    # Use the stronger of the live and historical feasible primary scores after drift.
    saved = (operating_point.get("tier_bests") or {}).get(tier or "capacity") or {}
    if _is_number(saved.get("score")) and saved["score"] > 0:
        if not champion_wm["feasible"] or champion_score is None:
            champion_score = saved["score"]
        else:
            champion_score = max(champion_score, saved["score"])
    result["champion_score"] = champion_score
    if champion_score is not None and champion_score > 0:
        result["gain_pct"] = round(((score / champion_score) - 1.0) * 100.0, 4)
        result["gain_ok"] = bool(score >= champion_score * (1.0 + g / 100.0) and score > champion_score)
    if mode == "track" and not champion_wm["feasible"] and not saved:
        if not champion_wm["available"]:
            result.update(decision="INVALID", reason="Champion watermark is unavailable")
            return result
        if feasible and score > 0:
            result.update(decision="VERIFY", reason="First feasible result needs independent confirmation")
            return result
        # Keep improving but still infeasible candidates in reserve.
        improved = False
        if champion_viol is not None and champion_viol > 0 and wm.get("viol") is not None:
            improved = ((champion_viol - float(wm["viol"])) / champion_viol * 100.0) > eps
        entry_drain = operating_point.get("stage_entry_drain_ms") or (operating_point.get("entry_snapshot") or {}).get("drain_ms")
        drain = measurement.get("drain_ms", measurement.get("latency_ms"))
        cap = float(operating_point.get("track_regression_cap_pct") or 25.0)
        drain_ok = True
        if _is_number(entry_drain) and float(entry_drain) > 0 and _is_number(drain):
            drain_ok = ((float(drain) - float(entry_drain)) / float(entry_drain) * 100.0) <= cap
        if improved and drain_ok and stability_ok:
            result.update(decision="RESERVE", reason="viol improved by more than eps but is still above the watermark")
        else:
            result.update(decision="REJECT", reason="Candidate is infeasible under the frozen watermark")
        return result

    # A feasible incumbent needs a reproducible gain under either calibration mode.
    if not feasible:
        if wm.get("viol") is not None and float(wm["viol"]) <= 1.0 + eps / 100.0:
            result.update(decision="RESERVE", reason="Near-line candidate retained in exploration reserve; hard limit still exceeded")
        else:
            result.update(decision="REJECT", reason="Candidate is infeasible under the enforced watermark")
        return result
    if result["gain_ok"]:
        result.update(decision="VERIFY", reason="Feasible with gain above g; schedule the independent confirmation window")
        return result
    result.update(
        decision="RESERVE",
        reason=(
            f"Feasible but gain {result['gain_pct']}% is below the noise gate g={g}%; "
            "retain as exploration reserve / re-test within budget"
        ),
    )
    return result


def _failure_kind(row: Dict[str, Any]) -> Tuple[str, str]:
    """Use typed transport evidence. A bare client deadline has no proven cause."""
    status = row.get("http_status")
    kind = row.get("error_type") or "unattributed"
    if not isinstance(kind, str):
        return "invalid_error_type", "INVALID"
    if status is not None:
        if type(status) is not int or not 100 <= status <= 599 or 200 <= status < 300:
            return kind, "INVALID"
        if kind not in ("unattributed", f"HTTP_{status}"):
            return kind, "INVALID"
        kind = f"HTTP_{status}"
        if status in (408, 429) or 500 <= status < 600:
            return kind, "REJECT"
    if kind in ("transport_error", "protocol_error", "ConnectionResetError",
                "ConnectionRefusedError", "IncompleteReadError", "JSONDecodeError"):
        return kind, "INVALID"
    return kind, "ISOLATE"


def instrument_self_check(measurement: Dict[str, Any], operating_point: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the denominator and raw evidence independently of service feasibility.

    A complete refusal has no token timestamps. Validate successful rows as strictly
    as in a clean window, even if another request in this window was refused.
    """
    def result(decision, reasons, types=None):
        valid = None if decision == "ISOLATE" else decision != "INVALID"
        return {"ok": valid is True, "evidence_valid": valid, "decision": decision,
                "service_failure": decision == "REJECT", "reasons": reasons,
                "error_types": dict(types or {})}
    reasons: List[str] = []
    n = operating_point.get("requests")
    width = operating_point.get("expected_serving_width") or operating_point.get("serving_width")
    if not _is_number(n) or n < 1 or measurement.get("requests") != n:
        reasons.append("missing or mismatched request count")
    if not _is_number(width) or width < 1 or measurement.get("serving_width") != width:
        reasons.append("missing or mismatched serving_width")
    effective = operating_point.get("effective_slo") or {}
    elapsed = measurement.get("elapsed_s")
    latency = measurement.get("latency_ms")
    if not _is_number(latency) or latency <= 0:
        reasons.append("missing or invalid latency_ms")
    if effective.get("tiers") or elapsed is not None:
        if not _is_number(elapsed) or elapsed <= 0 or round(elapsed * 1000, 2) != latency:
            reasons.append("missing or inconsistent window duration")

    # Closed-loop stores rows in client_telemetry, open-loop returns them at the top level.
    telemetry = measurement.get("client_telemetry", measurement)
    rows = telemetry.get("request_samples") if isinstance(telemetry, dict) else None
    if not isinstance(rows, list) or not rows or len(rows) != n or not all(isinstance(r, dict) for r in rows):
        return result("INVALID", reasons + ["missing or incomplete per-request evidence"])
    failures = [row for row in rows if row.get("ok") is False]
    count = len(failures)
    rate = measurement.get("error_rate")
    if type(measurement.get("errors")) is not int or measurement["errors"] != count:
        reasons.append("errors disagrees with failed request count")
    if not _is_number(rate) or not 0 <= rate <= 1 or not math.isclose(rate, count / len(rows), abs_tol=1e-9):
        reasons.append("error_rate disagrees with failed request count")
    if telemetry.get("dispatched_requests", n) != n:
        reasons.append("dispatch count differs from frozen denominator")
    output = measurement.get("output_tok_s")
    if not _is_number(output) or output < 0 or (output == 0 and count < len(rows)):
        reasons.append("missing or invalid output_tok_s")
    kinds = [_failure_kind(row) for row in failures]
    types = Counter(kind for kind, _ in kinds)
    actions = {action for _, action in kinds}
    for source in (measurement, telemetry):
        reported = source.get("error_types", {})
        if (not isinstance(reported, dict) or any(type(v) is not int or v <= 0 for v in reported.values())
                or ("error_types" in source and reported != dict(types))):
            reasons.append("error_types disagrees with failed request rows")
            break
    if "INVALID" in actions:
        reasons.append("transport, protocol or malformed failure evidence")
    hashes = [row.get("input_sha256") for row in rows]
    digest = hashlib.sha256(json.dumps(hashes, separators=(",", ":")).encode()).hexdigest()
    if (any(not isinstance(h, str) or len(h) != 64 for h in hashes)
            or digest != operating_point.get("input_order_digest")
            or digest != measurement.get("input_order_digest")
            or digest != telemetry.get("input_order_digest")
            or hashes != telemetry.get("input_sha256") or hashes != measurement.get("input_sha256")):
        reasons.append("request hashes or input_order_digest differ from the frozen order")
    no_cache = (operating_point.get("cache_policy") or "no_cache") in ("no_cache", "none", "no_reuse")
    if no_cache and (measurement.get("cached_tokens", 0) != 0 or telemetry.get("cached_tokens", 0) != 0):
        reasons.append("non-zero cached tokens under a no-cache contract")
    salts = set()
    for i, row in enumerate(rows):
        issue = ""
        ttft, tpot, e2e = (row.get(k) for k in ("ttft_ms", "avg_tpot_ms", "e2e_ms"))
        tokens = row.get("tokens")
        salt = row.get("cache_salt")
        if type(row.get("index")) is not int or row["index"] != i or type(row.get("ok")) is not bool:
            issue = "missing status or out-of-order request"
        elif salt and (not isinstance(salt, str) or salt in salts):
            issue = "invalid or repeated cache_salt"
        elif not _is_number(e2e) or e2e < 0 or type(tokens) is not int or tokens < 0:
            issue = "missing or invalid duration or output count"
        elif row["ok"] is False:
            # A rejected HTTP call has no model output or cache metadata. It must
            # still retain its original row, prompt digest, index and elapsed time.
            if row.get("http_status") is not None and (tokens or ttft is not None or tpot is not None):
                issue = "HTTP failure conflicts with token evidence"
            elif any(x is not None and (not _is_number(x) or x <= 0) for x in (ttft, tpot)):
                issue = "invalid failed-request timing"
            elif ttft is not None and ttft > e2e + 1:
                issue = "invalid failed-request timeline"
            elif no_cache and row.get("cached_tokens", 0) not in (None, 0):
                issue = "cached tokens in failed request"
            elif (row.get("prompt_tokens") is not None and operating_point.get("expected_isl") is not None
                  and row["prompt_tokens"] != operating_point["expected_isl"]):
                issue = "inconsistent failed-request prompt length"
        elif row.get("error_type") or row.get("error") or row.get("http_status") is not None:
            issue = "successful request carries error evidence"
        elif not all(_is_number(x) and x > 0 for x in (ttft, tpot, e2e)):
            issue = "missing or invalid TTFT/TPOT/e2e"
        elif type(tokens) is not int or tokens < 2 or (
                operating_point.get("expected_osl") is not None and tokens != operating_point["expected_osl"]):
            issue = "unexpected output token count"
        elif (operating_point.get("expected_isl") is not None
              and row.get("prompt_tokens") != operating_point["expected_isl"]):
            issue = "missing or unexpected prompt_tokens"
        elif ttft > e2e + 1 or ttft + tpot * (tokens - 1) > e2e + max(2.0, 0.01 * (e2e - ttft)):
            issue = "inconsistent TTFT/TPOT timeline"
        elif no_cache and (row.get("cached_tokens_reported") is not True or row.get("cached_tokens") != 0):
            issue = "nonzero or unreported cached_tokens"
        if issue:
            reasons.append(f"request {i}: {issue}")
            break
        if salt:
            salts.add(salt)
    if reasons:
        return result("INVALID", reasons, types)
    if "ISOLATE" in actions:
        return result("ISOLATE", ["unattributed_request_failure"], types)
    if failures:
        return result("REJECT", ["service_capacity_failure"], types)

    if measurement.get("stream_metrics_available") is not True:
        reasons.append(measurement.get("stream_metrics_reason") or "incomplete streaming evidence")
    if effective and not compute_watermark(measurement, effective)["available"]:
        reasons.append("missing contract metrics")
    if not reasons and effective:
        from redrsi_serve.async_benchmark import summarize_request_samples
        observed = summarize_request_samples(rows)
        for metric in effective_slo_limits(effective):
            if observed[metric] != measurement.get(metric):
                reasons.append(f"{metric} disagrees with per-request evidence")
        if effective.get("tiers"):
            verified = compute_tier_goodput(rows, effective, elapsed)
            for key in ("tier_goodput", "tier_pass_count"):
                if verified[key] != measurement.get(key):
                    reasons.append(f"{key} disagrees with per-request evidence")
    return result("INVALID" if reasons else None, reasons)


def inspect_window_failures(windows: Sequence[Dict[str, Any]], op: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Check every repeat before scoring. Broken evidence outranks an otherwise credible rejection."""
    if not windows or len(windows) != op.get("n_repeats", len(windows)):
        return {"decision": "INVALID", "reason": "Incomplete measurement block", "qualified_tiers": [],
                "evidence_valid": False, "service_failure": False, "feasible": False}
    checks = [instrument_self_check(w, op) for w in windows]
    for decision in ("INVALID", "ISOLATE", "REJECT"):
        for index, check in enumerate(checks, 1):
            if check["decision"] != decision:
                continue
            summary = [{"window": i, "requests": w.get("requests"), "errors": w.get("errors"),
                        "error_types": c["error_types"], "samples_path": w.get("samples_path"),
                        "decision": c["decision"], "evidence_valid": c["evidence_valid"]}
                       for i, (w, c) in enumerate(zip(windows, checks), 1)]
            reason = "; ".join(check["reasons"])
            return {"decision": decision, "reason": f"window {index}: {reason}",
                    "reason_code": check["reasons"][0], "failed_window": index,
                    "service_failure": check["service_failure"], "evidence_valid": check["evidence_valid"],
                    "window_evidence": summary, "error_types": check["error_types"],
                    "feasible": False, "qualified_tiers": []}
    return None


def evaluate_window_block(windows: Sequence[Dict[str, Any]], op: Dict[str, Any]) -> Dict[str, Any]:
    """Check raw evidence before aggregation. Gains use medians, hard SLOs apply to every window."""
    failure = inspect_window_failures(windows, op)
    if failure:
        return failure
    verdict = evaluate_watermark_decision(combine_repeat_measurements(windows), op)
    verdict.update(evidence_valid=True, service_failure=False)
    primary = op.get("primary_tier") or "capacity"
    qualified = set()
    if verdict["decision"] == "VERIFY":
        qualified.add(primary)
    if verdict["decision"] not in ("ERROR", "INVALID"):
        for name, detail in verdict.get("tiers", {}).items():
            if name != primary and detail["eligible"]:
                qualified.add(name)
    for name in list(qualified):
        if not all(compute_watermark(w, op["effective_slo"], tier=name)["feasible"] for w in windows):
            qualified.remove(name)
            if name == primary:
                verdict.update(decision="REJECT", reason="Repeated window violates the primary SLO")
            if name in verdict.get("tiers", {}):
                verdict["tiers"][name].update(eligible=False, feasible=False)
    verdict["qualified_tiers"] = sorted(qualified)
    return verdict


def minimum_watermark_margin_pct(operating_point: Dict[str, Any]) -> Optional[float]:
    wm = compute_watermark(
        _champion_metrics(operating_point.get("champion_snapshot") or {}),
        operating_point.get("effective_slo") or {},
        tier=operating_point.get("primary_tier"),
    )
    return wm.get("watermark_margin_pct")


# ---------------------------------------------------------------------------
# TrialRecord (Appendix A.3)
# ---------------------------------------------------------------------------

def apply_mode_to_record(result: Dict[str, Any]) -> str:
    return str(result.get("apply_mode") or "")


def build_trial_record(
    *,
    trial_id: str,
    candidate_id: str,
    base_commit: str,
    base_champion: str,
    apply_mode: str,
    measurement: Dict[str, Any],
    operating_point: Dict[str, Any],
    status: str = "MEASURED",
    decision: str = "",
    reason: str = "",
    retry_count: int = 0,
    golden: Optional[Dict[str, Any]] = None,
    phase: str = "primary",
    pair_id: str = "",
    control_trial_id: str = "",
    input_order_digest: str = "",
    reference_id: str = "",
    cache_policy: str = "",
    change_digest: str = "",
    parent_ids: Optional[List[str]] = None,
    hypothesis: str = "",
    device_evidence: Optional[Dict[str, Any]] = None,
    quality_result: Optional[Dict[str, Any]] = None,
    profile_ref: str = "",
) -> Dict[str, Any]:
    snap = snapshot_from_measurement(measurement)
    record: Dict[str, Any] = {
        "trial_id": trial_id,
        "candidate_id": candidate_id,
        "base_commit": base_commit,
        "base_champion": base_champion,
        "apply_mode": apply_mode,
        "operating_point": {
            "client_concurrency": operating_point.get("client_concurrency"),
            "admission_per_replica": operating_point.get("admission_per_replica"),
            "requests": operating_point.get("requests"),
            "serving_width": operating_point.get("serving_width"),
            "drain_target_ms": operating_point.get("drain_target_ms"),
        },
        "drain_ms": snap.get("drain_ms"),
        "qps": snap.get("qps"),
        "qps_per_card": snap.get("qps_per_card"),
        "p50_ttft_ms": snap.get("p50_ttft_ms"),
        "avg_itl_ms": snap.get("avg_itl_ms"),
        "itl_p99_ms": snap.get("itl_p99_ms"),
        "e2e_p50_ms": snap.get("e2e_p50_ms"),
        "e2e_p95_ms": snap.get("e2e_p95_ms"),
        "avg_tpot_ms": snap.get("avg_tpot_ms"),
        "p95_ttft_ms": snap.get("p95_ttft_ms"),
        "p95_tpot_ms": snap.get("p95_tpot_ms"),
        "output_tok_s": snap.get("output_tok_s"),
        "total_tok_s": snap.get("total_tok_s"),
        "tier_goodput": snap.get("tier_goodput"),
        "tier_pass_count": snap.get("tier_pass_count"),
        "golden": dict(golden or {}),
        "samples_path": measurement.get("samples_path") or "",
        "n_repeats": measurement.get("n_repeats", operating_point.get("n_repeats")),
        "median_of": measurement.get("median_of") or [],
        "phase": phase,
        "pair_id": pair_id,
        "control_trial_id": control_trial_id,
        "traffic_mode": operating_point.get("traffic_mode") or "",
        "schedule_id": operating_point.get("schedule_id") or "",
        "input_group": operating_point.get("input_group") or "",
        "input_order_digest": input_order_digest,
        "reference_id": reference_id,
        "cache_policy": cache_policy,
        "offered_qps": operating_point.get("offered_qps"),
        "queue_growth_rps": measurement.get("queue_growth_rps"),
        "send_lag_ms": measurement.get("send_lag_ms"),
        "drain_tail_ms": measurement.get("drain_tail_ms"),
        "requests": measurement.get("requests"),
        "errors": measurement.get("errors"),
        "error_rate": measurement.get("error_rate"),
        "error_types": dict(measurement.get("error_types") or {}),
        "evidence_valid": status == "MEASURED" if status != "ISOLATE" else None,
        "service_failure": False,
        "error_count": measurement.get("errors"),
        "cached_tokens": measurement.get("cached_tokens"),
        "change_digest": change_digest,
        "parent_ids": list(parent_ids or []),
        "hypothesis": hypothesis,
        "device_evidence": dict(device_evidence or {}),
        "quality_result": dict(quality_result or {}),
        "profile_ref": profile_ref,
        "status": status,
        "decision": decision,
        "reason": reason,
        "retry_count": retry_count,
    }
    return record


# ---------------------------------------------------------------------------
# StageReport + stage gate (§4.5 / Appendix A.4)
# ---------------------------------------------------------------------------

def load_external_check(path: str) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    fp = pathlib.Path(path)
    if not fp.is_file():
        return None
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"parse_error": f"{type(exc).__name__}: {exc}", "source_path": str(fp)}
    if not isinstance(data, dict):
        return {"parse_error": "external check must be a JSON object", "source_path": str(fp)}
    data.setdefault("source_path", str(fp))
    return data


def _external_verdict(external: Optional[Dict[str, Any]]) -> Optional[str]:
    if not external or external.get("parse_error"):
        return None
    raw = str(external.get("verdict") or "").upper()
    if raw in ("PASS", "CONTINUE", "DEMOTE"):
        return raw
    for key in ("passed", "external_pass"):
        if key in external:
            return "PASS" if bool(external[key]) else "DEMOTE"
    component_keys = ("quality_ok", "latency_ok", "stability_ok", "throughput_ok")
    if any(k in external for k in component_keys):
        # An incomplete external record cannot be turned into PASS: every component is required.
        if not all(k in external for k in component_keys):
            return None
        quality = bool(external.get("quality_ok"))
        latency = bool(external.get("latency_ok"))
        stability = bool(external.get("stability_ok"))
        throughput = bool(external.get("throughput_ok"))
        if not (quality and stability):
            return "DEMOTE"
        if latency and throughput:
            return "PASS"
        if latency and not throughput:
            return "CONTINUE"
        return "DEMOTE"
    return None


def external_watermark_margin_pct(external: Optional[Dict[str, Any]]) -> Optional[float]:
    """The external acceptance margin (minimum over contract metrics), when supplied."""
    if not isinstance(external, dict):
        return None
    for key in ("watermark_margin_pct", "min_watermark_margin_pct"):
        value = external.get(key)
        if _is_number(value):
            return float(value)
    for key in ("watermark_margins_pct", "margins_pct", "watermark_margin_by_metric"):
        value = external.get(key)
        if isinstance(value, dict):
            nums = [float(v) for v in value.values() if _is_number(v)]
            if nums:
                return min(nums)
    return None


def build_stage_report(
    *,
    spec: Dict[str, Any],
    operating_point: Dict[str, Any],
    board_summary: Dict[str, Any],
    external_check: Optional[Dict[str, Any]] = None,
    drift_pct_record: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Stage exit report.  With no valid external evidence the verdict stays empty."""
    champ = operating_point.get("champion_snapshot") or {}
    wm = compute_watermark(
        _champion_metrics(champ),
        operating_point.get("effective_slo") or {},
        tier=operating_point.get("primary_tier"),
    )
    floors = {"drain_ms": champ.get("drain_ms"), "qps_per_card": champ.get("qps_per_card"),
              "p50_ttft_ms": champ.get("p50_ttft_ms"), "avg_itl_ms": champ.get("avg_itl_ms"),
              "avg_tpot_ms": champ.get("avg_tpot_ms"), "p95_ttft_ms": champ.get("p95_ttft_ms"),
              "p95_tpot_ms": champ.get("p95_tpot_ms"), "tier_goodput": champ.get("tier_goodput")}
    verdict = _external_verdict(external_check)
    stage_status = "complete" if verdict else "pending_external_validation"
    stop_reason = str(board_summary.get("stop_reason") or "")
    report: Dict[str, Any] = {
        "stage_id": str(spec.get("stage_id") or operating_point.get("stage_id") or board_summary.get("run_id") or ""),
        "stage_status": stage_status,
        "verdict": verdict,
        "operating_point": {
            "client_concurrency": operating_point.get("client_concurrency"),
            "admission_per_replica": operating_point.get("admission_per_replica"),
            "requests": operating_point.get("requests"),
            "serving_width": operating_point.get("serving_width"),
            "drain_target_ms": operating_point.get("drain_target_ms"),
        },
        **floors,
        "watermark_margin_pct": wm.get("watermark_margin_pct"),
        "watermark_margin_by_metric": {
            v["metric"]: v.get("margin_pct") for v in (wm.get("violations") or [])
        },
        "watermark_violations": wm.get("violations") or [],
        "watermark_viol": wm.get("viol"),
        "watermark_mode": operating_point.get("watermark_mode"),
        "watermark_limits": effective_slo_limits(operating_point.get("effective_slo") or {}, tier=operating_point.get("primary_tier")),
        "accepted_count": int(board_summary.get("accepted_count") or 0),
        "rejected_count": int(board_summary.get("rejected_count") or 0),
        "invalid_count": int(board_summary.get("invalid_count") or 0),
        "error_count": int(board_summary.get("error_count") or 0),
        "tier_bests": copy.deepcopy(operating_point.get("tier_bests") or {}),
        "queue_stability": board_summary.get("queue_stability"),
        "verified_loads": board_summary.get("verified_loads") or [],
        "holdout_results": board_summary.get("holdout_results") or [],
        "device_hours": board_summary.get("device_hours"),
        "wall_minutes": board_summary.get("wall_minutes"),
        "model_calls": board_summary.get("model_calls"),
        "time_to_first_pass": board_summary.get("time_to_first_pass"),
        "stop_reason": stop_reason,
        "checkpoint": str(board_summary.get("checkpoint") or ""),
        "rollback_ref": str(board_summary.get("rollback_ref") or ""),
        "drift_pct_record": list(drift_pct_record if drift_pct_record is not None else board_summary.get("drift_pct_record") or []),
        "external_check": copy.deepcopy(external_check) if external_check else None,
        "external_watermark_margin_pct": external_watermark_margin_pct(external_check),
        "external_state": "verified" if verdict else "pending_external_validation",
    }
    return report


def next_stage_run_spec(
    spec: Dict[str, Any],
    stage_report: Dict[str, Any],
    *,
    min_margin_pct_for_scale: float = 30.0,
) -> Optional[Dict[str, Any]]:
    """Produce the next stage's RunSpec without starting a campaign (§3.3 / §4.5).

    * PASS with >=30% minimum watermark margin: C x 1.25, rounded up by replica admission.
    * PASS with 0–30% margin: no automatic scale; caller may pick the same stage again.
    * CONTINUE / DEMOTE or missing evidence: no next stage is emitted.
    """
    verdict = str(stage_report.get("verdict") or "").upper()
    if verdict != "PASS":
        return None
    new_spec = copy.deepcopy(spec)
    new_spec["spec_version"] = SPEC_VERSION
    margin = stage_report.get("external_watermark_margin_pct")
    if margin is None:
        margin = stage_report.get("watermark_margin_pct")
    if margin is None or float(margin) < min_margin_pct_for_scale:
        return None
    op = operating_point_declaration(spec)
    client = int(op.get("client_concurrency") or 0)
    admission = int(op.get("admission_per_replica") or 1) or 1
    if client <= 0:
        return None
    raw_next = int(math.ceil(client * 1.25))
    # round up to a whole number of replicas' admission budget.
    new_client = int(math.ceil(raw_next / admission) * admission)
    new_spec.setdefault("operating_point", {})["client_concurrency"] = new_client
    new_spec["operating_point"]["requests"] = 5 * new_client
    new_spec["operating_point"]["admission_per_replica"] = admission
    old_stage = str(stage_report.get("stage_id") or spec.get("stage_id") or "stage")
    new_spec["stage_id"] = f"{old_stage}-next-c{new_client}"
    new_spec.pop("stage_entry_calibration", None)
    return new_spec


def stage_report_verdict_from_external(external: Optional[Dict[str, Any]]) -> Optional[str]:
    return _external_verdict(external)
