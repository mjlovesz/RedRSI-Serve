"""ott6-modified: Pure LLM Stagnation Diagnosis & Baseline-Drift Detector (`redrsi_serve/stagnation_doctor.py`).

Zero external platform dependencies. Invoked when an inner-loop specialist stream experiences
consecutive no-gain or invalid rounds to pre-fetch missing verbatim source context, ban saturated
knobs, and detect systematic thermal/allocator baseline drift.
"""

from __future__ import annotations

import json
import pathlib
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.analysis_artifacts import render_doctor_plan_markdown


STAGNATION_DOCTOR_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["diagnosis", "next_round_directive"],
    "properties": {
        "diagnosis": {"type": "string"},
        "root_cause_category": {"type": "string"},
        "next_round_directive": {"type": "string"},
        "inspect_targets": {"type": "array"},
        "ban_launch_keys": {"type": "array"},
        "force_subtrack": {"type": "string"},
        "recalibrate_accepted_baseline": {"type": "boolean"},
    },
}


def detect_systematic_baseline_drift(
    history: List[Dict[str, Any]],
    accepted_val: Optional[float],
    direction: str = "max",
) -> bool:
    """Detect if the last >=4 measured rounds cluster tightly (-5.8% to -0.5%) below an outlier baseline."""
    if not isinstance(accepted_val, (int, float)) or float(accepted_val) <= 0:
        return False
    recent = history[-6:]
    measured_vals = [
        float(h["measured_primary"])
        for h in recent
        if h.get("verdict") == "reject"
        and isinstance(h.get("measured_primary"), (int, float))
        and float(h["measured_primary"]) > 0
    ]
    if len(measured_vals) < 4:
        return False
    ref = float(accepted_val)
    rel_deltas = [
        ((ref / v) - 1.0) * 100.0 if direction == "min" else ((v / ref) - 1.0) * 100.0
        for v in measured_vals
    ]
    if all(-5.8 <= d <= -0.5 for d in rel_deltas):
        mean_v = statistics.mean(measured_vals)
        spread_pct = ((max(measured_vals) - min(measured_vals)) / max(1e-6, mean_v)) * 100.0
        if spread_pct <= 2.2:
            return True
    return False


def run_stagnation_doctor(
    agent: Any,
    round_num: int,
    no_gain_streak: int,
    state: Dict[str, Any],
    config: Dict[str, Any],
    digest_obj: Optional[Dict[str, Any]],
    profile_summary: Optional[Dict[str, Any]],
    out_dir: pathlib.Path,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Diagnose multi-round stagnation and prescribe concrete source-inspection targets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = state.get("history") or []
    recent_slice = [
        {
            "round": h.get("round"),
            "verdict": h.get("verdict"),
            "before": h.get("before_primary"),
            "measured": h.get("measured_primary"),
            "launch_overrides": h.get("launch_overrides"),
            "changed_files": h.get("changed_files"),
            "summary": str(h.get("summary") or "")[:200],
            "reason": str((h.get("judge") or {}).get("reason") or "")[:220],
        }
        for h in hist[-6:]
    ]
    pm = str(state.get("primary_metric") or "output_tok_s")
    direction = str(((config.get("slo") or {}).get("direction")) or "max")
    acc_val = (state.get("accepted") or {}).get(pm)
    drift_suspected = detect_systematic_baseline_drift(hist, acc_val, direction=direction)

    default_plan: Dict[str, Any] = {
        "diagnosis": (
            f"Observed {no_gain_streak} consecutive non-improving trials; "
            "rotating optimization subtrack and pre-loading verbatim hotspot source files."
        ),
        "root_cause_category": "baseline_drift" if drift_suspected else "search_stagnation",
        "next_round_directive": (
            "Do not repeat recently rejected flags or submit empty edits. "
            "Synthesize a focused, lossless in-engine kernel, graph, or scheduler patch (<=2 files, <=120 lines) "
            "targeting the top profiled hotspot."
        ),
        "inspect_targets": [
            {"file": f, "symbol": ""}
            for f in ((digest_obj or {}).get("model_source_files") or [])[:2]
        ],
        "ban_launch_keys": [],
        "force_subtrack": "kernel_epilogue_prologue_fusion",
        "recalibrate_accepted_baseline": drift_suspected,
    }
    def _write_plan_files(plan_obj: Dict[str, Any]) -> None:
        # ott6: 新增函数，将 Stagnation Doctor 诊断计划保存为 out_dir/diagnosis_plan.json 与 .md。
        try:
            payload = {
                "schema_version": 1,
                "updated_ts": time.time(),
                "agent_id": getattr(agent, "agent_id", ""),
                "role": getattr(agent, "role", ""),
                "round": round_num,
                "no_gain_streak": no_gain_streak,
                "diagnosis": plan_obj.get("diagnosis", ""),
                "root_cause_category": plan_obj.get("root_cause_category", ""),
                "next_round_directive": plan_obj.get("next_round_directive", ""),
                "inspect_targets": plan_obj.get("inspect_targets") or [],
                "ban_launch_keys": plan_obj.get("ban_launch_keys") or [],
                "force_subtrack": plan_obj.get("force_subtrack", ""),
                "recalibrate_accepted_baseline": bool(plan_obj.get("recalibrate_accepted_baseline")),
                "raw_plan": plan_obj,
            }
            (out_dir / "diagnosis_plan.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            (out_dir / "diagnosis_plan.md").write_text(render_doctor_plan_markdown(payload), encoding="utf-8")
        except OSError:
            pass

    if agent.__class__.__name__ == "HeuristicCoarseToFineAgent":
        _write_plan_files(default_plan)
        return default_plan, {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}

    # ott6: 调用 LLM 诊断前先落盘 prompt；诊断结果通过 _write_plan_files 持久化。
    prompt = (
        f"[RedRSI-Serve Stagnation Doctor @ Round {round_num} ({no_gain_streak} consecutive non-improving trials)]\n"
        "Analyze the recent failed/reverted trials and live profiler hotspots, and output a JSON recovery prescription:\n\n"
        f"1. Recent 6 trials:\n{json.dumps(recent_slice, ensure_ascii=False, indent=2)}\n\n"
        f"2. Current frontier `{pm}` = {acc_val} (baseline = {(state.get('baseline') or {}).get(pm)}) | drift_suspected={drift_suspected}\n"
        f"3. Current accepted launch config: {json.dumps(state.get('accepted_launch') or {}, ensure_ascii=False)}\n"
        f"4. Live hardware profiler hotspots: {json.dumps(profile_summary or {}, ensure_ascii=False)}\n"
        f"5. Introspected engine/model files: {json.dumps((digest_obj or {}).get('model_source_files') or [], ensure_ascii=False)}\n\n"
        "Return strictly one JSON object:\n"
        '{"diagnosis": "root-cause summary", "root_cause_category": "missing_source|param_saturated|baseline_drift|preflight_bug", '
        '"next_round_directive": "concrete actionable directive (<180 words)", "inspect_targets": [{"file": "...", "symbol": "..."}], '
        '"ban_launch_keys": [], "force_subtrack": "kernel_epilogue_prologue_fusion", "recalibrate_accepted_baseline": false}'
    )
    (out_dir / "stagnation_doctor_prompt.txt").write_text(prompt, encoding="utf-8")
    try:
        reply, usage = agent.run_step("self_heal_doctor", prompt, {}, STAGNATION_DOCTOR_SCHEMA, out_dir)
        if not isinstance(reply, dict):
            return default_plan, usage
        if drift_suspected and "recalibrate_accepted_baseline" not in reply:
            reply["recalibrate_accepted_baseline"] = True
        reply.setdefault("diagnosis", default_plan["diagnosis"])
        reply.setdefault("next_round_directive", default_plan["next_round_directive"])
        reply.setdefault("inspect_targets", default_plan["inspect_targets"])
        reply.setdefault("ban_launch_keys", [])
        _write_plan_files(reply)
        return reply, usage
    except Exception:
        _write_plan_files(default_plan)
        return default_plan, {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
