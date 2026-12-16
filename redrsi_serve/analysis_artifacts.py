# Copyright 2026 RedRSI Team, RAI Studio (Xiaohongshu Inc.)
# SPDX-License-Identifier: Apache-2.0
# ott6: 新增统一分析报告/诊断计划持久化与加载模块（Analysis Report & Diagnosis Plan Artifacts）。
# ott6: 文件职责：将各阶段产生的分析计划、调查/诊断报告、stagnation doctor 诊断、bootstrap 诊断
# ott6: 与持久任务笔记统一保存为 analysis_report.json/.md 与 analysis_plan.json/.md，并供 Web/TUI/站点 UI 读取。
"""ott6: Persistent Analysis Report & Diagnosis/Analysis Plan artifacts (`analysis_artifacts.py`).

Zero-dependency persistence layer that consolidates diagnosis and analysis-plan
evidence produced across the RedRSI-Serve control plane into stable run-level
files consumed by the Web Observatory and Terminal TUI:

- ``analysis_report.json`` / ``analysis_report.md``:
  cumulative diagnosis report (baseline bottleneck diagnosis, investigator
  reports, stagnation-doctor diagnoses, bootstrap startup diagnoses, and round
  outcomes).
- ``analysis_plan.json`` / ``analysis_plan.md``:
  current analysis/diagnosis plan (search protocol, per-agent analysis plans,
  doctor directives, next inspection targets, and persistent task notes).

Writers are idempotent and thread-safe; readers also reconstruct artifacts from
the legacy per-agent round directories so existing runs render in the UI
without re-running optimization.
"""

from __future__ import annotations

import json
import os
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple


SCHEMA_VERSION = 1
MAX_DIAGNOSES = 240
MAX_PLANS = 240
MAX_DOCTOR_DIRECTIVES = 80
MAX_HOTSPOTS = 16
MAX_TASK_NOTE_ITEMS = 60

_LOCK = threading.RLock()


# ---------------------------------------------------------------------------
# Low-level atomic IO helpers
# ---------------------------------------------------------------------------

def _now() -> float:
    # ott6: 返回当前 Unix 时间戳，供所有分析产物记录统一时间轴。
    return time.time()


def _read_json(path: pathlib.Path, default: Any = None) -> Any:
    # ott6: 安全读取 JSON 文件并解析，缺失或损坏时返回默认值。
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        pass
    return default


def _atomic_write_json(path: pathlib.Path, payload: Any) -> None:
    # ott6: 以临时文件原子替换方式写入 JSON，避免并发读到半截文件。
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    # ott6: 以临时文件原子替换方式写入 Markdown/文本产物。
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _safe_str(value: Any, limit: int = 600) -> str:
    # ott6: 规范化并截断任意文本字段，避免超长模型输出污染持久化产物。
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    return text[:limit]


def _clean_targets(raw: Any, limit: int = 8) -> List[Dict[str, str]]:
    # ott6: 清洗 inspect_targets 列表，统一 {file, symbol} 结构并限制条目数。
    out: List[Dict[str, str]] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                fp = _safe_str(item.get("file") or item.get("file_path") or item.get("path") or "", 240)
                sym = _safe_str(item.get("symbol") or item.get("symbol_name") or "", 180)
                if fp or sym:
                    out.append({"file": fp, "symbol": sym})
            elif isinstance(item, str) and item.strip():
                out.append({"file": item.strip()[:240], "symbol": ""})
            if len(out) >= limit:
                break
    return out


def _dedupe_append(target: List[Dict[str, Any]], entry: Dict[str, Any], key_fields: Sequence[str], cap: int) -> bool:
    # ott6: 按关键字段去重追加事件，并裁切历史长度防止分析产物无限膨胀。
    sig = tuple(str(entry.get(k, ""))[:240] for k in key_fields)
    for existing in target:
        if tuple(str(existing.get(k, ""))[:240] for k in key_fields) == sig:
            return False
    target.append(entry)
    if len(target) > cap:
        del target[: len(target) - cap]
    return True


# ---------------------------------------------------------------------------
# Skeleton / loading helpers
# ---------------------------------------------------------------------------

def _empty_report(run_dir: pathlib.Path) -> Dict[str, Any]:
    # ott6: 构造空的 analysis_report.json 结构骨架。
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_ts": _now(),
        "run_dir": str(run_dir),
        "model_name": "",
        "engine_kind": "",
        "topology_summary": "",
        "status": "",
        "baseline": {},
        "hotspots": [],
        "diagnoses": [],
        "task_notes": {"confirmed_facts": [], "falsified_hypotheses": [], "open_clues": [], "round_journal": []},
        "summary": {},
    }


def _empty_plan(run_dir: pathlib.Path) -> Dict[str, Any]:
    # ott6: 构造空的 analysis_plan.json 结构骨架。
    return {
        "schema_version": SCHEMA_VERSION,
        "updated_ts": _now(),
        "run_dir": str(run_dir),
        "search_protocol": {},
        "objective": {},
        "plans": [],
        "doctor_directives": [],
        "next_targets": [],
        "latest_by_agent": {},
        "task_notes": {"confirmed_facts": [], "falsified_hypotheses": [], "open_clues": [], "round_journal": []},
    }


def _load_or_init_report(run_dir: pathlib.Path) -> Dict[str, Any]:
    # ott6: 加载已有 analysis_report.json 或创建新的报告对象，并补齐缺失字段。
    loaded = _read_json(run_dir / "analysis_report.json")
    base = _empty_report(run_dir)
    if isinstance(loaded, dict):
        base.update(loaded)
    for key in ("diagnoses",):
        if not isinstance(base.get(key), list):
            base[key] = []
    if not isinstance(base.get("baseline"), dict):
        base["baseline"] = {}
    if not isinstance(base.get("hotspots"), list):
        base["hotspots"] = []
    if not isinstance(base.get("task_notes"), dict):
        base["task_notes"] = {"confirmed_facts": [], "falsified_hypotheses": [], "open_clues": [], "round_journal": []}
    base["schema_version"] = SCHEMA_VERSION
    base["run_dir"] = str(run_dir)
    return base


def _load_or_init_plan(run_dir: pathlib.Path) -> Dict[str, Any]:
    # ott6: 加载已有 analysis_plan.json 或创建新的计划对象，并补齐缺失字段。
    loaded = _read_json(run_dir / "analysis_plan.json")
    base = _empty_plan(run_dir)
    if isinstance(loaded, dict):
        base.update(loaded)
    for key in ("plans", "doctor_directives", "next_targets"):
        if not isinstance(base.get(key), list):
            base[key] = []
    if not isinstance(base.get("search_protocol"), dict):
        base["search_protocol"] = {}
    if not isinstance(base.get("objective"), dict):
        base["objective"] = {}
    if not isinstance(base.get("latest_by_agent"), dict):
        base["latest_by_agent"] = {}
    if not isinstance(base.get("task_notes"), dict):
        base["task_notes"] = {"confirmed_facts": [], "falsified_hypotheses": [], "open_clues": [], "round_journal": []}
    base["schema_version"] = SCHEMA_VERSION
    base["run_dir"] = str(run_dir)
    return base


def _trim_notes(notes: Any) -> Dict[str, Any]:
    # ott6: 裁切任务笔记（已确认事实/被证伪假设/待验证线索/轮次日志）以便持久化与展示。
    if not isinstance(notes, dict):
        return {"confirmed_facts": [], "falsified_hypotheses": [], "open_clues": [], "round_journal": []}
    facts = [str(x) for x in (notes.get("confirmed_facts") or []) if str(x).strip()]
    falsified = [x for x in (notes.get("falsified_hypotheses") or []) if isinstance(x, dict)]
    clues = [str(x) for x in (notes.get("open_clues") or []) if str(x).strip()]
    journal = [x for x in (notes.get("round_journal") or []) if isinstance(x, dict)]
    return {
        "confirmed_facts": facts[-MAX_TASK_NOTE_ITEMS:],
        "falsified_hypotheses": falsified[-MAX_TASK_NOTE_ITEMS:],
        "open_clues": clues[-MAX_TASK_NOTE_ITEMS:],
        "round_journal": journal[-MAX_TASK_NOTE_ITEMS:],
    }


def _refresh_from_run_files(run_dir: pathlib.Path, report: Dict[str, Any], plan: Dict[str, Any]) -> None:
    # ott6: 从 shared_board.json / baseline_initialization.json / search_protocol.json / task_notes.json 刷新报告与计划中的基线、目标瓶颈与搜索协议。
    board = _read_json(run_dir / "shared_board.json", {}) or {}
    init = _read_json(run_dir / "baseline_initialization.json", {}) or {}
    protocol = _read_json(run_dir / "search_protocol.json", {}) or {}
    notes = _trim_notes(_read_json(run_dir / "task_notes.json", {}))

    if isinstance(board, dict) and board:
        report["status"] = str(board.get("status") or report.get("status") or "")
        if board.get("model_name"):
            report["model_name"] = str(board.get("model_name"))
        if board.get("topology_summary"):
            report["topology_summary"] = str(board.get("topology_summary"))
        if board.get("engine_kind"):
            report["engine_kind"] = str(board.get("engine_kind"))
        profiler = board.get("profiler_report") if isinstance(board.get("profiler_report"), dict) else {}
        waterfall = board.get("stage_waterfall") or profiler.get("stage_waterfall") or {}
        hotspots = board.get("hotspots") or profiler.get("hotspots") or []
        ap = board.get("accelerator_profile") if isinstance(board.get("accelerator_profile"), dict) else {}
        workload = profiler.get("full_workload_observation") or {}
        baseline = {
            "baseline_tok_s": float(board.get("baseline_tok_s") or 0.0),
            "baseline_ms": float(board.get("baseline_ms") or 0.0),
            "current_best_tok_s": float(board.get("current_best_tok_s") or 0.0),
            "current_best_ms": float(board.get("current_best_ms") or 0.0),
            "best_probe_ms": float(board.get("best_probe_ms") or 0.0),
            "cumulative_speedup_pct": float(board.get("cumulative_speedup_pct") or 0.0),
            "sol_ratio_pct": float(board.get("sol_ratio_pct") or 0.0),
            "roofline": dict(board.get("roofline") or {}),
            "stage_waterfall": dict(waterfall or {}),
            "primary_bottleneck_stage": str(
                (waterfall or {}).get("primary_bottleneck_stage")
                or (workload or {}).get("primary_bottleneck")
                or ""
            ),
            "workload_observation": workload if isinstance(workload, dict) else {},
            "current_launch": dict(board.get("current_launch") or {}),
            "base_commit": str(board.get("base_commit") or ""),
            "current_commit": str(board.get("current_commit") or ""),
            "accelerator_profile": {
                k: ap.get(k) for k in ("vendor", "count", "name", "mem_gb", "arch") if k in ap
            },
        }
        if isinstance(init, dict) and init:
            baseline["probe_ms"] = init.get("probe_ms")
            baseline["reference_pack_sha256"] = init.get("reference_pack_sha256") or protocol.get("reference_pack_sha256", "")
            baseline["launch"] = init.get("launch") or baseline.get("current_launch") or {}
            baseline["cold_start_sec"] = init.get("cold_start_sec") or (init.get("startup_sec") if isinstance(init, dict) else None)
        report["baseline"] = baseline
        report["hotspots"] = [
            {
                "kernel": _safe_str(h.get("kernel") or h.get("name") or "", 180),
                "share_pct": h.get("share_pct"),
                "self_ms": h.get("self_ms"),
            }
            for h in hotspots[:MAX_HOTSPOTS]
            if isinstance(h, dict)
        ]
        wf_ev = board.get("workflow_evolution") if isinstance(board.get("workflow_evolution"), dict) else {}
        if wf_ev:
            plan["objective"] = {
                **(plan.get("objective") or {}),
                "workflow_generation": wf_ev.get("generation"),
                "workflow_mode": wf_ev.get("default_mode") or wf_ev.get("mode"),
                "dead_symbols_count": len(wf_ev.get("dead_symbols") or []),
                "fleet_events": (board.get("fleet_events") or wf_ev.get("fleet_events") or [])[-6:],
            }

    if isinstance(protocol, dict) and protocol:
        plan["search_protocol"] = {
            "search_started_ts": protocol.get("search_started_ts"),
            "search_budget_minutes": protocol.get("search_budget_minutes"),
            "agent_mode": protocol.get("agent_mode"),
            "engine_internal_only": protocol.get("engine_internal_only"),
            "workload": protocol.get("workload"),
            "baseline_commit": protocol.get("baseline_commit"),
            "reference_pack_sha256": protocol.get("reference_pack_sha256"),
            "quality_scope": protocol.get("quality_scope"),
        }

    report["task_notes"] = notes
    plan["task_notes"] = notes

    if report.get("baseline"):
        b = report["baseline"]
        obj = plan.get("objective") or {}
        obj.setdefault("goal", "Maximize verified lossless end-to-end serving throughput")
        obj.setdefault("baseline_tok_s", b.get("baseline_tok_s"))
        obj.setdefault("current_best_tok_s", b.get("current_best_tok_s"))
        obj.setdefault("sol_max_output_tok_s", (b.get("roofline") or {}).get("sol_max_output_tok_s"))
        obj.setdefault("primary_bottleneck_stage", b.get("primary_bottleneck_stage"))
        obj.setdefault("model_name", report.get("model_name"))
        plan["objective"] = obj


def _refresh_latest_by_agent(report: Dict[str, Any], plan: Dict[str, Any]) -> None:
    # ott6: 汇总每个智能体最新的分析计划与 doctor 指令，并生成 next_targets 与报告摘要。
    latest: Dict[str, Dict[str, Any]] = {}
    for entry in plan.get("plans") or []:
        aid = str(entry.get("agent_id") or entry.get("role") or "agent")
        cur = latest.get(aid)
        ts = float(entry.get("ts") or 0.0)
        if cur is None or ts >= float(cur.get("ts") or 0.0):
            latest[aid] = {
                "agent_id": aid,
                "role": entry.get("role", ""),
                "round": entry.get("round"),
                "ts": ts,
                "source": entry.get("source", "analyze"),
                "summary": entry.get("summary", ""),
                "target_scope": entry.get("target_scope", ""),
                "inspect_targets": entry.get("inspect_targets") or [],
                "eval_mode": entry.get("eval_mode", ""),
                "execution_path": entry.get("execution_path", ""),
            }
    for entry in plan.get("doctor_directives") or []:
        aid = str(entry.get("agent_id") or entry.get("role") or "agent")
        ts = float(entry.get("ts") or 0.0)
        cur = latest.get(aid) or {}
        if ts >= float(cur.get("ts") or 0.0):
            latest[aid] = {
                **cur,
                "agent_id": aid,
                "role": entry.get("role", ""),
                "round": entry.get("round"),
                "ts": ts,
                "source": "stagnation_doctor",
                "summary": entry.get("next_round_directive") or entry.get("diagnosis") or "",
                "diagnosis": entry.get("diagnosis", ""),
                "root_cause_category": entry.get("root_cause_category", ""),
                "target_scope": entry.get("target_scope", ""),
                "inspect_targets": entry.get("inspect_targets") or [],
            }
    plan["latest_by_agent"] = latest

    # Build a compact ranked next-target list from latest plans/directives/task notes.
    targets: List[Dict[str, Any]] = []
    seen = set()
    for entry in list(plan.get("doctor_directives") or [])[-8:][::-1]:
        for t in entry.get("inspect_targets") or []:
            sig = (t.get("file"), t.get("symbol"))
            if sig not in seen:
                seen.add(sig)
                targets.append({**t, "agent_id": entry.get("agent_id", ""), "reason": _safe_str(entry.get("next_round_directive") or entry.get("diagnosis"), 160)})
    for entry in list(plan.get("plans") or [])[-12:][::-1]:
        for t in entry.get("inspect_targets") or []:
            sig = (t.get("file"), t.get("symbol"))
            if sig not in seen:
                seen.add(sig)
                targets.append({**t, "agent_id": entry.get("agent_id", ""), "reason": _safe_str(entry.get("summary"), 160)})
    plan["next_targets"] = targets[:12]

    notes = report.get("task_notes") or {}
    report["summary"] = {
        "diagnosis_count": len(report.get("diagnoses") or []),
        "plan_count": len(plan.get("plans") or []),
        "doctor_directive_count": len(plan.get("doctor_directives") or []),
        "latest_diagnosis": _safe_str((report.get("diagnoses") or [{}])[-1].get("diagnosis") if report.get("diagnoses") else "", 240),
        "open_clues_count": len(notes.get("open_clues") or []),
        "confirmed_facts_count": len(notes.get("confirmed_facts") or []),
        "falsified_count": len(notes.get("falsified_hypotheses") or []),
    }


def _persist(run_dir: pathlib.Path, report: Dict[str, Any], plan: Dict[str, Any]) -> None:
    # ott6: 统一落盘 analysis_report.json/.md 与 analysis_plan.json/.md。
    now = _now()
    report["updated_ts"] = now
    plan["updated_ts"] = now
    _refresh_from_run_files(run_dir, report, plan)
    _refresh_latest_by_agent(report, plan)
    _atomic_write_json(run_dir / "analysis_report.json", report)
    _atomic_write_json(run_dir / "analysis_plan.json", plan)
    _atomic_write_text(run_dir / "analysis_report.md", render_report_markdown(report))
    _atomic_write_text(run_dir / "analysis_plan.md", render_plan_markdown(plan))


# ---------------------------------------------------------------------------
# Public writers
# ---------------------------------------------------------------------------

def ensure_baseline_report(
    # ott6: 基线锁定后生成初始瓶颈诊断报告（stage waterfall、roofline、热点算子和工作负载）。
    run_dir: pathlib.Path,
    board_snapshot: Optional[Dict[str, Any]] = None,
    init_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create/refresh the baseline-level diagnosis report after initial bring-up."""
    run_dir = pathlib.Path(run_dir)
    with _LOCK:
        report = _load_or_init_report(run_dir)
        plan = _load_or_init_plan(run_dir)
        if board_snapshot:
            # Seed from the in-memory snapshot when shared_board.json is not yet flushed.
            if not (run_dir / "shared_board.json").is_file():
                _atomic_write_json(run_dir / "shared_board.json", board_snapshot)
        if init_info and not (run_dir / "baseline_initialization.json").is_file():
            _atomic_write_json(run_dir / "baseline_initialization.json", init_info)
        _refresh_from_run_files(run_dir, report, plan)
        b = report.get("baseline") or {}
        wf = b.get("stage_waterfall") or {}
        hotspots = report.get("hotspots") or []
        top_hot = ", ".join(
            f"{h.get('kernel')} ({h.get('share_pct')}%)" for h in hotspots[:3] if h.get("kernel")
        )
        diagnosis_text = (
            f"Baseline locked at {b.get('baseline_tok_s', 0)} tok/s "
            f"(full batch {b.get('baseline_ms', 0)} ms). "
            f"Primary bottleneck stage: {b.get('primary_bottleneck_stage') or 'unknown'}"
        )
        if wf.get("estimated_prefill_share_pct") is not None:
            diagnosis_text += (
                f" (prefill ~{wf.get('estimated_prefill_share_pct')}% / "
                f"decode ~{wf.get('estimated_decode_share_pct')}%)"
            )
        if top_hot:
            diagnosis_text += f". Top hotspots: {top_hot}"
        entry = {
            "ts": _now(),
            "source": "baseline",
            "kind": "baseline_profile",
            "agent_id": "agent_bootstrap",
            "role": "global_coordinator",
            "round": 0,
            "status": "ready",
            "diagnosis": _safe_str(diagnosis_text, 700),
            "root_cause_category": "bottleneck_profile",
            "next_round_directive": "Inspect the top profiled bottleneck stage and hotspots before proposing the first lossless optimization.",
            "inspect_targets": [],
            "evidence": {
                "stage_waterfall": wf,
                "roofline": b.get("roofline") or {},
                "workload_observation": b.get("workload_observation") or {},
                "top_hotspots": hotspots[:4],
            },
        }
        _dedupe_append(report["diagnoses"], entry, ("source", "kind", "agent_id", "round", "diagnosis"), MAX_DIAGNOSES)
        _persist(run_dir, report, plan)
        return {"report": report, "plan": plan}


def record_investigation_report(
    # ott6: 将 Bounded ReAct Investigator 报告写入诊断事件流，并记录可执行的调查计划。
    run_dir: pathlib.Path,
    *,
    agent_id: str,
    role: str,
    round_num: int,
    report: Dict[str, Any],
) -> None:
    """Persist a bounded investigator report as diagnosis evidence (and provisional plan)."""
    run_dir = pathlib.Path(run_dir)
    if not isinstance(report, dict):
        return
    decision = report.get("decision") if isinstance(report.get("decision"), dict) else {}
    action = _safe_str(report.get("status") or decision.get("action") or "insufficient_evidence", 80)
    summary = _safe_str(decision.get("summary") or decision.get("reason") or decision.get("hypothesis") or "", 700)
    targets = _clean_targets(decision.get("inspect_targets") or decision.get("required_probe"))
    steps = report.get("steps_trace") if isinstance(report.get("steps_trace"), list) else []
    tool_trace = [
        {
            "step": s.get("step"),
            "action": s.get("action"),
            "tool": s.get("tool"),
            "ok": s.get("ok"),
            "novel_info": s.get("novel_info"),
        }
        for s in steps[-10:]
        if isinstance(s, dict)
    ]
    with _LOCK:
        plan_payload = _load_or_init_plan(run_dir)
        rep_payload = _load_or_init_report(run_dir)
        entry = {
            "ts": _now(),
            "source": "investigation",
            "kind": "investigation_report",
            "agent_id": agent_id,
            "role": role,
            "round": round_num,
            "status": action,
            "stop_reason": report.get("stop_reason", ""),
            "steps_used": report.get("steps_used"),
            "wall_sec": report.get("wall_sec"),
            "diagnosis": summary or f"Investigation {action} after {report.get('steps_used', 0)} steps",
            "next_round_directive": _safe_str(decision.get("reason") or decision.get("summary") or "", 500),
            "inspect_targets": targets,
            "open_clues": decision.get("open_clues") if isinstance(decision.get("open_clues"), list) else [],
            "evidence": {
                "action": action,
                "stop_reason": report.get("stop_reason", ""),
                "steps_used": report.get("steps_used"),
                "steps_trace": tool_trace,
                "required_probe": decision.get("required_probe"),
            },
        }
        _dedupe_append(
            rep_payload["diagnoses"], entry,
            ("source", "kind", "agent_id", "round", "diagnosis"), MAX_DIAGNOSES,
        )
        if action in ("propose_candidate", "insufficient_evidence") and summary:
            plan_entry = {
                "ts": _now(),
                "source": "investigate",
                "agent_id": agent_id,
                "role": role,
                "round": round_num,
                "summary": summary,
                "target_scope": _safe_str(decision.get("target_scope") or "", 220),
                "inspect_targets": targets,
                "fleet_actions": [],
                "eval_mode": "",
                "execution_path": action,
            }
            _dedupe_append(
                plan_payload["plans"], plan_entry,
                ("source", "agent_id", "round", "summary", "target_scope"), MAX_PLANS,
            )
        _persist(run_dir, rep_payload, plan_payload)


def record_analysis_plan(
    # ott6: 将 Analyze/Fused Analyze 阶段产出的分析计划持久化到 analysis_plan.json 并汇总进报告时间线。
    run_dir: pathlib.Path,
    *,
    agent_id: str,
    role: str,
    round_num: int,
    plan: Dict[str, Any],
    source: str = "analyze",
) -> None:
    """Persist an Analyze-step plan (summary/targets/fleet actions) at run level."""
    run_dir = pathlib.Path(run_dir)
    if not isinstance(plan, dict):
        return
    summary = _safe_str(plan.get("summary") or plan.get("hypothesis") or plan.get("mechanism") or "", 700)
    target_scope = _safe_str(plan.get("target_scope") or "", 240)
    if not summary and not target_scope:
        return
    inspect_targets = _clean_targets(plan.get("inspect_targets"))
    fleet_actions = plan.get("fleet_actions") if isinstance(plan.get("fleet_actions"), list) else []
    with _LOCK:
        report = _load_or_init_report(run_dir)
        plan_payload = _load_or_init_plan(run_dir)
        entry = {
            "ts": _now(),
            "source": source,
            "agent_id": agent_id,
            "role": role,
            "round": round_num,
            "summary": summary,
            "target_scope": target_scope,
            "inspect_targets": inspect_targets,
            "fleet_actions": fleet_actions[:8],
            "eval_mode": _safe_str(plan.get("eval_mode") or "", 60),
            "execution_path": _safe_str(plan.get("execution_path") or plan.get("mode") or "", 80),
        }
        _dedupe_append(
            plan_payload["plans"], entry,
            ("source", "agent_id", "round", "summary", "target_scope"), MAX_PLANS,
        )
        # Mirror the plan into the cumulative report timeline as a plan record.
        diag_entry = {
            "ts": entry["ts"],
            "source": source,
            "kind": "analysis_plan",
            "agent_id": agent_id,
            "role": role,
            "round": round_num,
            "status": "planned",
            "diagnosis": summary or target_scope,
            "next_round_directive": summary or target_scope,
            "inspect_targets": inspect_targets,
            "evidence": {"target_scope": target_scope, "eval_mode": entry["eval_mode"], "fleet_actions": fleet_actions[:4]},
        }
        _dedupe_append(
            report["diagnoses"], diag_entry,
            ("source", "kind", "agent_id", "round", "diagnosis"), MAX_DIAGNOSES,
        )
        _persist(run_dir, report, plan_payload)


def record_stagnation_diagnosis(
    # ott6: 持久化 Stagnation Doctor 的 root-cause 诊断与下一轮指令，并写出本地 diagnosis_plan.json/.md。
    run_dir: pathlib.Path,
    *,
    agent_id: str,
    role: str,
    round_num: int,
    plan: Dict[str, Any],
    no_gain_streak: int = 0,
    out_dir: Optional[pathlib.Path] = None,
) -> None:
    """Persist a Stagnation Doctor diagnosis plan and index it in run-level artifacts."""
    run_dir = pathlib.Path(run_dir)
    if not isinstance(plan, dict):
        return
    diagnosis = _safe_str(plan.get("diagnosis") or "Search stagnation diagnosed", 900)
    directive = _safe_str(plan.get("next_round_directive") or "", 700)
    targets = _clean_targets(plan.get("inspect_targets"))
    category = _safe_str(plan.get("root_cause_category") or "search_stagnation", 80)
    local_payload = {
        "schema_version": SCHEMA_VERSION,
        "updated_ts": _now(),
        "agent_id": agent_id,
        "role": role,
        "round": round_num,
        "no_gain_streak": no_gain_streak,
        "diagnosis": diagnosis,
        "root_cause_category": category,
        "next_round_directive": directive,
        "inspect_targets": targets,
        "ban_launch_keys": plan.get("ban_launch_keys") if isinstance(plan.get("ban_launch_keys"), list) else [],
        "force_subtrack": plan.get("force_subtrack", ""),
        "recalibrate_accepted_baseline": bool(plan.get("recalibrate_accepted_baseline")),
        "raw_plan": plan,
    }
    if out_dir:
        out_dir = pathlib.Path(out_dir)
        _atomic_write_json(out_dir / "diagnosis_plan.json", local_payload)
        _atomic_write_text(out_dir / "diagnosis_plan.md", render_doctor_plan_markdown(local_payload))
    with _LOCK:
        report = _load_or_init_report(run_dir)
        plan_payload = _load_or_init_plan(run_dir)
        entry = {
            "ts": _now(),
            "source": "stagnation_doctor",
            "kind": "diagnosis_plan",
            "agent_id": agent_id,
            "role": role,
            "round": round_num,
            "status": "diagnosed",
            "diagnosis": diagnosis,
            "root_cause_category": category,
            "next_round_directive": directive,
            "inspect_targets": targets,
            "evidence": {
                "no_gain_streak": no_gain_streak,
                "ban_launch_keys": local_payload["ban_launch_keys"],
                "force_subtrack": local_payload["force_subtrack"],
                "recalibrate_accepted_baseline": local_payload["recalibrate_accepted_baseline"],
            },
        }
        _dedupe_append(
            report["diagnoses"], entry,
            ("source", "kind", "agent_id", "round", "diagnosis"), MAX_DIAGNOSES,
        )
        directive_entry = {
            "ts": entry["ts"],
            "agent_id": agent_id,
            "role": role,
            "round": round_num,
            "diagnosis": diagnosis,
            "root_cause_category": category,
            "next_round_directive": directive,
            "inspect_targets": targets,
            "ban_launch_keys": local_payload["ban_launch_keys"],
            "force_subtrack": local_payload["force_subtrack"],
            "recalibrate_accepted_baseline": local_payload["recalibrate_accepted_baseline"],
        }
        _dedupe_append(
            plan_payload["doctor_directives"], directive_entry,
            ("agent_id", "round", "diagnosis"), MAX_DOCTOR_DIRECTIVES,
        )
        _persist(run_dir, report, plan_payload)


def record_bootstrap_diagnosis(
    # ott6: 记录启动失败/恢复诊断与修复方案，形成 bootstrap 诊断时间线。
    run_dir: pathlib.Path,
    *,
    attempt: int,
    status: str,
    error: str = "",
    proposal: Optional[Dict[str, Any]] = None,
    reason: str = "",
    launch_updates: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist a startup bring-up/recovery diagnosis event."""
    run_dir = pathlib.Path(run_dir)
    proposal = proposal if isinstance(proposal, dict) else {}
    hypothesis = _safe_str(proposal.get("hypothesis") or proposal.get("summary") or "", 500)
    edits = proposal.get("edits") if isinstance(proposal.get("edits"), list) else []
    targets: List[Dict[str, str]] = []
    for e in edits:
        if isinstance(e, dict):
            fp = _safe_str(e.get("file_path") or e.get("file") or e.get("path") or "", 240)
            sym = _safe_str(e.get("symbol_name") or e.get("symbol") or "", 180)
            if fp:
                targets.append({"file": fp, "symbol": sym})
    diagnosis_text = hypothesis or _safe_str(error or reason or f"Startup recovery attempt {attempt}: {status}", 700)
    directive = _safe_str(reason or hypothesis or error or "", 500)
    entry = {
        "ts": _now(),
        "source": "bootstrap",
        "kind": f"bootstrap_{status}",
        "agent_id": "agent_bootstrap",
        "role": "global_coordinator",
        "round": attempt,
        "status": status,
        "diagnosis": diagnosis_text,
        "root_cause_category": "startup_failure" if status in ("failure", "blocked", "rejected") else "startup_repair",
        "next_round_directive": directive,
        "inspect_targets": targets[:8],
        "evidence": {
            "attempt": attempt,
            "error": _safe_str(error, 600),
            "reason": _safe_str(reason, 400),
            "launch_updates": launch_updates if isinstance(launch_updates, dict) else (proposal.get("launch_updates") or {}),
            "action": proposal.get("action", ""),
        },
    }
    with _LOCK:
        report = _load_or_init_report(run_dir)
        plan = _load_or_init_plan(run_dir)
        _dedupe_append(
            report["diagnoses"], entry,
            ("source", "kind", "agent_id", "round", "diagnosis"), MAX_DIAGNOSES,
        )
        _persist(run_dir, report, plan)


def record_round_outcome(
    # ott6: 记录每轮 Measure/Decide 的采纳或回滚结果，并刷新任务笔记到分析报告。
    run_dir: pathlib.Path,
    *,
    round_num: int,
    outcome_class: str,
    hypothesis: str,
    result_summary: str,
    agent_id: str = "",
    role: str = "",
) -> None:
    """Append the Decide-step outcome and refresh persistent task notes in artifacts."""
    run_dir = pathlib.Path(run_dir)
    entry = {
        "ts": _now(),
        "source": "round_outcome",
        "kind": outcome_class,
        "agent_id": agent_id,
        "role": role,
        "round": round_num,
        "status": "adopted" if outcome_class == "CANDIDATE_ADOPTED" else "rejected",
        "diagnosis": _safe_str(hypothesis, 600),
        "next_round_directive": _safe_str(result_summary, 600),
        "inspect_targets": [],
        "evidence": {"outcome_class": outcome_class, "result": _safe_str(result_summary, 600)},
    }
    with _LOCK:
        report = _load_or_init_report(run_dir)
        plan = _load_or_init_plan(run_dir)
        _dedupe_append(
            report["diagnoses"], entry,
            ("source", "kind", "agent_id", "round", "diagnosis"), MAX_DIAGNOSES,
        )
        _persist(run_dir, report, plan)


# ---------------------------------------------------------------------------
# Legacy-run reconstruction / UI loading
# ---------------------------------------------------------------------------

def _scan_nested_workflows(run_dir: pathlib.Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    # ott6: 向后兼容扫描 nested_workflows/*/round_* 下的 analyze_output 与 investigation_report 重建分析事件。
    plans: List[Dict[str, Any]] = []
    diagnoses: List[Dict[str, Any]] = []
    root = run_dir / "nested_workflows"
    if not root.is_dir():
        return plans, diagnoses
    try:
        agent_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    except OSError:
        return plans, diagnoses
    for agent_dir in agent_dirs:
        agent_id = agent_dir.name
        try:
            round_dirs = sorted([p for p in agent_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
        except OSError:
            continue
        for r_dir in round_dirs[-80:]:
            try:
                round_num = int(r_dir.name.split("_")[-1])
            except ValueError:
                round_num = 0
            a_fp = r_dir / "analyze_output.json"
            if a_fp.is_file():
                plan = _read_json(a_fp, {}) or {}
                if isinstance(plan, dict):
                    summary = _safe_str(plan.get("summary") or plan.get("hypothesis") or plan.get("mechanism") or "", 600)
                    target_scope = _safe_str(plan.get("target_scope") or "", 220)
                    if summary or target_scope:
                        role = agent_id[len("agent_"):] if agent_id.startswith("agent_") else agent_id
                        plans.append({
                            "ts": a_fp.stat().st_mtime,
                            "source": "analyze",
                            "agent_id": agent_id,
                            "role": role,
                            "round": round_num,
                            "summary": summary,
                            "target_scope": target_scope,
                            "inspect_targets": _clean_targets(plan.get("inspect_targets")),
                            "fleet_actions": plan.get("fleet_actions") if isinstance(plan.get("fleet_actions"), list) else [],
                            "eval_mode": _safe_str(plan.get("eval_mode") or "", 60),
                            "execution_path": _safe_str(plan.get("execution_path") or plan.get("mode") or "", 80),
                        })
            i_fp = r_dir / "investigate" / "investigation_report.json"
            if i_fp.is_file():
                inv = _read_json(i_fp, {}) or {}
                if isinstance(inv, dict):
                    decision = inv.get("decision") if isinstance(inv.get("decision"), dict) else {}
                    summary = _safe_str(decision.get("summary") or decision.get("reason") or decision.get("hypothesis") or "", 600)
                    role = agent_id[len("agent_"):] if agent_id.startswith("agent_") else agent_id
                    if summary:
                        diagnoses.append({
                            "ts": i_fp.stat().st_mtime,
                            "source": "investigation",
                            "kind": "investigation_report",
                            "agent_id": agent_id,
                            "role": role,
                            "round": round_num,
                            "status": _safe_str(inv.get("status") or decision.get("action") or "", 80),
                            "stop_reason": inv.get("stop_reason", ""),
                            "steps_used": inv.get("steps_used"),
                            "diagnosis": summary,
                            "next_round_directive": summary,
                            "inspect_targets": _clean_targets(decision.get("inspect_targets") or decision.get("required_probe")),
                            "open_clues": decision.get("open_clues") if isinstance(decision.get("open_clues"), list) else [],
                            "evidence": {"action": decision.get("action", inv.get("status", "")), "stop_reason": inv.get("stop_reason", ""), "steps_used": inv.get("steps_used")},
                        })
            d_fp = r_dir / "stagnation_doctor" / "diagnosis_plan.json"
            if d_fp.is_file():
                dp = _read_json(d_fp, {}) or {}
                if isinstance(dp, dict):
                    role = agent_id[len("agent_"):] if agent_id.startswith("agent_") else agent_id
                    diagnoses.append({
                        "ts": d_fp.stat().st_mtime,
                        "source": "stagnation_doctor",
                        "kind": "diagnosis_plan",
                        "agent_id": agent_id,
                        "role": role,
                        "round": dp.get("round", round_num),
                        "status": "diagnosed",
                        "diagnosis": _safe_str(dp.get("diagnosis") or "", 800),
                        "root_cause_category": dp.get("root_cause_category", "search_stagnation"),
                        "next_round_directive": _safe_str(dp.get("next_round_directive") or "", 600),
                        "inspect_targets": _clean_targets(dp.get("inspect_targets")),
                        "evidence": {
                            "no_gain_streak": dp.get("no_gain_streak"),
                            "ban_launch_keys": dp.get("ban_launch_keys") or [],
                            "force_subtrack": dp.get("force_subtrack", ""),
                            "recalibrate_accepted_baseline": dp.get("recalibrate_accepted_baseline"),
                        },
                    })
    plans.sort(key=lambda x: float(x.get("ts") or 0.0))
    diagnoses.sort(key=lambda x: float(x.get("ts") or 0.0))
    return plans, diagnoses


def _scan_bootstrap(run_dir: pathlib.Path) -> List[Dict[str, Any]]:
    # ott6: 向后兼容扫描 bootstrap 目录下的失败证据与已应用修复，重建启动诊断事件。
    out: List[Dict[str, Any]] = []
    root = run_dir / "bootstrap"
    if not root.is_dir():
        return out
    try:
        attempt_dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)[-6:]
    except OSError:
        return out
    for adir in attempt_dirs:
        try:
            attempt = int(adir.name)
        except ValueError:
            attempt = 0
        applied = _read_json(adir / "applied.json")
        if isinstance(applied, dict):
            req = applied.get("request") if isinstance(applied.get("request"), dict) else {}
            out.append({
                "ts": (adir / "applied.json").stat().st_mtime,
                "source": "bootstrap",
                "kind": "bootstrap_repair_applied",
                "agent_id": "agent_bootstrap",
                "role": "global_coordinator",
                "round": attempt,
                "status": "applied",
                "diagnosis": _safe_str(req.get("hypothesis") or "Startup compatibility repair applied", 600),
                "next_round_directive": _safe_str(req.get("hypothesis") or "", 500),
                "inspect_targets": _clean_targets(req.get("edits")),
                "evidence": {"attempt": attempt, "launch_updates": req.get("launch_updates") or {}},
            })
        ev = _read_json(adir / "evidence.json")
        if isinstance(ev, dict) and ev.get("error"):
            out.append({
                "ts": ev.get("ts") or (adir / "evidence.json").stat().st_mtime,
                "source": "bootstrap",
                "kind": "bootstrap_startup_failure",
                "agent_id": "agent_bootstrap",
                "role": "global_coordinator",
                "round": ev.get("attempt", attempt),
                "status": "failure",
                "diagnosis": _safe_str(ev.get("error"), 700),
                "root_cause_category": "startup_failure",
                "next_round_directive": "Investigate startup failure evidence and apply a minimal compatibility repair.",
                "inspect_targets": [],
                "evidence": {"attempt": ev.get("attempt", attempt), "reused_evidence": bool(ev.get("reused_startup_evidence"))},
            })
    out.sort(key=lambda x: float(x.get("ts") or 0.0))
    return out


def load_analysis_artifacts(run_dir: pathlib.Path) -> Dict[str, Any]:
    # ott6: 供 UI 读取完整分析产物（合并磁盘持久化文件与旧运行目录扫描结果）。
    """Load consolidated artifacts, reconstructing missing entries from legacy run files."""
    run_dir = pathlib.Path(run_dir)
    with _LOCK:
        report = _load_or_init_report(run_dir)
        plan = _load_or_init_plan(run_dir)
    if not report.get("baseline") or not report.get("model_name"):
        _refresh_from_run_files(run_dir, report, plan)
    notes = _trim_notes(report.get("task_notes") or _read_json(run_dir / "task_notes.json", {}))
    report["task_notes"] = notes
    plan["task_notes"] = notes

    scanned_plans, scanned_diag = _scan_nested_workflows(run_dir)
    for p in scanned_plans:
        _dedupe_append(plan["plans"], p, ("source", "agent_id", "round", "summary", "target_scope"), MAX_PLANS)
    for d in scanned_diag:
        _dedupe_append(report["diagnoses"], d, ("source", "kind", "agent_id", "round", "diagnosis"), MAX_DIAGNOSES)
    for d in _scan_bootstrap(run_dir):
        _dedupe_append(report["diagnoses"], d, ("source", "kind", "agent_id", "round", "diagnosis"), MAX_DIAGNOSES)

    # Derive doctor directives from reconstruction when needed.
    for d in report["diagnoses"]:
        if d.get("source") == "stagnation_doctor":
            _dedupe_append(
                plan["doctor_directives"],
                {
                    "ts": d.get("ts"),
                    "agent_id": d.get("agent_id"),
                    "role": d.get("role"),
                    "round": d.get("round"),
                    "diagnosis": d.get("diagnosis"),
                    "root_cause_category": d.get("root_cause_category"),
                    "next_round_directive": d.get("next_round_directive"),
                    "inspect_targets": d.get("inspect_targets") or [],
                    "ban_launch_keys": (d.get("evidence") or {}).get("ban_launch_keys") or [],
                    "force_subtrack": (d.get("evidence") or {}).get("force_subtrack", ""),
                    "recalibrate_accepted_baseline": (d.get("evidence") or {}).get("recalibrate_accepted_baseline"),
                },
                ("agent_id", "round", "diagnosis"), MAX_DOCTOR_DIRECTIVES,
            )

    report["diagnoses"].sort(key=lambda x: float(x.get("ts") or 0.0))
    plan["plans"].sort(key=lambda x: float(x.get("ts") or 0.0))
    plan["doctor_directives"].sort(key=lambda x: float(x.get("ts") or 0.0))
    _refresh_latest_by_agent(report, plan)

    bootstrap_result = _read_json(run_dir / "bootstrap" / "result.json", {}) or {}
    return {
        "report": report,
        "plan": plan,
        "task_notes": notes,
        "search_protocol": plan.get("search_protocol") or {},
        "bootstrap": bootstrap_result if isinstance(bootstrap_result, dict) else {},
        "files": {
            "report_json": str(run_dir / "analysis_report.json"),
            "plan_json": str(run_dir / "analysis_plan.json"),
            "task_notes_md": str(run_dir / "TASK_NOTES.md"),
        },
    }


def compact_analysis_for_ui(artifacts: Dict[str, Any], *, max_plans: int = 24, max_diagnoses: int = 24) -> Dict[str, Any]:
    # ott6: 将分析产物裁剪为 Web Observatory / TUI / 站点 API 使用的前端载荷。
    """Trim loaded artifacts to a UI-friendly payload for the observatory API."""
    report = artifacts.get("report") or {}
    plan = artifacts.get("plan") or {}
    notes = _trim_notes(artifacts.get("task_notes") or report.get("task_notes") or {})
    diagnoses = list(report.get("diagnoses") or [])
    plans = list(plan.get("plans") or [])
    directives = list(plan.get("doctor_directives") or [])

    diag_out = []
    for d in diagnoses[-max_diagnoses:]:
        diag_out.append({
            "ts": d.get("ts"),
            "source": d.get("source", ""),
            "kind": d.get("kind", ""),
            "agent_id": d.get("agent_id", ""),
            "role": d.get("role", ""),
            "round": d.get("round"),
            "status": d.get("status", ""),
            "diagnosis": _safe_str(d.get("diagnosis"), 700),
            "root_cause_category": d.get("root_cause_category", ""),
            "next_round_directive": _safe_str(d.get("next_round_directive"), 600),
            "inspect_targets": _clean_targets(d.get("inspect_targets"), 6),
            "evidence": d.get("evidence") if isinstance(d.get("evidence"), dict) else {},
        })
    plan_out = []
    for p in plans[-max_plans:]:
        plan_out.append({
            "ts": p.get("ts"),
            "source": p.get("source", "analyze"),
            "agent_id": p.get("agent_id", ""),
            "role": p.get("role", ""),
            "round": p.get("round"),
            "summary": _safe_str(p.get("summary"), 600),
            "target_scope": _safe_str(p.get("target_scope"), 240),
            "inspect_targets": _clean_targets(p.get("inspect_targets"), 6),
            "fleet_actions": p.get("fleet_actions") if isinstance(p.get("fleet_actions"), list) else [],
            "eval_mode": p.get("eval_mode", ""),
            "execution_path": p.get("execution_path", ""),
        })
    directive_out = []
    for d in directives[-12:]:
        directive_out.append({
            "ts": d.get("ts"),
            "agent_id": d.get("agent_id", ""),
            "role": d.get("role", ""),
            "round": d.get("round"),
            "diagnosis": _safe_str(d.get("diagnosis"), 600),
            "root_cause_category": d.get("root_cause_category", ""),
            "next_round_directive": _safe_str(d.get("next_round_directive"), 600),
            "inspect_targets": _clean_targets(d.get("inspect_targets"), 6),
            "ban_launch_keys": d.get("ban_launch_keys") if isinstance(d.get("ban_launch_keys"), list) else [],
            "force_subtrack": d.get("force_subtrack", ""),
            "recalibrate_accepted_baseline": bool(d.get("recalibrate_accepted_baseline")),
        })

    baseline = report.get("baseline") if isinstance(report.get("baseline"), dict) else {}
    compact_baseline = {
        "baseline_tok_s": baseline.get("baseline_tok_s"),
        "baseline_ms": baseline.get("baseline_ms"),
        "current_best_tok_s": baseline.get("current_best_tok_s"),
        "roofline": baseline.get("roofline") or {},
        "stage_waterfall": baseline.get("stage_waterfall") or {},
        "primary_bottleneck_stage": baseline.get("primary_bottleneck_stage", ""),
        "accelerator_profile": baseline.get("accelerator_profile") or {},
        "base_commit": baseline.get("base_commit", ""),
        "current_commit": baseline.get("current_commit", ""),
        "workload": baseline.get("workload_observation") or {},
        "current_launch": baseline.get("current_launch") or {},
    }
    return {
        "updated_ts": report.get("updated_ts") or plan.get("updated_ts"),
        "status": report.get("status", ""),
        "model_name": report.get("model_name", ""),
        "topology_summary": report.get("topology_summary", ""),
        "baseline": compact_baseline,
        "hotspots": [
            {
                "kernel": _safe_str(h.get("kernel"), 160),
                "share_pct": h.get("share_pct"),
                "self_ms": h.get("self_ms"),
            }
            for h in (report.get("hotspots") or [])[:8]
        ],
        "diagnoses": diag_out,
        "plans": plan_out,
        "doctor_directives": directive_out,
        "latest_by_agent": plan.get("latest_by_agent") or {},
        "next_targets": _clean_targets(plan.get("next_targets"), 12),
        "search_protocol": plan.get("search_protocol") or {},
        "objective": plan.get("objective") or {},
        "task_notes": {
            "confirmed_facts": [_safe_str(x, 420) for x in (notes.get("confirmed_facts") or [])[-20:]],
            "falsified_hypotheses": [
                {
                    "round": x.get("round"),
                    "hypothesis": _safe_str(x.get("hypothesis"), 320),
                    "reason": _safe_str(x.get("reason"), 320),
                }
                for x in (notes.get("falsified_hypotheses") or [])[-20:]
                if isinstance(x, dict)
            ],
            "open_clues": [_safe_str(x, 320) for x in (notes.get("open_clues") or [])[-16:]],
            "round_journal": [
                {
                    "round": x.get("round"),
                    "outcome_class": x.get("outcome_class", ""),
                    "hypothesis": _safe_str(x.get("hypothesis"), 320),
                    "result": _safe_str(x.get("result"), 320),
                }
                for x in (notes.get("round_journal") or [])[-12:]
                if isinstance(x, dict)
            ],
        },
        "bootstrap": artifacts.get("bootstrap") or {},
        "summary": report.get("summary") or {},
        "files": artifacts.get("files") or {},
    }


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------

def _fmt_ts(ts: Any) -> str:
    # ott6: 将时间戳格式化为人类可读的本地时间字符串。
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(ts)))
    except Exception:
        return ""


def render_report_markdown(report: Dict[str, Any]) -> str:
    # ott6: 渲染 analysis_report.md 的人类可读诊断报告。
    b = report.get("baseline") or {}
    wf = b.get("stage_waterfall") or {}
    roof = b.get("roofline") or {}
    lines: List[str] = [
        "# RedRSI-Serve Analysis & Diagnosis Report",
        "",
        f"- Updated: {_fmt_ts(report.get('updated_ts'))}",
        f"- Model: {report.get('model_name') or '-'}",
        f"- Topology: {report.get('topology_summary') or '-'}",
        f"- Status: {report.get('status') or '-'}",
        "",
        "## Baseline Profile Diagnosis",
        "",
        f"- Baseline throughput: {b.get('baseline_tok_s', '-')} tok/s ({b.get('baseline_ms', '-')} ms)",
        f"- Current best: {b.get('current_best_tok_s', '-')} tok/s",
        f"- Roofline SOL: {roof.get('sol_max_output_tok_s', '-')} tok/s · achieved {b.get('sol_ratio_pct', report.get('summary', {}).get('sol_ratio_pct', '-'))}%",
        f"- Primary bottleneck stage: {b.get('primary_bottleneck_stage') or '-'}",
        f"- Stage waterfall: prefill ~{wf.get('estimated_prefill_share_pct', '-')}% / decode ~{wf.get('estimated_decode_share_pct', '-')}%",
    ]
    hotspots = report.get("hotspots") or []
    if hotspots:
        lines.append("")
        lines.append("### Top Hardware Hotspots")
        lines.append("")
        for h in hotspots[:8]:
            lines.append(f"- `{h.get('kernel', '')}` — share {h.get('share_pct', '-')}% ({h.get('self_ms', '-')} ms)")
    diagnoses = report.get("diagnoses") or []
    lines.extend(["", "## Diagnosis & Analysis Timeline", ""])
    if diagnoses:
        for d in diagnoses[-60:]:
            label = " · ".join(
                str(x) for x in (
                    d.get("source"),
                    d.get("kind"),
                    d.get("agent_id"),
                    f"R{d.get('round')}" if d.get("round") is not None else "",
                ) if x
            )
            lines.append(f"### [{label}] {_fmt_ts(d.get('ts'))}")
            lines.append("")
            if d.get("diagnosis"):
                lines.append(f"- Diagnosis: {d.get('diagnosis')}")
            if d.get("root_cause_category"):
                lines.append(f"- Root cause category: {d.get('root_cause_category')}")
            if d.get("next_round_directive"):
                lines.append(f"- Directive / next step: {d.get('next_round_directive')}")
            targets = d.get("inspect_targets") or []
            if targets:
                ts = ", ".join(
                    f"{t.get('file')}" + (f"::{t.get('symbol')}" if t.get("symbol") else "")
                    for t in targets[:6]
                )
                lines.append(f"- Inspect targets: {ts}")
            lines.append("")
    else:
        lines.append("- *(No diagnosis events recorded yet)*")
        lines.append("")
    notes = report.get("task_notes") or {}
    lines.extend(["## Persistent Task Notes", ""])
    lines.append("### Confirmed Facts")
    lines.append("")
    facts = notes.get("confirmed_facts") or []
    lines.extend([f"- {f}" for f in facts[-20:]] or ["- *(None recorded yet)*"])
    lines.append("")
    lines.append("### Falsified Hypotheses")
    lines.append("")
    falsified = notes.get("falsified_hypotheses") or []
    if falsified:
        for item in falsified[-20:]:
            lines.append(f"- [R{item.get('round', '?')}] {item.get('hypothesis', '')} — {item.get('reason', '')}")
    else:
        lines.append("- *(None recorded yet)*")
    lines.append("")
    lines.append("### Open Clues")
    lines.append("")
    clues = notes.get("open_clues") or []
    lines.extend([f"- [ ] {c}" for c in clues[-20:]] or ["- *(No pending clues)*"])
    lines.append("")
    return "\n".join(lines)


def render_plan_markdown(plan: Dict[str, Any]) -> str:
    # ott6: 渲染 analysis_plan.md 的人类可读分析计划。
    obj = plan.get("objective") or {}
    sp = plan.get("search_protocol") or {}
    lines: List[str] = [
        "# RedRSI-Serve Analysis & Diagnosis Plan",
        "",
        f"- Updated: {_fmt_ts(plan.get('updated_ts'))}",
        f"- Goal: {obj.get('goal') or 'Maximize verified lossless end-to-end throughput'}",
        f"- Model / topology: {obj.get('model_name') or '-'} / {plan.get('topology_summary') or '-'}",
        f"- Primary bottleneck: {obj.get('primary_bottleneck_stage') or '-'}",
        f"- Baseline -> best: {obj.get('baseline_tok_s', '-')} -> {obj.get('current_best_tok_s', '-')} tok/s",
        f"- SOL ceiling: {obj.get('sol_max_output_tok_s', '-')} tok/s",
        f"- Search protocol: agent_mode={sp.get('agent_mode', '-')}, budget={sp.get('search_budget_minutes', '-')} min",
        "",
        "## Active Doctor Directives",
        "",
    ]
    directives = plan.get("doctor_directives") or []
    if directives:
        for d in directives[-10:]:
            lines.append(
                f"- **[R{d.get('round', '?')}] {d.get('agent_id', '')}** ({d.get('root_cause_category', '-')}): "
                f"{d.get('diagnosis', '')} -> {d.get('next_round_directive', '')}"
            )
    else:
        lines.append("- *(No stagnation-doctor directive yet)*")
    lines.extend(["", "## Per-Agent Analysis Plans (latest)", ""])
    latest = plan.get("latest_by_agent") or {}
    if latest:
        for aid in sorted(latest):
            item = latest[aid]
            lines.append(f"### {aid} ({item.get('role', '-')}) · Round {item.get('round', '-')} · {item.get('source', 'analyze')}")
            lines.append("")
            lines.append(f"- Plan: {item.get('summary') or '-'}")
            if item.get("target_scope"):
                lines.append(f"- Target scope: `{item.get('target_scope')}`")
            if item.get("diagnosis"):
                lines.append(f"- Diagnosis: {item.get('diagnosis')}")
            targets = item.get("inspect_targets") or []
            if targets:
                lines.append("- Inspect targets: " + ", ".join(
                    f"{t.get('file')}::{t.get('symbol')}" if t.get("symbol") else str(t.get("file"))
                    for t in targets[:6]
                ))
            lines.append("")
    else:
        lines.append("- *(No analysis plans recorded yet)*")
    lines.extend(["", "## Next Inspection Targets", ""])
    next_targets = plan.get("next_targets") or []
    if next_targets:
        for t in next_targets:
            sym = f"::{t.get('symbol')}" if t.get("symbol") else ""
            lines.append(f"- `{t.get('file', '')}{sym}` — {t.get('reason', '')}")
    else:
        lines.append("- *(None yet)*")
    lines.append("")
    return "\n".join(lines)


def render_doctor_plan_markdown(payload: Dict[str, Any]) -> str:
    # ott6: 渲染 stagnation_doctor/diagnosis_plan.md 的诊断与下一轮指令。
    lines: List[str] = [
        f"# Stagnation Doctor Diagnosis Plan — Round {payload.get('round', '-')}",
        "",
        f"- Agent: {payload.get('agent_id', '-')} ({payload.get('role', '-')})",
        f"- No-gain streak: {payload.get('no_gain_streak', 0)}",
        f"- Root cause category: {payload.get('root_cause_category', '-')}",
        f"- Updated: {_fmt_ts(payload.get('updated_ts'))}",
        "",
        "## Diagnosis",
        "",
        payload.get("diagnosis", ""),
        "",
        "## Next-Round Directive",
        "",
        payload.get("next_round_directive", ""),
        "",
        "## Inspect Targets",
        "",
    ]
    targets = payload.get("inspect_targets") or []
    if targets:
        for t in targets:
            sym = f"::{t.get('symbol')}" if t.get("symbol") else ""
            lines.append(f"- `{t.get('file', '')}{sym}`")
    else:
        lines.append("- *(none)*")
    lines.append("")
    return "\n".join(lines)