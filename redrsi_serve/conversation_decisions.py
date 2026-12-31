# Copyright 2026 RedRSI Team, RAI Studio (Xiaohongshu Inc.)
# SPDX-License-Identifier: Apache-2.0
"""Derive judgment cards (agent termination + CPU pre-check) for one conversation.

The web Observatory renders these as coloured boxes between ordinary LLM turns so the
reader can see where a proposal or an agent was judged.  Two data paths exist:

1. **Recorded decisions (authoritative).**  From Step 4 / agent removal onwards the
   orchestrator appends structured decisions (full CPU pre-check error, elapsed time,
   engine commit, runtime constraints, worker round) to
   `<round_dir>/conversation_decisions.json`.
2. **Historical derivation (best effort).**  For conversations written before that
   recording existed, decisions are derived read-only from the conversation turns
   (`implement_repair` prompts) and the run's fleet history.  A current-engine replay
   of the ACL pre-check is offered only as a separately labelled diagnostic — it is
   never presented as the original historical error.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import threading
import time
from typing import Any, Dict, Iterable, List, Optional


_PRECHECK_HEADER = "刚才提交的 Implement 候选方案在 Step 4 CPU 快速预检阶段被拦截"
_PRECHECK_DETAIL_END = "\n\n你的角色 `"
_PRUNE_RE = re.compile(r"auto_prune_\w+\((.*?)\)")
_RECORDED_FILENAME = "conversation_decisions.json"
_RECORD_LOCK = threading.Lock()


def _load_json(path: pathlib.Path) -> Optional[Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _atomic_write_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _recorded_path(round_dir: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(round_dir) / _RECORDED_FILENAME


def _normalize_recorded(obj: Any) -> List[Dict[str, Any]]:
    if isinstance(obj, dict):
        items = obj.get("decisions")
    elif isinstance(obj, list):
        items = obj
    else:
        items = []
    return [x for x in (items or []) if isinstance(x, dict)]


def load_recorded_decisions(round_dir: pathlib.Path) -> List[Dict[str, Any]]:
    """Load orchestrator-recorded decisions for one round directory (empty on any failure)."""
    try:
        return _normalize_recorded(_load_json(_recorded_path(round_dir)))
    except Exception:
        return []


def append_recorded_decision(round_dir: pathlib.Path, decision: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Append one structured decision to `<round_dir>/conversation_decisions.json` (atomic)."""
    try:
        path = _recorded_path(round_dir)
        with _RECORD_LOCK:
            payload = _load_json(path)
            items = _normalize_recorded(payload)
            items.append(decision)
            _atomic_write_json(path, {
                "schema_version": 1,
                "kind": "conversation_decisions",
                "updated_ts": round(time.time(), 3),
                "decisions": items,
            })
        return decision
    except Exception:
        return None


def _short_cpu_error(cpu_err: str, limit: int = 600) -> str:
    head = str(cpu_err or "").split("\nExact verbatim current source", 1)[0].strip()
    line = " ".join(head.split())
    if len(line) > limit:
        line = line[:limit] + "..."
    return line


def record_precheck_decision(
    round_dir: pathlib.Path,
    *,
    ok: bool,
    cpu_err: str = "",
    summary: str = "",
    target_scope: str = "",
    hypothesis: str = "",
    eval_mode: str = "",
    repair_index: int = 0,
    elapsed_s: float = 0.0,
    source_commit: str = "",
    engine_internal_only: bool = False,
    weight_resident_only: bool = False,
) -> Optional[Dict[str, Any]]:
    """Record one authoritative Step 4 CPU pre-check evaluation (pass or block)."""
    err = str(cpu_err or "")
    passed = bool(ok)
    reason = "Step 4 CPU 快速预检通过" if passed else (_short_cpu_error(err) or "Step 4 CPU 快速预检拦截")
    decision = {
        "kind": "precheck",
        "decision": "pass" if passed else "block",
        "ts": round(time.time(), 3),
        "agent_id": "",
        "role": "",
        "reason": reason,
        "summary": str(summary or ""),
        "target_scope": str(target_scope or ""),
        "details": {
            "stage": "Step 4 CPU pre-check",
            "source": "orchestrator_step4",
            "cpu_error": err,
            "cpu_error_chars": len(err),
            "elapsed_s": round(float(elapsed_s or 0.0), 3),
            "repair_index": int(repair_index or 0) + 1,
            "eval_mode": str(eval_mode or ""),
            "hypothesis": str(hypothesis or ""),
            "source_commit": str(source_commit or ""),
            "engine_internal_only": bool(engine_internal_only),
            "weight_resident_only": bool(weight_resident_only),
        },
    }
    return append_recorded_decision(round_dir, decision)


def record_agent_termination(
    run_dir: pathlib.Path,
    agent_id: str,
    round_num: int,
    *,
    role: str = "",
    reason: str = "",
    ts: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Record an agent termination decision into the worker's current round directory."""
    try:
        aid = str(agent_id or "").strip()
        rn = int(round_num or 0)
        if not aid or rn <= 0:
            return None
        round_dir = pathlib.Path(run_dir) / "nested_workflows" / aid / f"round_{rn:03d}"
        if not (round_dir / "analyze_conversation.json").is_file():
            return None
        rs = str(reason or "")
        decision = {
            "kind": "agent_termination",
            "decision": "terminate",
            "ts": round(float(ts if ts is not None else time.time()), 3),
            "agent_id": aid,
            "role": str(role or ""),
            "reason": rs,
            "summary": "",
            "target_scope": "",
            "details": {
                "source": "orchestrator_remove_agent",
                "round": rn,
                "signals": _parse_signals(rs),
            },
        }
        return append_recorded_decision(round_dir, decision)
    except Exception:
        return None


def _reason_from_prune_detail(detail: str) -> str:
    text = str(detail or "").strip()
    # "Pruned `agent_x` (role): auto_prune_ineffective(...)"
    idx = text.rfind("): ")
    if idx >= 0:
        return text[idx + 3:].strip()
    m = _PRUNE_RE.search(text)
    if m:
        return m.group(0)
    return text


def _parse_signals(reason: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    m = _PRUNE_RE.search(str(reason or ""))
    if not m:
        return out
    for part in m.group(1).split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        try:
            out[k.strip()] = int(v.strip())
        except Exception:
            pass
    return out


def _in_time_window(ts: float, started_ts: Optional[float], updated_ts: Optional[float]) -> bool:
    if started_ts is not None and ts < float(started_ts) - 1.0:
        return False
    if updated_ts is not None and ts > float(updated_ts) + 1.0:
        return False
    return True


def _termination_decisions(
    run_dir: Optional[pathlib.Path],
    agent_id: str,
    role: str,
    started_ts: Optional[float],
    updated_ts: Optional[float],
    board: Optional[Dict[str, Any]] = None,
    ev_state: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    raw: List[Dict[str, Any]] = []

    if isinstance(ev_state, dict):
        for e in ev_state.get("evolution_events") or []:
            if not isinstance(e, dict):
                continue
            if str(e.get("kind") or "") != "fleet_auto_prune":
                continue
            if str(e.get("agent_id") or "") != agent_id:
                continue
            ev_role = str(e.get("role") or "")
            if role and ev_role and ev_role != role:
                continue
            raw.append({
                "ts": float(e.get("ts") or 0.0),
                "role": ev_role or role,
                "reason": _reason_from_prune_detail(str(e.get("detail") or "")),
                "source": "workflow_evolution_state",
                "generation": e.get("generation"),
            })

    if isinstance(board, dict):
        for e in board.get("fleet_events") or []:
            if not isinstance(e, dict):
                continue
            if str(e.get("op") or "") != "remove":
                continue
            if str(e.get("agent_id") or "") != agent_id:
                continue
            ev_role = str(e.get("role") or "")
            if role and ev_role and ev_role != role:
                continue
            raw.append({
                "ts": float(e.get("ts") or 0.0),
                "role": ev_role or role,
                "reason": str(e.get("reason") or ""),
                "source": "shared_board",
                "generation": None,
            })
        for e in ((board.get("workflow_evolution") or {}).get("recent_events") or []):
            if not isinstance(e, dict):
                continue
            if str(e.get("kind") or "") != "fleet_auto_prune":
                continue
            if str(e.get("agent_id") or "") != agent_id:
                continue
            ev_role = str(e.get("role") or "")
            if role and ev_role and ev_role != role:
                continue
            raw.append({
                "ts": float(e.get("ts") or 0.0),
                "role": ev_role or role,
                "reason": _reason_from_prune_detail(str(e.get("detail") or "")),
                "source": "shared_board.recent_events",
                "generation": e.get("generation"),
            })

    raw.sort(key=lambda x: x["ts"])
    merged: List[Dict[str, Any]] = []
    for item in raw:
        if not _in_time_window(item["ts"], started_ts, updated_ts):
            continue
        if merged and abs(item["ts"] - merged[-1]["ts"]) < 1.5 and item["reason"] == merged[-1]["reason"]:
            continue
        merged.append(item)

    decisions: List[Dict[str, Any]] = []
    for item in merged:
        signals = _parse_signals(item["reason"])
        decisions.append({
            "kind": "agent_termination",
            "decision": "terminate",
            "ts": round(item["ts"], 3),
            "agent_id": agent_id,
            "role": item["role"],
            "reason": item["reason"],
            "summary": "",
            "target_scope": "",
            "details": {
                "source": item.get("source"),
                "generation": item.get("generation"),
                "signals": signals,
                "binding": "historical_time_window",
            },
        })
    return decisions


def _replay_precheck_on_cpu(
    prev_reply: Dict[str, Any], role: str, engine_dir: pathlib.Path
) -> Optional[Dict[str, Any]]:
    """Read-only replay of the ACL/syntax gate against the CURRENT engine tree.

    This is a diagnostic only: it does not have the historical CLI schema / runtime
    flags / accepted commit, so it must never be labelled as the original error.
    """
    try:
        if not engine_dir.is_dir():
            return None
        from redrsi_serve.board import FileEdit, PatchRequest
        from redrsi_serve.governance.sandbox import verify_role_write_acl_and_hygiene
    except Exception:
        return None
    try:
        edits: List[Any] = []
        blocks = prev_reply.get("search_replace_blocks") or prev_reply.get("edits") or []
        if isinstance(blocks, list):
            for blk in blocks:
                if not isinstance(blk, dict):
                    continue
                fp = str(blk.get("file") or blk.get("file_path") or blk.get("path") or "").strip()
                sym = str(blk.get("symbol") or blk.get("symbol_name") or "").strip()
                sc = str(blk.get("search") or blk.get("search_code") or "")
                rc = str(blk.get("replace") or blk.get("replace_code") or "")
                if fp and (sc or rc):
                    edits.append(FileEdit(file_path=fp, symbol_name=sym, search_code=sc, replace_code=rc))
        if not edits and str(prev_reply.get("file_path") or "").strip():
            edits.append(FileEdit(
                file_path=str(prev_reply.get("file_path") or "").strip(),
                symbol_name=str(prev_reply.get("symbol_name") or "").strip(),
                search_code=str(prev_reply.get("search_code") or ""),
                replace_code=str(prev_reply.get("replace_code") or ""),
            ))
        launch_updates = prev_reply.get("launch_overrides") or prev_reply.get("launch_updates") or {}
        env_updates = prev_reply.get("env_overrides") or prev_reply.get("env_updates") or {}
        if not edits and not launch_updates and not env_updates and not prev_reply.get("cuda_extension"):
            return None
        req = PatchRequest(
            req_id="web-precheck-replay",
            agent_id="web-replay",
            role=str(role or "kernel_moe"),
            target_scope=str(prev_reply.get("target_scope") or ""),
            hypothesis=str(prev_reply.get("summary") or prev_reply.get("hypothesis") or ""),
            edits=edits,
            launch_updates=dict(launch_updates) if isinstance(launch_updates, dict) else {},
            env_updates=dict(env_updates) if isinstance(env_updates, dict) else {},
            declared_eval_tier=str(prev_reply.get("eval_mode") or prev_reply.get("declared_eval_tier") or ""),
        )
        ok, err, _ = verify_role_write_acl_and_hygiene(
            req,
            engine_dir,
            cli_schema=None,
            weight_resident_only=False,
            cold_only_runtime=False,
        )
        return {
            "ok": bool(ok),
            "error": _short_cpu_error(str(err or ""), limit=800),
            "note": "基于当前 engine 源码与默认约束的只读回放，仅供参考，不代表历史原始报错；不能据此推断历史失败阶段。",
        }
    except Exception as exc:
        return {
            "ok": None,
            "error": f"replay failed: {type(exc).__name__}: {exc}",
            "note": "当前环境回放失败，仅供参考。",
        }


def _derived_precheck_decisions(
    turns: Iterable[Dict[str, Any]],
    run_dir: Optional[pathlib.Path] = None,
    role: str = "",
) -> List[Dict[str, Any]]:
    turns = list(turns or [])
    decisions: List[Dict[str, Any]] = []
    repair_no = 0
    for i, turn in enumerate(turns):
        if not isinstance(turn, dict):
            continue
        if str(turn.get("phase") or "") != "implement_repair":
            continue
        up = str(turn.get("user_prompt") or "")
        if _PRECHECK_HEADER not in up:
            continue
        repair_no += 1
        start = up.find("：\n")
        end = up.find(_PRECHECK_DETAIL_END)
        if start >= 0:
            detail = up[start + 2:end if end > start else None]
        else:
            detail = up
        detail = detail.strip()
        prev = turns[i - 1] if i > 0 else {}
        prev_reply = prev.get("parsed_reply") if isinstance(prev, dict) else {}
        if not isinstance(prev_reply, dict):
            prev_reply = {}
        summary = str(prev_reply.get("summary") or "")
        scope = str(prev_reply.get("target_scope") or "")
        turn_reply = turn.get("parsed_reply") if isinstance(turn.get("parsed_reply"), dict) else {}
        replay = None
        if run_dir is not None:
            replay = _replay_precheck_on_cpu(prev_reply, role, pathlib.Path(run_dir) / "engine")
        cand_blocks = []
        for blk in (prev_reply.get("search_replace_blocks") or prev_reply.get("edits") or []):
            if isinstance(blk, dict):
                cand_blocks.append({
                    "file": str(blk.get("file") or blk.get("file_path") or blk.get("path") or ""),
                    "symbol": str(blk.get("symbol") or blk.get("symbol_name") or ""),
                    "search": str(blk.get("search") or blk.get("search_code") or ""),
                    "replace": str(blk.get("replace") or blk.get("replace_code") or ""),
                })
        # Historical fact only: the repair prompt says the Step 4 CPU pre-check blocked the candidate.
        ts = float(turn.get("ts") or 0.0) - 0.001
        details: Dict[str, Any] = {
            "stage": "Step 4 CPU pre-check",
            "source": "historical_derived",
            "repair_index": repair_no,
            "repair_turn": turn.get("turn"),
            "eval_mode": str(prev_reply.get("eval_mode") or ""),
            "candidate_blocks": cand_blocks,
            "cpu_error": detail,
            "cpu_error_chars": len(detail),
            "repair_summary": str(turn_reply.get("summary") or ""),
            "repair_mechanism": str(turn_reply.get("mechanism") or ""),
            "note": "历史记录仅保留给修复轮的预检输出末尾 2400 字符片段；主原因来自该历史记录本身。",
        }
        if isinstance(replay, dict):
            details["current_env_replay"] = replay
        decisions.append({
            "kind": "precheck",
            "decision": "block",
            "ts": round(ts, 3),
            "agent_id": "",
            "role": str(turn.get("role") or prev.get("role") or ""),
            "reason": f"Step 4 CPU 快速预检拦截（第 {repair_no} 次修复前）",
            "summary": summary,
            "target_scope": scope,
            "details": details,
        })
    return decisions


def _recorded_precheck_decisions(decisions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for d in decisions:
        if str(d.get("kind") or "") != "precheck":
            continue
        item = dict(d)
        item.setdefault("decision", "block")
        item.setdefault("ts", round(time.time(), 3))
        item.setdefault("reason", "Step 4 CPU 快速预检拦截")
        item.setdefault("summary", "")
        item.setdefault("target_scope", "")
        det = dict(item.get("details") or {}) if isinstance(item.get("details"), dict) else {}
        det.setdefault("source", "orchestrator_step4")
        item["details"] = det
        out.append(item)
    return out


def attach_decisions(
    detail: Dict[str, Any],
    run_dir: Optional[pathlib.Path],
    agent_id: str = "",
    *,
    artifacts: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Add a `decisions` list to a conversation detail payload (best-effort, read-only).

    `artifacts` allows remote-cluster callers to supply `board`, `evolution` and
    `decisions` payloads fetched next to the conversation file without a local run_dir.
    """
    if not isinstance(detail, dict):
        return detail
    try:
        aid = str(agent_id or detail.get("agent_id") or "")
        role = str(detail.get("role") or "")
        rd = pathlib.Path(run_dir) if run_dir else None
        art = artifacts if isinstance(artifacts, dict) else {}
        board = art.get("board") if isinstance(art.get("board"), dict) else None
        ev_state = art.get("evolution") if isinstance(art.get("evolution"), dict) else None
        recorded_raw = art.get("decisions") if "decisions" in art else None

        if rd is not None:
            if board is None:
                b = _load_json(rd / "shared_board.json")
                board = b if isinstance(b, dict) else None
            if ev_state is None:
                ev = _load_json(rd / "workflow_evolution_state.json")
                ev_state = ev if isinstance(ev, dict) else None
            if recorded_raw is None:
                try:
                    rn = int(detail.get("round") or 0)
                except Exception:
                    rn = 0
                if rn > 0 and aid:
                    recorded_raw = _load_json(_recorded_path(
                        rd / "nested_workflows" / aid / f"round_{rn:03d}"
                    ))

        recorded = _normalize_recorded(recorded_raw)

        # --- Agent termination decisions ---
        rec_term = [d for d in recorded if str(d.get("kind") or "") == "agent_termination"]
        if rec_term:
            term = rec_term
        else:
            started_ts = detail.get("started_ts")
            updated_ts = detail.get("updated_ts")
            term = _termination_decisions(
                rd, aid, role,
                float(started_ts) if started_ts is not None else None,
                float(updated_ts) if updated_ts is not None else None,
                board=board,
                ev_state=ev_state,
            )

        # --- CPU pre-check decisions ---
        rec_pre = _recorded_precheck_decisions(recorded)
        if rec_pre:
            precheck = rec_pre
        else:
            precheck = _derived_precheck_decisions(detail.get("turns") or [], rd, role)

        decisions = list(precheck) + list(term)
        for d in decisions:
            if not d.get("agent_id"):
                d["agent_id"] = aid
            if not d.get("role"):
                d["role"] = role
        decisions.sort(key=lambda x: float(x.get("ts") or 0.0))
        detail["decisions"] = decisions

        if str(detail.get("status") or "") == "aborted" and not any(
            d.get("kind") == "agent_termination" for d in decisions
        ):
            ts = float(detail.get("updated_ts") or 0.0)
            b_status = str((board or {}).get("status") or "")
            stop_reason = str((board or {}).get("stop_reason") or "")
            if stop_reason or b_status.startswith("stopped"):
                reason = f"运行停止（{b_status or 'stopped'}: {stop_reason or '停止'}），该会话随之被标记为 aborted"
            else:
                reason = "会话被编排器标记为 aborted（未找到该会话时间窗内的终止事件）"
            detail["decisions"].append({
                "kind": "agent_termination",
                "decision": "terminate",
                "ts": round(ts, 3),
                "agent_id": aid,
                "role": role,
                "reason": reason,
                "summary": "",
                "target_scope": "",
                "details": {
                    "source": "conversation_status",
                    "board_status": b_status,
                    "stop_reason": stop_reason,
                    "binding": "conversation_time_window",
                },
            })
            detail["decisions"].sort(key=lambda x: float(x.get("ts") or 0.0))
    except Exception:
        pass
    return detail
