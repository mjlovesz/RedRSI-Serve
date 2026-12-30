# Copyright 2026 RedRSI Team, RAI Studio (Xiaohongshu Inc.)
# SPDX-License-Identifier: Apache-2.0
"""Derive judgment cards (agent termination + CPU pre-check) for one conversation.

The web Observatory renders these as coloured boxes between ordinary LLM turns so the
reader can see where a proposal or an agent was judged.  Everything here is derived
read-only from artifacts that already exist in the run directory:

* Agent termination: `workflow_evolution_state.json` (`fleet_auto_prune` events) and
  `shared_board.json` (`fleet_events` removals).
* CPU pre-check blocks: `implement_repair` turns in the conversation itself; their
  user prompt opens with the Step 4 CPU pre-check rejection note.
"""

from __future__ import annotations

import json
import pathlib
import re
from typing import Any, Dict, Iterable, List, Optional


_PRECHECK_HEADER = "刚才提交的 Implement 候选方案在 Step 4 CPU 快速预检阶段被拦截"
_PRECHECK_DETAIL_END = "\n\n你的角色 `"
_PRUNE_RE = re.compile(r"auto_prune_\w+\((.*?)\)")


def _load_json(path: pathlib.Path) -> Optional[Dict[str, Any]]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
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


def _termination_decisions(run_dir: pathlib.Path, agent_id: str) -> List[Dict[str, Any]]:
    raw: List[Dict[str, Any]] = []

    ev_state = _load_json(run_dir / "workflow_evolution_state.json") or {}
    for e in ev_state.get("evolution_events") or []:
        if not isinstance(e, dict):
            continue
        if str(e.get("kind") or "") != "fleet_auto_prune":
            continue
        if str(e.get("agent_id") or "") != agent_id:
            continue
        raw.append({
            "ts": float(e.get("ts") or 0.0),
            "role": str(e.get("role") or ""),
            "reason": _reason_from_prune_detail(str(e.get("detail") or "")),
            "source": "workflow_evolution_state",
            "generation": e.get("generation"),
        })

    board = _load_json(run_dir / "shared_board.json") or {}
    for e in board.get("fleet_events") or []:
        if not isinstance(e, dict):
            continue
        if str(e.get("op") or "") != "remove":
            continue
        if str(e.get("agent_id") or "") != agent_id:
            continue
        raw.append({
            "ts": float(e.get("ts") or 0.0),
            "role": str(e.get("role") or ""),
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
        raw.append({
            "ts": float(e.get("ts") or 0.0),
            "role": str(e.get("role") or ""),
            "reason": _reason_from_prune_detail(str(e.get("detail") or "")),
            "source": "shared_board.recent_events",
            "generation": e.get("generation"),
        })

    raw.sort(key=lambda x: x["ts"])
    merged: List[Dict[str, Any]] = []
    for item in raw:
        if merged and abs(item["ts"] - merged[-1]["ts"]) < 1.5 and item["reason"] == merged[-1]["reason"]:
            continue
        merged.append(item)

    decisions: List[Dict[str, Any]] = []
    for item in merged:
        signals = _parse_signals(item["reason"])
        decision = "terminate" if item["reason"].startswith("auto_prune") else "terminate"
        decisions.append({
            "kind": "agent_termination",
            "decision": decision,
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
            },
        })
    return decisions


def _replay_precheck_on_cpu(
    prev_reply: Dict[str, Any], role: str, engine_dir: pathlib.Path
) -> Optional[Dict[str, Any]]:
    """Re-run the read-only ACL/syntax CPU pre-check on an earlier candidate to recover its error.

    History only kept the trailing 2400 chars of the pre-check output (usually the verbatim source
    dump appended after the real error message). The candidate JSON is still in the conversation,
    and the engine tree is on disk, so replay the deterministic gate read-only to recover the
    exact failure text that was sent to the repair prompt.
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
        return {"ok": bool(ok), "error": str(err or "")}
    except Exception as exc:
        return {"ok": None, "error": f"replay failed: {type(exc).__name__}: {exc}"}


def _precheck_decisions(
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
        reason = f"Step 4 CPU 快速预检拦截（第 {repair_no} 次修复前）"
        exact_error = ""
        if isinstance(replay, dict):
            if replay.get("ok") is False and replay.get("error"):
                exact_error = str(replay["error"]).strip()
                reason = exact_error
            elif replay.get("ok") is True:
                reason = "Step 4 CPU 快速预检拦截：ACL/语法预检回放通过，失败来自后续门禁（duplicate / tier / topology）"
            elif replay.get("error"):
                reason = f"Step 4 CPU 快速预检拦截：{replay['error'][:300]}"
        cand_blocks = []
        for blk in (prev_reply.get("search_replace_blocks") or prev_reply.get("edits") or []):
            if isinstance(blk, dict):
                cand_blocks.append({
                    "file": str(blk.get("file") or blk.get("file_path") or blk.get("path") or ""),
                    "symbol": str(blk.get("symbol") or blk.get("symbol_name") or ""),
                    "search": str(blk.get("search") or blk.get("search_code") or ""),
                    "replace": str(blk.get("replace") or blk.get("replace_code") or ""),
                })
        # The pre-check verdict happened immediately before the repair LLM call.
        ts = float(turn.get("ts") or 0.0) - 0.001
        decisions.append({
            "kind": "precheck",
            "decision": "block",
            "ts": round(ts, 3),
            "agent_id": "",
            "role": str(turn.get("role") or prev.get("role") or ""),
            "reason": reason,
            "summary": summary,
            "target_scope": scope,
            "details": {
                "stage": "Step 4 CPU pre-check",
                "repair_index": repair_no,
                "repair_turn": turn.get("turn"),
                "eval_mode": str(prev_reply.get("eval_mode") or ""),
                "exact_error": exact_error,
                "replay_ok": replay.get("ok") if isinstance(replay, dict) else None,
                "candidate_blocks": cand_blocks,
                "cpu_error": detail,
                "cpu_error_chars": len(detail),
                "repair_summary": str(turn_reply.get("summary") or ""),
                "repair_mechanism": str(turn_reply.get("mechanism") or ""),
                "note": "exact_error 为离线回放 Step 4 CPU 预检得到；cpu_error 为当时给修复轮的末尾 2400 字符片段。",
            },
        })
    return decisions


def attach_decisions(
    detail: Dict[str, Any], run_dir: pathlib.Path, agent_id: str
) -> Dict[str, Any]:
    """Add a `decisions` list to a conversation detail payload (best-effort, read-only)."""
    if not isinstance(detail, dict):
        return detail
    try:
        aid = str(agent_id or detail.get("agent_id") or "")
        decisions = _precheck_decisions(
            detail.get("turns") or [],
            pathlib.Path(run_dir),
            str(detail.get("role") or ""),
        )
        term = _termination_decisions(pathlib.Path(run_dir), aid)
        decisions.extend(term)
        for d in decisions:
            if not d.get("agent_id"):
                d["agent_id"] = aid
            if not d.get("role"):
                d["role"] = str(detail.get("role") or "")
        decisions.sort(key=lambda x: float(x.get("ts") or 0.0))
        detail["decisions"] = decisions
        if str(detail.get("status") or "") == "aborted" and not any(
            d.get("kind") == "agent_termination" for d in decisions
        ):
            ts = float(detail.get("updated_ts") or 0.0)
            board = _load_json(pathlib.Path(run_dir) / "shared_board.json") or {}
            b_status = str(board.get("status") or "")
            stop_reason = str(board.get("stop_reason") or "")
            if stop_reason or b_status.startswith("stopped"):
                reason = f"运行停止（{b_status or 'stopped'}: {stop_reason or '停止'}），该会话随之被标记为 aborted"
            else:
                reason = "会话被编排器标记为 aborted（终止事件已滚出 board 最近事件窗口）"
            detail["decisions"].append({
                "kind": "agent_termination",
                "decision": "terminate",
                "ts": round(ts, 3),
                "agent_id": aid,
                "role": str(detail.get("role") or ""),
                "reason": reason,
                "summary": "",
                "target_scope": "",
                "details": {
                    "source": "conversation_status",
                    "board_status": b_status,
                    "stop_reason": stop_reason,
                },
            })
            detail["decisions"].sort(key=lambda x: float(x.get("ts") or 0.0))
    except Exception:
        pass
    return detail
