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


def _precheck_decisions(turns: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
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
        # The pre-check verdict happened immediately before the repair LLM call.
        ts = float(turn.get("ts") or 0.0) - 0.001
        result_word = "拦截"
        decisions.append({
            "kind": "precheck",
            "decision": "block",
            "ts": round(ts, 3),
            "agent_id": "",
            "role": str(turn.get("role") or prev.get("role") or ""),
            "reason": f"Step 4 CPU 快速预检{result_word}（第 {repair_no} 次修复前）",
            "summary": summary,
            "target_scope": scope,
            "details": {
                "stage": "Step 4 CPU pre-check",
                "repair_index": repair_no,
                "repair_turn": turn.get("turn"),
                "eval_mode": str(prev_reply.get("eval_mode") or ""),
                "cpu_error": detail,
                "cpu_error_chars": len(detail),
                "note": "当前历史会话仅保留了预检输出的末尾 2400 字符片段。",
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
        decisions = _precheck_decisions(detail.get("turns") or [])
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
            detail["decisions"].append({
                "kind": "agent_termination",
                "decision": "terminate",
                "ts": round(ts, 3),
                "agent_id": aid,
                "role": str(detail.get("role") or ""),
                "reason": "会话被编排器标记为 aborted（终止事件已滚出 board 最近事件窗口）",
                "summary": "",
                "target_scope": "",
                "details": {"source": "conversation_status"},
            })
            detail["decisions"].sort(key=lambda x: float(x.get("ts") or 0.0))
    except Exception:
        pass
    return detail
