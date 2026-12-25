# Copyright 2026 RedRSI Team, RAI Studio (Xiaohongshu Inc.)
# SPDX-License-Identifier: Apache-2.0
# ott6: Per-round LLM conversation recorder for RedRSI-Serve (harness-level capture).
# ott6: 每个函数注释里的留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
"""ott6: Harness-level capture of the full per-round analyze conversation.

All workflow agents share one `OpenAICompatibleLLMClient`; every LLM call passes
through `chat_json_with_stats`. A workflow round binds a `ConversationRecorder`
into thread-local `contextvars` here, the LLM client appends each attempt's actual
request messages / raw model reply / usage / parse error, and the investigator
attaches full tool outputs to the matching turn. Everything is persisted to
`nested_workflows/<agent>/round_NNN/analyze_conversation.json` (+ `.md`).
Any capture failure is swallowed so optimization rounds never break.
"""

from __future__ import annotations

import contextvars
import json
import os
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


_SCHEMA_VERSION = 1
_ACTIVE_RECORDER: contextvars.ContextVar = contextvars.ContextVar(
    "ott6_active_conversation_recorder", default=None
)
_ACTIVE_PHASE: contextvars.ContextVar = contextvars.ContextVar(
    "ott6_active_conversation_phase", default=""
)

_NOTE = (
    "agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，"
    "一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"
)


def _env_enabled() -> bool:
    """ott6: Whether conversation recording is enabled (env switch, default on).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    val = os.environ.get("REDRSI_SAVE_CONVERSATION", "1").strip().lower()
    return val not in ("0", "false", "no", "off")


def _tool_output_limit() -> int:
    """ott6: Max characters kept per tool output inside the conversation file.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        return max(2000, int(os.environ.get("REDRSI_CONVERSATION_TOOL_MAX_CHARS", "40000")))
    except Exception:
        return 40000


def current_recorder() -> Optional["ConversationRecorder"]:
    """ott6: Return the recorder bound to the current agent thread/round, or None.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        return _ACTIVE_RECORDER.get()
    except Exception:
        return None


def current_phase() -> str:
    """ott6: Return the workflow phase label currently bound to this thread.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        return str(_ACTIVE_PHASE.get() or "")
    except Exception:
        return ""


def set_phase(phase: str) -> None:
    """ott6: Tag subsequent LLM calls of this round with a workflow phase label.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        _ACTIVE_PHASE.set(str(phase or ""))
    except Exception:
        pass


def start_round_conversation(
    round_dir: pathlib.Path, agent_id: str, role: str, round_num: int
) -> Tuple[Optional["ConversationRecorder"], Optional[Tuple[Any, Any]]]:
    """ott6: Create a recorder for this workflow round and bind it to the current thread.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        rec = ConversationRecorder(round_dir, agent_id, role, round_num)
        if not rec.enabled:
            return rec, None
        rec_token = _ACTIVE_RECORDER.set(rec)
        phase_token = _ACTIVE_PHASE.set("")
        return rec, (rec_token, phase_token)
    except Exception:
        return None, None


def finish_round_conversation(
    recorder: Optional["ConversationRecorder"],
    tokens: Optional[Tuple[Any, Any]],
    status: str = "completed",
) -> None:
    """ott6: Finalize the round conversation and unbind contextvars (never raises).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        if recorder is not None:
            recorder.finish(status)
    except Exception:
        pass
    try:
        if tokens is not None:
            rec_token, phase_token = tokens
            _ACTIVE_PHASE.reset(phase_token)
            _ACTIVE_RECORDER.reset(rec_token)
    except Exception:
        pass


def record_llm_attempt(
    *,
    call_id: str,
    attempt: int = 1,
    messages: Optional[List[Dict[str, Any]]] = None,
    raw_content: str = "",
    reasoning_content: str = "",
    finish_reason: str = "",
    usage: Optional[Dict[str, Any]] = None,
    error: str = "",
    accepted: bool = False,
    elapsed_s: float = 0.0,
    tok_s: float = 0.0,
    parsed_reply: Optional[Dict[str, Any]] = None,
    system_prompt: str = "",
    user_prompt: str = "",
) -> None:
    """ott6: Called by the shared LLM client at every attempt exit to capture a turn.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        rec = current_recorder()
        if rec is None:
            return
        rec.record_attempt(
            call_id=call_id,
            phase=current_phase(),
            attempt=attempt,
            messages=messages,
            raw_content=raw_content,
            reasoning_content=reasoning_content,
            finish_reason=finish_reason,
            usage=usage,
            error=error,
            accepted=accepted,
            elapsed_s=elapsed_s,
            tok_s=tok_s,
            parsed_reply=parsed_reply,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
    except Exception:
        pass


def _atomic_write_text(path: pathlib.Path, text: str) -> None:
    """ott6: Write a file atomically via a temp sibling + os.replace.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _shorten(text: str, limit: int = 240) -> str:
    """ott6: Single-line preview helper for conversation index summaries.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    s = " ".join(str(text or "").split())
    return s if len(s) <= limit else s[:limit] + "..."


def _turn_summary(turn: Dict[str, Any]) -> str:
    """ott6: Derive a one-line summary for a recorded turn (parsed reply or raw prefix).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    parsed = turn.get("parsed_reply")
    if isinstance(parsed, dict):
        for key in ("summary", "hypothesis", "diagnosis", "reason", "tool", "action"):
            val = str(parsed.get(key) or "").strip()
            if val:
                scope = str(parsed.get("target_scope") or "").strip()
                return _shorten(f"{val} [{scope}]" if scope else val)
    raw = str(turn.get("raw_response") or "").strip()
    if raw:
        return _shorten(raw)
    attempts = turn.get("attempts") or []
    if attempts:
        err = str(attempts[-1].get("error") or "").strip()
        if err:
            return _shorten(err)
    return ""


class ConversationRecorder:
    """ott6: Per-round persistent recorder for all LLM turns (JSON + Markdown).

    Every method is failure-isolated: a bad disk or malformed payload must never
    interrupt the optimization workflow. Skipped entirely when
    `REDRSI_SAVE_CONVERSATION=0`.
    """

    def __init__(
        self,
        round_dir: pathlib.Path,
        agent_id: str,
        role: str,
        round_num: int,
    ) -> None:
        """ott6: Initialize the recorder for one round directory (loads existing data if resuming).
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        self.enabled = _env_enabled()
        self.round_dir = pathlib.Path(round_dir)
        self.json_path = self.round_dir / "analyze_conversation.json"
        self.md_path = self.round_dir / "analyze_conversation.md"
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {
            "schema_version": _SCHEMA_VERSION,
            "kind": "analyze_conversation",
            "agent_id": str(agent_id or ""),
            "role": str(role or ""),
            "round": int(round_num or 0),
            "status": "running",
            "started_ts": time.time(),
            "updated_ts": time.time(),
            "turns": [],
        }
        if not self.enabled:
            return
        try:
            if self.json_path.is_file():
                loaded = json.loads(self.json_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("turns"), list):
                    self._data = loaded
                    self._data.setdefault("schema_version", _SCHEMA_VERSION)
                    self._data.setdefault("kind", "analyze_conversation")
                    self._data["agent_id"] = str(agent_id or self._data.get("agent_id") or "")
                    self._data["role"] = str(role or self._data.get("role") or "")
                    self._data["round"] = int(round_num or self._data.get("round") or 0)
                    self._data["status"] = "running"
                    self._data["updated_ts"] = time.time()
        except Exception:
            pass

    def record_attempt(
        self,
        *,
        call_id: str,
        phase: str = "",
        attempt: int = 1,
        messages: Optional[List[Dict[str, Any]]] = None,
        raw_content: str = "",
        reasoning_content: str = "",
        finish_reason: str = "",
        usage: Optional[Dict[str, Any]] = None,
        error: str = "",
        accepted: bool = False,
        elapsed_s: float = 0.0,
        tok_s: float = 0.0,
        parsed_reply: Optional[Dict[str, Any]] = None,
        system_prompt: str = "",
        user_prompt: str = "",
    ) -> None:
        """ott6: Append one request/response attempt to its turn and persist JSON.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        if not self.enabled:
            return
        try:
            msg_snapshot = json.loads(json.dumps(messages or [], ensure_ascii=False))
        except Exception:
            msg_snapshot = list(messages or [])
        sys_p = str(system_prompt or "")
        usr_p = str(user_prompt or "")
        for m in msg_snapshot:
            if not isinstance(m, dict):
                continue
            if m.get("role") == "system" and not sys_p:
                sys_p = str(m.get("content") or "")
            elif m.get("role") == "user" and not usr_p:
                usr_p = str(m.get("content") or "")
        attempt_rec = {
            "attempt": int(attempt),
            "messages": msg_snapshot,
            "raw_content": str(raw_content or ""),
            "reasoning_content": str(reasoning_content or ""),
            "finish_reason": str(finish_reason or ""),
            "usage": usage if isinstance(usage, dict) else {},
            "error": str(error or ""),
            "accepted": bool(accepted),
            "elapsed_s": round(float(elapsed_s or 0.0), 3),
            "tok_s": round(float(tok_s or 0.0), 2),
        }
        with self._lock:
            turns: List[Dict[str, Any]] = self._data.setdefault("turns", [])
            turn: Optional[Dict[str, Any]] = None
            for t in turns:
                if t.get("call_id") == call_id:
                    turn = t
                    break
            if turn is None:
                turn = {
                    "turn": len(turns) + 1,
                    "phase": str(phase or "unknown"),
                    "call_id": str(call_id),
                    "ts": time.time(),
                    "elapsed_s": 0.0,
                    "tok_s": 0.0,
                    "system_prompt": sys_p,
                    "user_prompt": usr_p,
                    "messages": msg_snapshot,
                    "attempts": [],
                    "raw_response": "",
                    "parsed_reply": None,
                    "tool": None,
                }
                turns.append(turn)
            else:
                if sys_p and not turn.get("system_prompt"):
                    turn["system_prompt"] = sys_p
                if usr_p:
                    turn["user_prompt"] = usr_p
                if phase and turn.get("phase") == "unknown":
                    turn["phase"] = str(phase)
            if msg_snapshot:
                turn["messages"] = msg_snapshot
            turn.setdefault("attempts", []).append(attempt_rec)
            if raw_content:
                turn["raw_response"] = str(raw_content)
            if parsed_reply is not None:
                turn["parsed_reply"] = parsed_reply
            turn["elapsed_s"] = round(float(elapsed_s or 0.0), 3)
            if tok_s:
                turn["tok_s"] = round(float(tok_s or 0.0), 2)
            now = time.time()
            self._data["updated_ts"] = now
            self._save_json()

    def record_tool(
        self,
        *,
        step: Any,
        tool: str,
        args: Optional[Dict[str, Any]] = None,
        ok: bool = False,
        novel_info: bool = False,
        output: Any = None,
    ) -> None:
        """ott6: Attach a full investigator tool output to the latest investigate turn.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        if not self.enabled:
            return
        try:
            if isinstance(output, str):
                out_text = output
            else:
                out_text = json.dumps(output, ensure_ascii=False, indent=2)
        except Exception:
            out_text = str(output)
        limit = _tool_output_limit()
        truncated = len(out_text) > limit
        tool_rec = {
            "step": step,
            "tool": str(tool or ""),
            "args": args if isinstance(args, dict) else {},
            "ok": bool(ok),
            "novel_info": bool(novel_info),
            "output": out_text[:limit],
            "output_truncated": truncated,
            "output_chars": len(out_text),
        }
        with self._lock:
            turns: List[Dict[str, Any]] = self._data.setdefault("turns", [])
            target: Optional[Dict[str, Any]] = None
            for t in reversed(turns):
                if str(t.get("phase") or "") == "investigate" and t.get("tool") is None:
                    target = t
                    break
            if target is None and turns:
                target = turns[-1]
            if target is None:
                return
            target["tool"] = tool_rec
            self._data["updated_ts"] = time.time()
            self._save_json()

    def finish(self, status: str = "completed") -> None:
        """ott6: Mark the conversation finished, persist JSON and render the Markdown copy.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        if not self.enabled:
            return
        try:
            with self._lock:
                self._data["status"] = str(status or "completed")
                self._data["updated_ts"] = time.time()
                self._save_json()
                _atomic_write_text(self.md_path, self._render_markdown())
        except Exception:
            pass

    def _save_json(self) -> None:
        """ott6: Atomically persist the conversation JSON snapshot.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        _atomic_write_text(self.json_path, json.dumps(self._data, ensure_ascii=False, indent=2))

    def _render_markdown(self) -> str:
        """ott6: Render a human-readable Markdown transcript for one round.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        d = self._data
        lines = [
            f"# Analyze Conversation — {d.get('agent_id')} / round {d.get('round')}",
            "",
            f"- Role: `{d.get('role')}`",
            f"- Status: `{d.get('status')}`",
            f"- Turns: {len(d.get('turns') or [])}",
            f"- Updated: {d.get('updated_ts')}",
            "",
        ]
        for turn in d.get("turns") or []:
            lines.append(
                f"## Turn {turn.get('turn')} · `{turn.get('phase')}` · "
                f"{turn.get('elapsed_s')}s · {turn.get('tok_s')} tok/s"
            )
            lines.append("")
            if turn.get("system_prompt"):
                lines.append("### System Prompt")
                lines.append("~~~text")
                lines.append(str(turn.get("system_prompt")))
                lines.append("~~~")
                lines.append("")
            if turn.get("user_prompt"):
                lines.append("### User Prompt")
                lines.append("~~~text")
                lines.append(str(turn.get("user_prompt")))
                lines.append("~~~")
                lines.append("")
            attempts = turn.get("attempts") or []
            for att in attempts:
                label = f"### Attempt {att.get('attempt')}"
                lines.append(label)
                lines.append(
                    f"- accepted={att.get('accepted')} finish_reason={att.get('finish_reason') or '-'} "
                    f"error={att.get('error') or '-'}"
                )
                lines.append("~~~text")
                lines.append(str(att.get("raw_content") or ""))
                lines.append("~~~")
                lines.append("")
            if turn.get("parsed_reply") is not None:
                lines.append("### Parsed Reply")
                lines.append("~~~json")
                lines.append(json.dumps(turn.get("parsed_reply"), ensure_ascii=False, indent=2))
                lines.append("~~~")
                lines.append("")
            tool = turn.get("tool")
            if isinstance(tool, dict):
                lines.append(f"### Tool `{tool.get('tool')}` (ok={tool.get('ok')})")
                lines.append("~~~json")
                lines.append(json.dumps(tool.get("args") or {}, ensure_ascii=False, indent=2))
                lines.append("~~~")
                if tool.get("output_truncated"):
                    lines.append(
                        f"*(tool output truncated to {len(str(tool.get('output') or ''))} of {tool.get('output_chars')} chars)*"
                    )
                lines.append("~~~text")
                lines.append(str(tool.get("output") or ""))
                lines.append("~~~")
                lines.append("")
        return "\n".join(lines) + "\n"


def conversation_path(run_dir: pathlib.Path, agent_id: str, round_num: int) -> pathlib.Path:
    """ott6: Resolve the canonical conversation JSON path for (run, agent, round).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    return (
        pathlib.Path(run_dir)
        / "nested_workflows"
        / str(agent_id)
        / f"round_{int(round_num):03d}"
        / "analyze_conversation.json"
    )


def load_conversation(
    run_dir: pathlib.Path, agent_id: str, round_num: int
) -> Optional[Dict[str, Any]]:
    """ott6: Load one round's full conversation JSON (returns None if absent/invalid).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        p = conversation_path(run_dir, agent_id, round_num)
        if not p.is_file():
            return None
        obj = json.loads(p.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def summarize_conversations(run_dir: pathlib.Path) -> List[Dict[str, Any]]:
    """ott6: Scan a run directory and return lightweight conversation index items.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    base = pathlib.Path(run_dir) / "nested_workflows"
    items: List[Dict[str, Any]] = []
    if not base.is_dir():
        return items
    try:
        agent_dirs = sorted([p for p in base.iterdir() if p.is_dir()], key=lambda p: p.name)
    except Exception:
        return items
    for ad in agent_dirs:
        try:
            round_dirs = sorted([p for p in ad.iterdir() if p.is_dir() and p.name.startswith("round_")])
        except Exception:
            continue
        for rd in round_dirs:
            fp = rd / "analyze_conversation.json"
            if not fp.is_file():
                continue
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            turns = data.get("turns") or []
            phases: List[str] = []
            turn_summaries: List[Dict[str, Any]] = []
            for t in turns:
                if not isinstance(t, dict):
                    continue
                ph = str(t.get("phase") or "unknown")
                if ph not in phases:
                    phases.append(ph)
                turn_summaries.append(
                    {
                        "turn": t.get("turn"),
                        "phase": ph,
                        "ts": t.get("ts"),
                        "elapsed_s": t.get("elapsed_s"),
                        "tok_s": t.get("tok_s"),
                        "has_tool": bool(t.get("tool")),
                        "summary": _turn_summary(t),
                    }
                )
            items.append(
                {
                    "agent_id": str(data.get("agent_id") or ad.name),
                    "role": str(data.get("role") or ""),
                    "round": int(data.get("round") or 0),
                    "status": str(data.get("status") or ""),
                    "started_ts": data.get("started_ts"),
                    "updated_ts": data.get("updated_ts") or fp.stat().st_mtime,
                    "turn_count": len(turns),
                    "phases": phases,
                    "turns": turn_summaries,
                }
            )
    items.sort(key=lambda x: float(x.get("updated_ts") or 0.0), reverse=True)
    return items
