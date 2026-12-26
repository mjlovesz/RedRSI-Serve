"""Bounded Investigative Coding Agent & Persistent Cross-Round Task Notes.

Implements Section II.1 & III.1 of the RedRSI-Serve Next-Gen Architecture:
- **Strict Agent vs Platform Boundary**:
  The Agent investigates autonomously (reading source ranges, searching call chains,
  inspecting live runtime config/metrics/waterfall, running 0-GPU AST checks, and
  requesting short micro-probes), while the **Platform Harness** retains 100% authority
  over GPU allocation, frozen benchmark execution, formal acceptance, and hard git rollback.
- **Elastic Investigation Budget**:
  - Soft initial budget: `5 steps / 45.0s`
  - Justified extension: `+5 steps / +45.0s` per valid `extend_budget(reason)` up to
    hard ceiling `15 steps / 180.0s`
  - Auto-terminates immediately on `2` consecutive zero-new-information steps
  - Supports explicit `INSUFFICIENT_EVIDENCE` output when a targeted probe is needed
    before committing to a patch.
- **Pluggable Backends**:
  - `NativeReActInvestigator` (default, zero external CLI dependency)
  - `ExternalCLIInvestigator` (optional `codex` / `claude` CLI read-only adapter)
- **Multi-Turn Conversation** (`REDRSI_LLM_MULTI_TURN=1`):
  Earlier steps are replayed to the solver as real `assistant` / `user` messages
  (`ConversationHistory`) instead of the `prior_steps` block inside one prompt.
- **Runtime-Tunable Limits**: tool-output preview size, context budget, step/second
  budget and LLM timeout are read from `REDRSI_INV_*` env vars.
- **Cross-Round Persistent Memory (`TaskNotesManager`)**:
  Maintains `TASK_NOTES.md` + `task_notes.json` across all rounds so validated facts,
  falsified hypotheses, and open clues never reset between rounds.
"""

from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

# ott6: Harness-level conversation capture hook (留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。)
try:
    from redrsi_serve.analyze_conversation import current_recorder as _current_conv_recorder
except Exception:  # pragma: no cover
    def _current_conv_recorder() -> Any:  # ott6: no-op fallback when capture module is unavailable.
        # 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
        return None


SOFT_BUDGET_STEPS = 5
SOFT_BUDGET_SEC = 45.0
EXTENSION_INCREMENT_STEPS = 5
EXTENSION_INCREMENT_SEC = 45.0
HARD_CAP_STEPS = 15
HARD_CAP_SEC = 180.0
MAX_ZERO_INFO_STREAK = 2


@dataclasses.dataclass
class InvestigationBudget:
    soft_steps: int = SOFT_BUDGET_STEPS
    soft_sec: float = SOFT_BUDGET_SEC
    hard_steps: int = HARD_CAP_STEPS
    hard_sec: float = HARD_CAP_SEC
    max_zero_info_streak: int = MAX_ZERO_INFO_STREAK

    def __post_init__(self) -> None:
        self.soft_steps = max(1, min(self.soft_steps, self.hard_steps))
        self.soft_sec = max(5.0, min(float(self.soft_sec), float(self.hard_sec)))

    @classmethod
    def from_workflow_config(
        cls, wf_cfg: Dict[str, Any], env: Optional[Mapping[str, str]] = None
    ) -> "InvestigationBudget":
        """ott6: Per-round budget from the workflow config; `REDRSI_INV_*` env vars take precedence.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        env = os.environ if env is None else env
        return cls(
            soft_steps=int(env.get("REDRSI_INV_SOFT_STEPS") or wf_cfg["inv_soft_steps"]),
            soft_sec=float(env.get("REDRSI_INV_SOFT_SEC") or wf_cfg["inv_soft_sec"]),
            hard_steps=int(env.get("REDRSI_INV_HARD_STEPS") or wf_cfg["inv_hard_steps"]),
            hard_sec=float(env.get("REDRSI_INV_HARD_SEC") or wf_cfg["inv_hard_sec"]),
        )


# ---------------------------------------------------------------------------
# ott6: Runtime-tunable investigation limits. Every value is read from the
# environment when used, so `.redrsi.env` can raise it for a slow solver backend
# (for example a Codex-backed mock LLM endpoint) without a code change.
# ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
# ---------------------------------------------------------------------------

STEP_PREVIEW_CHARS = 6000
CONTEXT_CHARS = 40000
PRIOR_STEPS_WINDOW = 6
DEFAULT_LLM_TIMEOUT_SEC = 120.0
MULTI_TURN_ENV = "REDRSI_LLM_MULTI_TURN"


def _env_number(name: str, default, minimum: float, env: Optional[Mapping[str, str]] = None):
    """ott6: Positive int/float env var, or `default` when unset, blank, malformed or non-finite.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    raw = (os.environ if env is None else env).get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value) or value <= 0:
        return default
    value = max(float(minimum), value)
    return int(value) if isinstance(default, int) else value


def step_preview_chars(env: Optional[Mapping[str, str]] = None) -> int:
    """ott6: Max chars of one tool output replayed to the solver (`REDRSI_INV_STEP_CHARS`).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    return _env_number("REDRSI_INV_STEP_CHARS", STEP_PREVIEW_CHARS, 200, env)


def context_chars(env: Optional[Mapping[str, str]] = None) -> int:
    """ott6: Total chars of earlier steps replayed to the solver (`REDRSI_INV_CONTEXT_CHARS`).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    return _env_number("REDRSI_INV_CONTEXT_CHARS", CONTEXT_CHARS, 1000, env)


def prior_steps_window(env: Optional[Mapping[str, str]] = None) -> int:
    """ott6: How many earlier steps the single-turn `prior_steps` block keeps (`REDRSI_INV_PRIOR_STEPS`).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    return _env_number("REDRSI_INV_PRIOR_STEPS", PRIOR_STEPS_WINDOW, 1, env)


def investigation_llm_timeout(
    default: float = DEFAULT_LLM_TIMEOUT_SEC, env: Optional[Mapping[str, str]] = None
) -> float:
    """ott6: HTTP timeout in seconds for one investigator step (`REDRSI_INV_LLM_TIMEOUT_SEC`).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    return _env_number("REDRSI_INV_LLM_TIMEOUT_SEC", default, 1.0, env)


def multi_turn_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    """ott6: Whether investigator steps carry earlier turns as assistant/user messages (`REDRSI_LLM_MULTI_TURN`).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    raw = str((os.environ if env is None else env).get(MULTI_TURN_ENV, "")).strip().lower()
    return raw in ("1", "true", "yes", "on")


def _dumps(value: Any) -> str:
    """ott6: JSON text for a tool result, falling back to `str()` for non-serialisable values.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)


def _truncate_text(text: str, limit: int) -> str:
    """ott6: Cut `text` to `limit` chars and say how many were dropped.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    if len(text) <= limit:
        return text
    return text[:limit] + f" ...[truncated {len(text) - limit} chars]"


def _clip_payload(value: Any, limit: int) -> Any:
    """ott6: Shrink one tool result to about `limit` chars without losing its shape.
    Small fields stay intact and hand their leftover budget to the large ones, lists
    keep whole leading items and say how many were dropped, anything else is cut as text.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    if len(_dumps(value)) <= limit:
        return value
    if isinstance(value, dict) and value:
        sizes = {k: len(_dumps(v)) for k, v in value.items()}
        keep = {k for k, size in sizes.items() if size <= 200}
        rest = [k for k in sizes if k not in keep]
        budget = max(200, limit - sum(sizes[k] for k in keep))
        quota = max(200, budget // max(1, len(rest)))
        while True:
            fits = [k for k in rest if sizes[k] <= quota]
            if not fits:
                break
            keep.update(fits)
            rest = [k for k in rest if k not in keep]
            budget = max(200, budget - sum(sizes[k] for k in fits))
            quota = max(200, budget // max(1, len(rest)))
        clipped = {k: (v if k in keep else _clip_payload(v, quota)) for k, v in value.items()}
    elif isinstance(value, list):
        clipped = _clip_list(value, limit)
    else:
        return _truncate_text(_dumps(value), limit)
    if len(_dumps(clipped)) > int(limit * 1.2):
        return _truncate_text(_dumps(value), limit)
    return clipped


def _clip_list(items: List[Any], limit: int) -> List[Any]:
    """ott6: Keep whole leading list items within about `limit` chars and mark how many were dropped.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    out: List[Any] = []
    used = 30
    for idx, item in enumerate(items):
        size = len(_dumps(item))
        if out and used + size > limit:
            out.append(f"...[{len(items) - idx} more items dropped]")
            break
        out.append(item if size <= limit - used else _clip_payload(item, max(200, limit - used)))
        used += size + 2
    return out


def _fit_prior_steps(recent: List[Dict[str, Any]], max_total_chars: int) -> List[Dict[str, Any]]:
    """ott6: Copy of the latest trace steps whose previews together fit the context budget.
    The oldest tool outputs are replaced by a short note first, so the most recent
    evidence is always replayed in full. Used by the single-turn `prior_steps` block.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    out = [dict(entry) for entry in recent]
    with_preview = [i for i, entry in enumerate(out) if isinstance(entry.get("output_preview"), str)]
    total = sum(len(out[i]["output_preview"]) for i in with_preview)
    pos = 0
    while total > max_total_chars and pos < len(with_preview) - 1:
        i = with_preview[pos]
        old = out[i]["output_preview"]
        out[i]["output_preview"] = f"[dropped {len(old)} chars to fit the investigation context budget]"
        total += len(out[i]["output_preview"]) - len(old)
        pos += 1
    return out


class ConversationHistory:
    """ott6: Multi-turn message log for one investigation round.

    Holds the alternating turns of a round without the system message: each
    `assistant` turn is the solver's JSON action and each `user` turn is the tool
    result or budget notice it got back. `snapshot()` returns what may be replayed
    before the next step under the context budget, dropping whole oldest turns
    first; `pending_user` is the current step's own user message.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""

    def __init__(self, max_total_chars: Optional[int] = None, env: Optional[Mapping[str, str]] = None) -> None:
        self.max_total_chars = int(max_total_chars if max_total_chars is not None else context_chars(env))
        self.messages: List[Dict[str, str]] = []
        self.pending_user: str = ""

    def add_assistant(self, reply: Dict[str, Any]) -> None:
        """ott6: Record the solver's action for this step.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        self.messages.append({"role": "assistant", "content": json.dumps(reply, ensure_ascii=False)})
        self.pending_user = ""

    def add_user(self, content: str) -> None:
        """ott6: Record what the solver gets back for this step; it becomes the next step's user message.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        self.messages.append({"role": "user", "content": content})
        self.pending_user = content

    def snapshot(self) -> Tuple[List[Dict[str, str]], int]:
        """ott6: Return `(earlier_turns, omitted_turns)` for the next step, excluding that step's own user message.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        earlier = self.messages[:-1] if self.pending_user else list(self.messages)
        start = 0
        omitted = 0
        while start + 1 < len(earlier) and sum(len(m["content"]) for m in earlier[start:]) > self.max_total_chars:
            start += 2
            omitted += 1
        return [dict(m) for m in earlier[start:]], omitted


def _tool_turn_text(
    step_idx: int,
    trace_entry: Dict[str, Any],
    result: Any,
    *,
    budget: InvestigationBudget,
    allowed_steps: int,
    allowed_sec: float,
    elapsed: float,
) -> str:
    """ott6: The user message that hands one tool result back to the solver in multi-turn mode.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    body = json.dumps(
        {
            "tool": trace_entry.get("tool"),
            "args": trace_entry.get("args"),
            "ok": bool(trace_entry.get("ok")),
            "novel_info": bool(trace_entry.get("novel_info")),
            "result": result,
        },
        ensure_ascii=False,
    )
    return (
        f"## Result of your step-{step_idx} tool call\n```json\n{body}\n```\n"
        f"Budget now: step {step_idx} done, soft limit {allowed_steps} steps / {allowed_sec:.0f}s, "
        f"hard cap {budget.hard_steps} steps / {budget.hard_sec:.0f}s, elapsed {elapsed:.1f}s."
    )


def _budget_turn_text(
    step_idx: int,
    *,
    granted: bool,
    reason: str,
    allowed_steps: int,
    allowed_sec: float,
    budget: InvestigationBudget,
    elapsed: float,
) -> str:
    """ott6: The user message that reports an `extend_budget` decision to the solver in multi-turn mode.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    limits = (
        f"soft limit {allowed_steps} steps / {allowed_sec:.0f}s, "
        f"hard cap {budget.hard_steps} steps / {budget.hard_sec:.0f}s"
    )
    if granted:
        return (
            f"## Budget extended after your step-{step_idx} request\n"
            f"Reason accepted: {reason[:300]}\nBudget now: {limits}, elapsed {elapsed:.1f}s."
        )
    return (
        f"## Budget extension refused after your step-{step_idx} request\n"
        f"Why: {reason[:300] or 'the request gave no justification or new clue'}\n"
        f"Budget unchanged: {limits}, elapsed {elapsed:.1f}s."
    )


class TaskNotesManager:
    """Persistent structured cross-round research notebook (`TASK_NOTES.md` + `task_notes.json`)."""

    def __init__(self, run_root: pathlib.Path) -> None:
        self.run_root = pathlib.Path(run_root)
        self.json_path = self.run_root / "task_notes.json"
        self.md_path = self.run_root / "TASK_NOTES.md"
        self._data = self._load()

    def _load(self) -> Dict[str, Any]:
        if self.json_path.is_file():
            try:
                obj = json.loads(self.json_path.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
        return {
            "confirmed_facts": [],
            "falsified_hypotheses": [],
            "open_clues": [],
            "round_journal": [],
        }

    def add_fact(self, fact: str, round_num: int = 0) -> None:
        s = (fact or "").strip()
        if s and s not in self._data["confirmed_facts"]:
            self._data["confirmed_facts"].append(s)
            self._save()

    def add_falsified(self, hypothesis: str, reason: str, round_num: int = 0) -> None:
        entry = {"round": int(round_num), "hypothesis": (hypothesis or "").strip(), "reason": (reason or "").strip()}
        if entry["hypothesis"]:
            self._data["falsified_hypotheses"].append(entry)
            self._save()

    def update_open_clues(self, clues: Sequence[str]) -> None:
        cleaned = []
        for c in clues:
            cs = str(c or "").strip()
            if cs and cs not in cleaned:
                cleaned.append(cs)
        self._data["open_clues"] = cleaned[:12]
        self._save()

    def record_round_outcome(
        self,
        *,
        round_num: int,
        outcome_class: str,
        hypothesis: str,
        result_summary: str,
        next_clues: Optional[Sequence[str]] = None,
    ) -> None:
        self._data["round_journal"].append(
            {
                "round": int(round_num),
                "outcome_class": outcome_class,
                "hypothesis": (hypothesis or "").strip()[:300],
                "result": (result_summary or "").strip()[:400],
            }
        )
        if outcome_class == "CANDIDATE_ADOPTED":
            self.add_fact(f"[R{round_num} Adopted] {hypothesis} -> {result_summary}", round_num)
        elif outcome_class == "CANDIDATE_REJECTED":
            self.add_falsified(hypothesis, result_summary, round_num)
        if next_clues is not None:
            self.update_open_clues(next_clues)
        else:
            self._save()

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._data)

    def render_markdown(self, max_items: int = 12) -> str:
        lines = ["# RedRSI-Serve Persistent Task Notes", ""]
        lines.append("## 1. Confirmed Runtime & Code Facts")
        facts = self._data.get("confirmed_facts") or []
        if facts:
            for f in facts[-max_items:]:
                lines.append(f"- {f}")
        else:
            lines.append("- *(None recorded yet)*")
        lines.append("")
        lines.append("## 2. Falsified Hypotheses (Do Not Repeat Under Same Preconditions)")
        falsified = self._data.get("falsified_hypotheses") or []
        if falsified:
            for item in falsified[-max_items:]:
                lines.append(f"- **[R{item.get('round', '?')}]** {item.get('hypothesis')} — *Why failed*: {item.get('reason')}")
        else:
            lines.append("- *(None recorded yet)*")
        lines.append("")
        lines.append("## 3. Active Open Clues to Verify")
        clues = self._data.get("open_clues") or []
        if clues:
            for c in clues[:max_items]:
                lines.append(f"- [ ] {c}")
        else:
            lines.append("- *(No pending clues)*")
        lines.append("")
        return "\n".join(lines)

    def _save(self) -> None:
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        self.md_path.write_text(self.render_markdown(), encoding="utf-8")


class InvestigationToolbox:
    """Strictly read-only + bounded micro-probe toolbelt exposed to the Investigative Agent."""

    ALLOWED_TOOLS = (
        "read_file_range",
        "read_diagnostic",
        "search_codebase",
        "inspect_runtime_state",
        "check_python_syntax",
        "request_micro_probe",
        "extend_budget",
    )
    TOOL_ARGUMENTS = {
        "read_file_range": {"path":"engine-relative file (aliases file/file_path)","start_line":1,"end_line":120},
        "search_codebase": {"pattern":"regex or literal (alias query)","file_glob":"*.py (alias glob)","max_results":25},
        "inspect_runtime_state": {"aspect":"all or a supplied runtime field"},
        "check_python_syntax": {"code":"Python source"},
        "read_diagnostic": {"name":"registered diagnostic name","start_line":1,"count":100},
        "request_micro_probe": {"probe_kind":"operator_compare or latency_breakdown"},
    }

    def __init__(
        self,
        *,
        engine_dir: pathlib.Path,
        runtime_snapshot: Dict[str, Any],
        micro_probe_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        diagnostic_files: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.engine_dir = pathlib.Path(engine_dir).resolve()
        self.runtime_snapshot = dict(runtime_snapshot or {})
        self.micro_probe_fn = micro_probe_fn
        self.diagnostic_files = dict(diagnostic_files or {})

    def _safe_resolve(self, rel_path: str) -> pathlib.Path:
        clean = pathlib.Path((rel_path or "").strip())
        candidate = (clean if clean.is_absolute() else self.engine_dir / clean).resolve()
        if self.engine_dir not in candidate.parents and candidate != self.engine_dir:
            raise ValueError(f"Path traversal blocked outside workspace: {rel_path!r}")
        return candidate

    def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        """Execute a read-only / bounded tool and return `(result_dict, produced_new_evidence)`."""
        if tool_name == 'read_diagnostic':
            import itertools
            name=str(args.get('name') or '')
            if name not in self.diagnostic_files:
                return {'ok':False,'error':'Choose a registered diagnostic name','available':list(self.diagnostic_files)},False
            path=pathlib.Path(self.diagnostic_files[name])
            start=max(1,int(args.get('start_line') or 1));count=min(200,max(1,int(args.get('count') or 100)))
            with path.open(errors='replace') as handle:
                lines=[f'{index}: {line.rstrip()}' for index,line in enumerate(itertools.islice(handle,start-1,start-1+count),start)]
            return {'ok':True,'name':name,'start_line':start,'content':'\n'.join(lines)},bool(lines)
        if tool_name == "read_file_range":
            rel = str(args.get("path") or args.get("file") or args.get("file_path") or "")
            start = max(1, int(args.get("start_line") or 1))
            requested_end = args.get("end_line") or (start + max(1, int(args.get("count") or 91)) - 1)
            end = max(start, min(start + 160, int(requested_end)))
            fpath = self._safe_resolve(rel)
            if not fpath.is_file():
                return {"ok": False, "error": f"File not found: {rel}"}, False
            all_lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
            snippet = [
                f"{ln_no}: {all_lines[ln_no - 1]}"
                for ln_no in range(start, min(len(all_lines), end) + 1)
            ]
            return {
                "ok": True,
                "path": rel,
                "total_lines": len(all_lines),
                "range": [start, min(len(all_lines), end)],
                "content": "\n".join(snippet),
            }, bool(snippet)

        if tool_name == "search_codebase":
            pattern = str(args.get("pattern") or args.get("query") or "").strip()
            file_glob = str(args.get("file_glob") or args.get("glob") or "*.py").strip()
            if not pattern:
                return {"ok":False,"matches":[],"error":"Supply pattern (or query); engine_dir is already bound by the controller",
                        "arguments":self.TOOL_ARGUMENTS['search_codebase']},False
            if not self.engine_dir.is_dir():
                return {"ok":False,"matches":[],"error":"Controller-bound engine directory is unavailable"},False
            if pathlib.Path(file_glob).is_absolute() or '..' in pathlib.Path(file_glob).parts:
                return {"ok":False,"matches":[],"error":"file_glob must stay inside the engine workspace"},False
            limit=min(100,max(1,int(args.get('max_results') or 25)))
            matches: List[Dict[str, Any]] = []
            try:
                rx = re.compile(pattern)
            except re.error:
                rx = re.compile(re.escape(pattern))
            paths=sorted(self.engine_dir.rglob(file_glob),key=lambda p:(
                any(part in {'test','tests','examples','benchmarks'} for part in p.relative_to(self.engine_dir).parts),str(p)))
            for p in paths:
                if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
                    continue
                if self.engine_dir not in p.resolve().parents or p.stat().st_size>2*1024*1024:
                    continue
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                for idx, ln in enumerate(txt.splitlines(), 1):
                    if rx.search(ln):
                        matches.append(
                            {
                                "file": str(p.relative_to(self.engine_dir)),
                                "line": idx,
                                "text": ln.strip()[:200],
                            }
                        )
                        if len(matches) >= limit:
                            break
                if len(matches) >= limit:
                    break
            return {"ok": True, "pattern": pattern, "file_glob":file_glob,"max_results":limit,
                    "match_count": len(matches), "matches": matches,
                    "scope":"engine-bound files up to2MiB; production source ordered before tests/examples"}, bool(matches)

        if tool_name == "inspect_runtime_state":
            aspect = str(args.get("aspect") or "all").strip().lower()
            if aspect in self.runtime_snapshot:
                val = self.runtime_snapshot[aspect]
                return {"ok": True, "aspect": aspect, "data": val}, bool(val)
            return {"ok": True, "aspect": "all", "data": self.runtime_snapshot}, bool(self.runtime_snapshot)

        if tool_name == "check_python_syntax":
            code = str(args.get("code") or "")
            if not code.strip():
                return {"ok": False, "error": "Empty code snippet"}, False
            try:
                ast.parse(code)
                return {"ok": True, "syntax_valid": True}, True
            except SyntaxError as sexc:
                return {"ok": False, "syntax_valid": False, "error": f"Line {sexc.lineno}: {sexc.msg}"}, True

        if tool_name == "request_micro_probe":
            if self.micro_probe_fn is None:
                return {"ok": False, "error": "Micro-probe runner unavailable in current context"}, False
            spec = {
                "probe_kind": str(args.get("probe_kind") or "latency_breakdown"),
                "description": str(args.get("description") or "")[:240],
                "target": str(args.get("target") or ""),
            }
            for key in ('reference_module','reference_symbol','candidate_source','arguments','keyword_arguments',
                        'seed','graph_calls_per_replay','replays','repeats','input_origin'):
                if key in args:spec[key]=args[key]
            res = self.micro_probe_fn(spec)
            return {"ok": bool(res.get("ok", True)), "probe_result": res}, bool(res)

        return {"ok": False, "error": f"Disallowed or unknown tool: {tool_name!r}"}, False


class InvestigatorBackend(Protocol):
    """Protocol for pluggable investigative coding agents."""

    def investigate(
        self,
        *,
        round_num: int,
        toolbox: InvestigationToolbox,
        task_notes: TaskNotesManager,
        context: Dict[str, Any],
        budget: InvestigationBudget,
        out_dir: pathlib.Path,
    ) -> Dict[str, Any]: ...


class NativeReActInvestigator:
    """Built-in multi-step investigative loop over any JSON-capable `step_runner_fn`.

    Enforces:
    - Soft budget `5 steps / 45s`, extendable via `extend_budget(reason)` up to `15 steps / 180s`
    - Immediate auto-stop after `2` consecutive zero-new-information steps
    - Explicit `INSUFFICIENT_EVIDENCE` support when runtime evidence cannot yet justify a patch
    - With a `ConversationHistory`, earlier steps are replayed to the `step_runner_fn`
      as real assistant/user turns (`step_ctx["conversation"]` + `step_ctx["turn_prompt"]`)
      and the single-turn `prior_steps` block is omitted
    """

    def __init__(
        self,
        step_runner_fn: Callable[[str, str, Dict[str, Any], pathlib.Path], Tuple[Dict[str, Any], Dict[str, int]]],
        *,
        conversation: Optional[ConversationHistory] = None,
    ) -> None:
        # ott6: `conversation` turns on multi-turn replay; without it the loop behaves exactly as before.
        # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
        self.step_runner_fn = step_runner_fn
        self.conversation = conversation

    def investigate(
        self,
        *,
        round_num: int,
        toolbox: InvestigationToolbox,
        task_notes: TaskNotesManager,
        context: Dict[str, Any],
        budget: InvestigationBudget,
        out_dir: pathlib.Path,
    ) -> Dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        allowed_steps = budget.soft_steps
        allowed_sec = budget.soft_sec
        seen_digests = set()
        zero_info_streak = 0
        new_info_since_ext = 0
        steps_trace: List[Dict[str, Any]] = []
        usage_total = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
        stop_reason = "completed"
        final_decision: Optional[Dict[str, Any]] = None

        step_idx = 0
        while step_idx < allowed_steps:
            elapsed = time.monotonic() - t0
            if elapsed >= allowed_sec or elapsed >= budget.hard_sec:
                stop_reason = "time_budget_reached"
                break

            step_idx += 1
            step_ctx = {
                "round": round_num,
                "step": step_idx,
                "budget": {
                    "current_step": step_idx,
                    "soft_limit_steps": allowed_steps,
                    "hard_limit_steps": budget.hard_steps,
                    "elapsed_sec": round(elapsed, 2),
                    "allowed_sec": round(allowed_sec, 1),
                    "hard_cap_sec": round(budget.hard_sec, 1),
                },
                "allowed_tools": list(InvestigationToolbox.ALLOWED_TOOLS),
                "tool_arguments": InvestigationToolbox.TOOL_ARGUMENTS,
                "task_notes_md": task_notes.render_markdown(max_items=8),
            }
            if self.conversation is None:
                # ott6: Single-turn mode keeps the `prior_steps` block, sized by `REDRSI_INV_PRIOR_STEPS` / `REDRSI_INV_CONTEXT_CHARS`.
                # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
                step_ctx["prior_steps"] = _fit_prior_steps(
                    steps_trace[-prior_steps_window():], context_chars()
                )
            step_ctx["runtime_overview"] = context
            if self.conversation is not None:
                # ott6: Multi-turn mode replays earlier turns as real assistant/user messages instead of `prior_steps`.
                # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
                earlier, omitted_turns = self.conversation.snapshot()
                step_ctx["conversation"] = earlier
                step_ctx["conversation_omitted_turns"] = omitted_turns
                step_ctx["turn_prompt"] = self.conversation.pending_user
            prompt = (
                "You are RedRSI-Serve's Bounded Investigative Coding Agent. "
                "Never guess blindly: inspect actual code/config/waterfall first. "
                "Return JSON with `action` in ['tool', 'extend_budget', 'propose_candidate', 'insufficient_evidence']."
            )
            reply, usage = self.step_runner_fn(f"investigate_s{step_idx:02d}", prompt, step_ctx, out_dir)
            for uk in usage_total:
                usage_total[uk] += int((usage or {}).get(uk, 0) or 0)
            if self.conversation is not None:
                # ott6: The solver's action becomes this step's assistant turn.
                # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
                self.conversation.add_assistant(dict(reply or {}))

            action = str((reply or {}).get("action") or "").strip().lower()
            if action in ("propose_candidate", "insufficient_evidence"):
                final_decision = dict(reply)
                stop_reason = action
                steps_trace.append({"step": step_idx, "action": action, "summary": reply.get("summary") or reply.get("reason") or ""})
                break

            if action == "extend_budget":
                reason = str(reply.get("reason") or reply.get("verify_next") or "").strip()
                can_extend = (
                    len(reason) >= 10
                    and new_info_since_ext >= 1
                    and allowed_steps < budget.hard_steps
                    and allowed_sec < budget.hard_sec
                )
                if can_extend:
                    allowed_steps = min(budget.hard_steps, allowed_steps + EXTENSION_INCREMENT_STEPS)
                    allowed_sec = min(budget.hard_sec, allowed_sec + EXTENSION_INCREMENT_SEC)
                    new_info_since_ext = 0
                    steps_trace.append(
                        {
                            "step": step_idx,
                            "action": "extend_budget",
                            "granted": True,
                            "new_limit_steps": allowed_steps,
                            "new_limit_sec": allowed_sec,
                            "reason": reason,
                        }
                    )
                    if self.conversation is not None:
                        # ott6: Tell the solver the budget really grew; in multi-turn mode this is the next user message.
                        # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
                        self.conversation.add_user(
                            _budget_turn_text(
                                step_idx,
                                granted=True,
                                reason=reason,
                                allowed_steps=allowed_steps,
                                allowed_sec=allowed_sec,
                                budget=budget,
                                elapsed=time.monotonic() - t0,
                            )
                        )
                else:
                    zero_info_streak += 1
                    steps_trace.append(
                        {
                            "step": step_idx,
                            "action": "extend_budget",
                            "granted": False,
                            "reason": reason or "missing_justification_or_new_clue",
                        }
                    )
                    if self.conversation is not None:
                        # ott6: A refused extension is reported back to the solver the same way.
                        # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
                        self.conversation.add_user(
                            _budget_turn_text(
                                step_idx,
                                granted=False,
                                reason=reason or "missing_justification_or_new_clue",
                                allowed_steps=allowed_steps,
                                allowed_sec=allowed_sec,
                                budget=budget,
                                elapsed=time.monotonic() - t0,
                            )
                        )
                    if zero_info_streak >= budget.max_zero_info_streak:
                        stop_reason = "zero_new_info_auto_stop"
                        break
                continue

            # Default: tool invocation
            tool_name = str(reply.get("tool") or "").strip()
            tool_args = reply.get("args") if isinstance(reply.get("args"), dict) else {}
            call_sig = hashlib.sha256(
                f"{tool_name}:{json.dumps(tool_args, sort_keys=True, ensure_ascii=False)}".encode("utf-8")
            ).hexdigest()[:16]
            tool_out, has_evidence = toolbox.execute_tool(tool_name, tool_args)
            res_sig = hashlib.sha256(
                json.dumps(tool_out, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            combined_sig = f"{call_sig}:{res_sig}"

            is_novel = bool(has_evidence and combined_sig not in seen_digests)
            seen_digests.add(combined_sig)
            if is_novel:
                zero_info_streak = 0
                new_info_since_ext += 1
            else:
                zero_info_streak += 1

            # ott6: attach the full tool output to the active round's conversation turn.
            # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
            try:
                _conv = _current_conv_recorder()
                if _conv is not None:
                    _conv.record_tool(
                        step=step_idx,
                        tool=tool_name,
                        args=tool_args,
                        ok=bool(tool_out.get("ok")),
                        novel_info=is_novel,
                        output=tool_out,
                    )
            except Exception:
                pass

            # ott6: One tool result is replayed to the solver up to `REDRSI_INV_STEP_CHARS` (was a fixed 600 chars).
            # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
            clipped_result = _clip_payload(tool_out, step_preview_chars())
            trace_entry = {
                "step": step_idx,
                "action": "tool",
                "tool": tool_name,
                "args": tool_args,
                "ok": bool(tool_out.get("ok")),
                "novel_info": is_novel,
                "output_preview": _dumps(clipped_result),
            }
            steps_trace.append(trace_entry)
            if self.conversation is not None:
                # ott6: In multi-turn mode the clipped result is this step's user turn.
                # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
                self.conversation.add_user(
                    _tool_turn_text(
                        step_idx,
                        trace_entry,
                        clipped_result,
                        budget=budget,
                        allowed_steps=allowed_steps,
                        allowed_sec=allowed_sec,
                        elapsed=time.monotonic() - t0,
                    )
                )
            if zero_info_streak >= budget.max_zero_info_streak:
                stop_reason = "zero_new_info_auto_stop"
                break

        wall_s = round(time.monotonic() - t0, 3)
        if final_decision is None:
            final_decision = {
                "action": "insufficient_evidence",
                "reason": f"Investigation stopped ({stop_reason}) after {len(steps_trace)} steps without conclusive candidate",
                "required_probe": "collect_request_trace_waterfall",
            }

        if isinstance(final_decision.get("open_clues"), list):
            task_notes.update_open_clues(final_decision["open_clues"])

        report = {
            "round": round_num,
            "status": str(final_decision.get("action") or "insufficient_evidence"),
            "stop_reason": stop_reason,
            "steps_used": len(steps_trace),
            "allowed_steps_final": allowed_steps,
            "wall_sec": wall_s,
            "usage": usage_total,
            "decision": final_decision,
            "steps_trace": steps_trace,
        }
        (out_dir / "investigation_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return report


class ExternalCLIInvestigator:
    """Optional external Coding Agent CLI backend (`codex` or `claude`) in strict read-only mode."""

    def __init__(self, cli_binary: str = "codex") -> None:
        self.cli_binary = cli_binary.strip() or "codex"

    def is_available(self) -> bool:
        return shutil.which(self.cli_binary) is not None

    def investigate(
        self,
        *,
        round_num: int,
        toolbox: InvestigationToolbox,
        task_notes: TaskNotesManager,
        context: Dict[str, Any],
        budget: InvestigationBudget,
        out_dir: pathlib.Path,
    ) -> Dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        if not self.is_available():
            return {
                "round": round_num,
                "status": "insufficient_evidence",
                "stop_reason": "cli_unavailable",
                "steps_used": 0,
                "wall_sec": 0.0,
                "usage": {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0},
                "decision": {
                    "action": "insufficient_evidence",
                    "reason": f"External CLI {self.cli_binary!r} is not installed in PATH",
                },
                "steps_trace": [],
            }
        prompt_file = out_dir / "cli_investigation_prompt.md"
        prompt_file.write_text(
            f"# RedRSI-Serve Read-Only Investigation (Round {round_num})\n\n"
            f"Do NOT modify files or restart processes. Inspect `{toolbox.engine_dir}` and output a JSON block.\n\n"
            f"{task_notes.render_markdown(max_items=8)}\n\n"
            f"## Runtime Overview\n```json\n{json.dumps(context, ensure_ascii=False, indent=2)[:8000]}\n```\n",
            encoding="utf-8",
        )
        t0 = time.monotonic()
        timeout_s = min(float(budget.hard_sec), max(15.0, float(budget.soft_sec) * 2.0))
        cmd = (
            [self.cli_binary, "exec", "--sandbox", "read-only", prompt_file.read_text(encoding="utf-8")]
            if "codex" in self.cli_binary
            else [self.cli_binary, "-p", prompt_file.read_text(encoding="utf-8")]
        )
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(toolbox.engine_dir),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            wall_s = round(time.monotonic() - t0, 3)
            raw = (proc.stdout or "").strip()
            s_i, e_i = raw.find("{"), raw.rfind("}")
            parsed = json.loads(raw[s_i : e_i + 1]) if (s_i != -1 and e_i > s_i) else {
                "action": "insufficient_evidence",
                "reason": f"CLI exited {proc.returncode} without JSON decision",
            }
            return {
                "round": round_num,
                "status": str(parsed.get("action") or "insufficient_evidence"),
                "stop_reason": "cli_completed",
                "steps_used": 1,
                "wall_sec": wall_s,
                "usage": {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0},
                "decision": parsed,
                "steps_trace": [{"step": 1, "action": "external_cli", "cli": self.cli_binary, "rc": proc.returncode}],
            }
        except subprocess.TimeoutExpired:
            return {
                "round": round_num,
                "status": "insufficient_evidence",
                "stop_reason": "time_budget_reached",
                "steps_used": 1,
                "wall_sec": round(time.monotonic() - t0, 3),
                "usage": {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0},
                "decision": {"action": "insufficient_evidence", "reason": f"{self.cli_binary} timed out at {timeout_s}s"},
                "steps_trace": [],
            }
