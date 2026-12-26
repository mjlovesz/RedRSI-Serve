"""Zero-Dependency OpenAI-Compatible Solver LLM Client and JSON Proposal Extractor."""

from __future__ import annotations

import json
import os
import pathlib
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any, Dict, List, Optional, Tuple

from redrsi_serve.board import SharedOptimizationBoard

# ott6: Harness-level conversation capture hook — 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
try:
    from redrsi_serve.analyze_conversation import record_llm_attempt as _record_llm_attempt
except Exception:  # pragma: no cover - capture hook must never block LLM calls
    def _record_llm_attempt(**kwargs: Any) -> None:  # ott6: no-op fallback when capture module is unavailable.
        # 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
        return None


# ---------------------------------------------------------------------------
# Internal LLM Client (Reads `.orsi.env` or `ORSI_LLM_*` / `OPENAI_*` env)
# ---------------------------------------------------------------------------

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_ENV_OPENER = urllib.request.build_opener()


def load_dotenv_if_present(search_dirs: Optional[List[pathlib.Path]] = None) -> None:
    dirs = search_dirs or [pathlib.Path.cwd(), pathlib.Path(__file__).resolve().parents[2]]
    for d in dirs:
        for env_name in (".redrsi.env", ".env"):
            env_fp = d / env_name
            if env_fp.is_file():
                break
        else:
            continue
        if not env_fp.is_file():
            continue
        for raw in env_fp.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("'").strip('"')
            if k and k not in os.environ:
                os.environ[k] = v


def _is_private_or_local_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return (
        host in ("localhost", "127.0.0.1", "::1")
        or host.startswith("10.")
        or host.startswith("192.168.")
        or host.startswith("172.")
        or host.endswith(".internal")
        or host.endswith(".local")
    )


def _build_chat_messages(
    system_prompt: str,
    user_prompt: str,
    history: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, str]]:
    """ott6: Request messages for one solver call: system, earlier turns, then this turn's user prompt.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in history or []:
        if not isinstance(turn, dict):
            continue
        content = str(turn.get("content") or "").strip()
        role = str(turn.get("role") or "user").strip().lower()
        if content and role in ("user", "assistant"):
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_prompt})
    return messages


class OpenAICompatibleLLMClient:
    """Zero-dependency OpenAI-compatible client with live server load & client speed telemetry."""

    def __init__(
        self,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        load_dotenv_if_present()
        self.api_base = (
            api_base
            or (os.environ.get("REDRSI_LLM_API_BASE") or os.environ.get("OPENAI_BASE_URL") or os.environ.get("ORSI_LLM_API_BASE"))
            or os.environ.get("OPENAI_BASE_URL")
            or os.environ.get("OPENAI_API_BASE")
            or ""
        ).rstrip("/")
        self.api_key = (
            api_key
            or (os.environ.get("REDRSI_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or os.environ.get("ORSI_LLM_API_KEY"))
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        )
        self._use_direct = _is_private_or_local_url(self.api_base)
        explicit_model = (
            model
            or (os.environ.get("REDRSI_LLM_MODEL") or os.environ.get("OPENAI_MODEL") or os.environ.get("ORSI_LLM_MODEL"))
            or os.environ.get("OPEN_RSI_LLM_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or ""
        ).strip()
        if not explicit_model and self.api_base:
            try:
                req = urllib.request.Request(
                    f"{self.api_base}/models",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if self._use_direct else urllib.request.build_opener()
                with opener.open(req, timeout=1.5) as resp:
                    m_data = json.loads(resp.read().decode("utf-8", errors="ignore")).get("data") or []
                    if m_data and isinstance(m_data[0], dict) and m_data[0].get("id"):
                        explicit_model = str(m_data[0]["id"])
            except Exception:
                pass
        self.model = explicit_model or "deepseek-chat"
        if not self.api_base:
            raise RuntimeError(
                "Missing LLM API endpoint! Set `OPENAI_BASE_URL` and `OPENAI_MODEL` (or `REDRSI_LLM_API_BASE` / `REDRSI_LLM_MODEL`) in `.redrsi.env` or environment."
            )
        self._stats_lock = threading.Lock()
        self._llm_sem = threading.BoundedSemaphore(max(2, int(os.environ.get("ORSI_LLM_CONCURRENCY", "6"))))
        self.total_calls = 0
        self.reported_usage_calls = 0
        self.reported_prompt_tokens = 0
        self.reported_completion_tokens = 0
        self.per_agent_usage: Dict[str, Dict[str, int]] = {}
        self._tok_s_sum = 0.0

    def chat_json_with_stats(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.35,
        timeout: float = 180.0,
        *,
        max_tokens: int = 8192,
        reasoning_effort: str = "medium",
        agent_id: str = "",
        board: Optional[SharedOptimizationBoard] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Any], float, float]:
        import hashlib
        # Reasoning models (e.g. DeepSeek-V4.1-Flash) spend the entire
        # completion budget inside <think> when reasoning_effort is sent, so
        # the JSON decision is never emitted (finish_reason=length,
        # reasoning_tokens == completion_tokens). Measured on the live solver:
        # reasoning_effort=low/medium -> truncated/no candidate; with thinking
        # disabled -> immediate valid JSON, finish_reason=stop. Default to a
        # non-thinking JSON decision; allow explicit opt-in via env for models
        # that need reasoning. `reasoning_effort` is kept in the signature for
        # call-site compatibility but is not forwarded by default.
        disable_thinking = (
            not getattr(self, "_provider_rejects_chat_template_kwargs", False)
            and os.environ.get("REDRSI_LLM_DISABLE_THINKING", "1").strip().lower() not in ("0", "false", "no")
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": _build_chat_messages(system_prompt, user_prompt, history),
            "temperature": temperature, "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        if disable_thinking:
            payload["chat_template_kwargs"] = {"thinking": False}
        elif reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        opener = _DIRECT_OPENER if self._use_direct else _ENV_OPENER
        t0 = time.monotonic()
        total_completion = 0
        last_error = ""
        # ott6: per-call token used to group retry attempts into one conversation turn.
        # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
        call_id = f"{time.time_ns()}-{uuid.uuid4().hex[:8]}"
        for retry in range(3):
            req = urllib.request.Request(f"{self.api_base}/chat/completions", data=json.dumps(payload).encode(),
                headers={"Content-Type":"application/json", "Authorization":f"Bearer {self.api_key}"})
            try:
                with self._llm_sem:
                    with opener.open(req, timeout=timeout) as response:
                        body = json.loads(response.read().decode())
            except urllib.error.HTTPError as exc:
                if exc.code != 400:
                    # ott6: capture failed non-400 HTTP attempt in the active conversation turn.
                    _record_llm_attempt(
                        call_id=call_id, attempt=retry + 1,
                        messages=json.loads(json.dumps(payload["messages"], ensure_ascii=False)),
                        error=f"HTTP {exc.code}: {str(exc.read().decode(errors='replace'))[:400]}",
                        accepted=False, elapsed_s=round(max(.05, time.monotonic()-t0), 3),
                        system_prompt=system_prompt, user_prompt=user_prompt,
                    )
                    raise
                details = exc.read().decode(errors="replace")
                if "chat_template_kwargs" in payload:
                    payload.pop("chat_template_kwargs")
                    self._provider_rejects_chat_template_kwargs = True
                elif "reasoning_effort" in details and "reasoning_effort" in payload:
                    payload.pop("reasoning_effort")
                elif "response_format" in payload:
                    payload.pop("response_format")
                else:
                    raise
                last_error = "Provider rejected an optional formatting/reasoning parameter"
                # ott6: capture the 400 parameter-downgrade attempt in the conversation turn.
                _record_llm_attempt(
                    call_id=call_id, attempt=retry + 1,
                    messages=json.loads(json.dumps(payload["messages"], ensure_ascii=False)),
                    error=f"HTTP 400: {details[:400]}", accepted=False,
                    elapsed_s=round(max(.05, time.monotonic()-t0), 3),
                    system_prompt=system_prompt, user_prompt=user_prompt,
                )
                continue
            choice = body["choices"][0]
            msg_obj = choice.get("message") or {}
            content = str(msg_obj.get("content") or "")
            # ott6: keep reasoning content when the provider emits it (part of the raw reply).
            reasoning_content = str(msg_obj.get("reasoning_content") or "")
            usage = body.get("usage") or {}
            completion = int(usage.get("completion_tokens") or 0)
            total_completion += completion
            elapsed = max(.05, time.monotonic()-t0)
            with self._stats_lock:
                self.total_calls += 1
                self._tok_s_sum += completion/elapsed if completion else 0
                if usage:
                    p_toks = int(usage.get("prompt_tokens") or 0)
                    self.reported_usage_calls += 1
                    self.reported_prompt_tokens += p_toks
                    self.reported_completion_tokens += completion
                    if agent_id:
                        ag_u = self.per_agent_usage.setdefault(agent_id, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0})
                        ag_u["calls"] += 1
                        ag_u["prompt_tokens"] += p_toks
                        ag_u["completion_tokens"] += completion
            if usage and agent_id and board is not None:
                board.record_agent_token_usage(agent_id, int(usage.get("prompt_tokens") or 0), completion)
            audit = {"ts":time.time(), "agent_id":agent_id, "retry":retry, "finish_reason":choice.get("finish_reason"),
                     "max_tokens":payload["max_tokens"], "reasoning_effort":payload.get("reasoning_effort"), "usage":usage,
                     "history_messages":len(history or []),
                     "prompt_sha256":hashlib.sha256((system_prompt+user_prompt).encode()).hexdigest()}
            try:
                if choice.get("finish_reason") in ("length", "max_tokens"):
                    raise ValueError("Completion was truncated; no candidate may be extracted")
                obj = _extract_json_dict(content)
                if any(str(obj.get(k, "")).strip() in ("...", "…") for k in ("action", "summary", "target_scope")):
                    raise ValueError("Response copied placeholder schema instead of a decision")
                audit["accepted_response"] = True
                audit_dir = getattr(self, "audit_dir", None)
                if audit_dir:
                    audit_dir.mkdir(parents=True, exist_ok=True)
                    (audit_dir/f"{time.time_ns()}-{uuid.uuid4().hex[:6]}.json").write_text(json.dumps(audit))
                # ott6: capture accepted attempt (actual messages sent + raw reply) for the round conversation.
                _record_llm_attempt(
                    call_id=call_id, attempt=retry + 1,
                    messages=json.loads(json.dumps(payload["messages"], ensure_ascii=False)),
                    raw_content=content, reasoning_content=reasoning_content,
                    finish_reason=str(choice.get("finish_reason") or ""), usage=usage,
                    error="", accepted=True, elapsed_s=round(elapsed, 2),
                    tok_s=round(total_completion/elapsed, 1), parsed_reply=obj,
                    system_prompt=system_prompt, user_prompt=user_prompt,
                )
                return obj, round(elapsed,2), round(total_completion/elapsed,1)
            except ValueError as exc:
                last_error = str(exc)
                audit.update(accepted_response=False, error=last_error)
                audit_dir = getattr(self, "audit_dir", None)
                # ott6: capture rejected attempt (truncated/placeholder reply) before retrying.
                _record_llm_attempt(
                    call_id=call_id, attempt=retry + 1,
                    messages=json.loads(json.dumps(payload["messages"], ensure_ascii=False)),
                    raw_content=content, reasoning_content=reasoning_content,
                    finish_reason=str(choice.get("finish_reason") or ""), usage=usage,
                    error=last_error, accepted=False, elapsed_s=round(elapsed, 2),
                    tok_s=round(total_completion/elapsed, 1),
                    system_prompt=system_prompt, user_prompt=user_prompt,
                )
                if audit_dir:
                    audit_dir.mkdir(parents=True, exist_ok=True)
                    (audit_dir/f"{time.time_ns()}-{uuid.uuid4().hex[:6]}.json").write_text(json.dumps(audit))
                payload["max_tokens"] = min(32768, payload["max_tokens"]*2)
                if not getattr(self, "_provider_rejects_chat_template_kwargs", False):
                    payload["chat_template_kwargs"] = {"thinking": False}
                payload.pop("reasoning_effort", None)
                payload["messages"][-1]["content"] = (
                    user_prompt
                    + "\nPrevious response was truncated or a placeholder. Do NOT emit reasoning or <think> blocks. "
                    + "Return a complete, concrete JSON decision directly using the supplied schema (start with '{' and end with '}'); "
                    + "if evidence is insufficient, use the schema's supported investigation or abstention action."
                )
        raise ValueError(f"No complete grounded LLM response after bounded retries: {last_error}")

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.35,
        timeout: float = 150.0,
        *,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        # ott6: `history` carries the earlier assistant/user turns of one conversation; callers that omit it are unchanged.
        # ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
        obj, _, _ = self.chat_json_with_stats(
            system_prompt, user_prompt, temperature=temperature, timeout=timeout, history=history
        )
        return obj

    def query_server_load(self) -> Dict[str, Any]:
        parsed = urllib.parse.urlparse(self.api_base)
        root_url = f"{parsed.scheme}://{parsed.netloc}"
        opener = _DIRECT_OPENER if self._use_direct else _ENV_OPENER
        with self._stats_lock:
            avg_c = round(self._tok_s_sum / max(1, self.total_calls), 1) if self.total_calls else 0.0
            calls = self.total_calls
            token_usage = {"reported_usage_calls": self.reported_usage_calls,
                           "reported_prompt_tokens": self.reported_prompt_tokens,
                           "reported_completion_tokens": self.reported_completion_tokens,
                           "per_agent_usage": {k: dict(v) for k, v in self.per_agent_usage.items()}}
        info: Dict[str, Any] = {
            **token_usage,
            "model": self.model,
            "api_base": self.api_base,
            "total_calls": calls,
            "avg_client_tok_s": avg_c,
        }
        try:
            raw = json.loads(opener.open(f"{root_url}/v1/loads", timeout=3.0).read().decode("utf-8", errors="ignore"))
            loads = raw.get("loads") or [{}]
            l0 = loads[0] if loads else {}
            info.update({
                "accelerator": f"{raw.get('num_accelerators', 1)}x {raw.get('accelerator', 'Accelerator')}",
                "running_reqs": int(l0.get("num_running_reqs") or 0),
                "waiting_reqs": int(l0.get("num_waiting_reqs") or 0),
                "max_running_reqs": int(l0.get("max_running_requests") or 32),
                "server_gen_tok_s": round(float(l0.get("gen_throughput") or 0.0), 1),
                "kv_usage_pct": round(float(l0.get("token_usage") or 0.0) * 100.0, 2),
                "spec_accept_len": round(float((l0.get("speculative") or {}).get("accept_length") or 0.0), 2),
            })
        except Exception:
            pass
        return info


_PROPOSAL_SCHEMA_KEYS = frozenset({
    # Nested 6-Step Workflow keys (Investigate / Analyze / Implement / Doctor)
    "action",
    "tool",
    "summary",
    "inspect_targets",
    "launch_overrides",
    "env_overrides",
    "search_replace_blocks",
    "diagnosis",
    "next_round_directive",
    "repair_action",
    # Direct / Legacy v12 keys
    "target_scope",
    "edits",
    "launch_updates",
    "env_updates",
    "prefill_launch_updates",
    "decode_launch_updates",
    "cuda_extension",
    "file_path",
    "fleet_actions",
})


def _extract_json_dict(raw: str) -> Dict[str, Any]:
    cleaned = raw
    if "<think>" in cleaned and "</think>" not in cleaned:
        raise ValueError("Unfinished reasoning segment; do not parse embedded example JSON")
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL).strip()

    decoder = json.JSONDecoder()
    starts = [m.start() for m in re.finditer(r"\{", cleaned)]
    best_obj: Optional[Dict[str, Any]] = None
    for st in starts:
        try:
            obj, _ = decoder.raw_decode(cleaned, st)
            if isinstance(obj, dict) and (_PROPOSAL_SCHEMA_KEYS & set(obj.keys())):
                best_obj = obj
                if any(
                    k in obj
                    for k in (
                        "action",
                        "diagnosis",
                        "fleet_actions",
                        "search_replace_blocks",
                        "launch_overrides",
                        "env_overrides",
                        "inspect_targets",
                    )
                ) or (
                    "target_scope" in obj
                    and (
                        "edits" in obj
                        or "launch_updates" in obj
                        or "prefill_launch_updates" in obj
                        or "decode_launch_updates" in obj
                        or "cuda_extension" in obj
                        or "file_path" in obj
                        or "summary" in obj
                    )
                ):
                    return obj
        except json.JSONDecodeError:
            continue
    if best_obj is not None:
        return best_obj

    # Fallback: parse native DeepSeek `<｜DSML｜invoke name="...">` tool-call markup if emitted
    inv_m = re.search(r"<[｜|]DSML[｜|]\s*invoke\s+name=\"([^\"]+)\"[^>]*>(.*?)</[｜|]DSML[｜|]\s*invoke>", cleaned, flags=re.DOTALL)
    if inv_m:
        inv_name = inv_m.group(1).strip()
        inv_body = inv_m.group(2)
        params: Dict[str, Any] = {}
        for pm in re.finditer(
            r"<[｜|]DSML[｜|]\s*parameter\s+name=\"([^\"]+)\"[^>]*>(.*?)</[｜|]DSML[｜|]\s*parameter>",
            inv_body,
            flags=re.DOTALL,
        ):
            pk, pv = pm.group(1).strip(), pm.group(2).strip()
            try:
                params[pk] = json.loads(pv)
            except Exception:
                params[pk] = pv
        if inv_name == "tool":
            t_name = str(params.pop("tool", "") or params.pop("name", ""))
            t_args = params.get("args") if isinstance(params.get("args"), dict) else params
            return {"action": "tool", "tool": t_name, "args": t_args}
        if inv_name in ("propose_candidate", "insufficient_evidence", "extend_budget"):
            return {"action": inv_name, **params}
        return {"action": "tool", "tool": inv_name, "args": params}

    raise ValueError(f"LLM output did not contain valid workflow JSON object: {cleaned[:240]!r}")

