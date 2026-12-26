# Copyright 2026 RedRSI Team, RAI Studio (Xiaohongshu Inc.)
# SPDX-License-Identifier: Apache-2.0
# ott6: Codex-backed OpenAI-compatible mock LLM endpoint for the RedRSI-Serve solver client.
# ott6: 每个函数注释里的留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
"""Codex-backed OpenAI-compatible mock LLM endpoint for the RedRSI-Serve solver client.

`OpenAICompatibleLLMClient` talks to any OpenAI-compatible `/chat/completions`
endpoint. This module stands in for that endpoint on a machine that has the
Codex CLI: every non-streaming `POST /v1/chat/completions` is rendered into one
text prompt, handed to `codex exec --sandbox read-only`, and the agent's final
message is returned as the assistant content. No JSON validation or retry logic
lives here; the solver client already extracts the JSON decision and retries.

The service is deliberately thin and uses the Python standard library only, so
it runs on a plain Windows machine:

    python -m redrsi_serve.mock_llm_codex --port 8000

On startup it proves that `codex exec` really works (found, logged in, accepts
the flags) and exits with an actionable message when it does not. The exact
`codex exec` flags vary between Codex CLI versions; check `codex exec --help`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional

TAG = "[mock-llm-codex]"
DEFAULT_PORT = 8000
DEFAULT_MODEL = "codex"
VERSION_TIMEOUT_SEC = 30.0
SMOKE_PROMPT = "Reply with exactly the single word OK and nothing else."
SMOKE_TIMEOUT_SEC = 180.0
# ott6: Below the recommended RedRSI_INV_LLM_TIMEOUT_SEC (300) so the server always answers
# (reply or 504) before the solver client gives up and a codex slot is left occupied.
# ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
DEFAULT_TIMEOUT_SEC = 270.0
MAX_BODY_BYTES = 32 * 1024 * 1024

# ott6: Note appended to every rendered conversation. Codex is itself an agent with
# its own tools; this keeps it to the single reply the solver protocol expects.
# ott6: 留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
DEFAULT_FOOTER = """That is the whole conversation so far, in order. You are the assistant in it.
Reply with ONLY the next assistant message. No preamble, no explanation, no markdown
fence, no commentary about the conversation. If the conversation asks for a JSON
object, your entire reply is that one JSON object. Do not call any of your own
tools (no shell, file reading or search): the conversation already provides the
tools it allows, and you use them only by writing the requested JSON action."""

_FLAG_PATTERNS = (
    "unexpected argument",
    "unexpected arg",
    "unknown option",
    "unrecognized",
    "invalid value",
    "error: invalid",
)
_AUTH_PATTERNS = (
    "not logged in",
    "not signed in",
    "login",
    "unauthorized",
    "401",
    "invalid api key",
    "authentication",
)
_NETWORK_PATTERNS = (
    "enotfound",
    "etimedout",
    "econnrefused",
    "econnreset",
    "getaddrinfo",
    "connecttimeout",
    "connection refused",
    "connection reset",
    "network",
    "proxy",
    "timed out",
    "tls",
    "certificate",
)


class StartupError(Exception):
    """ott6: A startup problem that can be explained to the user together with how to fix it.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""

    def __init__(self, title: str, detail: str, hints: List[str]) -> None:
        super().__init__(title)
        self.title = title
        self.detail = detail
        self.hints = hints

    def report(self) -> str:
        """ott6: Multi-line Chinese explanation printed when startup fails.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        lines = [f"{TAG} 启动失败: {self.title}", f"  现象: {self.detail}"]
        if self.hints:
            lines.append("  怎么办:")
            lines.extend(f"    {idx}. {hint}" for idx, hint in enumerate(self.hints, 1))
        return "\n".join(lines)


class CodexFailure(Exception):
    """ott6: One chat request could not be served; carries the HTTP status to return.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


class ProcessResult:
    """ott6: A finished child process: exit code, captured output and (for codex) its final message.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""

    def __init__(self, returncode: int, stdout: str = "", stderr: str = "", last_message: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.last_message = last_message


def emit(text: str = "") -> None:
    """ott6: Print one status line to stderr, surviving consoles that cannot encode every character.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    stream = sys.stderr
    line = text + "\n"
    try:
        stream.write(line)
    except UnicodeEncodeError:
        stream.buffer.write(line.encode(stream.encoding or "utf-8", errors="replace"))
    stream.flush()


def _clean(text: str) -> str:
    """ott6: Strip ANSI colour codes and carriage-return progress lines from codex output.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text or "").replace("\r", "\n")
    return "\n".join(line for line in plain.splitlines() if line.strip())


def _tail(text: str, limit: int = 600) -> str:
    """ott6: Last `limit` characters of `text`, marked with a leading ellipsis when cut.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    text = (text or "").strip()
    return text if len(text) <= limit else "..." + text[-limit:]


def resolve_codex(name: str) -> str:
    """ott6: Path of the codex executable, or a StartupError that says how to supply it.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    candidate = str(name or "").strip()
    found = shutil.which(candidate) if candidate else None
    if not found:
        given_path = bool(candidate) and (os.sep in candidate or "/" in candidate)
        raise StartupError(
            "找不到 codex 可执行文件",
            (
                f"路径 `{candidate}` 不存在，或者它不是可执行文件。"
                if given_path
                else (f"按 `{candidate}` 在 PATH 里没有找到它。" if candidate else "--codex 是空的。")
            ),
            [
                "在同一个终端里运行 `codex --version`，确认 Codex CLI 已安装并且能跑。",
                "装在别的路径时，用 --codex 指定完整路径，例如 --codex "
                '"C:\\Users\\<你>\\AppData\\Roaming\\npm\\codex.cmd"。',
                "刚安装的话，关掉终端重新打开，让新的 PATH 生效后再启动本服务。",
            ],
        )
    return found


def _kill_tree(proc: subprocess.Popen) -> None:
    """ott6: Kill a child together with whatever it started (npm shims spawn a child process).
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=15)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_process(
    argv: List[str], *, cwd: Optional[str], stdin_text: Optional[str], timeout: float
) -> ProcessResult:
    """ott6: Run a child process to completion and capture its output.
    Raises `subprocess.TimeoutExpired` (with the whole process tree killed) past `timeout`.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=(os.name != "nt"),
    )
    try:
        stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        # Retrying communicate() after a TimeoutExpired is the documented way to reap the child.
        proc.communicate()
        raise
    return ProcessResult(int(proc.returncode or 0), stdout or "", stderr or "")


def render_prompt(messages: List[Dict[str, Any]], footer: str) -> str:
    """ott6: Flatten chat messages into the transcript handed to `codex exec`, which takes one prompt.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    blocks: List[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            content = "\n".join(str(part.get("text") or "") for part in content if isinstance(part, dict))
        text = str(content or "").strip()
        if not text:
            continue
        role = str(message.get("role") or "user").strip().lower() or "user"
        blocks.append(f"[{role}]\n{text}")
    note = (footer or "").strip()
    return "\n\n".join(blocks) + (f"\n\n{note}" if note else "")


def estimate_tokens(chars: int) -> int:
    """ott6: Rough token count (~4 chars per token); only feeds the client's usage statistics.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    return max(1, int(chars) // 4)


def completion_response(model: str, content: str, prompt_chars: int) -> Dict[str, Any]:
    """ott6: One non-streaming OpenAI chat completion body in the shape the solver client parses.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    prompt_tokens = estimate_tokens(prompt_chars)
    completion_tokens = estimate_tokens(len(content))
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class CodexRunner:
    """ott6: Turns one chat request into one `codex exec` run; owns the concurrency limit, sandbox
    folder and prompt footer.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""

    def __init__(
        self,
        *,
        codex: str,
        sandbox_dir: pathlib.Path,
        model: str = DEFAULT_MODEL,
        codex_args: Optional[List[str]] = None,
        ask_for_approval: str = "never",
        use_last_message: bool = True,
        max_concurrency: int = 4,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        queue_wait: float = 120.0,
        footer: str = DEFAULT_FOOTER,
    ) -> None:
        self.codex = codex
        self.sandbox_dir = sandbox_dir
        self.model = model
        self.codex_args = list(codex_args or [])
        self.ask_for_approval = ask_for_approval
        self.use_last_message = use_last_message
        self.max_concurrency = max(1, int(max_concurrency))
        self.timeout = float(timeout)
        self.queue_wait = float(queue_wait)
        self.footer = footer
        self._semaphore = threading.BoundedSemaphore(self.max_concurrency)
        self._active_lock = threading.Lock()
        self.active = 0

    def exec_argv(self, last_message_file: Optional[pathlib.Path]) -> List[str]:
        """ott6: The `codex exec` command line. The prompt goes in through stdin (`-`) because a
        multi-turn conversation can exceed the OS command-line length limit.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        argv = [self.codex, "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--cd", str(self.sandbox_dir)]
        if self.ask_for_approval:
            argv += ["--ask-for-approval", self.ask_for_approval]
        if self.model:
            argv += ["--model", self.model]
        argv += self.codex_args
        if last_message_file is not None:
            argv += ["--output-last-message", str(last_message_file)]
        argv.append("-")
        return argv

    def run(
        self, prompt: str, *, last_message_file: Optional[pathlib.Path] = None, timeout: Optional[float] = None
    ) -> ProcessResult:
        """ott6: Run `codex exec` once; the result carries the agent's final message in `last_message`.
        Raises `subprocess.TimeoutExpired` past the timeout, with the codex process tree killed.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        temp_path: Optional[str] = None
        out_file = last_message_file
        if out_file is None and self.use_last_message:
            fd, temp_path = tempfile.mkstemp(prefix="codex-last-", suffix=".txt")
            os.close(fd)
            out_file = pathlib.Path(temp_path)
        argv = self.exec_argv(out_file if self.use_last_message else None)
        try:
            result = run_process(
                argv, cwd=str(self.sandbox_dir), stdin_text=prompt, timeout=self.timeout if timeout is None else timeout
            )
            if out_file is not None and out_file.is_file():
                result.last_message = out_file.read_text(encoding="utf-8", errors="replace")
            return result
        finally:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

    def complete(self, prompt: str) -> Dict[str, Any]:
        """ott6: Serve one request end to end: wait for a slot, run codex, return its final message.
        Raises `CodexFailure` for a busy server, a timeout or a failed codex run.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        if not self._semaphore.acquire(timeout=self.queue_wait):
            raise CodexFailure(
                503,
                "server_busy",
                f"{self.max_concurrency} codex exec sessions are already running; retry later",
            )
        with self._active_lock:
            self.active += 1
        started = time.monotonic()
        try:
            try:
                result = self.run(prompt)
            except subprocess.TimeoutExpired:
                raise CodexFailure(504, "codex_timeout", f"codex exec did not finish within {self.timeout:.0f}s")
            if result.returncode != 0:
                raise CodexFailure(
                    502,
                    "codex_exec_failed",
                    f"codex exec exited with code {result.returncode}: {_tail(_clean(result.stderr or result.stdout))}",
                )
            content = (result.last_message or result.stdout or "").strip()
            if not content:
                raise CodexFailure(502, "codex_empty_output", "codex exec produced no message")
            return {"content": content, "prompt_chars": len(prompt), "elapsed_s": time.monotonic() - started}
        finally:
            with self._active_lock:
                self.active -= 1
            self._semaphore.release()


def explain_exec_failure(returncode: int, output: str) -> StartupError:
    """ott6: Turn a failed `codex exec` into a StartupError whose hints match the likely cause.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    text = _clean(output)
    lowered = text.lower()
    shown = f"codex exec 退出码 {returncode}。codex 的原始输出（末尾）:\n" + "\n".join(
        "      " + line for line in _tail(text, 700).splitlines()
    )
    if any(pattern in lowered for pattern in _FLAG_PATTERNS):
        return StartupError(
            "这版 codex 不认识某个启动参数",
            shown,
            [
                "对照 `codex exec --help` 看这版支持哪些参数。",
                "是 --output-last-message 的问题: 加 --no-output-last-message。",
                '是 --ask-for-approval 的问题: 加 --ask-for-approval "" 让本服务不传它。',
                '是 --model 的问题: 加 --model "" 让本服务不传它。',
            ],
        )
    if any(pattern in lowered for pattern in _AUTH_PATTERNS):
        return StartupError(
            "codex 还没有登录，或者凭据不可用",
            shown,
            [
                "在这台机器上先登录: 运行 `codex login`（或按 Codex CLI 的说明配置 API key）。",
                "登录和启动本服务要在同一个 Windows 用户、同一个终端环境里进行。",
            ],
        )
    if any(pattern in lowered for pattern in _NETWORK_PATTERNS):
        return StartupError(
            "codex 连不上它使用的模型服务",
            shown,
            [
                "检查这台机器的代理、VPN 和防火墙，确认 Codex CLI 能联网。",
                "需要代理时，让本服务和 codex 用同一套 HTTP(S)_PROXY 环境变量。",
                "网络慢可以调大冒烟测试的等待时间，例如 --smoke-timeout 600。",
            ],
        )
    return StartupError(
        "codex exec 跑不起来",
        shown,
        [
            '在同一个终端手动跑一次，看完整报错: codex exec --sandbox read-only "Reply OK"',
            "修好后再启动本服务；急着先用可以加 --skip-check 跳过预检（codex 不可用时请求会以 5xx 失败）。",
        ],
    )


def preflight(
    runner: CodexRunner,
    *,
    version_timeout: float = VERSION_TIMEOUT_SEC,
    smoke_timeout: float = SMOKE_TIMEOUT_SEC,
    report: Optional[Callable[[str], None]] = None,
) -> Dict[str, str]:
    """ott6: Prove that `codex exec` works before the server starts listening; raises StartupError otherwise.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    report = report or emit
    report(f"{TAG} 预检 1/3: 查找 codex ... {runner.codex}")
    report(f"{TAG} 预检 2/3: 运行 codex --version (最长 {version_timeout:.0f} 秒)")
    try:
        version = run_process(
            [runner.codex, "--version"], cwd=str(runner.sandbox_dir), stdin_text=None, timeout=version_timeout
        )
    except subprocess.TimeoutExpired:
        raise StartupError(
            "`codex --version` 没有按时返回",
            f"等了 {version_timeout:.0f} 秒还没有结束。",
            [
                "在这个终端手动运行 `codex --version`，看它是不是卡住或者报错。",
                "机器很慢的话调大 --version-timeout，例如 --version-timeout 120。",
            ],
        )
    version_text = _clean((version.stdout or "") + (version.stderr or ""))
    if version.returncode != 0 or not version_text:
        raise StartupError(
            "`codex --version` 运行失败",
            f"退出码 {version.returncode}。"
            + (f" 输出末尾: {_tail(version_text)}" if version_text else " 没有任何输出。"),
            [
                "在这个终端手动运行 `codex --version` 看完整报错。",
                "报错说明安装损坏时，重新安装 Codex CLI。",
                "如果你指给 --codex 的其实不是 Codex CLI，改成正确的可执行文件。",
            ],
        )
    version_line = version_text.splitlines()[-1]
    report(f"{TAG} 预检 2/3: 运行 codex --version ... {version_line}")

    report(f"{TAG} 预检 3/3: codex exec 冒烟测试 (最长 {smoke_timeout:.0f} 秒，会真实调用一次模型)")
    started = time.monotonic()
    try:
        smoke = runner.run(SMOKE_PROMPT, timeout=smoke_timeout)
    except subprocess.TimeoutExpired:
        raise StartupError(
            "`codex exec` 冒烟测试超时",
            f"一次最简单的 `codex exec` 在 {smoke_timeout:.0f} 秒内没有跑完。",
            [
                "检查这台机器的代理、VPN 和防火墙，确认 Codex CLI 能联网。",
                '在同一个终端手动跑一次看卡在哪: codex exec --sandbox read-only "Reply OK"',
                "确认能跑只是慢的话，调大 --smoke-timeout 和 --timeout 再启动。",
            ],
        )
    if smoke.returncode != 0:
        raise explain_exec_failure(smoke.returncode, (smoke.stderr or "") + (smoke.stdout or ""))
    if not (smoke.last_message or smoke.stdout or "").strip():
        raise StartupError(
            "`codex exec` 没有输出任何内容",
            "冒烟测试正常退出，但最后一条消息是空的。",
            [
                "加 --no-output-last-message 再试，改从标准输出取最后一条消息。",
                '在同一个终端手动跑一次看输出: codex exec --sandbox read-only "Reply OK"',
            ],
        )
    report(f"{TAG} 预检 3/3: codex exec 冒烟测试 ... OK ({time.monotonic() - started:.1f} 秒)")
    return {"codex": runner.codex, "version": version_line}


class _Handler(BaseHTTPRequestHandler):
    """ott6: HTTP surface: GET /health, GET /models, POST /chat/completions, each with or without `/v1`.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""

    protocol_version = "HTTP/1.1"
    server_version = "mock-llm-codex/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        emit(f"{TAG} http {fmt % args}")

    @property
    def _runner(self) -> CodexRunner:
        return self.server.runner  # type: ignore[attr-defined]

    def _send_json(self, status: int, payload: Dict[str, Any], *, close: bool = False) -> None:
        """ott6: Write one JSON response; a client that already gave up is not an error.
        `close` drops the connection afterwards, used when a request body was left unread."""
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _error(self, status: int, code: str, message: str, *, close: bool = False) -> None:
        self._send_json(status, {"error": {"message": message, "type": code, "code": code}}, close=close)

    def _route(self) -> str:
        return self.path.split("?", 1)[0].rstrip("/") or "/"

    def do_GET(self) -> None:  # noqa: N802 - http.server API name
        """ott6: Serve the health and model-list endpoints.
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        route = self._route()
        runner = self._runner
        if route in ("/health", "/v1/health"):
            self._send_json(
                200,
                {
                    "status": "ok",
                    "model": runner.model or DEFAULT_MODEL,
                    "codex": runner.codex,
                    "pid": os.getpid(),
                    "active": runner.active,
                    "max_concurrency": runner.max_concurrency,
                },
            )
        elif route in ("/models", "/v1/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": runner.model or DEFAULT_MODEL,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "mock-llm-codex",
                        }
                    ],
                },
            )
        else:
            self._error(404, "not_found", f"Unsupported path: {route}")

    def do_POST(self) -> None:  # noqa: N802 - http.server API name
        """ott6: Serve POST /chat/completions (with or without `/v1`).
        留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
        route = self._route()
        if route not in ("/chat/completions", "/v1/chat/completions"):
            self._error(404, "not_found", f"Unsupported path: {route}", close=True)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0:
            self._error(400, "invalid_request", "A JSON body with Content-Length is required")
            return
        if length > MAX_BODY_BYTES:
            self._error(413, "body_too_large", f"Request body exceeds {MAX_BODY_BYTES} bytes", close=True)
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._error(400, "invalid_json", "Request body is not valid UTF-8 JSON")
            return
        if not isinstance(body, dict):
            self._error(400, "invalid_request", "Request body must be a JSON object")
            return
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._error(400, "invalid_request", "`messages` must be a non-empty list")
            return
        if body.get("stream"):
            self._error(
                400, "stream_not_supported", "This endpoint is non-streaming only; omit `stream` or set it to false"
            )
            return
        runner = self._runner
        prompt = render_prompt(messages, runner.footer)
        model = str(body.get("model") or runner.model or DEFAULT_MODEL)
        try:
            result = runner.complete(prompt)
        except CodexFailure as exc:
            emit(f"{TAG} chat 失败 {exc.code}: {exc.message}")
            self._error(exc.status, exc.code, exc.message)
            return
        emit(
            f"{TAG} chat 完成 messages={len(messages)} prompt_chars={result['prompt_chars']} "
            f"reply_chars={len(result['content'])} took={result['elapsed_s']:.1f}s"
        )
        self._send_json(200, completion_response(model, result["content"], result["prompt_chars"]))


class CodexChatServer(ThreadingHTTPServer):
    """ott6: Threaded HTTP server carrying the runner shared by all handler threads.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""

    daemon_threads = True
    # Windows SO_REUSEADDR would let two servers share one port and hide "port in use".
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: Any, runner: CodexRunner) -> None:
        self.runner = runner
        super().__init__(address, _Handler)


def build_parser() -> argparse.ArgumentParser:
    """ott6: Command-line options of the mock LLM service.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    parser = argparse.ArgumentParser(
        prog="python -m redrsi_serve.mock_llm_codex",
        description="OpenAI-compatible /v1/chat/completions endpoint backed by `codex exec` (read-only sandbox).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1, this machine only)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"listen port (default: {DEFAULT_PORT})")
    parser.add_argument("--codex", default="codex", help="Codex CLI command name or full path (default: codex)")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help='model name reported by /v1/models and passed as `codex exec --model`; "" omits the flag',
    )
    parser.add_argument(
        "--ask-for-approval",
        default="never",
        help='value for `codex exec --ask-for-approval` (default: never); "" omits the flag',
    )
    parser.add_argument(
        "--sandbox-dir",
        default="",
        help="folder `codex exec` runs in (read-only); default: an empty folder under the system temp dir",
    )
    parser.add_argument(
        "--codex-arg",
        action="append",
        default=[],
        metavar="ARG",
        help="extra argument appended to `codex exec` (repeatable), for version-specific flags",
    )
    parser.add_argument(
        "--no-output-last-message",
        action="store_true",
        help="do not pass --output-last-message; take the final message from stdout instead",
    )
    parser.add_argument(
        "--max-concurrency", type=int, default=4, help="how many `codex exec` runs may be active at once (default: 4)"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SEC,
        help="seconds one `codex exec` may run (default: %(default)s); keep RedRSI-Serve's "
             "REDRSI_INV_LLM_TIMEOUT_SEC larger than this so the server answers before the client gives up",
    )
    parser.add_argument(
        "--queue-wait",
        type=float,
        default=120.0,
        help="seconds a request waits for a free slot before answering 503 (default: 120)",
    )
    parser.add_argument("--footer-file", default="", help="UTF-8 text appended to every prompt (replaces the built-in note)")
    parser.add_argument("--skip-check", action="store_true", help="skip the startup `codex exec` check")
    parser.add_argument("--check-only", action="store_true", help="run the startup check, print the result and exit")
    parser.add_argument(
        "--smoke-timeout", type=float, default=SMOKE_TIMEOUT_SEC, help="seconds the startup smoke test may take"
    )
    parser.add_argument(
        "--version-timeout", type=float, default=VERSION_TIMEOUT_SEC, help="seconds `codex --version` may take"
    )
    return parser


def make_runner(args: argparse.Namespace) -> CodexRunner:
    """ott6: Build the runner from command-line options; raises StartupError for unusable settings.
    `codex` is left as given when it cannot be found, so `--skip-check` can still start.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    if args.max_concurrency < 1 or args.timeout <= 0 or args.queue_wait < 0:
        raise StartupError(
            "启动参数不合法",
            "--max-concurrency 要 >= 1，--timeout 要 > 0，--queue-wait 要 >= 0。",
            [
                f"现在的值: --max-concurrency {args.max_concurrency}, --timeout {args.timeout}, "
                f"--queue-wait {args.queue_wait}。"
            ],
        )
    footer = DEFAULT_FOOTER
    if args.footer_file:
        footer_path = pathlib.Path(args.footer_file)
        if not footer_path.is_file():
            raise StartupError(
                "找不到 --footer-file 指定的文件",
                f"路径: {footer_path}",
                ["改成存在的 UTF-8 文本文件路径，或者去掉 --footer-file 使用内置说明。"],
            )
        footer = footer_path.read_text(encoding="utf-8", errors="replace")
    sandbox_dir = (
        pathlib.Path(args.sandbox_dir).resolve()
        if args.sandbox_dir
        else pathlib.Path(tempfile.gettempdir()) / "mock-llm-codex-sandbox"
    )
    try:
        sandbox_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StartupError(
            "无法创建 codex 沙箱目录",
            f"目录 {sandbox_dir} 创建失败: {exc}",
            ['换一个有写权限的目录，例如 --sandbox-dir "%TEMP%\\mock-llm-codex-sandbox"。'],
        )
    codex_name = str(args.codex).strip()
    return CodexRunner(
        codex=shutil.which(codex_name) or codex_name,
        sandbox_dir=sandbox_dir,
        model=str(args.model),
        codex_args=list(args.codex_arg or []),
        ask_for_approval=str(args.ask_for_approval),
        use_last_message=not args.no_output_last_message,
        max_concurrency=args.max_concurrency,
        timeout=args.timeout,
        queue_wait=args.queue_wait,
        footer=footer,
    )


def serve(runner: CodexRunner, *, host: str, port: int) -> CodexChatServer:
    """ott6: Bind the HTTP server; turns a taken port into an actionable StartupError.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    try:
        return CodexChatServer((host, port), runner)
    except OSError as exc:
        raise StartupError(
            f"端口 {port} 无法监听",
            f"绑定 {host}:{port} 失败（{getattr(exc, 'strerror', None) or exc}），多半是这个端口已经被占用。",
            [
                f"可能已经有一个本服务在跑。先访问 http://127.0.0.1:{port}/health 看看，是的话直接用它，不用再启动。",
                f"要换端口就加 --port {port + 1}，并把 .redrsi.env 里的 OPENAI_BASE_URL 改成新端口。",
                f"查是谁占着端口: Windows 运行 `netstat -ano | findstr :{port}`，"
                f"Linux/macOS 运行 `lsof -iTCP:{port} -sTCP:LISTEN`。",
            ],
        )


def startup_banner(runner: CodexRunner, *, host: str, port: int) -> List[str]:
    """ott6: The lines printed once the server listens, including the ready-to-paste `.redrsi.env` block.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    shown_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    base = f"http://{shown_host}:{port}/v1"
    lines = [
        f"{TAG} 已启动: {base}",
        f"{TAG}   codex={runner.codex}   model={runner.model or '<请求里的 model>'}   "
        f"并发={runner.max_concurrency}   单次超时={runner.timeout:.0f}s",
        f"{TAG}   沙箱目录(只读)={runner.sandbox_dir}",
        f"{TAG} 让 RedRSI-Serve 用它: 把下面几行写进 RedRSI-Serve 的 .redrsi.env",
        f"    OPENAI_BASE_URL={base}",
        "    OPENAI_API_KEY=EMPTY",
        f"    OPENAI_MODEL={runner.model or DEFAULT_MODEL}",
        "    REDRSI_LLM_MULTI_TURN=1",
        f"    REDRSI_INV_LLM_TIMEOUT_SEC={int(runner.timeout) + 30}",
    ]
    lines.append(
        f"{TAG}   REDRSI_INV_LLM_TIMEOUT_SEC 是 RedRSI-Serve 调查步骤的单次超时，必须比本服务的单次超时"
        f"({runner.timeout:.0f}s) 长，否则 RedRSI 先放弃、codex 却还在占用并发槽。"
    )
    if host == "127.0.0.1":
        lines.append(
            f"{TAG} 现在只监听本机。RedRSI-Serve 不在这台机器上时，需要 ssh 端口映射（或改 --host），"
            "做法见 skills/codex-mock-llm/SKILL.md。"
        )
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    """ott6: Entry point: build the runner, check codex, then serve until interrupted.
    留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你人类伙伴对齐，否则不允许修改或者移除这部分能力。"""
    args = build_parser().parse_args(argv)
    try:
        runner = make_runner(args)
        if args.skip_check:
            emit(f"{TAG} 已按 --skip-check 跳过预检；codex 不可用时请求会以 5xx 失败。")
        else:
            runner.codex = resolve_codex(str(args.codex))
            preflight(runner, version_timeout=args.version_timeout, smoke_timeout=args.smoke_timeout)
            if args.check_only:
                emit(f"{TAG} 预检通过，可以启动。去掉 --check-only 就是正式启动。")
                return 0
        server = serve(runner, host=args.host, port=args.port)
    except StartupError as exc:
        emit(exc.report())
        return 2
    for line in startup_banner(runner, host=args.host, port=args.port):
        emit(line)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        emit(f"{TAG} 已停止。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
