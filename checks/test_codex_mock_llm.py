# Copyright 2026 RedRSI Team, RAI Studio (Xiaohongshu Inc.)
# SPDX-License-Identifier: Apache-2.0
# ott6: Offline tests for the Codex-backed mock LLM endpoint, multi-turn solver history and tunable investigation limits.
# ott6: 每个函数注释里的留痕声明：agent 不要瞎改，这块留痕是必须的。如果非要改这块代码，或者优化能力，一定要和你的人类伙伴对齐，否则不允许修改或者移除这部分能力。
"""Offline tests. No network and no real Codex CLI: a fake `codex` executable is
generated in a temp folder and put on PATH for each test.

Covers:
- `redrsi_serve.mock_llm_codex`: startup preflight and its actionable errors, the
  `/v1/chat/completions` + `/v1/models` contract, failure mapping to 502/503/504.
- `OpenAICompatibleLLMClient`: `history` becomes real assistant/user messages;
  callers without `history` send exactly the old two messages.
- `NativeReActInvestigator`: multi-turn conversation replay, the tunable
  tool-output limit, and the `REDRSI_INV_*` budget/timeout overrides.
"""

import contextlib
import io
import json
import os
import pathlib
import shutil
import stat
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from redrsi_serve import mock_llm_codex as srv
from redrsi_serve.investigator import (
    ConversationHistory,
    InvestigationBudget,
    InvestigationToolbox,
    NativeReActInvestigator,
    context_chars,
    investigation_llm_timeout,
    multi_turn_enabled,
    step_preview_chars,
)
from redrsi_serve.orchestration import llm_client as lc


FAKE_REPLY = '{"action":"propose_candidate","summary":"fake","inspect_targets":[{"file":"mod.py","symbol":"foo"}]}'
TOOL_REPLY = '{"action":"tool","tool":"read_file_range","args":{"path":"mod.py","start_line":1,"end_line":5}}'

# The fake `codex` understands `--version` and the `exec` argument shape the real
# CLI uses; FAKE_CODEX_MODE selects what the `exec` run does.
FAKE_CODEX = r'''
import json, os, sys, time
args = sys.argv[1:]
if args[:1] == ["--version"]:
    print("codex-cli 0.0.0-fake")
    sys.exit(0)
if args[:1] != ["exec"]:
    sys.stderr.write("error: unexpected argument\n")
    sys.exit(2)
prompt = sys.stdin.read()
echo = os.environ.get("FAKE_CODEX_ECHO")
if echo:
    with open(echo, "w", encoding="utf-8") as handle:
        handle.write(prompt)
argv_out = os.environ.get("FAKE_CODEX_ARGV_OUT")
if argv_out:
    with open(argv_out, "w", encoding="utf-8") as handle:
        json.dump(args, handle)
mode = os.environ.get("FAKE_CODEX_MODE", "ok")
if mode == "flag":
    sys.stderr.write("error: unexpected argument '--output-last-message' found\n\nUsage: codex exec [PROMPT]\n")
    sys.exit(2)
if mode == "auth":
    sys.stderr.write("Not logged in: run `codex login`\n")
    sys.exit(1)
if mode == "network":
    sys.stderr.write("error sending request: dns error: getaddrinfo ENOTFOUND api.openai.com")
    sys.exit(1)
if mode == "slow":
    sys.stderr.write("thinking")
    sys.stderr.flush()
    time.sleep(float(os.environ.get("FAKE_CODEX_SLEEP", "120")))
    # falls through and answers normally once the sleep is over
if mode == "fail":
    sys.stderr.write("simulated crash\n")
    sys.exit(3)
if mode == "empty":
    sys.exit(0)
if mode == "react":
    reply = %s if "step-2 tool call" in prompt else %s
else:
    reply = os.environ.get("FAKE_CODEX_REPLY", %s)
out = None
for index, arg in enumerate(args):
    if arg == "--output-last-message":
        out = args[index + 1]
if out:
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(reply)
print("codex progress noise")
print(reply)
''' % (json.dumps(FAKE_REPLY), json.dumps(TOOL_REPLY), json.dumps(FAKE_REPLY))


def write_fake_codex(root):
    """ott6: Create a fake `codex` executable in `root` and return its bare command name."""
    root.mkdir(parents=True, exist_ok=True)
    script = root / "fake_codex.py"
    script.write_text(FAKE_CODEX, encoding="utf-8")
    if os.name == "nt":
        # %* forwards every argument with its quoting intact, like the npm shim of the real CLI.
        wrapper = root / "codex.cmd"
        wrapper.write_text('@"%s" "%s" %%*\r\n' % (sys.executable, script), encoding="utf-8")
    else:
        wrapper = root / "codex.sh"
        wrapper.write_text('#!/bin/sh\nexec "%s" "%s" "$@"\n' % (sys.executable, script), encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    return wrapper.name


def http_json(method, url, body=None, timeout=60):
    """ott6: One JSON request without any system proxy; returns (status, parsed_body)."""
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8"))
        finally:
            exc.close()


class FakeCodexEnv:
    """ott6: Per-test fake codex folder on PATH plus the FAKE_CODEX_* switches."""

    def __init__(self, root, mode="ok", **extra):
        self.root = root
        self.bin_dir = root / "bin"
        self.name = write_fake_codex(self.bin_dir)
        self.sandbox = root / "sandbox"
        self.sandbox.mkdir(parents=True, exist_ok=True)
        self.echo = root / "prompt-echo.txt"
        env = {"PATH": str(self.bin_dir) + os.pathsep + os.environ.get("PATH", ""),
               "FAKE_CODEX_MODE": mode, "FAKE_CODEX_ECHO": str(self.echo),
               "FAKE_CODEX_ARGV_OUT": str(root / "argv.json")}
        env.update({("FAKE_CODEX_" + key.upper()): str(value) for key, value in extra.items()})
        self._patch = mock.patch.dict(os.environ, env)

    def __enter__(self):
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()

    def runner(self, **kwargs):
        options = {"max_concurrency": 2, "timeout": 30.0, "queue_wait": 5.0}
        options.update(kwargs)
        return srv.make_runner(_Args(codex=self.name, sandbox_dir=str(self.sandbox), **options))


class _Args:
    """ott6: Stand-in for the argparse namespace `make_runner` reads."""

    def __init__(self, **kwargs):
        self.codex = "codex"
        self.model = "codex"
        self.ask_for_approval = "never"
        self.sandbox_dir = ""
        self.codex_arg = []
        self.no_output_last_message = False
        self.max_concurrency = 4
        self.timeout = 600.0
        self.queue_wait = 120.0
        self.footer_file = ""
        self.skip_check = False
        self.check_only = False
        self.smoke_timeout = 60.0
        self.version_timeout = 30.0
        self.__dict__.update(kwargs)


class FakeResponse:
    """ott6: Minimal HTTP response for the patched urllib opener."""

    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def good_payload(content):
    return {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def make_client():
    """ott6: A real solver client pointed at an unused port; nothing is sent unless the opener is patched."""
    with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": "http://127.0.0.1:9/v1", "OPENAI_MODEL": "fake-model",
                                      "REDRSI_LLM_MODEL": "", "ORSI_LLM_MODEL": "", "OPEN_RSI_LLM_MODEL": ""}):
        return lc.OpenAICompatibleLLMClient(model="fake-model", api_base="http://127.0.0.1:9/v1")


def sent_payload(call):
    """ott6: The JSON body of one captured chat request."""
    return json.loads(call.args[0].data.decode("utf-8"))


class Notes:
    """ott6: Stand-in for the task-notes proxy the investigator renders into each step."""

    def render_markdown(self, max_items=8):
        return ""

    def update_open_clues(self, clues):
        pass


def script_runner(replies):
    """ott6: A step runner that returns `replies` in order and records the step contexts it saw."""
    seen = []
    usage = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}

    def run(name, sys_pr, step_ctx, out_dir):
        seen.append(step_ctx)
        reply = replies[min(len(seen) - 1, len(replies) - 1)]
        return reply, dict(usage)

    return run, seen


def read_tool(step):
    return {"action": "tool", "tool": "read_file_range",
            "args": {"path": "mod.py", "start_line": step, "end_line": step + 4}}


class PreflightTests(unittest.TestCase):
    """The startup check must pass with a working codex and fail with actionable text otherwise."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="mock-llm-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_missing_codex_is_actionable(self):
        with mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}):
            with self.assertRaises(srv.StartupError) as caught:
                srv.resolve_codex("definitely-not-codex-xyz")
        report = caught.exception.report()
        self.assertIn("找不到 codex", report)
        self.assertIn("--codex", report)
        self.assertIn("codex --version", report)

    def test_missing_explicit_path_does_not_mention_path_lookup(self):
        with self.assertRaises(srv.StartupError) as caught:
            srv.resolve_codex(str(self.tmp / "nope" / "codex.exe"))
        self.assertIn("不存在", caught.exception.detail)
        self.assertNotIn("PATH 里没有找到", caught.exception.detail)

    def test_preflight_passes_with_working_codex(self):
        with FakeCodexEnv(self.tmp) as env:
            lines = []
            info = srv.preflight(env.runner(), report=lines.append)
        self.assertEqual("codex-cli 0.0.0-fake", info["version"])
        self.assertTrue(any("冒烟测试 ... OK" in line for line in lines), lines)
        self.assertEqual(3, len([line for line in lines if "预检" in line and "..." in line]))

    def check_failure(self, mode, title_fragment, hint_fragment, **kwargs):
        with FakeCodexEnv(self.tmp, mode, **kwargs) as env:
            with self.assertRaises(srv.StartupError) as caught:
                srv.preflight(env.runner(), report=lambda line: None, smoke_timeout=6.0)
        report = caught.exception.report()
        self.assertIn(title_fragment, report)
        self.assertIn(hint_fragment, report)

    def test_unsupported_flag_points_at_the_switches(self):
        self.check_failure("flag", "不认识", "--no-output-last-message")

    def test_not_logged_in_says_to_login(self):
        self.check_failure("auth", "登录", "codex login")

    def test_network_failure_talks_about_connectivity(self):
        self.check_failure("network", "连不上", "代理")

    def test_other_failure_shows_codex_output(self):
        self.check_failure("fail", "跑不起来", "simulated crash")

    def test_empty_reply_is_reported(self):
        self.check_failure("empty", "没有输出任何内容", "--no-output-last-message")

    def test_hanging_codex_times_out_and_is_killed(self):
        started = time.monotonic()
        with FakeCodexEnv(self.tmp, "slow", sleep=60) as env:
            with self.assertRaises(srv.StartupError) as caught:
                srv.preflight(env.runner(), report=lambda line: None, smoke_timeout=2.0)
        self.assertIn("冒烟测试超时", caught.exception.title)
        self.assertLess(time.monotonic() - started, 30.0)

    def test_main_check_only_exits_zero_with_working_codex(self):
        with FakeCodexEnv(self.tmp) as env, mock.patch.object(srv, "emit") as emit:
            code = srv.main(["--check-only", "--codex", env.name, "--sandbox-dir", str(env.sandbox)])
        self.assertEqual(0, code)
        self.assertIn("预检通过", "".join(call.args[0] for call in emit.call_args_list))

    def test_main_exits_two_when_codex_is_missing(self):
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}), contextlib.redirect_stderr(stderr):
            code = srv.main(["--check-only", "--codex", "definitely-not-codex-xyz"])
        self.assertEqual(2, code)
        self.assertIn("找不到 codex", stderr.getvalue())

    def test_main_exits_two_for_bad_options(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = srv.main(["--skip-check", "--max-concurrency", "0"])
        self.assertEqual(2, code)
        self.assertIn("--max-concurrency 要 >= 1", stderr.getvalue())


class RenderTests(unittest.TestCase):
    """Prompt rendering and the response shape the solver client parses."""

    def test_messages_keep_order_and_get_the_footer(self):
        prompt = srv.render_prompt(
            [{"role": "system", "content": "S"}, {"role": "assistant", "content": "A"},
             {"role": "user", "content": "U"}],
            "footer-note",
        )
        self.assertEqual("[system]\nS\n\n[assistant]\nA\n\n[user]\nU\n\nfooter-note", prompt)

    def test_blank_and_list_content(self):
        prompt = srv.render_prompt(
            [{"role": "user", "content": ""}, {"role": "user", "content": [{"type": "text", "text": "T"}, "junk"]},
             "junk"], "")
        self.assertEqual("[user]\nT", prompt)

    def test_completion_response_matches_client_contract(self):
        body = srv.completion_response("codex", FAKE_REPLY, prompt_chars=400)
        choice = body["choices"][0]
        self.assertEqual(("assistant", FAKE_REPLY, "stop"),
                         (choice["message"]["role"], choice["message"]["content"], choice["finish_reason"]))
        self.assertEqual(body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"],
                         body["usage"]["total_tokens"])
        self.assertEqual(100, body["usage"]["prompt_tokens"])

    def test_exec_argv_reads_prompt_from_stdin(self):
        runner = srv.CodexRunner(codex="codex.cmd", sandbox_dir=pathlib.Path("sb"), model="", ask_for_approval="",
                                 codex_args=["--json"])
        argv = runner.exec_argv(pathlib.Path("last.txt"))
        self.assertEqual(["codex.cmd", "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--cd", "sb",
                          "--json", "--output-last-message", "last.txt", "-"], argv)
        self.assertEqual("--sandbox", argv[2])
        self.assertEqual("read-only", argv[3])


class ServerTests(unittest.TestCase):
    """The HTTP contract over a real local server and a real fake-codex child process."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="mock-llm-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self._quiet = mock.patch.object(srv, "emit")
        self._quiet.start()
        self.addCleanup(self._quiet.stop)

    def start(self, mode="ok", **runner_kwargs):
        env = FakeCodexEnv(self.tmp, mode, sleep=runner_kwargs.pop("sleep", 60))
        env.__enter__()
        self.addCleanup(env.__exit__, None, None, None)
        runner = env.runner(**runner_kwargs)
        server = srv.serve(runner, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.env, self.server = env, server
        self.base = "http://127.0.0.1:%d" % server.server_address[1]
        return self.base

    def chat(self, messages, base=None, **extra):
        return http_json("POST", (base or self.base) + "/v1/chat/completions",
                         {"model": "codex", "messages": messages, "temperature": 0.25, "max_tokens": 2048,
                          "response_format": {"type": "json_object"}, **extra})

    def test_health_and_models(self):
        self.start()
        status, health = http_json("GET", self.base + "/health")
        self.assertEqual((200, "ok", 0), (status, health["status"], health["active"]))
        for path in ("/v1/models", "/models"):
            status, body = http_json("GET", self.base + path)
            self.assertEqual((200, "list", "codex"), (status, body["object"], body["data"][0]["id"]))

    def test_chat_returns_codex_final_message_without_the_noise(self):
        self.start()
        status, body = self.chat([{"role": "system", "content": "be an investigator"},
                                  {"role": "assistant", "content": '{"action":"tool"}'},
                                  {"role": "user", "content": "tool result"}])
        self.assertEqual(200, status)
        self.assertEqual(FAKE_REPLY, body["choices"][0]["message"]["content"])
        self.assertEqual("codex", body["model"])
        echoed = self.env.echo.read_text(encoding="utf-8")
        self.assertTrue(echoed.startswith("[system]\nbe an investigator\n\n[assistant]\n{\"action\":\"tool\"}\n\n"
                                          "[user]\ntool result\n\n"), echoed[:200])
        self.assertIn("Reply with ONLY the next assistant message", echoed)

    def test_codex_runs_read_only_in_the_sandbox(self):
        self.start()
        status, _ = self.chat([{"role": "user", "content": "x"}])
        self.assertEqual(200, status)
        argv = json.loads((self.tmp / "argv.json").read_text(encoding="utf-8"))
        self.assertEqual("exec", argv[0])
        self.assertEqual(["--sandbox", "read-only"], argv[1:3])
        self.assertEqual(str(self.env.sandbox), argv[argv.index("--cd") + 1])
        self.assertEqual("never", argv[argv.index("--ask-for-approval") + 1])
        self.assertEqual("-", argv[-1])

    def test_stream_and_bad_requests_are_rejected(self):
        self.start()
        self.assertEqual(400, self.chat([{"role": "user", "content": "x"}], stream=True)[0])
        self.assertEqual(400, self.chat([])[0])
        self.assertEqual(400, http_json("POST", self.base + "/v1/chat/completions", {"messages": "x"})[0])
        self.assertEqual(404, http_json("GET", self.base + "/v1/loads")[0])

    def test_prefix_free_path_also_works(self):
        self.start()
        status, _ = http_json("POST", self.base + "/chat/completions",
                              {"model": "codex", "messages": [{"role": "user", "content": "x"}]})
        self.assertEqual(200, status)

    def test_failed_codex_maps_to_502(self):
        self.start(mode="fail")
        status, body = self.chat([{"role": "user", "content": "x"}])
        self.assertEqual((502, "codex_exec_failed"), (status, body["error"]["code"]))
        self.assertIn("simulated crash", body["error"]["message"])

    def test_empty_codex_output_maps_to_502(self):
        self.start(mode="empty")
        status, body = self.chat([{"role": "user", "content": "x"}])
        self.assertEqual((502, "codex_empty_output"), (status, body["error"]["code"]))

    def test_timed_out_codex_maps_to_504(self):
        self.start(mode="slow", sleep=60, timeout=2.0)
        started = time.monotonic()
        status, body = self.chat([{"role": "user", "content": "x"}])
        self.assertEqual((504, "codex_timeout"), (status, body["error"]["code"]))
        self.assertLess(time.monotonic() - started, 30.0)

    def test_full_slots_map_to_503(self):
        self.start(mode="slow", sleep=8, max_concurrency=1, timeout=30.0, queue_wait=1.0)
        first = {}
        thread = threading.Thread(
            target=lambda: first.update(status=self.chat([{"role": "user", "content": "first"}])[0]), daemon=True)
        thread.start()
        deadline = time.monotonic() + 20
        while self.server.runner.active < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertEqual(1, self.server.runner.active)
        status, body = self.chat([{"role": "user", "content": "second"}])
        self.assertEqual((503, "server_busy"), (status, body["error"]["code"]))
        thread.join(timeout=60)
        self.assertEqual(200, first.get("status"))

    def test_taken_port_is_actionable(self):
        self.start()
        with self.assertRaises(srv.StartupError) as caught:
            srv.serve(self.server.runner, host="127.0.0.1", port=self.server.server_address[1])
        self.assertIn("端口", caught.exception.title)
        self.assertIn("netstat", caught.exception.report())

    def test_no_output_last_message_flag_reads_stdout(self):
        self.start()
        runner = srv.CodexRunner(codex=self.server.runner.codex, sandbox_dir=self.env.sandbox, use_last_message=False)
        result = runner.run("say it")
        self.assertEqual(0, result.returncode)
        self.assertNotIn("--output-last-message", runner.exec_argv(None))
        server2 = srv.serve(runner, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server2.serve_forever, daemon=True)
        thread.start()
        try:
            base2 = "http://127.0.0.1:%d" % server2.server_address[1]
            # Without --output-last-message the stdout fallback is only the tail; here the fake prints the reply last.
            status, body = self.chat([{"role": "user", "content": "x"}], base=base2)
            self.assertEqual(200, status)
            self.assertTrue(body["choices"][0]["message"]["content"].strip().endswith(FAKE_REPLY))
        finally:
            server2.shutdown()
            server2.server_close()


class ClientHistoryTests(unittest.TestCase):
    """`OpenAICompatibleLLMClient` with and without `history`."""

    def call(self, responses, **kwargs):
        client = make_client()
        opened = mock.patch.object(lc._DIRECT_OPENER, "open", side_effect=[FakeResponse(r) for r in responses])
        with opened as open_mock:
            client.chat_json_with_stats("SYS", "USER", history=kwargs.get("history"))
        return [sent_payload(call) for call in open_mock.call_args_list]

    def test_without_history_sends_exactly_two_messages(self):
        (payload,) = self.call([good_payload('{"action":"propose_candidate"}')])
        self.assertEqual([{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}],
                         payload["messages"])

    def test_history_becomes_real_turns_before_the_new_user_message(self):
        history = [{"role": "assistant", "content": '{"action":"tool"}'},
                   {"role": "user", "content": "tool result"}]
        (payload,) = self.call([good_payload(FAKE_REPLY)], history=history)
        self.assertEqual(["system", "assistant", "user", "user"], [m["role"] for m in payload["messages"]])
        self.assertEqual("tool result", payload["messages"][2]["content"])
        self.assertEqual("USER", payload["messages"][3]["content"])
        self.assertEqual("json_object", payload["response_format"]["type"])

    def test_unusable_history_turns_are_skipped(self):
        history = [{"role": "assistant", "content": "   "}, {"role": "tool", "content": "x"}, "junk",
                   {"role": "assistant", "content": "kept"}]
        (payload,) = self.call([good_payload(FAKE_REPLY)], history=history)
        self.assertEqual(["system", "assistant", "user"], [m["role"] for m in payload["messages"]])
        self.assertEqual("kept", payload["messages"][1]["content"])

    def test_retry_after_bad_json_keeps_history_and_appends_the_notice(self):
        history = [{"role": "assistant", "content": '{"action":"tool"}'},
                   {"role": "user", "content": "tool result"}]
        first, second = self.call([good_payload("no json at all"), good_payload(FAKE_REPLY)], history=history)
        for payload in (first, second):
            self.assertEqual(["system", "assistant", "user", "user"], [m["role"] for m in payload["messages"]])
        self.assertEqual("USER", first["messages"][-1]["content"])
        self.assertTrue(second["messages"][-1]["content"].startswith("USER\nPrevious response was truncated"))
        self.assertIn("tool result", second["messages"][2]["content"])

    def test_history_alone_is_not_enough_to_pass_the_json_gate(self):
        client = make_client()
        opened = mock.patch.object(lc._DIRECT_OPENER, "open", return_value=FakeResponse(good_payload("still no json")))
        with opened, self.assertRaises(ValueError):
            client.chat_json_with_stats("SYS", "USER", history=[{"role": "assistant", "content": '{"action":"tool"}'}])

    def test_chat_json_passes_history_through(self):
        client = make_client()
        with mock.patch.object(client, "chat_json_with_stats", return_value=({"action": "x"}, 1.0, 2.0)) as stats:
            client.chat_json("S", "U", history=[{"role": "assistant", "content": "a"}])
        self.assertEqual([{"role": "assistant", "content": "a"}], stats.call_args.kwargs["history"])


class LimitTests(unittest.TestCase):
    """`REDRSI_INV_*` / `REDRSI_LLM_MULTI_TURN` parsing and the budget override."""

    WF = {"inv_soft_steps": 2, "inv_soft_sec": 40.0, "inv_hard_steps": 3, "inv_hard_sec": 80.0}

    def test_env_limits_and_defaults(self):
        self.assertEqual(6000, step_preview_chars({}))
        self.assertEqual(12345, step_preview_chars({"REDRSI_INV_STEP_CHARS": "12345"}))
        self.assertEqual(6000, step_preview_chars({"REDRSI_INV_STEP_CHARS": "abc"}))
        self.assertEqual(6000, step_preview_chars({"REDRSI_INV_STEP_CHARS": "-5"}))
        self.assertEqual(6000, step_preview_chars({"REDRSI_INV_STEP_CHARS": "inf"}))
        self.assertEqual(200, step_preview_chars({"REDRSI_INV_STEP_CHARS": "10"}))
        self.assertEqual(40000, context_chars({}))
        self.assertEqual(90000, context_chars({"REDRSI_INV_CONTEXT_CHARS": "90000"}))

    def test_multi_turn_switch(self):
        self.assertFalse(multi_turn_enabled({}))
        for value in ("1", "true", "YES", " On "):
            self.assertTrue(multi_turn_enabled({"REDRSI_LLM_MULTI_TURN": value}), value)
        self.assertFalse(multi_turn_enabled({"REDRSI_LLM_MULTI_TURN": "0"}))

    def test_llm_timeout(self):
        self.assertEqual(120.0, investigation_llm_timeout(env={}))
        self.assertEqual(300.0, investigation_llm_timeout(env={"REDRSI_INV_LLM_TIMEOUT_SEC": "300"}))
        self.assertEqual(120.0, investigation_llm_timeout(env={"REDRSI_INV_LLM_TIMEOUT_SEC": "0"}))
        self.assertEqual(120.0, investigation_llm_timeout())

    def test_budget_from_workflow_config_without_env(self):
        budget = InvestigationBudget.from_workflow_config(self.WF, {})
        self.assertEqual((2, 40.0, 3, 80.0), (budget.soft_steps, budget.soft_sec, budget.hard_steps, budget.hard_sec))

    def test_env_overrides_the_workflow_budget(self):
        budget = InvestigationBudget.from_workflow_config(self.WF, {
            "REDRSI_INV_SOFT_STEPS": "6", "REDRSI_INV_SOFT_SEC": "300",
            "REDRSI_INV_HARD_STEPS": "15", "REDRSI_INV_HARD_SEC": "900"})
        self.assertEqual((6, 300.0, 15, 900.0), (budget.soft_steps, budget.soft_sec, budget.hard_steps, budget.hard_sec))

    def test_partial_env_is_clamped_by_the_hard_budget(self):
        budget = InvestigationBudget.from_workflow_config(self.WF, {"REDRSI_INV_SOFT_STEPS": "9"})
        self.assertEqual(3, budget.soft_steps)


class InvestigatorTurnTests(unittest.TestCase):
    """The ReAct loop in single-turn and multi-turn mode, over real read-only tools."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="investigator-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        (self.tmp / "mod.py").write_text("def foo():\n    return '%s'\n" % ("x" * 400), encoding="utf-8")
        self.toolbox = InvestigationToolbox(engine_dir=self.tmp, runtime_snapshot={"flag": "value"})
        self.budget = InvestigationBudget(soft_steps=8, soft_sec=60.0, hard_steps=12, hard_sec=120.0)

    def run_loop(self, replies, conversation=None):
        runner, seen = script_runner(replies)
        investigator = NativeReActInvestigator(runner, conversation=conversation)
        report = investigator.investigate(round_num=1, toolbox=self.toolbox, task_notes=Notes(),
                                          context={"hotspots": []}, budget=self.budget,
                                          out_dir=self.tmp / ("out-%d" % len(list(self.tmp.glob("out-*")))))
        return report, seen

    def test_single_turn_prompt_shape_is_unchanged(self):
        report, seen = self.run_loop([read_tool(1), read_tool(2), {"action": "propose_candidate", "summary": "s"}])
        self.assertEqual("propose_candidate", report["status"])
        self.assertEqual([0, 1, 2], [len(ctx["prior_steps"]) for ctx in seen])
        self.assertFalse(any("conversation" in ctx or "turn_prompt" in ctx for ctx in seen))

    def test_single_turn_preview_honours_the_step_limit(self):
        big = {"ok": True, "path": "mod.py", "content": "y" * 20000}
        with mock.patch.object(self.toolbox, "execute_tool", return_value=(big, True)):
            report, seen = self.run_loop([read_tool(1), {"action": "propose_candidate", "summary": "s"}])
        preview = seen[1]["prior_steps"][0]["output_preview"]
        self.assertGreater(len(preview), 600)          # the old hard-coded cap is gone
        self.assertLess(len(preview), 6000 * 1.25)
        self.assertIn("truncated", preview)

    def test_step_limit_is_configurable(self):
        big = {"ok": True, "path": "mod.py", "content": "y" * 20000}
        with mock.patch.object(self.toolbox, "execute_tool", return_value=(big, True)), \
                mock.patch.dict(os.environ, {"REDRSI_INV_STEP_CHARS": "900"}):
            report, seen = self.run_loop([read_tool(1), {"action": "propose_candidate", "summary": "s"}])
        self.assertLess(len(seen[1]["prior_steps"][0]["output_preview"]), 900 * 1.25)

    def test_single_turn_context_budget_drops_oldest_previews_first(self):
        # Three previews of ~3040 chars each; a 5000-char budget must drop the first two and keep the newest whole.
        big = {"ok": True, "path": "mod.py", "content": "y" * 3000}
        replies = [read_tool(step) for step in range(1, 4)] + [{"action": "propose_candidate", "summary": "s"}]
        with mock.patch.object(self.toolbox, "execute_tool", return_value=(big, True)), \
                mock.patch.dict(os.environ, {"REDRSI_INV_CONTEXT_CHARS": "5000"}):
            report, seen = self.run_loop(replies)
        previews = [entry["output_preview"] for entry in seen[3]["prior_steps"]]
        self.assertEqual(3, len(previews))
        self.assertTrue(previews[0].startswith("[dropped"), previews[0][:60])
        self.assertTrue(previews[1].startswith("[dropped"), previews[1][:60])
        self.assertIn('"content"', previews[2])

    def test_multi_turn_replays_turns_as_messages(self):
        replies = [read_tool(1), read_tool(2), {"action": "propose_candidate", "summary": "s"}]
        report, seen = self.run_loop(replies, conversation=ConversationHistory())
        self.assertEqual("propose_candidate", report["status"])
        self.assertEqual([], [m["role"] for m in seen[0]["conversation"]])
        self.assertEqual("", seen[0]["turn_prompt"])
        self.assertEqual(["assistant"], [m["role"] for m in seen[1]["conversation"]])
        self.assertEqual(["assistant", "user", "assistant"], [m["role"] for m in seen[2]["conversation"]])
        self.assertFalse(any("prior_steps" in ctx for ctx in seen))
        self.assertEqual(read_tool(1), json.loads(seen[1]["conversation"][0]["content"]))
        self.assertTrue(seen[1]["turn_prompt"].startswith("## Result of your step-1 tool call"))
        self.assertIn('"tool": "read_file_range"', seen[1]["turn_prompt"])
        self.assertIn("def foo", seen[1]["turn_prompt"])
        self.assertEqual(seen[1]["turn_prompt"], seen[2]["conversation"][1]["content"])

    def test_multi_turn_context_budget_drops_whole_oldest_turns(self):
        big = {"ok": True, "path": "mod.py", "content": "y" * 1500}
        replies = [read_tool(step) for step in range(1, 5)] + [{"action": "propose_candidate", "summary": "s"}]
        with mock.patch.object(self.toolbox, "execute_tool", return_value=(big, True)):
            report, seen = self.run_loop(replies, conversation=ConversationHistory(max_total_chars=2500))
        last = seen[4]
        self.assertGreaterEqual(last["conversation_omitted_turns"], 1)
        roles = [m["role"] for m in last["conversation"]]
        self.assertEqual("assistant", roles[0])
        self.assertEqual(["assistant", "user"] * (len(roles) // 2) + ["assistant"], roles)
        self.assertLessEqual(sum(len(m["content"]) for m in last["conversation"]), 2500)
        self.assertTrue(last["turn_prompt"].startswith("## Result of your step-4 tool call"))

    def test_granted_budget_extension_is_the_next_user_message(self):
        replies = [read_tool(1), {"action": "extend_budget", "reason": "need to confirm the exact symbol name"},
                   {"action": "propose_candidate", "summary": "s"}]
        report, seen = self.run_loop(replies, conversation=ConversationHistory())
        self.assertTrue(seen[2]["turn_prompt"].startswith("## Budget extended after your step-2 request"))
        self.assertIn("soft limit", seen[2]["turn_prompt"])
        self.assertEqual("propose_candidate", report["status"])

    def test_refused_budget_extension_is_reported_too(self):
        replies = [read_tool(1), read_tool(2), {"action": "extend_budget", "reason": "short"},
                   {"action": "propose_candidate", "summary": "s"}]
        report, seen = self.run_loop(replies, conversation=ConversationHistory())
        self.assertTrue(seen[3]["turn_prompt"].startswith("## Budget extension refused"))
        self.assertEqual(4, report["steps_used"])

    def test_history_omission_is_signalled_to_the_next_step(self):
        history = ConversationHistory(max_total_chars=10)
        history.add_assistant({"action": "tool", "tool": "x", "args": {}})
        history.add_user("u" * 500)
        history.add_assistant({"action": "tool", "tool": "y", "args": {}})
        history.add_user("latest turn")
        earlier, omitted = history.snapshot()
        self.assertEqual(1, omitted)
        self.assertEqual([{"role": "assistant", "content": '{"action": "tool", "tool": "y", "args": {}}'}], earlier)
        self.assertEqual("latest turn", history.pending_user)


class EndToEndTests(unittest.TestCase):
    """investigator -> real solver client -> HTTP -> fake codex child -> parsed reply."""

    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="mock-llm-e2e-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        quiet = mock.patch.object(srv, "emit")
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_investigation_round_over_the_mock_endpoint(self):
        env = FakeCodexEnv(self.tmp, "react")
        env.__enter__()
        self.addCleanup(env.__exit__, None, None, None)
        server = srv.serve(env.runner(), host="127.0.0.1", port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        (self.tmp / "engine").mkdir()
        (self.tmp / "engine" / "mod.py").write_text("def foo():\n    return 1\n", encoding="utf-8")

        with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": "http://127.0.0.1:%d/v1" % server.server_address[1],
                                          "OPENAI_MODEL": "", "REDRSI_LLM_MODEL": "", "ORSI_LLM_MODEL": "",
                                          "OPEN_RSI_LLM_MODEL": ""}):
            client = lc.OpenAICompatibleLLMClient()
        self.assertEqual("codex", client.model)
        sent = []

        def step_runner(name, sys_pr, step_ctx, out_dir):
            history = [dict(m) for m in step_ctx["conversation"]]
            user_prompt = step_ctx["turn_prompt"] or json.dumps(step_ctx["runtime_overview"])
            sent.append(([m["role"] for m in history], user_prompt[:40]))
            reply, elapsed_s, tok_s = client.chat_json_with_stats(
                sys_pr, user_prompt, temperature=0.25, timeout=60.0, max_tokens=2048,
                agent_id="agent_e2e", history=history)
            self.assertGreater(tok_s, 0.0)
            self.assertLess(elapsed_s, 60.0)
            return reply, {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}

        investigator = NativeReActInvestigator(step_runner, conversation=ConversationHistory())
        report = investigator.investigate(
            round_num=1, toolbox=InvestigationToolbox(engine_dir=self.tmp / "engine", runtime_snapshot={}),
            task_notes=Notes(), context={"hotspots": []},
            budget=InvestigationBudget(soft_steps=6, soft_sec=60.0, hard_steps=9, hard_sec=90.0),
            out_dir=self.tmp / "round")

        self.assertEqual("propose_candidate", report["status"])
        self.assertEqual(3, report["steps_used"])       # two tool calls, then the proposal
        self.assertEqual([[], ["assistant"], ["assistant", "user", "assistant"]], [roles for roles, _ in sent])
        self.assertTrue(sent[1][1].startswith("## Result of your step-1 tool call"), sent[1][1])
        self.assertTrue(sent[2][1].startswith("## Result of your step-2 tool call"), sent[2][1])
        echoed = env.echo.read_text(encoding="utf-8")       # the prompt of the last (step 3) request
        self.assertLess(echoed.index("[system]"), echoed.index("[assistant]"))
        self.assertLess(echoed.index('"tool": "read_file_range"'), echoed.index("step-1 tool call"))
        self.assertLess(echoed.index("step-1 tool call"), echoed.index("step-2 tool call"))
        self.assertEqual(3, len(sent))


if __name__ == "__main__":
    unittest.main()
