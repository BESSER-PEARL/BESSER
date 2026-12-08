"""The ``claude-code`` provider: the Spec-Driven Agent on the user's installed Claude Code CLI.

A fake ``claude`` executable (a Python script) prints what the real CLI prints with
``-p --output-format stream-json`` (shapes captured from Claude Code 2.1.335): the
reply on the last ``result`` line, or the not-signed-in / usage-limit error lines.
Each test drives the provider end to end through it, so the flags, the prompt on
stdin, the environment, the reply parsing and the error mapping are all exercised.
"""

from __future__ import annotations

import json
import os
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from besser.llm.pricing import PRICE_SOURCES
from besser.llm.retry import is_quota_exhausted, is_rate_limit
from besser.spec_driven_agent.errors import (
    ContextWindowExceeded,
    DeadlineReached,
    InvalidApiKeyError,
    UpstreamLLMError,
)
from besser.spec_driven_agent.execution.deadline import Deadline, under_deadline
from besser.spec_driven_agent.providers import cli_client
from besser.spec_driven_agent.providers.cli_client import (
    NOT_SIGNED_IN,
    ClaudeCodeCLIProvider,
    local_engine_available,
    local_engine_status,
)
from besser.spec_driven_agent.providers.llm_client import _ToolUseBlock, create_llm_client

FAKE_CLAUDE = r'''
import json, os, sys, time
log = os.environ["FAKE_CLAUDE_LOG"]
steps = json.load(open(os.environ["FAKE_CLAUDE_STEPS"]))
calls = sorted(name for name in os.listdir(log) if name.startswith("call-"))
n = len(calls)
step = steps[min(n, len(steps) - 1)]
argv = sys.argv[1:]
system = open(argv[argv.index("--system-prompt-file") + 1]).read()
record = {"argv": argv, "stdin": sys.stdin.read(), "system": system, "cwd": os.getcwd(),
          "env": {k: v for k, v in os.environ.items()}}
json.dump(record, open(os.path.join(log, "call-%02d.json" % n), "w"))
def out(event):
    print(json.dumps(event), flush=True)
out({"type": "system", "subtype": "init", "tools": [], "model": "claude-sonnet-5-5"})
if step.get("sleep"):
    time.sleep(step["sleep"])
if step.get("auth"):
    out({"type": "assistant", "message": {"content": [{"type": "text", "text": "Not logged in"}]},
         "error": "authentication_failed"})
    out({"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"})
    sys.exit(1)
if step.get("rate"):
    out({"type": "assistant", "message": {"content": []}, "error": "rate_limit"})
    out({"type": "result", "subtype": "success", "is_error": True, "result": "Claude AI usage limit reached|1796882400"})
    sys.exit(1)
if step.get("too_long"):
    out({"type": "result", "subtype": "success", "is_error": True, "result": "Prompt is too long"})
    sys.exit(1)
if step.get("garbage"):
    print("Segmentation fault")
    sys.exit(0)
result = {"type": "result", "subtype": "success", "is_error": False, "result": step["reply"],
          "stop_reason": step.get("stop_reason", "end_turn"), "total_cost_usd": 0.42}
if step.get("usage", True):
    result["usage"] = {"input_tokens": 12, "cache_creation_input_tokens": 300, "cache_read_input_tokens": 900,
                       "output_tokens": 40}
    result["modelUsage"] = {"claude-sonnet-5-5": {"inputTokens": 12, "outputTokens": 40}}
out({"type": "assistant", "message": {"model": "claude-sonnet-5-5", "content": [{"type": "text", "text": step["reply"]}]}})
out(result)
'''

WRITE_FILE = {
    "name": "write_file",
    "description": "Write a file.",
    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                     "required": ["path", "content"]},
}
TASKS = {"name": "submit_tasks", "description": "Submit tasks.",
         "input_schema": {"type": "object", "properties": {"tasks": {"type": "array", "items": {"type": "string"}}}}}


def _call(name: str, **inputs) -> dict:
    return {"name": name, "input": inputs}


def _contract(*calls: dict, text: str = "") -> str:
    return json.dumps({"text": text, "tool_calls": list(calls)})


class FakeCLI:
    """The fake executable plus what each of its runs received."""

    def __init__(self, tmp_path: Path, monkeypatch):
        self.path = tmp_path / "claude"
        self.path.write_text(f"#!{sys.executable}\n{FAKE_CLAUDE}", encoding="utf-8")
        self.path.chmod(self.path.stat().st_mode | stat.S_IEXEC)
        self.log = tmp_path / "log"
        self.log.mkdir()
        self.steps = tmp_path / "steps.json"
        monkeypatch.setenv("FAKE_CLAUDE_LOG", str(self.log))
        monkeypatch.setenv("FAKE_CLAUDE_STEPS", str(self.steps))

    def script(self, *steps: dict) -> None:
        self.steps.write_text(json.dumps(list(steps)), encoding="utf-8")

    def calls(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.log.glob("call-*.json"))]

    def prompt(self, index: int = -1) -> str:
        message = json.loads(self.calls()[index]["stdin"])
        assert message["type"] == "user"
        return message["message"]["content"][0]["text"]

    def client(self, **kwargs) -> ClaudeCodeCLIProvider:
        # The per-call engine; the session engine has its own tests (test_claude_code_session.py).
        return ClaudeCodeCLIProvider(str(self.path), session=False, **kwargs)


@pytest.fixture
def fake(tmp_path, monkeypatch) -> FakeCLI:
    return FakeCLI(tmp_path, monkeypatch)


def _ask(client, tools=(WRITE_FILE,), **kwargs):
    return client.chat("You are the BESSER harness.", [{"role": "user", "content": "Write hello.txt"}],
                       list(tools), **kwargs)


# ======================================================================
# Success
# ======================================================================

def test_a_tool_call_comes_back_as_the_harness_blocks(fake):
    fake.script({"reply": _contract(_call("write_file", path="hello.txt", content="hi\n"), text="Writing it.")})
    result = _ask(fake.client())

    assert result["stop_reason"] == "tool_use"
    text, call = result["content"]
    assert (text.type, text.text) == ("text", "Writing it.")
    assert isinstance(call, _ToolUseBlock)
    assert (call.type, call.name, call.input) == ("tool_use", "write_file", {"path": "hello.txt", "content": "hi\n"})
    assert call.id.startswith("toolu_cli_")


def test_the_cli_runs_with_no_tools_no_session_and_the_harness_prompt(fake):
    fake.script({"reply": _contract(_call("write_file", path="a", content="b"))})
    _ask(fake.client(model="claude-haiku-4-5"))

    run = fake.calls()[0]
    argv = run["argv"]
    assert argv[:5] == ["-p", "--input-format", "stream-json", "--output-format", "stream-json"]
    assert argv[argv.index("--tools") + 1] == ""
    for flag in ("--verbose", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"):
        assert flag in argv
    assert argv[argv.index("--setting-sources") + 1] == "user"
    assert argv[argv.index("--model") + 1] == "claude-haiku-4-5"
    # The harness's own system text, then the contract and the tool schemas.
    assert run["system"].startswith("You are the BESSER harness.")
    assert '"tool_calls"' in run["system"] and '"name": "write_file"' in run["system"]
    assert "Write hello.txt" in fake.prompt()
    # A scratch cwd, removed afterwards.
    assert Path(run["cwd"]).name.startswith("besser_llm_cli_")
    assert not Path(run["cwd"]).exists()


def test_the_cli_environment_drops_the_host_session_and_besser_secrets(fake, monkeypatch):
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "host")
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", "local-secret")
    monkeypatch.setenv("BESSER_FREE_LLM_TOKEN", "server-secret")
    monkeypatch.setenv("BESSER_CLI_ENV_ANTHROPIC_API_KEY", "users-own-key")
    fake.script({"reply": _contract(_call("write_file", path="a", content="b"))})
    _ask(fake.client(max_tokens=32768))

    env = fake.calls()[0]["env"]
    for gone in ("CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "BESSER_LOCAL_TOKEN", "BESSER_FREE_LLM_TOKEN",
                 "BESSER_CLI_ENV_ANTHROPIC_API_KEY", "FAKE_NOTHING"):
        assert gone not in env
    assert env["ANTHROPIC_API_KEY"] == "users-own-key"
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "32768"
    # The user's CLAUDE.md and auto-memory are not BESSER's instructions.
    assert (env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"], env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"]) == ("1", "1")
    assert env["HOME"] == os.environ["HOME"]


def test_usage_counts_the_cli_tokens_at_no_cost(fake):
    fake.script({"reply": _contract(_call("write_file", path="a", content="b"))})
    client = fake.client()
    _ask(client)

    usage = client.usage
    assert (usage.input_tokens, usage.output_tokens, usage.cache_creation_tokens, usage.cache_read_tokens) == (
        12, 40, 300, 900)
    assert usage.estimated_cost == 0  # the result line's total_cost_usd is not BESSER's spend
    summary = usage.summary()
    assert summary["pricing"]["source"] == "user_cli_plan" in PRICE_SOURCES
    # A process on the user's machine (pricing.ROUTE_KINDS); the source says the user's plan pays.
    assert summary["pricing"]["route_kind"] == "self_hosted"
    assert summary["model"] == "claude-code"
    assert usage.served_model == "claude-sonnet-5-5"
    assert "provider_reported_cost_usd" not in summary


def test_usage_without_a_usage_line_is_estimated(fake):
    fake.script({"reply": _contract(_call("write_file", path="a", content="b")), "usage": False})
    client = fake.client()
    _ask(client)
    assert client.usage.input_tokens > 0 and client.usage.output_tokens > 0
    assert client.usage.summary()["estimated_token_api_calls"] == 1


def test_a_final_answer_ends_the_turn(fake):
    fake.script({"reply": _contract(text="All done.")})
    result = _ask(fake.client())
    assert result["stop_reason"] == "end_turn"
    assert [b.text for b in result["content"]] == ["All done."]


def test_prose_without_json_is_a_final_answer(fake):
    fake.script({"reply": "The app is complete."})
    result = _ask(fake.client())
    assert result["stop_reason"] == "end_turn"
    assert result["content"][0].text == "The app is complete."
    assert len(fake.calls()) == 1


def test_a_lenient_reply_is_still_read(fake):
    # Prose around a fenced block, a differently-cased name, stringified input, text after it.
    reply = ('Here you go:\n```json\n{"tool_calls": [{"name": "Write_File", '
             '"input": "{\\"path\\": \\"a.txt\\", \\"content\\": \\"x\\"}"}]}\n```\nDecisions I made: none')
    fake.script({"reply": reply})
    result = _ask(fake.client())
    call = result["content"][0]
    assert (call.name, call.input) == ("write_file", {"path": "a.txt", "content": "x"})


def test_raw_newlines_inside_a_string_are_accepted(fake):
    # A model writing file content often puts literal line breaks in the JSON string.
    fake.script({"reply": '{"tool_calls": [{"name": "write_file", "input": {"path": "a.py", '
                          '"content": "line 1\nline 2\n"}}]}'})  # \n: real line breaks in the reply
    result = _ask(fake.client())
    assert result["content"][0].input == {"path": "a.py", "content": "line 1\nline 2\n"}
    assert len(fake.calls()) == 1


def test_a_stringified_array_argument_is_decoded_against_the_schema(fake):
    fake.script({"reply": json.dumps({"tool_calls": [{"name": "submit_tasks", "input": {"tasks": '["a", "b"]'}}]})})
    result = _ask(fake.client(), tools=(TASKS,), force_tool="submit_tasks")
    assert result["content"][0].input == {"tasks": ["a", "b"]}


def test_the_history_is_rendered_with_earlier_calls_and_results(fake):
    fake.script({"reply": _contract(text="ok")})
    messages = [
        {"role": "user", "content": "Build the app"},
        {"role": "assistant", "content": [_ToolUseBlock("toolu_1", "write_file", {"path": "m.py", "content": "x"})]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "Wrote m.py",
                                      "is_error": False}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "secret"},
                                          {"type": "text", "text": "Now the test."},
                                          {"type": "tool_use", "id": "toolu_2", "name": "write_file",
                                           "input": {"path": "t.py", "content": "y"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "is_error": True,
                                      "content": [{"type": "text", "text": "disk full"}]}]},
    ]
    fake.client().chat("sys", messages, [WRITE_FILE])
    prompt = fake.prompt()
    assert prompt.index("Build the app") < prompt.index('"toolu_1"') < prompt.index("Wrote m.py")
    assert '<tool_result id="toolu_1" name="write_file">' in prompt
    assert '<tool_result id="toolu_2" name="write_file" is_error="true">\ndisk full' in prompt
    assert "Now the test." in prompt and "secret" not in prompt
    assert prompt.rstrip().endswith("as the system prompt describes.")


def test_a_plain_completion_has_no_contract(fake):
    fake.script({"reply": "Just text."})
    result = fake.client().chat("Summarise.", [{"role": "user", "content": "x"}], [])
    assert result == {"stop_reason": "end_turn", "content": [result["content"][0]]}
    assert result["content"][0].text == "Just text."
    assert fake.calls()[0]["system"] == "Summarise."


def test_a_reply_cut_at_the_output_limit_reports_max_tokens(fake):
    fake.script({"reply": '{"tool_calls": [{"name": "write_file", "input": {"path": "a", "content": "unfinish',
                 "stop_reason": "max_tokens"})
    result = _ask(fake.client())
    assert result["stop_reason"] == "max_tokens"
    assert len(fake.calls()) == 1  # the harness's truncation recovery asks again, not the provider


def test_chat_stream_yields_one_chunk_then_the_message(fake):
    fake.script({"reply": _contract(_call("write_file", path="a", content="b"), text="Writing.")})
    events = list(fake.client().chat_stream("sys", [{"role": "user", "content": "go"}], [WRITE_FILE]))
    assert [e["type"] for e in events] == ["text_delta", "message_done"]
    assert events[0]["text"] == "Writing."
    assert events[1]["stop_reason"] == "tool_use"


# ======================================================================
# Retries of an unusable reply
# ======================================================================

def test_malformed_json_is_asked_again_once(fake):
    fake.script({"reply": '{"tool_calls": [{"name": "write_file", "input": {"path": '},
                {"reply": _contract(_call("write_file", path="a", content="b"))})
    result = _ask(fake.client())
    assert result["content"][0].name == "write_file"
    assert len(fake.calls()) == 2
    assert "Your previous reply could not be used" in fake.prompt(1)


def test_malformed_json_twice_raises(fake):
    fake.script({"reply": '{"tool_calls": [{"name": '})
    with pytest.raises(UpstreamLLMError, match="outside the tool-call format"):
        _ask(fake.client())
    assert len(fake.calls()) == 2


def test_a_wrong_tool_is_asked_again_with_the_tool_names(fake):
    fake.script({"reply": _contract(_call("create_file", path="a"))},
                {"reply": _contract(_call("write_file", path="a", content="b"))})
    result = _ask(fake.client())
    assert result["content"][0].name == "write_file"
    assert "'create_file', which is not one of the tools (write_file)" in fake.prompt(1)


def test_a_wrong_tool_twice_goes_to_the_executor_like_a_native_call(fake):
    fake.script({"reply": _contract(_call("create_file", path="a"))})
    result = _ask(fake.client())
    assert result["stop_reason"] == "tool_use"
    assert result["content"][0].name == "create_file"


def test_a_forced_tool_missing_then_present(fake):
    fake.script({"reply": _contract(text="Here are the tasks: a, b")},
                {"reply": _contract(_call("submit_tasks", tasks=["a", "b"]))})
    result = _ask(fake.client(), tools=(TASKS,), force_tool="submit_tasks")
    assert result["content"][0].name == "submit_tasks"
    assert "This reply must call the `submit_tasks` tool." in fake.prompt(0)
    assert "it did not call the `submit_tasks` tool" in fake.prompt(1)


def test_a_forced_tool_missing_twice_raises(fake):
    fake.script({"reply": "tasks: a, b"})
    with pytest.raises(UpstreamLLMError, match="submit_tasks"):
        _ask(fake.client(), tools=(TASKS,), force_tool="submit_tasks")
    assert len(fake.calls()) == 2


# ======================================================================
# Failures
# ======================================================================

def test_not_signed_in_is_the_auth_error_with_the_command_to_run(fake):
    fake.script({"auth": True})
    with pytest.raises(InvalidApiKeyError) as exc:
        _ask(fake.client())
    assert str(exc.value) == NOT_SIGNED_IN
    assert "`claude auth login`" in NOT_SIGNED_IN


def test_a_usage_limit_is_the_quota_path_and_not_retried(fake):
    fake.script({"rate": True})
    with pytest.raises(UpstreamLLMError) as exc:
        _ask(fake.client())
    assert not isinstance(exc.value, InvalidApiKeyError)
    assert is_rate_limit(exc.value) and is_quota_exhausted(exc.value)
    assert len(fake.calls()) == 1


def test_a_conversation_too_long_is_the_context_window_error(fake):
    """The harness's overflow recovery (``_infer_with_recovery``, #886) acts on
    ``ContextWindowExceeded`` only: as a plain provider failure, it ended the run as an API error."""
    fake.script({"too_long": True})
    with pytest.raises(ContextWindowExceeded, match="longer than the context window"):
        _ask(fake.client())
    assert len(fake.calls()) == 1


def test_a_reply_the_context_window_cut_is_the_context_window_error(fake):
    """The CLI passes on the API's ``model_context_window_exceeded`` stop: as a stop reason it read
    as a finished answer; the harness's recovery (#886) acts on ``ContextWindowExceeded``."""
    fake.script({"reply": '{"text": "partial', "stop_reason": "model_context_window_exceeded"})
    with pytest.raises(ContextWindowExceeded, match="context window"):
        _ask(fake.client())


def test_a_run_without_a_result_line_fails(fake):
    fake.script({"garbage": True})
    with pytest.raises(UpstreamLLMError, match="no result line"):
        _ask(fake.client())


def test_a_hung_cli_is_killed_at_the_timeout(fake):
    fake.script({"sleep": 60, "reply": "late"})
    started = time.monotonic()
    with pytest.raises(UpstreamLLMError, match="timed out"):
        _ask(fake.client(timeout=1.5))
    assert time.monotonic() - started < 15


def test_a_missing_executable_is_reported(tmp_path):
    client = ClaudeCodeCLIProvider(str(tmp_path / "no-claude"), session=False)
    with pytest.raises(UpstreamLLMError, match="could not be started"):
        _ask(client)


class _Run:
    def __init__(self, deadline):
        self.deadline = deadline

    @under_deadline
    def call(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


def test_cancelling_the_run_stops_the_cli(fake):
    fake.script({"sleep": 60, "reply": "late"})
    deadline = Deadline(lambda: 1000.0)
    threading.Timer(0.5, deadline.cancel).start()
    started = time.monotonic()
    with pytest.raises(DeadlineReached) as exc:
        _Run(deadline).call(_ask, fake.client())
    assert exc.value.cancelled
    assert time.monotonic() - started < 15


# ======================================================================
# Gate (factory) and the config's local engine
# ======================================================================

@pytest.fixture
def clean_gate(monkeypatch):
    for name in ("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", "BESSER_LLM_PROVIDER", "BESSER_LLM_CLI_PATH",
                 "BESSER_LLM_MODEL", "BESSER_LLM_CLI_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_the_factory_refuses_without_the_gate(clean_gate, fake):
    clean_gate.setenv("BESSER_LLM_CLI_PATH", str(fake.path))
    with pytest.raises(ValueError, match="BESSER_ENABLE_CLAUDE_CODE_PROVIDER"):
        create_llm_client(provider="claude-code")


def test_the_factory_refuses_without_a_cli(clean_gate, tmp_path):
    clean_gate.setenv("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", "1")
    clean_gate.setenv("BESSER_LLM_CLI_PATH", str(tmp_path / "missing" / "claude"))
    with pytest.raises(ValueError, match="not found"):
        create_llm_client(provider="claude-code")


def test_the_factory_builds_the_provider_behind_the_gate(clean_gate, fake):
    clean_gate.setenv("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", "1")
    clean_gate.setenv("BESSER_LLM_CLI_PATH", str(fake.path))
    clean_gate.setenv("BESSER_LLM_MODEL", "claude-sonnet-5-5")
    clean_gate.setenv("BESSER_LLM_CLI_TIMEOUT", "42")
    client = create_llm_client(provider="claude-code", api_key="ignored", max_tokens=1234, max_retries=0)
    assert isinstance(client, ClaudeCodeCLIProvider)
    assert (client.model, client.max_tokens, client.planning_model) == ("claude-sonnet-5-5", 1234, None)
    assert client._timeout == 42
    # The request's model wins; a value the CLI would read as an option never reaches argv.
    assert create_llm_client(provider="claude-code", model="claude-opus-5-5").model == "claude-opus-5-5"
    assert create_llm_client(provider="claude-code", model="--dangerous").model == "claude-sonnet-5-5"


@pytest.mark.parametrize("gate, provider, cli, available", [
    ("1", "claude-code", True, True),
    ("1", "", True, False),            # the gate alone does not offer it
    ("", "claude-code", True, False),  # nor the provider without the gate
    ("true", "claude-code", True, False),
    ("1", "claude-code", False, False),
])
def test_the_local_engine_is_offered_only_with_gate_provider_and_cli(clean_gate, fake, gate, provider, cli,
                                                                     available):
    clean_gate.setenv("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", gate)
    clean_gate.setenv("BESSER_LLM_PROVIDER", provider)
    clean_gate.setenv("BESSER_LLM_CLI_PATH", str(fake.path) if cli else "/nonexistent/claude")
    assert local_engine_available() is available
    assert local_engine_status() == ({"available": True, "provider": "claude-code", "label": cli_client.LABEL}
                                     if available else {"available": False, "provider": None, "label": None})
