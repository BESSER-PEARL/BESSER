"""The ``claude-code`` session engine: one live CLI process per agent conversation, native tools over MCP.

A fake ``claude`` speaks the session protocol with the stream-json shapes Claude Code
2.1.335 prints (``--include-partial-messages``: ``stream_event`` message_start /
content_block_start / message_delta / message_stop, then the complete ``assistant``
events, ``result`` at the end of a turn, ``rate_limit_event``). It reads the
``--mcp-config`` file, starts the real ``cli_relay.py`` from it, performs the MCP
handshake and makes every tool call through it (``tools/call`` with
``_meta["claudecode/toolUseId"]``), one at a time as the CLI does, so a call blocks
until the provider releases the harness's result. Each process follows its own
script of model steps and logs what it received.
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

from besser.llm.retry import is_quota_exhausted
from besser.spec_driven_agent.errors import (
    ContextWindowExceeded,
    DeadlineReached,
    InvalidApiKeyError,
    UpstreamLLMError,
)
from besser.spec_driven_agent.execution.deadline import Deadline, under_deadline
from besser.spec_driven_agent.providers import cli_session
from besser.spec_driven_agent.providers.cli_client import NOT_SIGNED_IN, ClaudeCodeCLIProvider
from besser.spec_driven_agent.providers.llm_client import create_llm_client

FAKE_SESSION_CLI = r'''
import json, os, queue, subprocess, sys, threading, time
log = os.environ["FAKE_CLAUDE_LOG"]
argv = sys.argv[1:]
n = len([f for f in os.listdir(log) if f.startswith("proc-")])
path = os.path.join(log, "proc-%02d.json" % n)
record = {"argv": argv, "pid": os.getpid(), "env": dict(os.environ), "inputs": [], "injected": [],
          "tool_results": []}
def save():
    json.dump(record, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
def out(event):
    print(json.dumps(event), flush=True)
if "--mcp-config" not in argv:  # a one-shot call (forced tool, plain completion)
    record["inputs"].append(json.loads(sys.stdin.readline())["message"]["content"][0]["text"]); save()
    out({"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn",
         "result": os.environ["FAKE_ONESHOT_REPLY"]})
    sys.exit(0)
steps = json.load(open(os.environ["FAKE_SESSION_SCRIPT"]))
steps = steps[min(n, len(steps) - 1)]
record["system"] = open(argv[argv.index("--system-prompt-file") + 1]).read()
config = json.load(open(argv[argv.index("--mcp-config") + 1]))["mcpServers"]["besser"]
relay_env = dict(os.environ, **config.get("env", {}))
relay = subprocess.Popen([config["command"], *config["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         env=relay_env, text=True)
rpc_id = 0
def rpc(method, params=None):
    global rpc_id
    rpc_id += 1
    relay.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params or {}}) + "\n")
    relay.stdin.flush()
    return json.loads(relay.stdout.readline())["result"]
rpc("initialize", {"protocolVersion": "2025-11-25"})
record["tools"] = [t["name"] for t in rpc("tools/list")["tools"]]
inbox = queue.Queue()
def read_stdin():
    for line in sys.stdin:
        if line.strip():
            inbox.put(json.loads(line)["message"]["content"][0]["text"])
    inbox.put(None)
threading.Thread(target=read_stdin, daemon=True).start()
def wait_user():
    text = inbox.get()
    if text is None:
        sys.exit(0)
    record["inputs"].append(text); save()
out({"type": "system", "subtype": "init", "tools": [], "model": "claude-sonnet-5-5"})
save()
wait_user()
for number, step in enumerate(steps):
    time.sleep(0.1)  # a message the provider wrote just before releasing results is now queued
    while not inbox.empty():
        text = inbox.get_nowait()
        if text is None:
            sys.exit(0)
        record["injected"].append(text); save()
    if step.get("sleep"):
        time.sleep(step["sleep"])
    if step.get("die"):
        sys.exit(3)
    if step.get("rate_reject"):
        out({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "rateLimitType": "seven_day",
                                                             "resetsAt": 1796882400, "utilization": 1.0}})
        out({"type": "result", "subtype": "success", "is_error": True, "result": "Claude AI usage limit reached"})
        wait_user(); continue
    if step.get("context_full"):
        out({"type": "result", "subtype": "success", "is_error": True, "result": "Prompt is too long"})
        wait_user(); continue
    if step.get("auth"):
        out({"type": "assistant", "message": {"content": []}, "error": "authentication_failed"})
        out({"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"})
        wait_user(); continue
    if step.get("warn"):
        out({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed_warning", "rateLimitType": "seven_day",
                                                             "utilization": 0.92}})
    message_id = "msg_%d_%d" % (n, number)
    calls = step.get("tool_calls", [])
    stop = "tool_use" if calls else step.get("stop", "end_turn")
    out({"type": "stream_event", "event": {"type": "message_start", "message": {"id": message_id, "usage": {
        "input_tokens": 3, "cache_creation_input_tokens": 100, "cache_read_input_tokens": 2000, "output_tokens": 1}}}})
    blocks = []
    if step.get("text"):
        out({"type": "stream_event", "event": {"type": "content_block_start", "index": 0,
                                               "content_block": {"type": "text", "text": ""}}})
        blocks.append({"type": "text", "text": step["text"]})
    ids = []
    for index, call in enumerate(calls):
        use_id = "toolu_%d_%d_%d" % (n, number, index)
        ids.append(use_id)
        out({"type": "stream_event", "event": {"type": "content_block_start", "index": index + 1, "content_block": {
            "type": "tool_use", "id": use_id, "name": "mcp__besser__" + call["name"], "input": {}}}})
        blocks.append({"type": "tool_use", "id": use_id, "name": "mcp__besser__" + call["name"], "input": call["input"]})
    def assistant_events():
        for block in blocks:
            out({"type": "assistant", "message": {"id": message_id, "model": "claude-sonnet-5-5", "content": [block],
                                                  "stop_reason": None}})
    if not step.get("late_blocks"):
        assistant_events()
    out({"type": "stream_event", "event": {"type": "message_delta", "delta": {"stop_reason": stop},
                                           "usage": {"output_tokens": 50}}})
    out({"type": "stream_event", "event": {"type": "message_stop"}})
    if step.get("late_blocks"):
        assistant_events()
    if calls:
        for use_id, call in zip(ids, calls):
            result = rpc("tools/call", {"name": call["name"], "arguments": call["input"],
                                        "_meta": {"claudecode/toolUseId": use_id, "progressToken": 1}})
            record["tool_results"].append({"id": use_id, "text": result["content"][0]["text"],
                                           "is_error": result["isError"]}); save()
            out({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use_id}]}})
        continue
    out({"type": "result", "subtype": "success", "is_error": False, "result": step.get("text", ""),
         "stop_reason": stop, "usage": {"input_tokens": 9, "output_tokens": 99}})
    wait_user()
while inbox.get() is not None:
    pass
'''

SYSTEM = "You are the BESSER harness."
WRITE_FILE = {"name": "write_file", "description": "Write a file.",
              "input_schema": {"type": "object", "properties": {"path": {"type": "string"},
                                                                "content": {"type": "string"}}}}
READ_FILE = {"name": "read_file", "description": "Read a file.",
             "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}
TOOLS = [WRITE_FILE, READ_FILE]


def _call(name, **inputs):
    return {"name": name, "input": inputs}


class FakeSession:
    def __init__(self, tmp_path: Path, monkeypatch):
        self.path = tmp_path / "claude"
        self.path.write_text(f"#!{sys.executable}\n{FAKE_SESSION_CLI}", encoding="utf-8")
        self.path.chmod(self.path.stat().st_mode | stat.S_IEXEC)
        self.log = tmp_path / "log"
        self.log.mkdir()
        self.script_file = tmp_path / "script.json"
        monkeypatch.setenv("FAKE_CLAUDE_LOG", str(self.log))
        monkeypatch.setenv("FAKE_SESSION_SCRIPT", str(self.script_file))
        monkeypatch.setenv("FAKE_ONESHOT_REPLY", json.dumps({"tool_calls": [_call("write_file", path="x")]}))
        self.clients: list[ClaudeCodeCLIProvider] = []

    def script(self, *processes: list[dict]) -> None:
        self.script_file.write_text(json.dumps(list(processes)), encoding="utf-8")

    def processes(self) -> list[dict]:
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.log.glob("proc-*.json"))]

    def client(self, **kwargs) -> ClaudeCodeCLIProvider:
        client = ClaudeCodeCLIProvider(str(self.path), **kwargs)
        self.clients.append(client)
        return client

    def wait_for(self, predicate, seconds: float = 10.0) -> None:
        ends = time.monotonic() + seconds
        while time.monotonic() < ends:
            if predicate():
                return
            time.sleep(0.05)
        raise AssertionError("timed out waiting for the fake CLI")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    fake = FakeSession(tmp_path, monkeypatch)
    yield fake
    for client in fake.clients:
        client.close()


def _results(response: dict, texts: dict[str, str] | None = None, *, order=None, extra_text: str | None = None):
    """The user message a harness appends after running the reply's tools."""
    blocks = [b for b in response["content"] if b.type == "tool_use"]
    if order:
        blocks = [blocks[i] for i in order]
    content: list[dict] = [{"type": "tool_result", "tool_use_id": b.id,
                            "content": (texts or {}).get(b.input.get("path", ""), f"ran {b.name}")} for b in blocks]
    if extra_text:
        content.append({"type": "text", "text": extra_text})
    return {"role": "user", "content": content}


def _run_two_turns(fake, client):
    messages = [{"role": "user", "content": "Build the library app"}]
    first = client.chat(SYSTEM, messages, TOOLS)
    messages += [{"role": "assistant", "content": first["content"]},
                 _results(first, {"a.py": "Wrote a.py", "b.py": "Wrote b.py"})]
    second = client.chat(SYSTEM, messages, TOOLS)
    return messages, first, second


# ======================================================================
# The session protocol
# ======================================================================

def test_two_tool_calls_then_the_end_of_the_turn_in_one_process(fake):
    fake.script([{"text": "Writing both.", "tool_calls": [_call("write_file", path="a.py", content="A"),
                                                          _call("write_file", path="b.py", content="B")]},
                 {"text": "Done."}])
    client = fake.client()
    messages, first, second = _run_two_turns(fake, client)

    assert first["stop_reason"] == "tool_use"
    text, call_a, call_b = first["content"]
    assert text.text == "Writing both."
    assert [(c.id, c.name, c.input) for c in (call_a, call_b)] == [
        ("toolu_0_0_0", "write_file", {"path": "a.py", "content": "A"}),
        ("toolu_0_0_1", "write_file", {"path": "b.py", "content": "B"})]
    assert second == {"stop_reason": "end_turn", "content": [second["content"][0]]}
    assert second["content"][0].text == "Done."

    (proc,) = fake.processes()  # one process for the whole conversation
    assert proc["inputs"] == ["Build the library app"]  # the history was never re-sent
    assert proc["tool_results"] == [{"id": "toolu_0_0_0", "text": "Wrote a.py", "is_error": False},
                                    {"id": "toolu_0_0_1", "text": "Wrote b.py", "is_error": False}]
    usage = client.usage
    assert usage.api_calls == 2 and usage.cache_read_tokens == 4000 and usage.output_tokens == 100
    assert usage.estimated_cost == 0 and usage.served_model == "claude-sonnet-5-5"
    assert usage.summary()["cli_session_starts"] == 1 and usage.summary()["cli_session_reseeds"] == 0


def test_the_session_runs_with_native_tools_and_the_harness_prompt(fake):
    fake.script([{"text": "Done."}])
    fake.client(max_tokens=32768).chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)

    (proc,) = fake.processes()
    argv = proc["argv"]
    for flag in ("--include-partial-messages", "--strict-mcp-config", "--no-session-persistence", "--verbose"):
        assert flag in argv
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--allowedTools") + 1] == "mcp__besser__write_file,mcp__besser__read_file"
    assert argv[argv.index("--effort") + 1] == "low"
    assert proc["tools"] == ["write_file", "read_file"]  # the relay lists the harness's schemas
    assert proc["system"].startswith(SYSTEM) and "`mcp__besser__write_file`" in proc["system"]
    env = proc["env"]
    assert (env["DISABLE_AUTO_COMPACT"], env["MAX_MCP_OUTPUT_TOKENS"], env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]) == (
        "1", "100000", "32768")
    assert int(env["MCP_TOOL_TIMEOUT"]) >= 3600 * 1000
    assert env["CLAUDE_CODE_DISABLE_CLAUDE_MDS"] == "1"
    assert not any(k.startswith("BESSER_") for k in env)  # the relay token goes to the relay only


def test_tool_blocks_arriving_after_message_stop_are_still_waited_for(fake):
    fake.script([{"late_blocks": True, "tool_calls": [_call("write_file", path="a.py"), _call("read_file", path="b")]},
                 {"text": "Done."}])
    first = fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert [b.name for b in first["content"]] == ["write_file", "read_file"]


def test_results_are_released_by_tool_use_id_not_by_order(fake):
    fake.script([{"tool_calls": [_call("write_file", path="a.py"), _call("write_file", path="b.py")]},
                 {"text": "Done."}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    first = client.chat(SYSTEM, messages, TOOLS)
    messages += [{"role": "assistant", "content": first["content"]},
                 _results(first, {"a.py": "result A", "b.py": "result B"}, order=[1, 0])]
    client.chat(SYSTEM, messages, TOOLS)
    assert [(r["id"], r["text"]) for r in fake.processes()[0]["tool_results"]] == [
        ("toolu_0_0_0", "result A"), ("toolu_0_0_1", "result B")]


def test_a_harness_reminder_goes_in_as_its_own_message_not_inside_a_result(fake):
    fake.script([{"tool_calls": [_call("write_file", path="a.py")]}, {"text": "Done."}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    first = client.chat(SYSTEM, messages, TOOLS)
    messages += [{"role": "assistant", "content": first["content"]},
                 _results(first, {"a.py": "Wrote a.py"}, extra_text="Reminder: 3 turns left.")]
    client.chat(SYSTEM, messages, TOOLS)
    (proc,) = fake.processes()
    assert proc["injected"] == ["Reminder: 3 turns left."]
    assert proc["tool_results"][0]["text"] == "Wrote a.py"


def test_a_message_after_the_end_of_the_turn_continues_the_same_session(fake):
    fake.script([{"text": "Done."}, {"tool_calls": [_call("read_file", path="a.py")]}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    first = client.chat(SYSTEM, messages, TOOLS)
    messages += [{"role": "assistant", "content": first["content"]},
                 {"role": "user", "content": [{"type": "text", "text": "Ending the turn ran validate_app: fix it."}]}]
    second = client.chat(SYSTEM, messages, TOOLS)
    assert second["stop_reason"] == "tool_use"
    (proc,) = fake.processes()
    assert proc["inputs"] == ["go", "Ending the turn ran validate_app: fix it."]


def test_a_tool_call_written_as_text_is_resent_in_the_same_session(fake):
    """#901's resend on the session engine: the orchestrator detects ``<invoke>`` markup in a
    session reply and appends the reply and its request, which the session sends on as one
    user message in the same process (no re-seed) before the real call comes back."""
    from types import SimpleNamespace

    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
    from besser.spec_driven_agent.state.tracing import NullTraceWriter

    fake.script([{"text": 'Testing now. <invoke name="read_file"><parameter name="path">a.py</parameter></invoke>'},
                 {"tool_calls": [_call("read_file", path="a.py")]}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    first = client.chat(SYSTEM, messages, TOOLS)
    orchestrator = SimpleNamespace(_text_tool_call_resends=0, _MAX_TEXT_TOOL_CALL_RESENDS=3,
                                   _trace=NullTraceWriter())
    assert LLMOrchestrator._resend_written_tool_call(orchestrator, first, messages, "phase2")
    second = client.chat(SYSTEM, messages, TOOLS)

    assert second["stop_reason"] == "tool_use" and second["content"][-1].name == "read_file"
    (proc,) = fake.processes()
    assert proc["inputs"][0] == "go" and "`read_file` as text" in proc["inputs"][1]
    assert client.usage.summary()["cli_session_reseeds"] == 0


def test_an_empty_end_of_turn_the_harness_does_not_keep_is_followed(fake):
    fake.script([{"text": ""}, {"text": "Now done."}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    assert client.chat(SYSTEM, messages, TOOLS)["content"] == []
    messages.append({"role": "user", "content": "Continue."})  # no assistant message for an empty reply
    assert client.chat(SYSTEM, messages, TOOLS)["content"][0].text == "Now done."
    assert len(fake.processes()) == 1


def test_chat_stream_uses_the_session(fake):
    fake.script([{"text": "Writing.", "tool_calls": [_call("write_file", path="a.py")]}])
    events = list(fake.client().chat_stream(SYSTEM, [{"role": "user", "content": "go"}], TOOLS))
    assert [e["type"] for e in events] == ["text_delta", "message_done"]
    assert events[1]["content"][1].id == "toolu_0_0_0"
    assert len(fake.processes()) == 1


# ======================================================================
# Re-seeds
# ======================================================================

def test_a_shrunk_history_re_seeds_a_new_process(fake):
    fake.script([{"tool_calls": [_call("write_file", path="a.py")]}, {"text": "Done."}], [{"text": "Resumed."}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    first = client.chat(SYSTEM, messages, TOOLS)
    messages += [{"role": "assistant", "content": first["content"]}, _results(first, {"a.py": "Wrote a.py"})]
    client.chat(SYSTEM, messages, TOOLS)
    compacted = [{"role": "user", "content": "Summary of the work so far: a.py written."},
                 {"role": "assistant", "content": [{"type": "text", "text": "Noted."}]},
                 {"role": "user", "content": "Continue."}]
    third = client.chat(SYSTEM, compacted, TOOLS)

    assert third["content"][0].text == "Resumed."
    first_proc, second_proc = fake.processes()
    assert second_proc["inputs"][0].startswith(cli_session._RESEED_INTRO)
    assert "Summary of the work so far" in second_proc["inputs"][0]
    assert client.usage.summary()["cli_session_reseeds"] == 1
    fake.wait_for(lambda: not _alive(first_proc["pid"]))


def test_a_rewritten_older_tool_input_is_not_a_change(fake):
    # without_rejected_edit_drafts rewrites older inputs before every call: positions and ids decide.
    fake.script([{"tool_calls": [_call("write_file", path="a.py", content="draft")]},
                 {"tool_calls": [_call("read_file", path="a.py")]}, {"text": "Done."}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    first = client.chat(SYSTEM, messages, TOOLS)
    messages += [{"role": "assistant", "content": first["content"]}, _results(first)]
    second = client.chat(SYSTEM, messages, TOOLS)
    messages[1]["content"][0].input = {"path": "a.py", "content": "[refused draft removed]"}
    messages += [{"role": "assistant", "content": second["content"]}, _results(second)]
    client.chat(SYSTEM, messages, TOOLS)
    assert len(fake.processes()) == 1


def test_another_system_prompt_re_seeds(fake):
    fake.script([{"text": "Phase 2 done."}], [{"text": "Fixed."}])
    client = fake.client()
    client.chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    client.chat("You fix the blockers.", [{"role": "user", "content": "Fix these blockers"}], TOOLS)
    first, second = fake.processes()
    assert second["system"].startswith("You fix the blockers.")
    assert second["inputs"] == ["Fix these blockers"]


def test_a_dead_process_is_re_seeded_once(fake):
    fake.script([{"tool_calls": [_call("write_file", path="a.py")]}, {"die": True}], [{"text": "Recovered."}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    first = client.chat(SYSTEM, messages, TOOLS)
    messages += [{"role": "assistant", "content": first["content"]}, _results(first, {"a.py": "Wrote a.py"})]
    second = client.chat(SYSTEM, messages, TOOLS)
    assert second["content"][0].text == "Recovered."
    assert "Wrote a.py" in fake.processes()[1]["inputs"][0]  # the history, results included


def test_a_process_dying_twice_fails_the_call(fake):
    fake.script([{"die": True}])
    with pytest.raises(UpstreamLLMError, match="ended unexpectedly twice"):
        fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert len(fake.processes()) == 2


def test_a_reply_cut_at_the_output_limit_is_reported_then_re_seeded(fake):
    fake.script([{"text": "partial", "stop": "max_tokens"}], [{"text": "Smaller."}])
    client = fake.client()
    messages = [{"role": "user", "content": "go"}]
    assert client.chat(SYSTEM, messages, TOOLS)["stop_reason"] == "max_tokens"
    messages.append({"role": "user", "content": "Your reply was cut; write less."})
    assert client.chat(SYSTEM, messages, TOOLS)["content"][0].text == "Smaller."
    assert len(fake.processes()) == 2


# ======================================================================
# Stopping, limits, failures
# ======================================================================

def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


class _Run:
    def __init__(self, deadline):
        self.deadline = deadline

    @under_deadline
    def call(self, fn, *args, **kwargs):
        return fn(*args, **kwargs)


def test_cancelling_the_run_kills_the_session(fake):
    fake.script([{"sleep": 60, "text": "late"}])
    client = fake.client()
    deadline = Deadline(lambda: 1000.0)
    threading.Timer(0.8, deadline.cancel).start()
    started = time.monotonic()
    with pytest.raises(DeadlineReached) as exc:
        _Run(deadline).call(client.chat, SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert exc.value.cancelled and time.monotonic() - started < 10
    fake.wait_for(lambda: not _alive(fake.processes()[0]["pid"]))


def _live_session_pid(fake) -> int:
    (proc,) = fake.processes()
    assert "--mcp-config" in proc["argv"] and _alive(proc["pid"])
    return proc["pid"]


def test_finish_now_closes_the_session_and_its_relay(fake):
    # The harness stops calling after a tool_use reply (finish-now, a budget): close() ends it all.
    fake.script([{"tool_calls": [_call("write_file", path="a.py")]}])
    client = fake.client()
    client.chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    pid = _live_session_pid(fake)  # blocked in a relayed tool call
    client.close()
    fake.wait_for(lambda: not _alive(pid))


def test_the_end_of_a_run_closes_the_session(fake):
    from besser.spec_driven_agent.agent.tool_executor import ends_shell_session

    class _Run:
        def __init__(self, client):
            self.client, self.executor = client, type("Executor", (), {"close": lambda self: None})()

        @ends_shell_session
        def run(self):
            return self.client.chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)

    fake.script([{"tool_calls": [_call("write_file", path="a.py")]}])
    run = _Run(fake.client())
    run.run()
    fake.wait_for(lambda: len(fake.processes()) == 1 and not _alive(fake.processes()[0]["pid"]))


def test_an_idle_session_is_stopped(fake, monkeypatch):
    monkeypatch.setattr(cli_session, "IDLE_SECONDS", 1.0)
    fake.script([{"text": "Done."}])
    fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    pid = _live_session_pid(fake)
    fake.wait_for(lambda: not _alive(pid))


def test_a_session_that_outgrew_the_context_is_re_seeded(fake):
    fake.script([{"context_full": True}], [{"text": "Fits again."}])
    result = fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert result["content"][0].text == "Fits again." and len(fake.processes()) == 2


def test_a_session_still_too_long_after_its_re_seed_is_the_context_window_error(fake):
    """Twice full is the harness's to shorten (``_infer_with_recovery``, #886), not a provider failure."""
    fake.script([{"context_full": True}])
    with pytest.raises(ContextWindowExceeded, match="outgrew the context window twice"):
        fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert len(fake.processes()) == 2


def test_a_reply_the_context_window_cut_re_seeds_then_is_the_context_window_error(fake):
    fake.script([{"text": "partial", "stop": "model_context_window_exceeded"}], [{"text": "Fits again."}])
    result = fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert result["content"][0].text == "Fits again." and len(fake.processes()) == 2

    fake.script([{"text": "partial", "stop": "model_context_window_exceeded"}])
    with pytest.raises(ContextWindowExceeded):
        fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)


def test_a_rejected_rate_limit_is_the_quota_path(fake):
    fake.script([{"rate_reject": True}])
    with pytest.raises(UpstreamLLMError) as exc:
        fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert is_quota_exhausted(exc.value) and len(fake.processes()) == 1


def test_a_usage_warning_is_logged_and_the_turn_goes_on(fake, caplog):
    fake.script([{"warn": True, "text": "Done."}])
    assert fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)["content"][0].text == "Done."
    assert "near its seven_day usage limit (92% used)" in caplog.text


def test_not_signed_in_is_the_auth_error(fake):
    fake.script([{"auth": True}])
    with pytest.raises(InvalidApiKeyError) as exc:
        fake.client().chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert str(exc.value) == NOT_SIGNED_IN


# ======================================================================
# Which calls use the session
# ======================================================================

def test_a_forced_tool_stays_one_process_per_call(fake):
    fake.script([{"text": "unused"}])
    client = fake.client()
    result = client.chat(SYSTEM, [{"role": "user", "content": "plan"}], [WRITE_FILE], force_tool="write_file")
    assert result["content"][0].name == "write_file"
    (proc,) = fake.processes()
    assert "--mcp-config" not in proc["argv"] and client.usage.session_starts == 0


def test_the_session_can_be_switched_off(fake, monkeypatch):
    monkeypatch.setenv("BESSER_ENABLE_CLAUDE_CODE_PROVIDER", "1")
    monkeypatch.setenv("BESSER_LLM_CLI_PATH", str(fake.path))
    monkeypatch.setenv("BESSER_LLM_CLI_SESSION", "0")
    client = create_llm_client(provider="claude-code")
    fake.clients.append(client)
    client.chat(SYSTEM, [{"role": "user", "content": "go"}], TOOLS)
    assert "--mcp-config" not in fake.processes()[0]["argv"]
    monkeypatch.delenv("BESSER_LLM_CLI_SESSION")
    assert create_llm_client(provider="claude-code")._session_enabled


def test_the_orchestrator_can_route_with_this_provider(fake):
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    probe = LLMOrchestrator.__new__(LLMOrchestrator)
    probe.client = fake.client()
    assert probe._can_route()


# ======================================================================
# The harness's own Phase 2 loop on the session
# ======================================================================

def test_the_phase2_loop_runs_its_tools_through_the_session(fake, tmp_path, monkeypatch):
    import besser.spec_driven_agent.pipeline.orchestrator as orchestrator_module
    from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: [])
    fake.script([{"text": "Writing the notes.",
                  "tool_calls": [_call("write_file", path="NOTES.md", content="# Library\n"),
                                 _call("task_list", action="list")]},
                 {"tool_calls": [_call("read_file", path="NOTES.md")]},
                 {"text": "The notes are written."}])
    book = Class(name="Book")
    book.attributes = {Property(name="title", type=PrimitiveDataType("str"), is_id=True)}
    workspace = tmp_path / "out"
    workspace.mkdir()
    client = fake.client()
    orch = LLMOrchestrator(llm_client=client, domain_model=DomainModel(name="Library", types={book}),
                           output_dir=str(workspace), enable_tracing=False, enable_checkpointing=False,
                           enable_toolchain_validation=False)
    orch._run_phase2("Write a NOTES.md for the library", extra_issues=[])

    assert (workspace / "NOTES.md").read_text(encoding="utf-8") == "# Library\n"
    proc = [p for p in fake.processes() if "--mcp-config" in p["argv"]]
    assert len(proc) == 1  # the whole loop in one session
    results = proc[0]["tool_results"]
    # Both calls of the first message, then the second message's call, each answered by id.
    assert [r["id"][-4:] for r in results] == ["_0_0", "_0_1", "_1_0"]
    assert "# Library" in results[2]["text"]  # the executor's real read_file result went back by id
    assert {"write_file", "read_file", "task_list"} <= set(proc[0]["tools"])
    assert orch._phase2_stop_reason == "completed"


def test_the_phase2_nudges_and_reminders_stay_in_one_session(fake, tmp_path, monkeypatch):
    """An end of turn with an open checklist item gets the harness's nudge as a new message, not a re-seed."""
    import besser.spec_driven_agent.pipeline.orchestrator as orchestrator_module
    from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: ["Write NOTES.md"])
    fake.script([{"text": "I think we are done."},  # open item: the harness nudges
                 {"tool_calls": [_call("write_file", path="NOTES.md", content="# Notes\n")]},
                 {"tool_calls": [_call("task_list", action="done", id=1)]},
                 {"text": "All items are done."}])
    book = Class(name="Book")
    book.attributes = {Property(name="title", type=PrimitiveDataType("str"), is_id=True)}
    workspace = tmp_path / "out"
    workspace.mkdir()
    client = fake.client()
    orch = LLMOrchestrator(llm_client=client, domain_model=DomainModel(name="Library", types={book}),
                           output_dir=str(workspace), enable_tracing=False, enable_checkpointing=False,
                           enable_toolchain_validation=False)
    orch._run_phase2("Write a NOTES.md for the library", extra_issues=[])

    sessions = [p for p in fake.processes() if "--mcp-config" in p["argv"]]
    assert len(sessions) == 1 and client.usage.session_reseeds == 0
    assert len(sessions[0]["inputs"]) == 2  # the task, then the nudge after the early end of turn
    assert "Write NOTES.md" in sessions[0]["inputs"][1]
    assert orch._phase2_stop_reason == "completed" and not orch.executor.open_tasks()
