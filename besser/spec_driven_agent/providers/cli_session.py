"""One live ``claude -p`` session per harness conversation (the ``claude-code`` turn engine).

The per-call path (``cli_client.py``) starts a process per LLM call and re-sends the
whole conversation each time. Here one process serves the agent loop: stdin stays
open (``--input-format stream-json``), the harness's tools are real MCP tools served by
``cli_relay.py``, and the CLI's own prompt cache carries the history.

How a ``chat()`` maps onto the session:

* The harness's message list is authoritative; the session is a disposable copy.
  What is new is found by position and tool-use ids, never by content
  (``without_rejected_edit_drafts`` rewrites older tool inputs before every call).
* The new part is sent as it is: tool results are released to the relay calls
  waiting for them (matched by tool-use id), any other text goes in as its own user
  message, never inside a tool result.
* Events are read until the model's message is complete: ``stream_event``
  ``message_stop`` (``--include-partial-messages``) with every tool_use block the
  message announced (``content_block_start``) delivered in full by its ``assistant``
  event. A message that called tools returns ``tool_use`` with the CLI's own
  tool-use ids as block ids; a ``result`` returns the end of the turn.
* Anything else is a re-seed: a new process given the history once, rendered as
  text. That is a list that shrank or changed shape (compaction, a resume), another
  system prompt or tool set (each Phase 3 fix attempt), a reply cut at the output
  limit, events the harness did not ask for, a process that died or a session that
  outgrew the context (once per call; twice fails the call) and an idle session
  (stopped after ``IDLE_SECONDS``).

Trade-off: the session keeps what the harness hides from the model afterwards (a
refused edit draft, a file body history eviction stubbed in place: edits that keep
the list's shape), until the next re-seed. With the CLI's own compaction off, a
session that grows past the context is re-seeded from the harness's smaller copy.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import logging
import os
import queue
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from besser.spec_driven_agent.agent.history_eviction import _THINKING_BLOCK_TYPES
from besser.spec_driven_agent.agent.tools import dumps_for_model
from besser.spec_driven_agent.errors import ContextWindowExceeded, UpstreamLLMError
from besser.spec_driven_agent.execution.deadline import (
    CANCELLED,
    OUT_OF_TIME,
    current_deadline,
)
from besser.spec_driven_agent.execution.process import apply_child_limits
from besser.spec_driven_agent.providers.cli_client import (
    CONTEXT_FULL,
    LABEL,
    _get,
    _PlanUsageTracker,
    _render_user,
    _result_text,
    child_environment,
    failure,
    rate_limited,
)
from besser.spec_driven_agent.providers.llm_client import (
    _CONTEXT_WINDOW_STOP,
    _TextBlock,
    _ToolUseBlock,
)
from besser.spec_driven_agent.providers.tool_input import normalize_tool_blocks

logger = logging.getLogger(__name__)

SERVER = "besser"
TOOL_PREFIX = f"mcp__{SERVER}__"
RELAY_SCRIPT = Path(__file__).with_name("cli_relay.py")
# A session nobody called for this long is stopped (the run ended or moved on); the next call re-seeds.
IDLE_SECONDS = 900.0
# Environment of the session's CLI. The harness owns compaction (it re-seeds), a relayed tool call
# waits as long as the harness takes to run the batch (a build, the app's checks), and a tool
# result is already cut to size by the harness.
SESSION_ENV = {
    "DISABLE_AUTO_COMPACT": "1",
    "MCP_TOOL_TIMEOUT": str(24 * 3600 * 1000),
    "MAX_MCP_OUTPUT_TOKENS": "100000",
}
_POLL_SECONDS = 0.25
_EOF = object()
_STRAY_EVENTS = ("assistant", "stream_event", "result")

_TOOL_NAMES_NOTE = (
    "\n\nYour tools are served by the `{server}` MCP server: the tool these instructions call `write_file` "
    "is `{prefix}write_file`, and so on for every tool named here."
)
_RESEED_INTRO = (
    "This conversation continues in a new session. Its earlier turns, including the tools you called "
    "and their results, are below. Continue from where it stopped, calling the tools natively; do not "
    "repeat a call that already has its result.\n\n"
)


class _SessionDied(Exception):
    """The CLI exited (or closed its output) in the middle of a call."""


class _ContextFull(_SessionDied):
    """The session outgrew the model's context (it keeps what the harness evicted): re-seed."""




def _render_history(messages: list[dict]) -> str:
    """The conversation as text for a re-seed: earlier tool calls as ``<tool_call>`` tags."""
    tool_names: dict[str, str] = {}
    parts = []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "assistant":
            parts.append(f"<user>\n{_render_user(content, tool_names)}\n</user>")
            continue
        lines = []
        for block in content if isinstance(content, list) else [{"type": "text", "text": content or ""}]:
            kind = _get(block, "type")
            if kind == "text":
                lines.append(_get(block, "text", ""))
            elif kind == "tool_use":
                tool_names[_get(block, "id", "")] = _get(block, "name", "")
                lines.append(f'<tool_call id="{_get(block, "id")}" name="{_get(block, "name")}">'
                             f"{dumps_for_model(_get(block, 'input', {}))}</tool_call>")
            elif kind not in _THINKING_BLOCK_TYPES:
                lines.append(f"[{kind or 'content'} omitted]")
        parts.append("<assistant>\n" + "\n".join(lines) + "\n</assistant>")
    return "\n\n".join(parts)


def _ids(message: dict) -> tuple[str, ...]:
    content = message.get("content")
    if not isinstance(content, list):
        return ()
    return tuple(sorted(str(_get(b, "id", "")) for b in content if _get(b, "type") == "tool_use"))


def _shape(messages: list[dict]) -> list[tuple[str, tuple[str, ...]]]:
    return [(str(m.get("role")), _ids(m)) for m in messages]


class _RelayChannel:
    """The TCP endpoint ``cli_relay.py`` connects to: calls in, results out, matched by tool-use id."""

    def __init__(self) -> None:
        self.token = secrets.token_hex(16)
        self._server = socket.create_server(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self._lock = threading.Lock()
        self._conn: socket.socket | None = None
        self._waiting: set[str] = set()  # calls the relay holds open
        self._ready: dict[str, dict] = {}  # results released before their call arrived
        self.calls: list[str] = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        try:
            conn, _ = self._server.accept()
        except OSError:
            return
        reader = conn.makefile("r", encoding="utf-8")
        hello = json.loads(reader.readline() or "{}")
        if not hmac.compare_digest(str(hello.get("token", "")), self.token):
            conn.close()
            return
        with self._lock:
            self._conn = conn
        for line in reader:
            call = json.loads(line)
            use_id = str(call.get("id"))
            with self._lock:
                self.calls.append(use_id)
                result = self._ready.pop(use_id, None)
                if result is None:
                    self._waiting.add(use_id)
                else:
                    self._send(result)

    def _send(self, result: dict) -> None:
        if self._conn is not None:
            try:
                self._conn.sendall((json.dumps(result) + "\n").encode())
            except OSError:
                pass

    def release(self, use_id: str, content: str, is_error: bool) -> None:
        result = {"id": use_id, "content": content, "is_error": is_error}
        with self._lock:
            if use_id in self._waiting:
                self._waiting.discard(use_id)
                self._send(result)
            else:
                self._ready[use_id] = result

    def close(self) -> None:
        for closable in (self._conn, self._server):
            try:
                if closable is not None:
                    closable.close()
            except OSError:
                pass


@dataclass
class _Message:
    """One model message as the session's events describe it."""

    texts: list[str] = field(default_factory=list)
    announced: list[str] = field(default_factory=list)  # tool_use ids from content_block_start
    blocks: dict[str, tuple[str, Any]] = field(default_factory=dict)  # id -> (name, input)
    stop_reason: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    done: bool = False
    recorded: bool = False


class ClaudeCodeSession:
    """The live process, its relay, and what of the harness's conversation it has seen."""

    def __init__(self, executable: str, model: str | None, max_tokens: int, timeout: float,
                 usage: _PlanUsageTracker, environ: dict[str, str] | None = None):
        self._executable = executable
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._usage = usage
        self._environ = environ
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._relay: _RelayChannel | None = None
        self._events: queue.Queue = queue.Queue()
        self._workdir: str | None = None
        self._fingerprint: tuple | None = None
        self._shape: list[tuple[str, tuple[str, ...]]] = []
        self._returned: tuple[str, ...] | None = None  # ids of the last reply; None: re-seed next call
        self._returned_content = False
        self._idle: threading.Timer | None = None
        self._warned_limit = False
        self.starts = 0

    # -- the call --------------------------------------------------------

    def chat(self, system: str, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        with self._lock:
            if self._idle is not None:
                self._idle.cancel()
            try:
                return self._chat(system, messages, tools)
            finally:
                self._idle = threading.Timer(IDLE_SECONDS, self.close)
                self._idle.daemon = True
                self._idle.start()

    def _chat(self, system: str, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        deadline = current_deadline()
        timeout = self._timeout if deadline is None else deadline.call_timeout(self._timeout)
        fingerprint = (system, tuple(t.get("name") for t in tools), dumps_for_model(tools))
        for attempt in range(2):
            try:
                delta = None if attempt else self._delta(fingerprint, messages)
                if delta is None:
                    self._reseed(system, tools, messages, fingerprint)
                else:
                    self._send_delta(*delta)
                self._shape = _shape(messages)
                result = self._collect(timeout, deadline, tools)
            except _SessionDied as exc:
                stderr = self._stderr_tail()
                self.close()
                if attempt and isinstance(exc, _ContextFull):
                    # Re-seeded from the harness's copy and still too long: the harness shortens it.
                    raise ContextWindowExceeded(f"{LABEL} session outgrew the context window twice: {exc}") from None
                if attempt:
                    raise UpstreamLLMError(f"{LABEL} session ended unexpectedly twice: {exc}. {stderr}") from None
                logger.warning("%s session %s (%s); re-seeding once. %s", LABEL,
                               "is full" if isinstance(exc, _ContextFull) else "ended", exc, stderr[-300:])
                continue
            return result
        raise AssertionError("unreachable")

    def _delta(self, fingerprint: tuple, messages: list[dict]) -> tuple[list[str], list[tuple]] | None:
        """The new part of ``messages`` (texts, tool results), or None when the session must be re-seeded."""
        if self._proc is None or self._proc.poll() is not None or fingerprint != self._fingerprint:
            return None
        if self._returned is None or self._stray_events():
            return None
        start = len(self._shape)
        if len(messages) <= start or _shape(messages[:start]) != self._shape:
            return None
        if self._returned_content:  # the harness keeps the reply as the next message
            if (messages[start].get("role"), _ids(messages[start])) != ("assistant", self._returned):
                return None
            start += 1
        texts, results = [], []
        for message in messages[start:]:
            content = message.get("content")
            if message.get("role") != "user":
                return None
            if isinstance(content, str):
                texts.append(content)
                continue
            for block in content or []:
                if _get(block, "type") == "tool_result":
                    results.append((str(_get(block, "tool_use_id", "")), _result_text(_get(block, "content", "")),
                                    bool(_get(block, "is_error"))))
                elif _get(block, "type") == "text":
                    texts.append(_get(block, "text", ""))
        if sorted(r[0] for r in results) != sorted(self._returned) or not (results or texts):
            return None
        return texts, results

    def _send_delta(self, texts: list[str], results: list[tuple]) -> None:
        # Text first, so a reminder is queued before the released results let the CLI go on.
        if texts:
            self._write("\n\n".join(t for t in texts if t))
        assert self._relay is not None
        for use_id, content, is_error in results:
            self._relay.release(use_id, content, is_error)

    # -- the process -----------------------------------------------------

    def _reseed(self, system: str, tools: list[dict], messages: list[dict], fingerprint: tuple) -> None:
        reseed = self.starts > 0
        self.close()
        self._start(system, tools)
        self._fingerprint = fingerprint
        last = messages[-1] if messages else {}
        if len(messages) == 1 and last.get("role") == "user":
            self._write(_render_user(last.get("content"), {}))
        else:
            self._write(_RESEED_INTRO + _render_history(messages))
        if reseed:
            logger.info("%s session re-seeded with %d messages", LABEL, len(messages))
            self._usage.session_reseeds += 1

    def _start(self, system: str, tools: list[dict]) -> None:
        self._workdir = workdir = tempfile.mkdtemp(prefix="besser_llm_cli_")
        relay = self._relay = _RelayChannel()
        system_file = Path(workdir) / "system-prompt.txt"
        system_file.write_text(system + _TOOL_NAMES_NOTE.format(server=SERVER, prefix=TOOL_PREFIX), encoding="utf-8")
        tools_file = Path(workdir) / "tools.json"
        tools_file.write_text(json.dumps(tools, ensure_ascii=False), encoding="utf-8")
        config = {"mcpServers": {SERVER: {
            "command": sys.executable, "args": ["-I", str(RELAY_SCRIPT), str(relay.port), str(tools_file)],
            "env": {"BESSER_RELAY_TOKEN": relay.token}}}}
        config_file = Path(workdir) / "mcp.json"
        config_file.write_text(json.dumps(config), encoding="utf-8")
        argv = [self._executable, "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                "--verbose", "--include-partial-messages", "--tools", "", "--strict-mcp-config",
                "--mcp-config", str(config_file),
                "--allowedTools", ",".join(TOOL_PREFIX + t["name"] for t in tools),
                "--disable-slash-commands", "--setting-sources", "user", "--no-session-persistence",
                "--system-prompt-file", str(system_file), "--effort", "low"]
        if self._model:
            argv += ["--model", self._model]
        env = child_environment(os.environ if self._environ is None else self._environ)
        env.update(SESSION_ENV, CLAUDE_CODE_MAX_OUTPUT_TOKENS=str(self._max_tokens))
        stderr = open(Path(workdir) / "stderr.txt", "wb")  # noqa: SIM115 - the process owns it until close()
        try:
            self._proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                          cwd=workdir, env=env, start_new_session=os.name == "posix",
                                          preexec_fn=None if os.name == "nt" else apply_child_limits)
        except (OSError, subprocess.SubprocessError) as exc:  # SubprocessError: apply_child_limits failed
            self.close()
            raise failure(f"{LABEL} could not be started ({self._executable}): {exc}", None, "") from None
        finally:
            stderr.close()
        self._events = events = queue.Queue()
        threading.Thread(target=self._read, args=(self._proc, events), daemon=True).start()
        self.starts += 1
        self._usage.session_starts += 1

    @staticmethod
    def _read(proc: subprocess.Popen, events: queue.Queue) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if isinstance(event, dict):
                events.put(event)
        events.put(_EOF)

    def _write(self, text: str) -> None:
        message = {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}
        try:
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write((json.dumps(message) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except (OSError, ValueError) as exc:
            raise _SessionDied(f"its input closed ({exc})") from None

    def _stray_events(self) -> bool:
        """Drain what arrived between calls; True when the CLI did model work nobody asked for."""
        stray = False
        while True:
            try:
                event = self._events.get_nowait()
            except queue.Empty:
                return stray
            if event is _EOF or (isinstance(event, dict) and event.get("type") in _STRAY_EVENTS):
                logger.warning("%s session: unrequested output between calls; re-seeding", LABEL)
                stray = True

    def _stderr_tail(self) -> str:
        try:
            return (Path(self._workdir or "") / "stderr.txt").read_text(encoding="utf-8", errors="replace")[-1500:]
        except OSError:
            return ""

    def close(self) -> None:
        """Stop the process tree and the relay; the next call re-seeds."""
        with self._lock:
            proc, self._proc = self._proc, None
            if proc is not None and proc.poll() is None:
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.kill()
                except OSError:
                    pass
            if proc is not None:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            if self._relay is not None:
                self._relay.close()
                self._relay = None
            if self._workdir:
                shutil.rmtree(self._workdir, ignore_errors=True)
                self._workdir = None
            self._returned = None

    # -- reading one reply -----------------------------------------------

    def _collect(self, timeout: float, deadline, tools: list[dict]) -> dict[str, Any]:
        ends_at = time.monotonic() + timeout
        message = _Message()
        with deadline.on_cancel(self.close) if deadline is not None else contextlib.nullcontext():
            while True:
                if deadline is not None and deadline.cancelled:
                    self.close()
                    raise deadline.reached(CANCELLED)
                if time.monotonic() >= ends_at:
                    self.close()
                    if deadline is not None and deadline.out_of_time():
                        raise deadline.reached(OUT_OF_TIME)
                    raise UpstreamLLMError(f"{LABEL} gave no answer within {timeout:.0f} s (timed out); "
                                           "the session was stopped.")
                try:
                    event = self._events.get(timeout=_POLL_SECONDS)
                except queue.Empty:
                    continue
                if event is _EOF:
                    if deadline is not None and deadline.cancelled:
                        raise deadline.reached(CANCELLED)
                    raise _SessionDied("the CLI exited")
                reply = self._on_event(event, message, tools)
                if isinstance(reply, _Message):
                    message = reply
                elif reply is not None:
                    return reply

    def _on_event(self, event: dict, message: _Message, tools: list[dict]) -> _Message | dict | None:
        kind = event.get("type")
        if kind == "stream_event":
            inner = event.get("event") or {}
            inner_kind = inner.get("type")
            if inner_kind == "message_start":
                fresh = _Message(usage=_usage((inner.get("message") or {}).get("usage")))
                return fresh
            if inner_kind == "content_block_start":
                block = inner.get("content_block") or {}
                if block.get("type") == "tool_use":
                    message.announced.append(str(block.get("id")))
            elif inner_kind == "message_delta":
                message.stop_reason = (inner.get("delta") or {}).get("stop_reason") or message.stop_reason
                message.usage.update(_usage(inner.get("usage")))
            elif inner_kind == "message_stop":
                message.done = True
        elif kind == "assistant":
            self._usage.set_served_model((event.get("message") or {}).get("model"))
            for block in (event.get("message") or {}).get("content") or []:
                if block.get("type") == "text" and block.get("text"):
                    message.texts.append(block["text"])
                elif block.get("type") == "tool_use":
                    message.blocks[str(block.get("id"))] = (str(block.get("name", "")), block.get("input") or {})
        elif kind == "rate_limit_event":
            self._on_rate_limit(event.get("rate_limit_info") or {})
        elif kind == "result":
            self._record(message)
            return self._on_result(event)
        if message.done and not message.recorded:
            self._record(message)
        if message.done and message.stop_reason == "tool_use" and message.announced and all(
                use_id in message.blocks for use_id in message.announced):
            return self._tool_reply(message, tools)
        return None

    def _tool_reply(self, message: _Message, tools: list[dict]) -> dict[str, Any]:
        content: list[Any] = [_TextBlock("\n".join(message.texts))] if message.texts else []
        for use_id in message.announced:
            name, arguments = message.blocks[use_id]
            name = name[len(TOOL_PREFIX):] if name.startswith(TOOL_PREFIX) else name
            content.append(_ToolUseBlock(use_id, name, arguments if isinstance(arguments, dict) else {}))
        self._returned = tuple(sorted(message.announced))
        self._returned_content = True
        return {"stop_reason": "tool_use", "content": normalize_tool_blocks(content, tools)}

    def _on_result(self, event: dict) -> dict[str, Any]:
        if event.get("is_error") or event.get("subtype", "success") != "success":
            error = str(event.get("result") or event.get("subtype") or "error")
            if CONTEXT_FULL.search(error):
                raise _ContextFull(error)
            self.close()
            raise failure(error, None, self._stderr_tail())
        text = event.get("result") if isinstance(event.get("result"), str) else ""
        stop = event.get("stop_reason")
        if stop == _CONTEXT_WINDOW_STOP:  # the window cut the reply: re-seed from the harness's copy
            raise _ContextFull(f"stopped: {stop}")
        stop_reason = stop if stop in ("max_tokens", "refusal") else "end_turn"
        content = [_TextBlock(text)] if text else []
        # After a cut or refused reply the harness does not continue this turn as sent: re-seed next call.
        self._returned = () if stop_reason == "end_turn" else None
        self._returned_content = bool(content)
        return {"stop_reason": stop_reason, "content": content}

    def _on_rate_limit(self, info: dict) -> None:
        status = str(info.get("status") or "")
        if status == "rejected":
            self.close()
            raise rate_limited(f"({info.get('rateLimitType', 'limit')} limit, resets at {info.get('resetsAt')})")
        if status == "allowed_warning" and not self._warned_limit:
            self._warned_limit = True
            logger.warning("%s: the account is near its %s usage limit (%.0f%% used)", LABEL,
                           info.get("rateLimitType", ""), 100 * float(info.get("utilization") or 0))

    def _record(self, message: _Message) -> None:
        if message.recorded or not message.usage:
            return
        message.recorded = True
        self._usage.record(_UsageView(message.usage))


def _usage(raw: Any) -> dict[str, int]:
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    if not isinstance(raw, dict):
        return {}
    return {k: raw[k] for k in keys if isinstance(raw.get(k), int) and not isinstance(raw.get(k), bool)}


class _UsageView:
    """A message's usage in the shape ``UsageTracker.record`` reads."""

    def __init__(self, usage: dict[str, int]):
        self.input_tokens = usage.get("input_tokens", 0)
        self.output_tokens = usage.get("output_tokens", 0)
        self.cache_creation_input_tokens = usage.get("cache_creation_input_tokens", 0)
        self.cache_read_input_tokens = usage.get("cache_read_input_tokens", 0)

