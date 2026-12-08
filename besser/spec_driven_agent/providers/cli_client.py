"""The Spec-Driven Agent on the user's own installed Claude Code CLI.

For a single local user (the BESSER desktop app's own backend), a run may use
the ``claude`` command-line tool the user installed and signed in to, instead
of an API key. BESSER never handles the credentials: it starts the CLI with
the user's environment (``HOME``, ``CLAUDE_CONFIG_DIR`` untouched) and the CLI
authenticates however the user set it up. Nothing here reads a credential
file or signs anyone in.

The agent loop runs in one live session with the tools served over MCP
(``cli_session.py``). Every other call here (a forced tool, a plain completion, or
all of them with ``BESSER_LLM_CLI_SESSION=0``) is one ``claude -p`` process with the
built-in tools, MCP servers, slash commands and session saving off, the harness's
own system prompt, the prompt on stdin and an empty scratch directory as cwd. Its
tool calls are emulated: the system prompt carries the tool schemas and an output
contract (one JSON object of ``text`` plus ``tool_calls``), the conversation,
earlier tool calls and results included, is rendered into one user message,
and the reply is parsed back into the content blocks the harness expects.

Gate: ``provider="claude-code"`` builds a client only with
``BESSER_ENABLE_CLAUDE_CODE_PROVIDER=1`` and a resolvable CLI; the editor is
offered it (``local_engine``) only when ``BESSER_LLM_PROVIDER=claude-code`` too.
Never configure it on a shared server: every user's run would spend the
operator's own CLI account.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from besser.llm.pricing import ZERO_PRICING
from besser.spec_driven_agent.agent.history_eviction import _THINKING_BLOCK_TYPES
from besser.spec_driven_agent.agent.tools import INVALID_ARGUMENTS_KEY, dumps_for_model
from besser.spec_driven_agent.errors import (
    ContextWindowExceeded,
    InvalidApiKeyError,
    RequestRejectedError,
    UpstreamLLMError,
)
from besser.spec_driven_agent.execution.deadline import (
    CANCELLED,
    OUT_OF_TIME,
    current_deadline,
)
from besser.spec_driven_agent.execution.process import CommandStopped, run_bounded
from besser.spec_driven_agent.providers.llm_client import (
    LLMProvider,
    UsageTracker,
    _canonical_tool_name,
    _EstimatedUsage,
    _price_record,
    _raise_if_context_window_stop,
    _TextBlock,
    _tool_name_index,
    _ToolUseBlock,
)
from besser.spec_driven_agent.providers.model_settings import DEFAULT_MAX_OUTPUT_TOKENS
from besser.spec_driven_agent.providers.tool_input import normalize_tool_blocks
from besser.spec_driven_agent.settings import AgentSettings
from besser.utilities.secret_redaction import redact_text

logger = logging.getLogger(__name__)

CLAUDE_CODE_PROVIDER = "claude-code"
LABEL = "Claude Code (your installed CLI)"
NOT_SIGNED_IN = "Claude Code (your installed CLI) is not signed in. Run `claude auth login` in a terminal."
DEFAULT_TIMEOUT_SECONDS = 300.0
# The price source a usage summary names for these calls (besser.llm.pricing.PRICE_SOURCES).
PRICE_SOURCE = "user_cli_plan"
# ``BESSER_CLI_ENV_<NAME>`` reaches the CLI as ``<NAME>`` (e.g. the user's own ANTHROPIC_API_KEY).
FORWARD_PREFIX = "BESSER_CLI_ENV_"

# Set by a Claude Code session that started this process: a child claude would act as part of it.
_HOST_SESSION_VARIABLES = (
    "CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_HOST_SESSION_ID", "CLAUDE_CODE_CHILD_SESSION",
    "CLAUDE_CODE_SESSION_ATTENDED", "CLAUDE_CODE_MESSAGING_SOCKET", "CLAUDE_CODE_MESSAGING_TOKEN",
    "CLAUDE_CODE_EXECPATH", "CLAUDE_CODE_DESKTOP_APP_VERSION", "CLAUDE_EFFORT", "CLAUDE_PID",
    "CLAUDE_AGENT_SDK_VERSION", "CLAUDE_CODE_ENTRYPOINT",
    # Electron's "run as Node" switch would make an Electron app the CLI starts exit.
    "ELECTRON_RUN_AS_NODE",
)

# The user's CLAUDE.md files and auto-memory are instructions for their own sessions, not for
# BESSER's agent (a live run answered with a user's "Decisions I made" section): the CLI loads none.
_NO_USER_MEMORY = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}

# A model name as the CLI takes it; never starting with "-", which the CLI would read as an option.
_MODEL_RE = re.compile(r"[A-Za-z0-9][\w.:/@\[\]-]{0,99}")

# How many JSON-object starts a reply is scanned at (each try parses from that point).
_MAX_JSON_STARTS = 64
_FENCED = re.compile(r"```(?:json)?\s*\n(.*?)\n?```", re.DOTALL)

_AUTH = re.compile(
    r"authentication_failed|not logged in|please run /login|run `?claude auth login|invalid api key|"
    r"invalid x-api-key|oauth token (?:has )?expired|\b401\b|unauthorized|not authenticated|login required",
    re.IGNORECASE,
)
_RATE = re.compile(
    r"rate_limit|rate limit|usage limit|limit reached|\b429\b|too many requests|quota|credit balance is too low",
    re.IGNORECASE,
)
# The CLI's error for a conversation longer than the model's context window.
CONTEXT_FULL = re.compile(r"prompt is too long|context (?:length|window)|maximum context", re.IGNORECASE)


# ======================================================================
# Gate
# ======================================================================

def _settings() -> AgentSettings:
    """The environment, read now (pyright cannot see pydantic-settings fill the fields from it)."""
    return AgentSettings()  # pyright: ignore[reportCallIssue]


def cli_path(settings: AgentSettings | None = None) -> str | None:
    """The claude executable: ``BESSER_LLM_CLI_PATH`` (a path or a name), else ``claude`` on PATH."""
    s = settings or _settings()
    return shutil.which(s.llm_cli_path.strip() or "claude")


def local_engine_available() -> bool:
    """True when this server offers the user's installed CLI: the gate is on,
    ``BESSER_LLM_PROVIDER=claude-code`` and the CLI is found."""
    s = _settings()
    return (s.enable_claude_code_provider and s.llm_provider.strip() == CLAUDE_CODE_PROVIDER
            and cli_path(s) is not None)


def local_engine_status() -> dict[str, Any]:
    """``local_engine`` of ``GET /spec-driven/config``."""
    available = local_engine_available()
    return {"available": available,
            "provider": CLAUDE_CODE_PROVIDER if available else None,
            "label": LABEL if available else None}


def _valid_model(value: str | None) -> str | None:
    value = (value or "").strip()
    return value if value and _MODEL_RE.fullmatch(value) else None


def _timeout(settings: AgentSettings) -> float:
    try:
        value = float(settings.llm_cli_timeout)
    except ValueError:
        return DEFAULT_TIMEOUT_SECONDS
    return value if value > 0 else DEFAULT_TIMEOUT_SECONDS


def create_cli_client(model: str | None = None, max_tokens: int | None = None,
                      timeout: float | None = None, **_ignored: Any) -> ClaudeCodeCLIProvider:
    """The ``claude-code`` provider of ``create_llm_client``. Raises ValueError when the
    gate is off or the CLI is not found. ``max_retries`` and the like are accepted and
    ignored: a failed CLI call is not retried."""
    s = _settings()
    if not s.enable_claude_code_provider:
        raise ValueError(f"{LABEL} is not enabled on this server (BESSER_ENABLE_CLAUDE_CODE_PROVIDER=1, "
                         "desktop app only).")
    executable = cli_path(s)
    if executable is None:
        raise ValueError(f"{LABEL} was not found: install Claude Code, or set BESSER_LLM_CLI_PATH.")
    return ClaudeCodeCLIProvider(executable, model=_valid_model(model) or _valid_model(s.llm_model),
                                 max_tokens=max_tokens, timeout=timeout or _timeout(s), session=s.llm_cli_session)


def child_environment(environ: dict[str, str] | os._Environ) -> dict[str, str]:
    """The CLI's environment: this process's, without a host Claude Code session's
    variables and without the backend's own ``BESSER_*`` configuration and secrets,
    plus each ``BESSER_CLI_ENV_<NAME>`` as ``<NAME>``, with the user's memory off."""
    env = {k: v for k, v in environ.items() if not k.startswith("BESSER_") and k not in _HOST_SESSION_VARIABLES}
    for key, value in environ.items():
        if key.startswith(FORWARD_PREFIX) and len(key) > len(FORWARD_PREFIX):
            env[key[len(FORWARD_PREFIX):]] = value
    return env | _NO_USER_MEMORY


# ======================================================================
# Usage: tokens counted, priced at $0
# ======================================================================

class _PlanUsageTracker(UsageTracker):
    """Counts the CLI's tokens and prices them at $0: the user's own CLI plan pays,
    not BESSER per token, so the run's cost cap never trips on them."""

    # An id ``price_basis`` prices at $0 without a lookup (or an "unpriced model" warning).
    _ZERO_PRICED_ID = "user-cli:plan"

    def __init__(self, model: str):
        super().__init__(self._ZERO_PRICED_ID)
        self.model = self._billing_model = model
        self.pricing = dict(ZERO_PRICING)
        self._price = self._primary_price = _price_record(self.pricing, PRICE_SOURCE, self.route_kind)
        # Session engine (cli_session.py): processes started, and how many of them were re-seeds.
        self.session_starts = 0
        self.session_reseeds = 0

    def record(self, usage, model: str | None = None) -> None:
        """Every call at $0, a per-call model override included."""
        super().record(usage)

    def summary(self) -> dict[str, Any]:
        summary = super().summary()
        if self.session_starts:
            summary["cli_session_starts"] = self.session_starts
            summary["cli_session_reseeds"] = self.session_reseeds
        return summary


# ======================================================================
# Prompt: the output contract and the conversation
# ======================================================================

_CONTRACT = """

# How to call tools

This session has no native tool calling. Every reply you write is exactly ONE JSON object and nothing \
else: no prose before or after it, no Markdown code fence.

To call tools:
{"text": "<optional short note>", "tool_calls": [{"name": "<tool name>", "input": {<arguments>}}]}

When you are done and answer without calling a tool:
{"text": "<your final answer>", "tool_calls": []}

Rules:
- "input" is a JSON object (not a string) that follows the tool's input_schema exactly.
- The calls run in order; their results come back in the next message as <tool_result> blocks.
- Use only the tools listed below, by their exact names.

# Tools

"""


def _system_prompt(system: str, tools: list[dict]) -> str:
    listed = [{key: tool[key] for key in ("name", "description", "input_schema") if key in tool} for tool in tools]
    return system + _CONTRACT + json.dumps(listed, ensure_ascii=False)


def _get(block: Any, key: str, default: Any = None) -> Any:
    return block.get(key, default) if isinstance(block, dict) else getattr(block, key, default)


def _result_text(content: Any) -> str:
    """A tool result's content as text (an image is named, not sent)."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        kind = _get(block, "type")
        parts.append(_get(block, "text", "") if kind == "text" else f"[{kind or 'content'} omitted]")
    return "\n".join(parts)


def _render_assistant(content: Any) -> str:
    """An earlier assistant turn, in the contract's own shape."""
    if isinstance(content, str):
        return json.dumps({"text": content, "tool_calls": []}, ensure_ascii=False)
    texts, calls = [], []
    for block in content or []:
        kind = _get(block, "type")
        if kind == "text":
            texts.append(_get(block, "text", ""))
        elif kind == "tool_use":
            calls.append({"id": _get(block, "id"), "name": _get(block, "name"), "input": _get(block, "input", {})})
    return dumps_for_model({"text": "\n".join(texts), "tool_calls": calls})


def _render_user(content: Any, tool_names: dict[str, str]) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        kind = _get(block, "type")
        if kind == "tool_result":
            call_id = _get(block, "tool_use_id", "")
            error = ' is_error="true"' if _get(block, "is_error") else ""
            parts.append(f'<tool_result id="{call_id}" name="{tool_names.get(call_id, "")}"{error}>\n'
                         f"{_result_text(_get(block, 'content', ''))}\n</tool_result>")
        elif kind == "text":
            parts.append(_get(block, "text", ""))
        elif kind not in _THINKING_BLOCK_TYPES:
            parts.append(f"[{kind or 'content'} omitted]")
    return "\n".join(parts)


def _render_conversation(messages: list[dict]) -> str:
    """The whole conversation as one prompt, earlier tool calls and results included."""
    tool_names: dict[str, str] = {}
    parts = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role == "assistant":
            for block in content if isinstance(content, list) else []:
                if _get(block, "type") == "tool_use":
                    tool_names[_get(block, "id", "")] = _get(block, "name", "")
            parts.append(f"<assistant>\n{_render_assistant(content)}\n</assistant>")
        else:
            parts.append(f"<user>\n{_render_user(content, tool_names)}\n</user>")
    return "\n\n".join(parts)


def _reply_instruction(force_tool: str | None) -> str:
    text = "\n\nWrite the assistant's next reply now: exactly one JSON object, as the system prompt describes."
    if force_tool:
        text += f" This reply must call the `{force_tool}` tool."
    return text


# ======================================================================
# Reply parsing
# ======================================================================

@dataclass
class _Reply:
    """A parsed reply: text and calls, or why it could not be used."""

    text: str = ""
    calls: list[_ToolUseBlock] = field(default_factory=list)
    problem: str | None = None
    unknown: list[str] = field(default_factory=list)


def _first_json_object(text: str) -> dict | None:
    """The first JSON object in ``text``: inside a code fence or after prose too; text after it is ignored."""
    candidates = [match.group(1) for match in _FENCED.finditer(text)] + [text]
    decoder = json.JSONDecoder(strict=False)  # a raw newline inside a string (file content) is common
    for candidate in candidates:
        starts = (i for i, char in enumerate(candidate) if char == "{")
        for _, start in zip(range(_MAX_JSON_STARTS), starts, strict=False):
            try:
                value, _ = decoder.raw_decode(candidate, start)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return None


def _attempts_contract(text: str) -> bool:
    """True when ``text`` tries the output contract (a final answer in prose does not)."""
    return '"tool_calls"' in text or text.lstrip().startswith(("{", "```"))


def _call_input(raw: Any) -> dict:
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw, strict=False)
        except ValueError as exc:
            return {INVALID_ARGUMENTS_KEY: f"{type(exc).__name__}: {exc}"}
    return raw if isinstance(raw, dict) else {INVALID_ARGUMENTS_KEY: "the input is not a JSON object"}


def _parse_reply(text: str, tools: list[dict]) -> _Reply:
    obj = _first_json_object(text)
    if obj is None:
        return _Reply(text=text.strip(), problem="it was not a JSON object")
    if "tool_calls" in obj or "text" in obj:
        raw_calls = obj.get("tool_calls") or []
    elif "name" in obj:  # one call sent bare
        raw_calls = [obj]
    else:
        return _Reply(problem='the JSON object has neither "text" nor "tool_calls"')
    if isinstance(raw_calls, dict):
        raw_calls = [raw_calls]
    if not isinstance(raw_calls, list):
        return _Reply(problem='"tool_calls" is not a list')
    index = _tool_name_index(tools)
    note = obj.get("text")
    reply = _Reply(text=note if isinstance(note, str) else "")
    for raw in raw_calls:
        name = (raw.get("name") or raw.get("tool")) if isinstance(raw, dict) else None
        if not isinstance(raw, dict) or not isinstance(name, str) or not name:
            return _Reply(problem="a tool call has no name")
        name = _canonical_tool_name(name, index)
        if name not in index.values():
            reply.unknown.append(name)
        arguments = next((raw[key] for key in ("input", "arguments", "args", "parameters") if key in raw), None)
        reply.calls.append(_ToolUseBlock(f"toolu_cli_{uuid.uuid4().hex[:24]}", name, _call_input(arguments)))
    if reply.unknown:
        reply.problem = (f"it called {', '.join(map(repr, reply.unknown))}, which is not one of the tools "
                         f"({', '.join(sorted(index.values()))})")
    return reply


def _result(reply: _Reply, tools: list[dict]) -> dict[str, Any]:
    content: list[Any] = [_TextBlock(reply.text)] if reply.text else []
    content += reply.calls
    return {"stop_reason": "tool_use" if reply.calls else "end_turn",
            "content": normalize_tool_blocks(content, tools)}


# ======================================================================
# One CLI run
# ======================================================================

@dataclass
class _Outcome:
    """What one ``claude -p`` run printed: the reply, or an error, plus usage."""

    text: str | None = None
    error: str | None = None
    error_kind: str | None = None
    stop_reason: str | None = None
    model: str | None = None
    usage: dict[str, int] | None = None


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def parse_stream(stdout: str) -> _Outcome:
    """Claude Code's ``--output-format stream-json``: the last ``result`` line carries the
    reply, ``is_error``, ``stop_reason``, ``usage`` and ``modelUsage``; an ``assistant``
    line may carry ``"error": "authentication_failed"`` / ``"rate_limit"``."""
    outcome, result = _Outcome(), None
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "result":
            result = event
        elif event.get("type") == "assistant" and isinstance(event.get("error"), str):
            outcome.error_kind = event["error"]
    if result is None:
        outcome.error = "no result line from Claude Code"
        return outcome
    text = result.get("result")
    if result.get("is_error") or result.get("subtype", "success") != "success":
        outcome.error = str(text or result.get("subtype") or "error")
        if result.get("api_error_status"):
            outcome.error += f" (status {result['api_error_status']})"
        return outcome
    outcome.text = text if isinstance(text, str) else ""
    outcome.stop_reason = result.get("stop_reason") if isinstance(result.get("stop_reason"), str) else None
    usage = result.get("usage")
    if isinstance(usage, dict):
        outcome.usage = {key: _int(usage.get(key)) for key in (
            "input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")}
    models = result.get("modelUsage")
    if isinstance(models, dict) and models:
        outcome.model = next(iter(models))
    return outcome


class ClaudeCodeCLIProvider(LLMProvider):
    """``LLMProvider`` over the user's installed ``claude`` CLI.

    The agent loop's calls (tools offered, none forced) run in one live session with
    the tools served natively over MCP (``cli_session.py``); a forced tool, a plain
    completion, or every call when ``session`` is off (``BESSER_LLM_CLI_SESSION=0``)
    is one process per call with emulated tool calls (the JSON contract here).
    ``max_tokens`` reaches the CLI as ``CLAUDE_CODE_MAX_OUTPUT_TOKENS``. No planning
    model (one model per run), no retries of a failed call (a plan limit does not
    clear in seconds); a reply outside the output contract is asked again once.
    """

    def __init__(self, executable: str, model: str | None = None, max_tokens: int | None = None,
                 timeout: float = DEFAULT_TIMEOUT_SECONDS, environ: dict[str, str] | None = None,
                 session: bool = True):
        self._executable = executable
        # The orchestrator's _can_route asks a real provider for its SDK client; this is the CLI.
        self._client = executable
        self._model_flag = model  # None: the CLI's own default model
        self._model = model or CLAUDE_CODE_PROVIDER
        self._max_tokens = max_tokens or DEFAULT_MAX_OUTPUT_TOKENS
        self._timeout = timeout
        self._environ = environ
        self._usage: _PlanUsageTracker = _PlanUsageTracker(self._model)
        self._session_enabled = session
        self._session: Any = None

    def _live_session(self):
        if self._session is None:
            from besser.spec_driven_agent.providers.cli_session import ClaudeCodeSession

            self._session = ClaudeCodeSession(self._executable, self._model_flag, self._max_tokens,
                                              self._timeout, self._usage, self._environ)
            weakref.finalize(self, self._session.close)
        return self._session

    def close(self) -> None:
        """Stop the live session, if any (the next agent-loop call starts a new one)."""
        if self._session is not None:
            self._session.close()

    @property
    def model(self) -> str:
        return self._model

    @property
    def usage(self) -> UsageTracker:
        return self._usage

    @usage.setter
    def usage(self, value: UsageTracker) -> None:
        if not isinstance(value, _PlanUsageTracker):
            raise TypeError("the claude-code provider counts its calls at $0 with its own tracker")
        self._usage = value

    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        *,
        force_tool: str | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        if tools and not force_tool and self._session_enabled and not model_override:
            return self._live_session().chat(system, messages, tools)
        model = _valid_model(model_override) or self._model_flag
        conversation = _render_conversation(messages)
        if not tools:  # a plain completion: no contract, the reply is the answer
            outcome = self._run(system, conversation, model)
            return {"stop_reason": "max_tokens" if outcome.stop_reason == "max_tokens" else "end_turn",
                    "content": [_TextBlock(outcome.text or "")]}
        system_prompt = _system_prompt(system, tools)
        prompt = conversation + _reply_instruction(force_tool)
        reply = _Reply()
        for attempt in range(2):
            outcome = self._run(system_prompt, prompt, model)
            text = outcome.text or ""
            reply = _parse_reply(text, tools)
            if reply.problem and outcome.stop_reason == "max_tokens":
                # Cut at the output limit: the harness's truncation recovery asks for a smaller turn.
                return {"stop_reason": "max_tokens", "content": [_TextBlock(text)]}
            if reply.problem is None and force_tool and not any(c.name == force_tool for c in reply.calls):
                reply.problem = f"it did not call the `{force_tool}` tool"
            if reply.problem is None:
                return _result(reply, tools)
            if not force_tool and not _attempts_contract(text):
                return _result(_Reply(text=text.strip()), tools)  # prose: a final answer
            logger.warning("%s reply unusable (attempt %d): %s", LABEL, attempt + 1, reply.problem)
            prompt = (conversation + f"\n\nYour previous reply could not be used: {reply.problem}."
                      + _reply_instruction(force_tool))
        if reply.unknown and not force_tool:
            # Like a native call to an unknown tool: the executor answers it "Unknown tool".
            return _result(reply, tools)
        if force_tool:
            raise UpstreamLLMError(f"{LABEL} did not call the required `{force_tool}` tool: {reply.problem}")
        raise UpstreamLLMError(f"{LABEL} answered outside the tool-call format twice: {reply.problem}")

    def chat_stream(self, system: str, messages: list[dict], tools: list[dict]):
        """One chunk: the reply's text, then ``message_done`` (the CLI's reply is parsed whole)."""
        result = self.chat(system, messages, tools)
        text = "".join(block.text for block in result["content"] if getattr(block, "type", None) == "text")
        if text:
            yield {"type": "text_delta", "text": text}
        yield {"type": "message_done", **result}

    # -- one process ------------------------------------------------------

    def _argv(self, system_file: Path, model: str | None) -> list[str]:
        argv = [self._executable, "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                "--verbose", "--tools", "", "--strict-mcp-config", "--disable-slash-commands",
                "--setting-sources", "user", "--no-session-persistence", "--system-prompt-file", str(system_file)]
        return argv + ["--model", model] if model else argv

    def _run(self, system: str, prompt: str, model: str | None) -> _Outcome:
        deadline = current_deadline()
        timeout = self._timeout if deadline is None else deadline.call_timeout(self._timeout)
        env = child_environment(os.environ if self._environ is None else self._environ)
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self._max_tokens)
        message = {"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": prompt}]}}
        workdir = tempfile.mkdtemp(prefix="besser_llm_cli_")
        try:
            system_file = Path(workdir) / "system-prompt.txt"
            system_file.write_text(system, encoding="utf-8")
            proc = run_bounded(self._argv(system_file, model), timeout=timeout, cwd=workdir, env=env,
                               input=json.dumps(message) + "\n", encoding="utf-8")
        except CommandStopped as exc:
            if deadline is not None and exc.reason in (CANCELLED, OUT_OF_TIME):
                raise deadline.reached(exc.reason) from None
            raise UpstreamLLMError(f"{LABEL} was stopped: {exc.reason}") from None
        except subprocess.TimeoutExpired:
            raise UpstreamLLMError(f"{LABEL} gave no answer within {timeout:.0f} s (timed out); "
                                   "the CLI was stopped.") from None
        except OSError as exc:  # not found, not executable
            raise RequestRejectedError(f"{LABEL} could not be started ({self._executable}): {exc}. "
                                       "Install Claude Code, or set BESSER_LLM_CLI_PATH.") from None
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        outcome = parse_stream(proc.stdout)
        logger.info("[claude-code] exit=%s model=%s stop=%s", proc.returncode, outcome.model, outcome.stop_reason)
        if outcome.text is None or outcome.error or proc.returncode != 0:
            raise self._error(outcome, proc)
        self._record_usage(outcome, system, prompt)
        _raise_if_context_window_stop(outcome.stop_reason, LABEL)  # a reply the window cut
        return outcome

    def _record_usage(self, outcome: _Outcome, system: str, prompt: str) -> None:
        if outcome.usage is not None:
            self._usage.record(SimpleNamespace(**outcome.usage))
        else:
            self._usage.record(_EstimatedUsage(input_tokens=(len(system) + len(prompt)) // 4,
                                               output_tokens=len(outcome.text or "") // 4))
        self._usage.set_served_model(outcome.model)

    def _error(self, outcome: _Outcome, proc: subprocess.CompletedProcess) -> Exception:
        return failure(outcome.error or f"exit status {proc.returncode}", outcome.error_kind, proc.stderr or "")


def failure(error: str, error_kind: str | None, stderr: str) -> Exception:
    """The harness's error for a failed CLI call: the auth path when not signed in, the
    spent-quota path for a usage limit, the context-window path for a conversation too long,
    else a provider failure."""
    stderr = stderr.strip()
    detail = redact_text(" | ".join(part for part in (error, stderr[-1500:]) if part), env_style=False)[0]
    logger.warning("%s failed: %s", LABEL, detail[:500])
    evidence = " ".join((error, error_kind or "", stderr[-4000:]))
    if _AUTH.search(evidence):
        return InvalidApiKeyError(NOT_SIGNED_IN)
    if _RATE.search(evidence):
        return rate_limited(detail)
    if CONTEXT_FULL.search(error):
        # The harness shortens the history and asks once more, or stops on the window (_infer_with_recovery).
        return ContextWindowExceeded(f"{LABEL} refused the conversation as longer than the context window: {detail}")
    return UpstreamLLMError(f"{LABEL} failed: {detail}")


def rate_limited(detail: str) -> UpstreamLLMError:
    # "rate limit" and "quota exceeded" are what besser.llm.retry classifies as a spent quota.
    return UpstreamLLMError(f"{LABEL} reached a usage or rate limit of your account (rate limit, quota "
                            f"exceeded). Try again when it resets. {detail}")
