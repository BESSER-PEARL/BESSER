"""Run the real orchestrator against a scripted model that makes N tool calls per turn.

``ScriptedAgent`` extends :class:`run_transport.ScriptedModel`: instead of a
list of replies it holds an ordered list of tool calls and sends them
``calls_per_turn`` at a time, Phase 2's first and then Phase 3's. When its list
is empty it ends the turn. A :class:`Rule` reacts to a tool result: when the
result of a call to ``tool`` contains ``text``, its calls are sent next (once).

Everything below the SDK is real: the provider client, the orchestrator's
Phase 2 loop, Phase 3 validation and repair, the tool executor, the run log.

``script_from_trace`` turns a recorded run log into such a list; see
``scripts/trace_metrics.py`` for which recorded inputs are complete.
"""

from __future__ import annotations

import json
import time as _time
from dataclasses import dataclass, field

import anthropic
import httpx

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from tests.spec_driven_agent.run_transport import FakeAnthropic, ScriptedModel, Step, claude_run_client, plain
from tests.spec_driven_agent.scripts.trace_metrics import load_runs
from tests.spec_driven_agent.shelf_app import shelf_model

MODEL_ID = "claude-sonnet-4-6"
REQUEST = "Build a REST API for my book shelf, with a stats endpoint for page totals."
# A script entry is (tool name, input), or a callable taking the agent that
# returns one when it is sent (e.g. a task_list call that looks up a task id).


@dataclass
class Rule:
    tool: str
    text: str
    then: list = field(default_factory=list)
    fired: bool = False


class FakeClock:
    """A ``time`` module whose ``monotonic`` only moves when told to."""

    def __init__(self, start: float = 1_000.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def __getattr__(self, name):
        return getattr(_time, name)


class ScriptedAgent(ScriptedModel):
    def __init__(self, workspace: str, calls: list, tasks: list[str], *, calls_per_turn: int = 1,
                 phase3_calls: list | None = None, rules: list[Rule] | None = None,
                 clock: FakeClock | None = None, seconds_per_turn: float = 0.0):
        super().__init__(workspace, [], tasks)
        self.queue = {"phase2": list(calls), "phase3": list(phase3_calls or [])}
        self.calls_per_turn = calls_per_turn
        self.rules = list(rules or [])
        self.clock, self.seconds_per_turn = clock, seconds_per_turn
        self.transport = None   # the fake SDK client, set by run_scripted
        self.sent: dict[str, list[list[tuple[str, dict]]]] = {"phase2": [], "phase3": []}
        self.forced: dict[str, list[str | None]] = {"phase2": [], "phase3": []}

    def phase(self) -> str:
        return "phase3" if self.orchestrator.phase3_started_at is not None else "phase2"

    def _last_results(self) -> list[tuple[str, str]]:
        """(tool name, result text) of the calls the last request answers."""
        messages = plain(self.transport.requests[-1].kwargs.get("messages") or [])
        if len(messages) < 2 or not isinstance(messages[-1].get("content"), list):
            return []
        names = {block.get("id"): block.get("name") for block in messages[-2].get("content") or []
                 if isinstance(block, dict) and block.get("type") == "tool_use"}
        results = []
        for block in messages[-1]["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                content = block.get("content")
                text = content if isinstance(content, str) else str(plain(content))
                results.append((names.get(block.get("tool_use_id"), ""), text))
        return results

    def reply(self, kind: str):
        if kind != "phase2":   # routing, planning: the fixed answers
            return super().reply(kind)
        phase = self.phase()
        queue = self.queue[phase]
        for tool, text in self._last_results():
            for rule in self.rules:
                if not rule.fired and rule.tool == tool and rule.text in text:
                    rule.fired = True
                    queue[:0] = rule.then
        choice = self.transport.requests[-1].kwargs.get("tool_choice") or {}
        self.forced[phase].append(choice.get("name"))
        batch = [entry(self) if callable(entry) else entry for entry in queue[:self.calls_per_turn]]
        del queue[:self.calls_per_turn]
        self.sent[phase].append(batch)
        if self.clock:
            self.clock.advance(self.seconds_per_turn)
        self.phase2 = [Step(calls=batch) if batch else Step(text="Done.")]
        return super().reply(kind)


def run_scripted(workspace, agent: ScriptedAgent, *, max_turns: int | None = None,
                 max_runtime_seconds: int = 1200, auto_fix: bool = True,
                 on_findings=None, should_finish=None) -> LLMOrchestrator:
    """One whole run of the shelf app (FastAPI scaffold) driven by ``agent``."""
    client, fake = claude_run_client(MODEL_ID, agent, with_thinking=False)
    agent.transport = fake
    orchestrator = LLMOrchestrator(
        llm_client=client, domain_model=shelf_model(), output_dir=str(workspace),
        max_turns=max_turns, max_runtime_seconds=max_runtime_seconds, use_streaming=False,
        enable_requirements_ledger=False, auto_fix_issues=auto_fix, on_findings=on_findings,
        should_finish=should_finish,
    )
    agent.orchestrator = orchestrator
    orchestrator.run(REQUEST)
    return orchestrator


# ----------------------------------------------------------------------
# Through the backend runner, with faults at the provider seam (S31)
# ----------------------------------------------------------------------

SSE_HEADERS = {"content-type": "text/event-stream"}


class Killed(BaseException):
    """The worker dying mid-run: nothing in the run catches it, as nothing outlives a SIGKILL."""


class _Body(httpx.SyncByteStream):
    """A response body sent as ``text``, then broken by ``error``."""

    def __init__(self, text: str, error: Exception):
        self._text, self._error = text, error

    def __iter__(self):
        yield self._text.encode()
        raise self._error


def _wire(response: httpx.Response):
    """The real ``anthropic`` SDK over a transport that answers every request with ``response``."""
    return anthropic.Anthropic(api_key="sk-ant-test", max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(lambda request: response)))


def _sse_cut_in_tool_input(response, tool: str) -> str:
    """``response`` as Anthropic streams it, ending halfway through the arguments of its ``tool`` call."""
    events = [{"type": "message_start", "message": {
        "id": "msg_cut", "type": "message", "role": "assistant", "model": MODEL_ID, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 1}}}]
    for index, block in enumerate(response.content):
        if block.type != "tool_use" or block.name != tool:
            continue
        arguments = json.dumps(block.input)
        events += [{"type": "content_block_start", "index": index, "content_block": {
                        "type": "tool_use", "id": block.id, "name": block.name, "input": {}}},
                   {"type": "content_block_delta", "index": index, "delta": {
                        "type": "input_json_delta", "partial_json": arguments[:len(arguments) // 2]}}]
        break
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


class CutInToolArguments(FakeAnthropic):
    """The connection drops inside the arguments of the first reply that calls ``tool``, ``cuts`` times.

    The cut reply is read by the real SDK, which has the call's name and half its JSON when the
    body breaks. A retry of the cut request is answered with the same reply, as the model's.
    """

    def __init__(self, model: ScriptedModel, *, tool: str = "write_file", cuts: int = 1):
        super().__init__(model, with_thinking=False)
        self.tool, self.cuts_left, self.cuts = tool, cuts, 0
        self._held = None  # (messages of the cut request, its reply)

    def _stream(self, **kwargs):
        messages = kwargs.get("messages")
        if self._held and self._held[0] == len(messages):
            self._record(kwargs, [t["name"] for t in kwargs.get("tools") or []])
            response = self._held[1]
        else:
            response = self._response(kwargs)
        self._held = None
        if self.cuts_left and any(b.type == "tool_use" and b.name == self.tool for b in response.content):
            self.cuts_left -= 1
            self.cuts += 1
            self._held = (len(messages), response)
            cut = httpx.RemoteProtocolError("peer closed connection without sending complete message body")
            body = _Body(_sse_cut_in_tool_input(response, self.tool), cut)
            return _wire(httpx.Response(200, headers=SSE_HEADERS, stream=body)).messages.stream(**kwargs)
        return self._as_stream(response)


class ContextOverflow(FakeAnthropic):
    """The provider refuses the agent's requests in ``phase`` (``phase2``, or ``phase3`` for repair
    turns) as too long, from that phase's ``after``-th request on, ``times`` times."""

    def __init__(self, model: ScriptedAgent, *, after: int, times: int, phase: str = "phase2"):
        super().__init__(model, with_thinking=False)
        self.after, self.times, self.phase, self.refused = after, times, phase, 0
        self.seen = 0  # requests of ``phase`` so far, refused ones included

    def _refusal(self, kwargs):
        """The SDK over a 400 "prompt is too long" when this request is refused, else ``None``."""
        names = [t["name"] for t in kwargs.get("tools") or []]
        if self.model.classify(names) != "phase2" or self.model.phase() != self.phase:
            return None
        self.seen += 1
        if self.seen <= self.after or self.refused >= self.times:
            return None
        self._record(kwargs, names)
        self.refused += 1
        return _wire(httpx.Response(400, json={"type": "error", "error": {
            "type": "invalid_request_error", "message": "prompt is too long: 212000 tokens > 200000 maximum"}}))

    def _stream(self, **kwargs):
        refusal = self._refusal(kwargs)
        return refusal.messages.stream(**kwargs) if refusal else super()._stream(**kwargs)

    def _create(self, **kwargs):
        refusal = self._refusal(kwargs)
        return refusal.messages.create(**kwargs) if refusal else super()._create(**kwargs)


class KillAt(FakeAnthropic):
    """The worker dies when the ``at``-th Phase 2 request is sent; ``on_kill`` sees the disk first."""

    def __init__(self, model: ScriptedModel, *, at: int, on_kill=None):
        super().__init__(model, with_thinking=False)
        self.at, self.on_kill = at, on_kill

    def _stream(self, **kwargs):
        names = [t["name"] for t in kwargs.get("tools") or []]
        if self.model.classify(names) == "phase2" and len(self.of("phase2")) + 1 >= self.at:
            if self.on_kill:
                self.on_kill()
            raise Killed("worker killed")
        return super()._stream(**kwargs)


@dataclass
class RunnerRun:
    """One run through ``SmartGenerationRunner``: its parsed frames and how the engine said it ended."""

    runner: object
    frames: list[dict]

    @property
    def done(self) -> dict | None:
        return next((f for f in self.frames if f.get("event") == "done"), None)

    @property
    def outcome(self):
        return self.runner._t_outcome

    @property
    def record(self) -> dict:
        """The run record's ``run`` section, from the recipe the done event carries."""
        return (self.done or {}).get("recipe", {}).get("run") or {}


def runner_request(*, max_runtime_seconds: int = 1200):
    """The Shelf request as the editor sends it: the class diagram drawn, the Anthropic key typed."""
    from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
    from besser.utilities.web_modeling_editor.backend.models.spec_driven import SmartGenerateRequest
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
        class_buml_to_json,
    )

    project = ProjectInput(
        id="shelf", type="BesserProject", name="Shelf", createdAt="2026-12-05T00:00:00Z",
        diagrams={"ClassDiagram": [{"id": "cd1", "title": "Shelf", "model": class_buml_to_json(shelf_model())}]},
        currentDiagramIndices={"ClassDiagram": 0})
    return SmartGenerateRequest(project=project, instructions=REQUEST, api_key="sk-ant-test-0123456789abcdef",
                                provider="anthropic", llm_model=MODEL_ID, max_cost_usd=5.0,
                                max_runtime_seconds=max_runtime_seconds)


def run_through_runner(monkeypatch, runtime, agent: ScriptedAgent, transport: FakeAnthropic | None = None, *,
                       resume_run_id: str | None = None, run_id: str | None = None,
                       edit: tuple[str, str] | None = None) -> RunnerRun:
    """One whole run of the Shelf request through the backend runner, as the editor starts it.
    ``edit`` is (base run id, message) of an edit; a resume gets no mode, as from its route.

    The runner builds the real ``ClaudeLLMClient`` and orchestrator; only the SDK client under the
    provider is ``transport`` (default: :class:`FakeAnthropic`). Settings, the workspace root and the
    app boot are the caller's (``monkeypatch``).
    """
    import asyncio
    import contextlib

    from besser.spec_driven_agent.providers import llm_client
    from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module

    transport = transport or FakeAnthropic(agent, with_thinking=False)
    agent.transport = transport

    def scripted_client(**_):
        client = llm_client.ClaudeLLMClient(api_key="sk-ant-test", model=MODEL_ID)
        client._client = transport
        return client

    class Orchestrator(LLMOrchestrator):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            agent.orchestrator = self

    monkeypatch.setattr(runner_module, "create_llm_client", scripted_client)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", Orchestrator)
    monkeypatch.setattr(llm_client, "_backoff_seconds", lambda error, attempt: 0.0)
    request, options = runner_request(), {}
    if edit:
        request = request.model_copy(update={"mode": "modify", "base_run_id": edit[0], "instructions": edit[1]})
        options = {} if resume_run_id else {"mode": "modify", "base_run_id": edit[0]}
    runner = runner_module.SmartGenerationRunner(request, runtime=runtime, run_id=run_id,
                                                 resume_run_id=resume_run_id, **options)
    frames: list[dict] = []

    async def consume():
        async with contextlib.aclosing(runner.generate_and_stream()) as stream:
            async for frame in stream:
                data = next(line for line in frame.decode().splitlines() if line.startswith("data: "))
                frames.append(json.loads(data[len("data: "):]))

    asyncio.run(consume())
    return RunnerRun(runner, frames)


def script_from_trace(path: str, run: int = -1) -> tuple[list, list, int]:
    """(Phase 2 calls, Phase 3 calls, calls whose recorded input was cut) of one recorded run.

    A cut input keeps its recorded prefix, so such a write lands shorter than it
    was made, or is refused where its old_text was cut.
    """
    recorded = load_runs(path)[run]
    phase2 = [(c.tool, c.input) for c in recorded.calls if c.phase in ("phase2", None)]
    phase3 = [(c.tool, c.input) for c in recorded.calls if c.phase == "phase3"]
    return phase2, phase3, sum(c.lossy for c in recorded.calls) + recorded.calls_dropped
