"""Context-management audit: long-running, model-aware context (December 2026).

Every test here drives the REAL orchestrator, provider client, executor and
validators through the scripted SDK transports in ``run_transport`` /
``scripted_rig``; only the model's replies and, where named, the served window
are simulated. Each test was observed to FAIL against the revision it was
written on and records one confirmed deficiency.

The simulated served window rejects a request the way OpenAI, vLLM and
Anthropic do: when its input plus the requested output (``max_tokens``) exceeds
the window. Input is measured as a server tokenizes it: characters/4 of the text
the model reads (system prompt, tool schemas, message text, tool-call arguments
and results, ids and names; not the JSON escapes of the request body) plus 4
tokens of framing per message (OpenAI documents 3). Characters/4 is the
harness's own offline estimator (``offline_context`` pins it), so "doomed" below
means doomed by the harness's own arithmetic, not by a stricter tokenizer.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

import besser.spec_driven_agent.pipeline.orchestrator as orchestrator_module
from besser.BUML.metamodel.structural import (
    BinaryAssociation, BooleanType, Class, DateTimeType, DomainModel, Enumeration, EnumerationLiteral,
    FloatType, IntegerType, Multiplicity, Property, StringType,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from tests.spec_driven_agent.run_transport import claude_run_client, openai_run_client, plain, request_chars
from tests.spec_driven_agent.scripted_rig import MODEL_ID, REQUEST, ScriptedAgent, run_scripted
from tests.spec_driven_agent.scripts.benchmark_shelf import offline_context
from tests.spec_driven_agent.shelf_app import shelf_model
from tests.spec_driven_agent.test_scripted_loop_structure import (
    BOOK_ROUTER, CREATE_500, MAIN, TASKS, shelf_script,
)

_REJECT_URL = httpx.Request("POST", "https://fixture.invalid")
ENTITY_500 = ("create contract: backend: POST /entity00/ - observed a server/persistence failure "
              "creating Entity00 (500: Internal Server Error)")


def big_model(n_classes: int) -> DomainModel:
    """``n_classes`` classes of eight attributes each, chained by 0..1 -> 0..* associations."""
    status = Enumeration(name="Status", literals={EnumerationLiteral(name=n) for n in
                                                  ("DRAFT", "ACTIVE", "SUSPENDED", "ARCHIVED")})
    classes = [Class(name=f"Entity{i:02d}", attributes={
        Property(name="code", type=StringType, is_id=True), Property(name="title", type=StringType),
        Property(name="description", type=StringType), Property(name="quantity", type=IntegerType),
        Property(name="amount", type=FloatType), Property(name="active", type=BooleanType),
        Property(name="created", type=DateTimeType), Property(name="status", type=status),
    }) for i in range(n_classes)]
    associations = {BinaryAssociation(name=f"Link{i:02d}", ends={
        Property(name=f"items{i:02d}", type=classes[i + 1], multiplicity=Multiplicity(0, "*")),
        Property(name=f"owner{i:02d}", type=classes[i], multiplicity=Multiplicity(0, 1)),
    }) for i in range(n_classes - 1)}
    return DomainModel(name="Big", types=set(classes) | {status}, associations=associations)


def _served_input_tokens(kwargs: dict) -> int:
    """Input tokens a served window counts for one request (see the module docstring)."""
    def text(value) -> int:
        if isinstance(value, str):
            return len(value)
        if isinstance(value, dict):
            return sum(text(v) for v in value.values())
        if isinstance(value, list):
            return sum(text(v) for v in value)
        return 0

    tools = json.dumps(plain(kwargs.get("tools") or []), ensure_ascii=False, separators=(",", ":"))
    messages = plain(kwargs.get("messages") or [])
    return (len(tools) + text(plain(kwargs.get("system") or "")) + text(messages)) // 4 + 4 * len(messages)


# A pasted specification: since the customization prompt recaps its inventory and routes on a
# small window (``recap_sections``), a 60-class model alone leaves devstral's history its room.
_AUDIT_NOTE = "Every record keeps an audit note of who changed it, when, and why it changed. "


def _served_window_run(workspace, monkeypatch, *, model_id: str, window: int, domain_model,
                       phase2_calls: list, blockers=(ENTITY_500,),
                       request: str = "Build a REST API with a stats endpoint."):
    """One whole run on an OpenAI-protocol endpoint that serves ``window`` tokens.

    Returns (orchestrator, agent, log); each log row is
    (request kind, phase, estimated input tokens, max_tokens, rejected).
    """
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", lambda self: list(blockers))
    agent = ScriptedAgent(str(workspace), phase2_calls, ["Add a stats endpoint"], calls_per_turn=1,
                          phase3_calls=[("list_files", {})] * 3)
    client, transport = openai_run_client(model_id, agent)
    agent.transport = transport
    create = transport.chat.completions.create
    log = []

    def served(**kwargs):
        estimated = _served_input_tokens(kwargs)
        output = kwargs.get("max_tokens") or kwargs.get("max_completion_tokens") or 0
        kind = agent.classify([t["function"]["name"] for t in kwargs.get("tools") or []])
        orch = agent.orchestrator
        phase = "phase3" if orch is not None and orch.phase3_started_at is not None else "phase2"
        rejected = estimated + output > window
        log.append(SimpleNamespace(kind=kind, phase=phase, input=estimated, output=output, rejected=rejected))
        if rejected:
            from openai import BadRequestError
            raise BadRequestError("context length exceeded", response=httpx.Response(400, request=_REJECT_URL),
                                  body={"code": "context_length_exceeded", "message": "input exceeds served window"})
        return create(**kwargs)

    transport.chat.completions.create = served
    orch = LLMOrchestrator(llm_client=client, domain_model=domain_model, output_dir=str(workspace), max_turns=6,
                           enable_requirements_ledger=False, use_streaming=False, auto_fix_issues=True)
    agent.orchestrator = orch
    with offline_context():
        orch.run(request)
    return orch, agent, log


_DEVSTRAL_120_RUN: list = []


@pytest.fixture
def devstral_120_run(tmp_path_factory, monkeypatch, _network_guard):
    """The 120-class run on devstral (32,000 served) that three tests below read.

    Validating a 120-class scaffold is most of this module's time and none of the three
    changes the run, so it runs once per process. ``systems`` holds every system prompt
    ``_send_fitted`` was given. The run is made inside the first test that asks for it,
    under the directory's autouse guards like any test's own run (a module-scoped fixture
    would run outside them), and a connection the network guard refused during it fails
    every test that reads the run, not only the first.
    """
    if _DEVSTRAL_120_RUN:
        _network_guard.extend(_DEVSTRAL_120_RUN[0].refused)
        return _DEVSTRAL_120_RUN[0]
    systems: list[str] = []
    send_fitted = LLMOrchestrator._send_fitted

    def spy(self, system, *args, **kwargs):
        systems.append(system)
        return send_fitted(self, system, *args, **kwargs)

    monkeypatch.setattr(LLMOrchestrator, "_send_fitted", spy)
    # With its inventory and routes recapped the 120-class prompt fits (~16.9k tokens): kept
    # whole here, so the run still reaches the stop these tests are about.
    monkeypatch.setattr(orchestrator_module, "_PHASE2_ROOMY_HISTORY_TOKENS", float("-inf"))
    orch, _, log = _served_window_run(
        tmp_path_factory.mktemp("devstral_120"), monkeypatch, model_id="devstral:24b", window=32_000,
        domain_model=big_model(120), phase2_calls=[("list_files", {})] * 3)
    _DEVSTRAL_120_RUN.append(SimpleNamespace(orch=orch, log=log, systems=systems, refused=list(_network_guard)))
    return _DEVSTRAL_120_RUN[0]


# ----------------------------------------------------------------------
# 1. The output reservation and the fixed prefix are never fitted to a known served window
# ----------------------------------------------------------------------

@pytest.mark.parametrize("model_id, window, classes", [
    # The harness's own measured row says devstral serves 32,000 tokens, yet every
    # request after routing asks for 32,768 output tokens: doomed for ANY model.
    ("devstral:24b", 32_000, 3),
    # qwen3 is served 60,000 tokens (measured row). A 120-class prefix (~42k) fits on
    # its own, but prefix + the fixed 32,768 reservation does not.
    ("qwen3-coder:30b", 60_000, 120),
])
def test_no_request_is_sent_that_the_known_served_window_cannot_hold(tmp_path, monkeypatch, model_id, window, classes):
    orch, agent, log = _served_window_run(tmp_path, monkeypatch, model_id=model_id, window=window,
                                          domain_model=big_model(classes),
                                          phase2_calls=[("list_files", {})] * 3)
    doomed = [(r.kind, r.phase, r.input, r.output) for r in log if r.rejected]
    assert not doomed, f"requests sent that the harness's own {window:,}-token window table rules out: {doomed}"
    assert orch._phase2_stop_reason != "api_error", orch._phase2_api_error


def test_a_prefix_larger_than_the_known_window_stops_typed_without_sending_it(devstral_120_run):
    """120 classes, inventory and routes whole: the customization prompt alone (~42k estimated
    tokens) exceeds devstral's 32k.

    No reservation can make that fit. The run must say so as a context-window outcome
    instead of sending the request, reporting a generic provider error and then
    sending Phase 3's equally impossible request.
    """
    orch, log = devstral_120_run.orch, devstral_120_run.log
    impossible = [(r.kind, r.phase, r.input) for r in log if r.kind == "phase2" and r.input > 32_000]
    assert not impossible, f"loop requests whose input alone exceeds the known window were sent: {impossible}"
    assert orch._phase2_stop_reason not in ("api_error", "completed", "validation_required")


# ----------------------------------------------------------------------
# 2. A single capped tool result can exceed the history budget the harness computed
# ----------------------------------------------------------------------

def test_one_capped_read_does_not_end_customization_on_a_known_window(tmp_path, monkeypatch):
    """20 classes on qwen3 (60k served): the generated api_contract.json is ~180k chars.

    read_file caps it at MAX_FILE_READ (60,000 chars, ~15k tokens) whatever the window;
    the history budget left after the ~16k prefix and 32,768 reservation is ~11k. The
    next request is rejected, recovery cannot shorten the newest tool result, and
    Phase 2 stops on 'api_error' after one tool call.
    """
    calls = [("read_file", {"path": "backend/api_contract.json"}), ("list_files", {})]
    orch, agent, log = _served_window_run(tmp_path, monkeypatch, model_id="qwen3-coder:30b", window=60_000,
                                          domain_model=big_model(20), phase2_calls=calls)
    assert not [r for r in log if r.rejected], [(r.kind, r.input, r.output) for r in log]
    assert [c for batch in agent.sent["phase2"] for c in batch] == calls
    assert orch._phase2_stop_reason != "api_error", orch._phase2_api_error


# ----------------------------------------------------------------------
# 3. Context-window recovery does not work in repair (Phase 3)
# ----------------------------------------------------------------------

def _reject_phase3_request(agent, transport, index: int) -> list:
    """Reject the ``index``-th repair request (1-based), and any later one at least as large."""
    from anthropic import BadRequestError

    create = transport.messages.create
    seen: dict = {"count": 0, "limit": None, "log": []}

    def limited(**kwargs):
        orch = agent.orchestrator
        names = [t.get("name") for t in kwargs.get("tools") or []]
        if orch is not None and orch.phase3_started_at is not None and "task_list" in names:
            size = sum(request_chars(kwargs).values())
            seen["count"] += 1
            if seen["count"] == index and seen["limit"] is None:
                seen["limit"] = size
            rejected = seen["limit"] is not None and size >= seen["limit"]
            seen["log"].append((size, rejected))
            if rejected:
                raise BadRequestError("prompt is too long", response=httpx.Response(400, request=_REJECT_URL), body={
                    "type": "invalid_request_error", "message": "prompt is too long: served window exceeded"})
        return create(**kwargs)

    transport.messages.create = limited
    return seen["log"]


@pytest.mark.parametrize("rejected_request", [1, 2])
def test_repair_recovers_from_a_context_window_rejection(tmp_path, monkeypatch, rejected_request):
    """The engineering record says repair gets the same one recovery inference as customization.

    On the first repair turn the history is the fix prompt alone; on the second it is the
    fix prompt plus one tool exchange. In both, overflow compaction keeps the fix prompt
    verbatim and the newest exchange, frees nothing, and the attempt is interrupted
    without a smaller retry.
    """
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", lambda self: [CREATE_500])
    reads = [("read_file", {"path": p}) for p in
             (BOOK_ROUTER, "backend/sql_alchemy.py", "backend/pydantic_classes.py", MAIN, "backend/routers/library.py")]
    agent = ScriptedAgent(str(tmp_path), shelf_script(), TASKS, calls_per_turn=4, phase3_calls=reads)
    client, transport = claude_run_client(MODEL_ID, agent, with_thinking=False)
    agent.transport = transport
    sent = _reject_phase3_request(agent, transport, rejected_request)
    orch = LLMOrchestrator(llm_client=client, domain_model=shelf_model(), output_dir=str(tmp_path), max_turns=12,
                           enable_requirements_ledger=False, use_streaming=False, auto_fix_issues=True)
    agent.orchestrator = orch
    orch.run(REQUEST)
    assert any(not rejected for _, rejected in sent[rejected_request:]), (
        f"no smaller repair request followed the rejection: {sent}")
    assert not orch._phase3_interrupted, orch._phase3_interrupt_detail


# ----------------------------------------------------------------------
# 4. A threshold compaction in repair drops the attempt's brief
# ----------------------------------------------------------------------

def _message_text(messages) -> str:
    """The text a request's messages carry: plain strings, text blocks and tool results."""
    parts = []
    for message in plain(messages):
        content = message["content"]
        for block in [content] if isinstance(content, str) else content:
            if isinstance(block, str):
                parts.append(block)
            elif block.get("type") == "text":
                parts.append(block["text"])
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), str):
                parts.append(block["content"])
    return "\n".join(parts)


def test_repair_compaction_keeps_the_unresolved_finding_and_the_attempt_instructions(tmp_path, monkeypatch):
    """The blocker and the fix instructions live only in repair's first user message.

    A compaction summarizes that message away; the work-state carries the blocker
    clipped to 200 characters (its required behaviour, "Preserve business
    constraints; handle invalid input ...", is cut) and the instructions not at all.
    """
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", lambda self: [CREATE_500])
    real = orchestrator_module.effective_threshold
    holder: dict = {}

    def small_in_repair(model, *args, **kwargs):
        orch = holder.get("orch")
        # A small served window during repair only; customization is unchanged.
        return 2_500 if orch is not None and orch.phase3_started_at is not None else real(model, *args, **kwargs)

    monkeypatch.setattr(orchestrator_module, "effective_threshold", small_in_repair)
    init = LLMOrchestrator.__init__

    def keep(self, *args, **kwargs):
        init(self, *args, **kwargs)
        holder["orch"] = self

    monkeypatch.setattr(LLMOrchestrator, "__init__", keep)
    reads = [("read_file", {"path": p}) for p in
             (BOOK_ROUTER, "backend/sql_alchemy.py", "backend/pydantic_classes.py", MAIN)]
    agent = ScriptedAgent(str(tmp_path), shelf_script(), TASKS, calls_per_turn=4, phase3_calls=reads)
    run_scripted(tmp_path, agent, max_turns=12)
    assert holder["orch"]._compaction_count >= 1
    repair = [r.kwargs for r in agent.transport.requests if r.kind == "phase2"][-len(agent.sent["phase3"]):]
    instruction = "Fix actual code defects"
    first = _message_text(repair[0]["messages"])
    assert CREATE_500 in first and instruction in first, "fixture: the brief is in repair's first request"
    for kwargs in repair[1:]:
        text = _message_text(kwargs["messages"])
        assert CREATE_500 in text, "the unresolved finding is no longer present in full after compaction"
        assert instruction in text, "the repair attempt's instructions were summarized away"


# ----------------------------------------------------------------------
# 5. Repeated reads of one unchanged file carry duplicate bodies
# ----------------------------------------------------------------------

@pytest.mark.parametrize("label, calls", [
    # The same window of an unchanged file, asked for as "whole", "limit=500" and "limit=400".
    ("covering windows", [("read_file", {"path": MAIN}), ("read_file", {"path": MAIN, "offset": 0, "limit": 500}),
                          ("read_file", {"path": MAIN, "limit": 400})]),
    # Identical calls; the "insisted" full re-send also fires when the repeat is not right after the stub.
    ("interleaved repeats", [("read_file", {"path": MAIN}), ("read_file", {"path": BOOK_ROUTER}),
                             ("read_file", {"path": MAIN}), ("read_file", {"path": BOOK_ROUTER}),
                             ("read_file", {"path": MAIN})]),
])
def test_repeated_reads_of_an_unchanged_file_send_its_body_once(tmp_path, monkeypatch, label, calls):
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", lambda self: [])
    agent = ScriptedAgent(str(tmp_path), calls, TASKS, calls_per_turn=1)
    run_scripted(tmp_path, agent, max_turns=12)
    after_reads = [r.kwargs for r in agent.transport.requests if r.kind == "phase2"][len(calls)]
    sent = json.dumps(plain(after_reads["messages"]), ensure_ascii=False)
    first_line = (tmp_path / MAIN).read_text(encoding="utf-8").splitlines()[0]
    assert sent.count(json.dumps(first_line, ensure_ascii=False)[1:-1]) == 1, f"{label}: duplicate bodies of {MAIN}"


# ----------------------------------------------------------------------
# 6. The repair prompt embeds the whole model; nothing lets it inspect on demand
# ----------------------------------------------------------------------

_REPAIR_MODEL_SECTION_CHARS = 8_000   # ~2k tokens: a 10-class model's JSON is ~5k chars


def test_repair_prompt_for_a_60_class_model_is_bounded_and_the_model_is_inspectable(tmp_path):
    """60 classes: the model JSON is ~30k chars (~7.9k tokens), 98% of the repair system prompt.

    It is re-sent with every repair request, also when no blocker concerns the model,
    and no tool in the menu can look up one class or association on demand.

    The decided rule: only a KNOWN SMALL served window switches the repair prompt to the
    model recap plus read_model. A large or unknown window keeps the whole model section,
    byte for byte as before; read_model is offered on every window.
    """
    from besser.spec_driven_agent.model_serializer import serialize_domain_model, to_prompt_json

    def model_section(model_id: str):
        workspace = tmp_path / model_id.replace(":", "_")
        workspace.mkdir()
        orch = _repair_orchestrator(workspace, model_id, big_model(60))
        with offline_context():
            system = orch._phase3_fix_system_prompt([])
        return orch, system.split("## Domain model and conversion losses", 1)[-1]

    small, section = model_section("qwen3-coder:30b")   # 60,000 served (measured row)
    assert len(section) <= _REPAIR_MODEL_SECTION_CHARS, f"model section {len(section):,} chars"
    for model_id in ("claude-sonnet-4-6", "some-unlisted-model"):   # 1M served; unknown
        large, section = model_section(model_id)
        assert section == "\n" + "\n".join([
            "conversion_issues are NOT implemented constraints. Recover their "
            "intended behavior using actual relationship names; the original "
            "request takes precedence over conflicting model expressions.",
            to_prompt_json(serialize_domain_model(large.domain_model))]), model_id
        assert "read_model" in [tool["name"] for tool in large.tools], model_id
    assert "read_model" in [tool["name"] for tool in small.tools]


# ----------------------------------------------------------------------
# 7. Anthropic's input-plus-output overflow is not classified as a context-window rejection
# ----------------------------------------------------------------------

def test_anthropic_input_plus_max_tokens_overflow_reaches_compaction():
    """Anthropic rejects input + max_tokens over the window with this wording (as documented
    in its API errors; the exact text is from the API, not from a captured run).
    ``_context_overflow`` keys on "prompt is too long" only, so this becomes a plain
    RequestRejectedError and no recovery is attempted."""
    from anthropic import BadRequestError

    from besser.spec_driven_agent.errors import ContextWindowExceeded
    from besser.spec_driven_agent.providers.llm_client import ClaudeLLMClient

    error = BadRequestError("input rejected", response=httpx.Response(400, request=_REJECT_URL), body={
        "type": "error", "error": {"type": "invalid_request_error", "message": (
            "input length and `max_tokens` exceed context limit: 188240 + 32768 > 200000, "
            "decrease input length or `max_tokens` and try again")}})

    class Messages:
        def create(self, **kwargs):
            raise error
        stream = create

    client = ClaudeLLMClient(api_key="sk-ant-test", max_retries=0)
    client._client = SimpleNamespace(messages=Messages())
    with pytest.raises(ContextWindowExceeded):
        client.chat("sys", [{"role": "user", "content": "go"}], tools=[])


# ----------------------------------------------------------------------
# The fixes' own contracts
# ----------------------------------------------------------------------

def test_an_impossible_prefix_stops_customization_as_a_context_window_outcome(devstral_120_run):
    """The stop names the window, the prefix and what the user can change, and the run
    card reads it as a context-window stop, not a provider error."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_record import (
        _STOP_MESSAGES, _STOP_REASONS)

    orch, log = devstral_120_run.orch, devstral_120_run.log
    assert orch._phase2_stop_reason == "context_window"
    detail = orch._phase2_stop_detail
    assert "32,000-token context window" in detail and "larger context window" in detail, detail
    assert "smaller diagram" in detail
    assert "context window" in _STOP_MESSAGES[_STOP_REASONS["context_window"]]
    # Repair evaluates its own request and does not send one the window cannot hold either.
    assert not [r for r in log if r.rejected]


def _phase2_system(agent) -> str:
    """The system prompt of the run's first customization request (OpenAI: the first message)."""
    content = plain(agent.transport.of("phase2")[0]["messages"][0]["content"])
    return content if isinstance(content, str) else "".join(block.get("text", "") for block in content)


_RECAP_LINE = "Link58: Entity58.items58 -> Entity59 [0..*]"


def test_a_model_too_large_for_the_prefix_is_recapped_and_customization_goes_on(tmp_path, monkeypatch):
    """S30. 60 classes on devstral (32,000 served): with the whole model the customization
    prefix is ~25.6k estimated tokens, which leaves ~1k tokens of history beside the 4,096-token
    reply; on 1cc9eca49 Phase 2 stopped with 'context_window' after its second read. Only there
    does the prompt carry the model recap, and read_model answers the rest."""
    calls = [("read_model", {"name": "Entity07"}), ("read_file", {"path": "backend/api_contract.json"}),
             ("list_files", {}), ("read_file", {"path": "backend/main_api.py"}), ("list_files", {})]
    # With inventory and routes recapped, the whole 60-class model leaves ~8k tokens of history;
    # a ~4.5k-token specification takes that room again.
    orch, agent, log = _served_window_run(tmp_path, monkeypatch, model_id="devstral:24b", window=32_000,
                                          domain_model=big_model(60), phase2_calls=calls,
                                          request="Build a REST API with a stats endpoint. " + _AUDIT_NOTE * 300)
    assert orch._phase2_stop_reason != "context_window", orch._phase2_stop_detail
    assert not [r for r in log if r.rejected], [(r.kind, r.input, r.output) for r in log if r.rejected]
    assert [c for batch in agent.sent["phase2"] for c in batch] == calls
    system = _phase2_system(agent)
    assert _RECAP_LINE in system and "read_model" in system
    assert '"name":"Entity07"' not in system   # a class's attributes come from read_model


def test_the_stop_still_fires_where_the_recapped_prefix_does_not_fit(devstral_120_run):
    """120 classes on devstral, inventory and routes whole: the recap is tried, the prefix still leaves no reply, so
    Phase 2 stops with 'context_window' as before and sends nothing the window cannot hold."""
    orch, log, systems = devstral_120_run.orch, devstral_120_run.log, devstral_120_run.systems
    assert orch._phase2_stop_reason == "context_window"
    assert systems and _RECAP_LINE in systems[0]
    assert not [r for r in log if r.rejected]


@pytest.mark.parametrize("model_id, window, classes", [
    ("devstral:24b", 32_000, 15),               # small window, the whole prefix fits
    ("gpt-4.1", 1_000_000, 60),                 # large window
    ("some-unlisted-model", 1_000_000, 60),     # unknown window
])
def test_a_prefix_that_fits_keeps_the_whole_model_in_customization(tmp_path, monkeypatch, model_id, window,
                                                                    classes):
    from besser.spec_driven_agent.model_serializer import serialize_domain_model, to_prompt_json

    model = big_model(classes)
    orch, agent, _ = _served_window_run(tmp_path, monkeypatch, model_id=model_id, window=window,
                                        domain_model=model, phase2_calls=[("list_files", {})])
    system = _phase2_system(agent)
    assert to_prompt_json(serialize_domain_model(model)) in system
    assert "recapped below" not in system   # MODEL_RECAP_NOTE; devstral's inventory and routes are recapped


@pytest.mark.parametrize("classes, recapped", [(15, False), (60, True)])
def test_a_long_request_recaps_only_a_model_past_the_repair_share(tmp_path, classes, recapped):
    """A ~20k-token opening message leaves devstral (32,000) too little history room
    whatever the model. 15 classes (~1.9k tokens) are within the repair prompt's 10%
    share: recapping them frees almost nothing, so the whole model stays. 60 classes are
    past it and are recapped. The prefix returned is the prompt actually sent."""
    from besser.spec_driven_agent.agent.compaction import estimate_prefix_tokens

    orch = _repair_orchestrator(tmp_path, "devstral:24b", big_model(classes))
    with offline_context():
        system, prefix = orch._phase2_system_prompt(
            orch._instructions, None, None, [{"role": "user", "content": "x" * 80_000}])
        assert prefix == estimate_prefix_tokens(system, orch.tools)
    assert ("recapped" in system) is recapped
    assert ('"name":"Entity07"' in system) is not recapped


def test_an_unknown_window_keeps_the_requested_output_reservation():
    from besser.spec_driven_agent.agent.compaction import fit_output_tokens

    history = [{"role": "user", "content": "x" * 2_000_000}]
    assert fit_output_tokens("some-unlisted-model", 32_768, "system", [], history) == 32_768
    assert fit_output_tokens(None, 32_768, "system", [], history) == 32_768


def test_a_known_window_fits_the_reservation_or_refuses_typed():
    from besser.spec_driven_agent.agent.compaction import MIN_OUTPUT_TOKENS, fit_output_tokens
    from besser.spec_driven_agent.errors import ContextBudgetExceeded

    with offline_context():
        fitted = fit_output_tokens("devstral:24b", 32_768, "s" * 40_000, [], [{"role": "user", "content": "go"}])
        assert MIN_OUTPUT_TOKENS <= fitted < 32_000 - 10_000
        with pytest.raises(ContextBudgetExceeded) as refused:
            fit_output_tokens("devstral:24b", 32_768, "s" * 120_000, [], [{"role": "user", "content": "go"}])
    assert refused.value.window == 32_000 and not refused.value.history_can_help
    assert refused.value.prefix_tokens >= 30_000


def test_clipping_a_result_body_never_touches_its_status_fields():
    from besser.spec_driven_agent.agent.tool_executor import clip_bulk_body

    payload = {"exit_code": 2, "success": False, "error": "boom " * 100, "full_output_path": "x.log",
               "stdout": "o" * 20_000, "stderr": "e" * 20_000}
    clip_bulk_body(payload, 6_000)
    assert payload["exit_code"] == 2 and payload["success"] is False and payload["error"] == "boom " * 100
    assert len(payload["stdout"]) + len(payload["stderr"]) <= 6_000
    assert "of 20,000 characters" in payload["stdout_clipped"] and "full_output_path" in payload["stdout_clipped"]


def test_a_read_on_a_small_window_is_clipped_with_how_to_get_the_rest(tmp_path):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    (tmp_path / "big.py").write_text("".join(f"value_{n} = {n}\n" for n in range(3_000)), encoding="utf-8")
    executor = ToolExecutor(workspace=str(tmp_path))
    executor.result_chars_cap = 5_000
    result = executor.execute_typed("read_file", {"path": "big.py"}).payload
    assert len(result["content"]) < 5_400 and result["truncated"] is True
    assert f"read_file with offset={result['end_line']} continues" in result["content"]
    assert "of 3,001" in result["content"]
    # The read_id authorizes only the lines shown.
    refused = executor.execute_typed("replace_file_lines", {
        "path": "big.py", "read_id": result["read_id"], "start_line": result["end_line"] + 1,
        "end_line": result["end_line"] + 1, "new_text": "x = 1"}).payload
    assert "error" in refused


def _rich_model(n_classes: int) -> DomainModel:
    """``big_model`` plus what a recap could lose: OCL on a class, a model-wide constraint,
    inheritance, a composite and a non-navigable end, a method."""
    from besser.BUML.metamodel.structural import Constraint, Generalization, Method, Parameter

    model = big_model(n_classes)
    classes = {c.name: c for c in model.get_classes()}
    first, second, third = classes["Entity05"], classes["Entity06"], classes["Entity07"]
    first.methods = {Method(name="close", parameters={Parameter(name="reason", type=StringType)},
                            type=BooleanType)}
    model.generalizations = {Generalization(general=classes["Entity09"], specific=classes["Entity10"])}
    model.associations = set(model.associations) | {
        BinaryAssociation(name="Holds", ends={
            Property(name="parts", type=second, multiplicity=Multiplicity(1, "*"), is_composite=True),
            Property(name="whole", type=third, multiplicity=Multiplicity(1, 1)),
        }),
        BinaryAssociation(name="Cites", ends={
            Property(name="cited", type=second, multiplicity=Multiplicity(0, "*")),
            Property(name="citing", type=third, multiplicity=Multiplicity(0, 1), is_navigable=False),
        }),
    }
    model.constraints = {
        Constraint(name="positive_quantity", context=first, language="OCL",
                   expression="context Entity05 inv: self.quantity > 0"),
        Constraint(name="titled", context=second, language="OCL",
                   expression="context Entity06 inv: self.title <> ''"),
    }
    return model


def test_nothing_of_a_60_class_model_is_unreachable_from_the_recap_and_read_model(tmp_path):
    """Every class, association (with each end's role, multiplicity, navigability and
    composition), generalization, enumeration and constraint of the full serialization
    is in the recap or in a read_model answer."""
    from besser.spec_driven_agent.agent.model_inspection import model_recap
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    from besser.spec_driven_agent.model_serializer import serialize_domain_model

    model = _rich_model(60)
    full = serialize_domain_model(model)
    recap = model_recap(full, set())
    executor = ToolExecutor(workspace=str(tmp_path), domain_model=model)

    def read(**args):
        return json.loads(executor.execute("read_model", args))

    overview = read()
    answers = [read(name=name) for name in overview["classes"] + overview["enumerations"]]
    reachable = json.dumps([recap, overview, answers], sort_keys=True)

    def reached(element) -> bool:
        return json.dumps(element, sort_keys=True) in reachable

    assert len(overview["classes"]) == 60 and overview["associations"] == [a["name"] for a in full["associations"]]
    for section in ("classes", "enumerations", "associations", "generalizations", "constraints"):
        missing = [element for element in full[section] if not reached(element)]
        assert not missing, (section, missing)
    # The recap alone names each association end's class, role and multiplicity.
    for association in full["associations"]:
        line = next(text for text in recap["associations"] if text.startswith(association["name"] + ":"))
        for end in association["ends"]:
            assert f".{end['role']} -> {end['class']} [{end['multiplicity']}]" in line
    assert "(composite)" in next(text for text in recap["associations"] if text.startswith("Holds:"))
    assert "(not navigable)" in next(text for text in recap["associations"] if text.startswith("Cites:"))


def test_an_unknown_class_name_is_a_typed_error_with_suggestions(tmp_path):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor

    executor = ToolExecutor(workspace=str(tmp_path), domain_model=big_model(5))
    result = executor.execute_typed("read_model", {"name": "Entity3"})
    assert result.status == "error" and result.payload["rejection_kind"] == "unknown_model_element"
    assert "Entity03" in result.payload["suggestions"]


def _repair_orchestrator(tmp_path, model_id: str, domain_model) -> LLMOrchestrator:
    class Client:
        model = model_id
        usage = UsageTracker(model_id)

        def chat(self, **kwargs):
            return {"stop_reason": "end_turn", "content": []}

    orch = LLMOrchestrator(llm_client=Client(), domain_model=domain_model, output_dir=str(tmp_path))
    orch._instructions = "Build a REST API with a stats endpoint."
    return orch


def test_a_small_window_gets_the_model_recap_and_read_model_in_both_loops(tmp_path):
    from besser.spec_driven_agent.validation.issues import ValidationIssue

    orch = _repair_orchestrator(tmp_path, "qwen3-coder:30b", big_model(60))
    with offline_context():
        system = orch._phase3_fix_system_prompt([])
        detail = orch._focus_model_detail([ValidationIssue("blocker", ENTITY_500)], None)
    section = system.split("## Domain model and conversion losses", 1)[-1]
    assert len(section) <= _REPAIR_MODEL_SECTION_CHARS and "read_model" in section
    assert "Link58: Entity58.items58 -> Entity59 [0..*]" in section
    assert '"name":"Entity00"' in "\n".join(detail) and '"name":"Entity01"' not in "\n".join(detail)
    assert "read_model" in [tool["name"] for tool in orch.tools]


def test_a_large_window_keeps_the_whole_model_section(tmp_path):
    from besser.spec_driven_agent.model_serializer import serialize_domain_model, to_prompt_json

    orch = _repair_orchestrator(tmp_path, "claude-sonnet-4-6", big_model(60))
    with offline_context():
        system = orch._phase3_fix_system_prompt([])
    assert to_prompt_json(serialize_domain_model(orch.domain_model)) in system


# ----------------------------------------------------------------------
# Review fixes (December 2026)
# ----------------------------------------------------------------------

def _read_history(target_tokens: int) -> list[dict]:
    """read_file round trips of quote- and newline-heavy code, as large as ``_estimate_tokens``
    allows under ``target_tokens``. Each tool result is JSON text, as the executor returns it."""
    from besser.spec_driven_agent.agent.compaction import _estimate_tokens
    from besser.spec_driven_agent.agent.tools import dumps_for_model

    code = "".join(f'    row["field_{n}"] = {{"name": "value {n}", "ok": "yes"}}\n' for n in range(80))
    history: list[dict] = []
    while True:
        call = f"call_{len(history)}"
        exchange = [
            {"role": "assistant", "content": [{"type": "tool_use", "id": call, "name": "read_file",
                                               "input": {"path": f"backend/m{len(history)}.py"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call, "content": dumps_for_model(
                {"path": f"backend/m{len(history)}.py", "content": code, "start_line": 1, "end_line": 80})}]},
        ]
        if _estimate_tokens(history + exchange) > target_tokens:
            return history
        history += exchange


@pytest.mark.parametrize("model_id, requested", [
    ("gpt-4o", 16_384),                 # 128k served
    ("mistral-large-latest", 32_768),   # 256k served
])
def test_history_just_under_the_compaction_threshold_keeps_the_full_output_reservation(model_id, requested):
    """The pre-send fit measured history as re-serialized JSON, escaping every tool result a
    second time (~14% high on code). Just under the compaction threshold gpt-4o was cut from
    16,384 to ~8.5k output tokens (write_file truncations) or refused outright. The fit now
    measures with compaction's own estimator, so a history compaction accepts is sent whole."""
    from besser.spec_driven_agent.agent.compaction import (
        _estimate_tokens, estimate_prefix_tokens, fit_output_tokens)
    from besser.spec_driven_agent.agent.tools import get_tools_for
    from besser.spec_driven_agent.pipeline.orchestrator import _history_budget

    system, tools = "Build the app the request describes. Keep the generated layout.\n" * 400, get_tools_for()
    with offline_context():
        prefix = estimate_prefix_tokens(system, tools)
        _, history_limit = _history_budget(model_id, requested, prefix)
        history = _read_history(history_limit - 500)
        assert history_limit - 2_000 < _estimate_tokens(history) <= history_limit, "fixture: just under"
        assert fit_output_tokens(model_id, requested, system, tools, history) == requested


def test_the_truncation_retry_names_the_output_limit_the_request_was_cut_at(tmp_path):
    """A fitted request is cut at its fitted max_tokens; the client's own value is restored
    after the send, so the retry prompt used to name the unfitted 16,384."""
    from besser.spec_driven_agent.agent.compaction import estimate_prefix_tokens

    orch = _repair_orchestrator(tmp_path, "gpt-4o", big_model(3))
    orch.client.max_tokens = 16_384
    sent_with = []
    system, tools = "s" * 40_000, []
    with offline_context():
        history = _read_history(100_000)
        orch._send_fitted(system, tools, estimate_prefix_tokens(system, tools), history,
                          lambda: sent_with.append(orch.client.max_tokens) or {"stop_reason": "length", "content": []})
    assert sent_with[0] < 16_384 and orch.client.max_tokens == 16_384, "fixture: the request was fitted"
    text = orch._truncation_retry_prompt()["content"][0]["text"]
    assert f"({sent_with[0]} tokens)" in text and "16384" not in text, text


@pytest.mark.parametrize("model_id, max_tokens, history_tokens, calls, clipped", [
    # 1M served, history near the 200k compaction threshold: three parallel reads were
    # capped at ~6.6k characters each by the threshold, a cost policy, not the window.
    ("claude-sonnet-4-6", 32_768, 195_000, 3, False),
    # 128k served, mid-history: the window holds three whole reads beside 50k of history.
    ("gpt-4o", 16_384, 50_000, 3, False),
    # 60k served (the case clipping is for): late in the history the window does not hold
    # one whole read beside the 12,000-token reply reserve (OUTPUT_RESERVE_CEILING).
    ("qwen3-coder:30b", 32_768, 35_000, 1, True),
])
def test_tool_results_are_clipped_only_where_the_served_window_demands(tmp_path, model_id, max_tokens,
                                                                         history_tokens, calls, clipped):
    from besser.spec_driven_agent.agent.compaction import estimate_prefix_tokens
    from besser.spec_driven_agent.agent.tool_executor import MAX_FILE_READ
    from besser.spec_driven_agent.agent.tools import get_tools_for

    orch = _repair_orchestrator(tmp_path, model_id, big_model(3))
    orch.client.max_tokens = max_tokens
    system, tools = "Build the app the request describes.\n" * 400, get_tools_for()
    with offline_context():
        prefix = estimate_prefix_tokens(system, tools)
        orch._send_fitted(system, tools, prefix, _read_history(history_tokens),
                          lambda: {"stop_reason": "tool_use", "content": []})
        share = orch._result_share(calls)
    read_cap = MAX_FILE_READ if share is None else min(MAX_FILE_READ, share)
    if clipped:
        assert read_cap < MAX_FILE_READ, share
    else:
        assert read_cap == MAX_FILE_READ, f"{model_id}: each of {calls} reads capped at {share:,} characters"
