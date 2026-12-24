"""A tool call the model wrote into its reply text instead of the tool-call channel.

Recorded on the free tier (MiniMax-M3 through the Command Code gateway), 5 runs
between 2026-11-26 and 2026-12-08 on the editor and experimental: an assistant
text turn ended with ``<invoke name="test_api">`` and the arguments as XML-like
tags. BESSER took it as a plain reply: the markup streamed into the run card,
the call never ran, and the end_turn gate ran validate_app and spent a checklist
nudge on it. Run 7fd8a5dd showed a second shape: only the tail of the markup in
the text, next to a real tool call that did run.

The real orchestrator and the real OpenAI-compatible provider client run here;
only the SDK transport is scripted (``run_transport``).
"""

from __future__ import annotations

import json

import besser.spec_driven_agent.pipeline.phase3_repair as phase3_module
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.text_tool_calls import (
    MarkupStreamFilter, without_tool_call_markup, written_tool_call,
)
from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
from tests.spec_driven_agent.run_transport import ScriptedModel, Step, openai_run_client, plain
from tests.spec_driven_agent.scripted_rig import ScriptedAgent, run_scripted
from tests.spec_driven_agent.shelf_app import shelf_model
from tests.spec_driven_agent.test_scripted_loop_structure import BOOK_ROUTER, CREATE_500, TASKS, shelf_script

SEP = "]<]minimax[>["
PROSE = "Now let me exercise the API end-to-end. Let me start with the core lifecycle scenario."
# Run 7fcbbddd (library_loans, 2026-12-08), cut to one request; the tags are as recorded.
RECORDED_CALL = SEP.join([
    "", '<invoke name="test_api">', "<scenario_id>library_core_lifecycle", "</scenario_id>",
    "<backend>web_app/backend", "</backend>", "<requests>", "<item>", "<method>POST", "</method>",
    "<path>/librarian/", "</path>", "<json>", "<name>Ada Lovelace", "</name>", "</json>",
    "<expected_status>200", "</expected_status>", "<expected_fields>",
    "<librarian.name>Ada Lovelace", "</librarian.email>ada@library.org", "</librarian.id>1",
    "</librarian.id>", "</expected_fields>", "</item>", "</requests>", "</invoke>",
])
MARKUP_REPLY = PROSE + RECORDED_CALL
# Run 7fd8a5dd (calculator, 2026-12-03): the tail only, beside a test_api call that ran.
TAIL_TEXT = ("Now let me test the operator/equals flow, memory actions, history actions and display "
             "update:" + SEP + "<scenario_id>keypad-memory-display-actions" + SEP + "</scenario_id>"
             + SEP + "</invoke>\n")

TASK = "Add a GET /book/stats/ endpoint returning the total page count of all books"
RESEND_MARK = "did not run"
NUDGE_MARK = "You ended the turn, but these checklist items"


def _drop_task(model: ScriptedModel) -> Step:
    task = next(t["id"] for t in model.orchestrator.executor.task_snapshot() if t["text"] == TASK)
    return Step(calls=[("task_list", {"drop": [{"id": task, "reason": "not needed for this test"}]})])


def _run(tmp_path, script: list):
    """One streamed run of the Shelf scaffold; returns (orchestrator, card text, phase 2 requests)."""
    model = ScriptedModel(str(tmp_path), script, [TASK])
    client, fake = openai_run_client("MiniMaxAI/MiniMax-M3", model)
    card: list[str] = []
    orchestrator = LLMOrchestrator(
        llm_client=client, domain_model=shelf_model(), output_dir=str(tmp_path), max_turns=20,
        use_streaming=True, on_text=card.append, enable_requirements_ledger=False,
        auto_fix_issues=False,
    )
    model.orchestrator = orchestrator
    validations: list[int] = []
    validate = orchestrator._validate_app

    def counted_validate():
        validations.append(len(fake.of("phase2")))
        return validate()

    orchestrator._validate_app = counted_validate
    orchestrator.run("Build a REST API for my book shelf, with a stats endpoint for page totals.")
    return orchestrator, "".join(card), fake.of("phase2"), validations


def _last_user_text(request: dict) -> str:
    messages = plain(request["messages"])
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, str):
        return content
    return "\n".join(str(block.get("text") or block.get("content") or "") for block in content or [])


def _trace_events(tmp_path, name: str) -> list[dict]:
    with open(tmp_path / TRACE_FILENAME, encoding="utf-8") as trace:
        return [record for record in map(json.loads, trace) if record.get("event") == name]


# ----------------------------------------------------------------------
# Detection
# ----------------------------------------------------------------------

def test_written_call_names_the_tool_of_the_recorded_markup():
    assert written_tool_call([_text(MARKUP_REPLY)]) == "test_api"


def test_written_call_names_a_tool_that_does_not_exist():
    # Run a55689a2 (experimental, 2026-12-07): the model invoked a tool it was never offered.
    text = "Now let me point reviewStats.ts at the client." + SEP + '<invoke name="edit_placeholder">' + SEP + "</new_text>" + SEP + "</invoke>"
    assert written_tool_call([_text(text)]) == "edit_placeholder"


def test_prose_and_code_are_no_written_call():
    for text in ("a < b and b > c", "Map<String, List<Integer>> totals", '<div className="card">',
                 "The <invoke> element is unrelated here.", "List<invoke name>"):
        assert written_tool_call([_text(text)]) is None
        assert without_tool_call_markup(text) == text


def test_strip_keeps_the_prose_before_the_markup():
    assert without_tool_call_markup(MARKUP_REPLY) == PROSE
    assert without_tool_call_markup(TAIL_TEXT) == (
        "Now let me test the operator/equals flow, memory actions, history actions and display update:")


# ----------------------------------------------------------------------
# The run card's stream
# ----------------------------------------------------------------------

def _stream(text: str, size: int) -> tuple[str, bool]:
    shown: list[str] = []
    stream = MarkupStreamFilter(shown.append)
    for start in range(0, len(text), size):
        stream.feed(text[start:start + size])
    stream.close()
    return "".join(shown), stream.cut


def test_stream_never_shows_markup_whatever_the_delta_boundaries():
    for size in (1, 2, 3, 5, 7, 11, 64, len(MARKUP_REPLY)):
        shown, cut = _stream(MARKUP_REPLY, size)
        assert shown == PROSE, size
        assert cut


def test_stream_splits_recorded_across_the_closing_tag():
    # Run d94525f5 split "</in" | "voke>" across two deltas.
    shown, cut = _stream(TAIL_TEXT, 4)
    assert "minimax" not in shown and "invoke" not in shown and cut


def test_stream_keeps_streaming_text_without_whitespace():
    # A reply in a language written without spaces must not wait for the end of the message.
    text = "图书馆借阅应用已经完成" * 20
    shown: list[str] = []
    stream = MarkupStreamFilter(shown.append)
    for char in text:
        stream.feed(char)
    assert "".join(shown) == text  # before close()
    stream.close()
    assert "".join(shown) == text


def test_stream_passes_ordinary_text_through_whole():
    text = ("Fixed `Map<String, List<Integer>>` and the <div> wrapper; a < b holds.\n"
            "Next: run the checks.")
    for size in (1, 3, len(text)):
        assert _stream(text, size) == (text, False)


# ----------------------------------------------------------------------
# Whole runs
# ----------------------------------------------------------------------

def test_markup_turn_asks_for_the_call_again_instead_of_ending_the_turn(tmp_path):
    orchestrator, card, requests, validations = _run(tmp_path, [
        Step(text=MARKUP_REPLY),
        Step(calls=[("read_file", {"path": "backend/main_api.py"})]),
        _drop_task,
        Step(text="All checklist items are closed."),
    ])
    asked = _last_user_text(requests[1])
    assert RESEND_MARK in asked and "test_api" in asked
    assert NUDGE_MARK not in asked
    # Ending the turn runs validate_app; the markup turn did not end it.
    assert 1 not in validations
    assert orchestrator._end_turn_task_nudges == 0
    assert "minimax" not in card and "<invoke" not in card and PROSE in card
    events = _trace_events(tmp_path, "text_tool_call")
    assert [(e["payload"]["tool"], e["payload"]["resend"]) for e in events] == [("test_api", 1)]
    assert "read_file" in [call["tool"] for call in orchestrator.tool_calls_log]


def test_resends_are_capped_then_the_turn_ends_as_before(tmp_path):
    cap = LLMOrchestrator._MAX_TEXT_TOOL_CALL_RESENDS
    orchestrator, card, requests, _ = _run(tmp_path, [
        *[Step(text=MARKUP_REPLY) for _ in range(cap + 1)],
        _drop_task,
        Step(text="All checklist items are closed."),
    ])
    asked = [_last_user_text(request) for request in requests[1:cap + 2]]
    assert all(RESEND_MARK in text for text in asked[:cap])
    assert RESEND_MARK not in asked[cap] and NUDGE_MARK in asked[cap]
    assert len(_trace_events(tmp_path, "text_tool_call")) == cap
    assert "minimax" not in card


def test_tail_beside_a_real_call_is_scrubbed_without_a_resend(tmp_path):
    orchestrator, card, requests, _ = _run(tmp_path, [
        Step(text=TAIL_TEXT, calls=[("read_file", {"path": "backend/main_api.py"})]),
        _drop_task,
        Step(text="All checklist items are closed."),
    ])
    assert all(RESEND_MARK not in _last_user_text(request) for request in requests)
    assert "minimax" not in card and "invoke" not in card
    assert "display update:" in card
    assert _trace_events(tmp_path, "text_tool_call") == []


class _MarkupInPhase3(ScriptedAgent):
    """The scripted agent, whose first Phase 3 fix reply is the recorded markup."""

    markup_sent = False

    def reply(self, kind: str):
        if kind == "phase2" and self.phase() == "phase3" and not self.markup_sent:
            self.markup_sent = True
            self.phase2 = [Step(text=MARKUP_REPLY)]
            return ScriptedModel.reply(self, kind)
        return super().reply(kind)


def test_phase3_resend_on_the_attempts_last_turn_is_still_sent(tmp_path, monkeypatch):
    # One call per attempt: the markup reply takes the attempt's only turn.
    monkeypatch.setattr(phase3_module, "_PHASE3_FIX_CALLS", 1)
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", lambda self: [CREATE_500])
    agent = _MarkupInPhase3(str(tmp_path), shelf_script(), TASKS, calls_per_turn=4,
                            phase3_calls=[("read_file", {"path": BOOK_ROUTER})])
    run_scripted(tmp_path, agent)
    assert agent.markup_sent
    # The first request that carries the markup reply in its history is the resend.
    after_markup = [request.kwargs for request in agent.transport.requests
                    if '<invoke name=\\"test_api\\">' in json.dumps(plain(request.kwargs["messages"]))]
    assert after_markup, "the resend was never sent"
    assert RESEND_MARK in _last_user_text(after_markup[0])
    assert agent.sent["phase3"][0] == [("read_file", {"path": BOOK_ROUTER})]


class _text:
    type = "text"

    def __init__(self, text: str):
        self.text = text
