"""An extracted item with no statable content is not a requirement.

b5 Clinic run 1 (``b5-clinic.jsonl`` row 1, ``kept-b5/clinic-claude-sonnet-5-5-1``): the requirements
extraction (planning model) returned 18 items and the ledger kept the tenth, whose text is ``"..."``,
as R10. The judge answered that the requirement text is empty and there is nothing concrete to judge,
and the run carried ``requirement unverified: R10 — ...``.

The trace (``.besser_trace.jsonl`` line 9, the ``requirements`` event) shows more than one bad item:
items 1-8 carry ``met_by``, items 9-17 carry neither a ``met_by`` nor a class from the required
``subject`` ("Preserve the existing CRUD API and model." has no ``preservation`` kind, "Verify the behavior
by exercising the API." no ``instruction`` kind), and item 18 repeats item 17 with the ``instruction``
kind. The domain items the three other b5 runs extracted (entities, attributes) are absent, and the
reply took 625 output tokens against 858-900 on those runs. The raw tool input is not recorded, so
whether items 9-17 were bare strings or objects without the required fields cannot be told; either
way the reply left fields and items out, and ``"..."`` stands for what it left out.

A placeholder item is dropped at extraction with a log line. Since it marks a reply that elided part
of the list, the extraction is asked once more (the existing single retry); a second reply with a
placeholder is kept without it rather than leaving the run with no ledger. The follow-up extraction
does the same.
"""
from __future__ import annotations

import logging

import pytest

from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker

REQUEST = "Build a clinic: appointments of one doctor must not overlap. Verify the behavior by exercising the API."
PREVIOUS = "Build a clinic."
FOLLOW_UP = f"{PREVIOUS}{ledger.LATER_REQUEST_MARKER}Appointments of one doctor must not overlap."

# b5 run 1's items as the trace records them; items 9-17 without met_by or subject.
_CHECKED = [
    "Creating an appointment must be refused with HTTP 409 or 422 when it overlaps another non-cancelled "
    "appointment of the same doctor.",
    "Two appointments overlap when each starts before the other ends.",
    "An appointment that starts exactly when another ends is not an overlap.",
    "Appointments of other doctors never block a new appointment from being created.",
    "Cancelled appointments never block a new appointment from being created.",
    "Creating an appointment whose own status is cancelled is always allowed.",
    "Add a GET endpoint that takes the doctor's id as a path parameter and the day as a query parameter "
    "named `date` in YYYY-MM-DD form.",
    "The day-listing endpoint returns a JSON array of that doctor's appointments starting on that day.",
]
_FIELDLESS = [
    "The day-listing endpoint orders appointments earliest start first.",
    "...",
    "Each element of the day-listing response carries the appointment's id.",
    "POST /appointment/{id}/cancel/ sets the appointment's status to cancelled.",
    "POST /appointment/{id}/cancel/ answers with a 2xx status.",
    "After an appointment is cancelled, its slot is free and a new appointment may take it.",
    "Read values from the database.",
    "Preserve the existing CRUD API and model.",
    "Verify the behavior by exercising the API.",
]
B5_RUN_1_REPLY = {"requirements": [
    *({"text": text, "subject": "app", "met_by": "check"} for text in _CHECKED),
    *({"text": text} for text in _FIELDLESS),
    {"text": "Verify the behavior by exercising the API.", "kind": "instruction", "subject": "builder",
     "met_by": "check"},
]}
CLEAN_REPLY = {"requirements": [
    {"text": _CHECKED[0], "subject": "app", "met_by": "check"},
    {"text": "Verify the behavior by exercising the API.", "subject": "builder", "met_by": "check"},
]}


class _ToolClient:
    """A real provider to the ledger: answers each forced tool call with the next payload."""

    model = "tool-model"

    def __init__(self, payloads):
        self.usage = UsageTracker("tool-model")
        self._client = object()
        self.payloads = list(payloads)
        self.calls = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls.append(force_tool)
        block = type("B", (), {"type": "tool_use", "name": force_tool, "input": self.payloads.pop(0)})()
        return {"stop_reason": "tool_use", "content": [block]}


def _texts(requirements):
    return [item["text"] for item in requirements]


@pytest.mark.parametrize("placeholder", ["...", "…", " . . . ", "[...]", "-", "?"])
def test_an_item_with_no_word_character_is_not_a_requirement(placeholder, caplog):
    with caplog.at_level(logging.WARNING, logger=ledger.logger.name):
        requirements = ledger._requirement_items([{"text": _CHECKED[0]}, {"text": placeholder},
                                                  placeholder, {"text": _CHECKED[1]}])
    assert requirements == [{"id": 1, "text": _CHECKED[0], "kind": ""}, {"id": 2, "text": _CHECKED[1], "kind": ""}]
    assert any(repr(placeholder) in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("text", ["R2", "Titles are unique...", "名前は必須です", "…etc", "2xx"])
def test_an_item_with_a_word_character_is_kept(text):
    requirement, = ledger._requirement_items([{"text": text}])
    assert requirement["text"] == text


def test_b5_run_1_a_reply_with_a_placeholder_is_asked_once_more():
    client = _ToolClient([B5_RUN_1_REPLY])
    assert ledger.extract_requirements(REQUEST, client) is None
    assert client.calls == ["submit_requirements"]


@pytest.mark.parametrize("empty", ["", "   ", None])
def test_an_empty_item_is_skipped_as_before_and_not_asked_again(empty):
    client = _ToolClient([{"requirements": [{"text": _CHECKED[0]}, {"text": empty}]}])
    assert _texts(ledger.extract_requirements(REQUEST, client)) == [_CHECKED[0]]
    assert client.calls == ["submit_requirements"]


def test_b5_run_1_on_the_last_attempt_the_reply_is_kept_without_the_placeholder():
    extracted = ledger.extract_requirements(REQUEST, _ToolClient([B5_RUN_1_REPLY]), last_attempt=True)
    assert "..." not in _texts(extracted)
    assert len(extracted) == 17
    assert [item["id"] for item in extracted] == list(range(1, 18))


def test_with_no_call_left_the_reply_is_kept_without_the_placeholder():
    extracted = ledger.extract_requirements(REQUEST, _ToolClient([B5_RUN_1_REPLY]), can_call=lambda: False)
    assert len(extracted) == 17 and "..." not in _texts(extracted)


def _orchestrator(client, tmp_path):
    from besser.BUML.metamodel.structural import Class, DomainModel
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    return LLMOrchestrator(llm_client=client, domain_model=DomainModel(name="Clinic", types={Class(name="Doctor")}),
                           output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)


def test_the_run_takes_the_second_reply(tmp_path):
    client = _ToolClient([B5_RUN_1_REPLY, CLEAN_REPLY])
    orch = _orchestrator(client, tmp_path)
    orch._extract_requirements(REQUEST)
    assert client.calls == ["submit_requirements", "submit_requirements"]
    assert _texts(orch._requirements) == _texts(CLEAN_REPLY["requirements"])
    assert orch._requirements_source == "extracted"


def test_the_run_keeps_a_second_reply_with_a_placeholder_without_it(tmp_path):
    client = _ToolClient([B5_RUN_1_REPLY, B5_RUN_1_REPLY])
    orch = _orchestrator(client, tmp_path)
    orch._extract_requirements(REQUEST)
    assert len(client.calls) == 2, "one retry, no third call"
    assert len(orch._requirements) == 17 and "..." not in _texts(orch._requirements)
    assert orch._requirements_source == "extracted"


def _follow_up_reply(*texts):
    return {"requirements": [{"text": text, "subject": "app", "met_by": "check"} for text in texts],
            "replaces": [], "continues_earlier_work": False}


def test_a_follow_up_reply_with_a_placeholder_is_asked_again():
    previous = [{"id": 1, "text": "Patients have a name.", "kind": ""}]
    client = _ToolClient([_follow_up_reply(_CHECKED[0], "…")])
    assert ledger.extract_follow_up(previous, FOLLOW_UP, PREVIOUS, client) is None


def test_on_the_last_attempt_a_follow_up_reply_is_kept_without_the_placeholder():
    previous = [{"id": 1, "text": "Patients have a name.", "kind": ""}]
    client = _ToolClient([_follow_up_reply(_CHECKED[0], "…")])
    follow_up = ledger.extract_follow_up(previous, FOLLOW_UP, PREVIOUS, client, last_attempt=True)
    assert _texts(follow_up["requirements"]) == [_CHECKED[0]]


def _modify_orchestrator(client, tmp_path):
    import json

    (tmp_path / ".besser_recipe.json").write_text(json.dumps({"instructions": PREVIOUS, "requirements": [
        {"id": 1, "text": "Patients have a name.", "kind": "", "status": "implemented", "evidence": "",
         "note": ""}]}), encoding="utf-8")
    orch = _orchestrator(client, tmp_path)
    orch._instructions = FOLLOW_UP
    orch._modify_mode = True
    orch._previous_verdicts = orch._load_previous_verdicts()
    return orch


def test_a_modify_run_whose_follow_up_and_whole_request_replies_both_hold_a_placeholder_keeps_a_ledger(tmp_path):
    """The whole-request extraction after a follow-up reply with a placeholder is the second, last attempt."""
    client = _ToolClient([_follow_up_reply(_CHECKED[0], "…"), B5_RUN_1_REPLY])
    orch = _modify_orchestrator(client, tmp_path)
    orch._extract_requirements(FOLLOW_UP)
    assert client.calls == ["submit_follow_up_requirements", "submit_requirements"]
    assert len(orch._requirements) == 17 and "..." not in _texts(orch._requirements)
