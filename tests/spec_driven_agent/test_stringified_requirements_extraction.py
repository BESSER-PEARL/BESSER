"""A requirements extraction whose list came back as a JSON string.

Live baseline E0 Clinic, run 3 (claude-sonnet-5-5, planning model
claude-haiku-5-5): the extraction call returned ``requirements`` as a string
("came back as str, not a list"), so Phase 2 planned without the ledger. The
recovery attempt then waited for Phase 3, and the sweep wrote "the requirements
ledger did not run (1 extraction attempt(s) ...)" before that attempt ran: the
recipe holds 16 judged requirements next to a warning that their checks were
skipped.
"""

import json

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.issues import REQUIREMENTS_NOT_EXTRACTED

REQUEST = "Creating an appointment is refused when it overlaps another appointment of the same doctor."
ITEMS = [{"text": "Overlapping appointments of one doctor are refused.", "kind": "rule", "met_by": "check"}]
EXPECTED = [{"id": 1, "text": ITEMS[0]["text"], "kind": "rule", "met_by": "check"}]


class _ToolClient:
    """Answers each forced tool call with the next canned input, as a provider would."""

    model = "tool-model"

    def __init__(self, *inputs):
        self.usage = UsageTracker("tool-model")
        self._client = object()  # a real provider, to the ledger
        self.inputs = list(inputs)
        self.calls = 0

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls += 1
        block = type("B", (), {"type": "tool_use", "name": force_tool, "input": self.inputs.pop(0)})()
        return {"stop_reason": "tool_use", "content": [block]}


@pytest.mark.parametrize("value", [
    json.dumps(ITEMS),
    json.dumps({"requirements": ITEMS}),
    json.dumps(json.dumps(ITEMS)),
    json.dumps(ITEMS).replace("are refused", "are\nrefused"),  # a raw line break inside a value
], ids=["list", "whole-input", "encoded-twice", "raw-line-break"])
def test_a_json_encoded_list_is_parsed(value):
    extracted = ledger.extract_requirements(REQUEST, _ToolClient({"requirements": value}))
    assert [item["kind"] for item in extracted] == ["rule"]
    assert extracted[0]["text"].replace("\n", " ") == EXPECTED[0]["text"]


@pytest.mark.parametrize("value", ['{"text": "one requirement"}', '"one requirement"', "42", "not json"])
def test_a_string_that_is_not_a_list_after_parsing_is_rejected(value):
    assert ledger.extract_requirements(REQUEST, _ToolClient({"requirements": value})) is None


# ------------------------------------------------------- the recovery attempt


@pytest.fixture
def orch(simple_library_book_model, tmp_path):
    return LLMOrchestrator(llm_client=_ToolClient(), domain_model=simple_library_book_model,
                           output_dir=str(tmp_path), enable_checkpointing=False, enable_requirements_ledger=True)


def _extractions(monkeypatch, *results):
    answers = iter(results)
    calls = []

    def extract(instructions, client, **_kwargs):
        calls.append(instructions)
        return next(answers)

    monkeypatch.setattr(ledger, "extract_requirements", extract)
    return calls


def test_an_unusable_reply_is_asked_once_more_before_planning(orch, monkeypatch):
    calls = _extractions(monkeypatch, None, list(EXPECTED))

    planned = orch._planner_instructions(REQUEST)

    assert len(calls) == 2
    assert orch._requirements == EXPECTED
    assert EXPECTED[0]["text"] in planned, "Phase 2 planned without the ledger"


def test_two_unusable_replies_give_up(orch, monkeypatch):
    calls = _extractions(monkeypatch, None, None)

    orch._planner_instructions(REQUEST)
    orch._collect_requirement_issues()

    assert len(calls) == 2
    assert orch._requirements is None


def _ledger_notes(issues):
    return [str(getattr(i, "message", i)) for i in issues
            if "requirements ledger did not run" in str(getattr(i, "message", i))]


def test_a_recovery_in_the_sweep_is_not_reported_as_a_skipped_ledger(orch, monkeypatch):
    """The run-3 shape: one failed attempt before the sweep, a good one inside it."""
    orch._requirements = None
    orch._requirement_extraction_attempts = 1
    _extractions(monkeypatch, list(EXPECTED))
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, *_a, **_k: [
        dict(item, status="missing") for item in requirements])

    issues = orch._collect_validation_issues()

    assert orch._requirements == EXPECTED
    assert not _ledger_notes(issues)


def test_a_first_extraction_inside_the_sweep_that_fails_is_reported_once(orch, monkeypatch):
    """No attempt before the sweep: its own failed attempts are reported by the judge step
    ("requirement extraction failed"), not a second time as a skipped ledger."""
    calls = _extractions(monkeypatch, None, None)

    issues = orch._collect_validation_issues()

    assert len(calls) == 2
    assert any(REQUIREMENTS_NOT_EXTRACTED in str(getattr(i, "message", i)) for i in issues)
    assert not _ledger_notes(issues)


@pytest.mark.parametrize("attempts_before_sweep, replies, ledger_at_end", [
    (1, [list(EXPECTED)], True),         # e0 run 3 as recorded: one failed attempt in Phase 2, the sweep's answers
    (1, [None], False),                  # the same, but the sweep's attempt fails too: the warning counts it
    (0, [None, list(EXPECTED)], True),   # the same replies today: Phase 2 asks again and plans with the ledger
    (0, [None, None], False),            # both attempts fail: the warning stays, with the final count
], ids=["e0-run-3", "sweep-attempt-fails", "phase-2-recovers", "both-fail"])
def test_the_skipped_ledger_warning_reflects_the_final_state(orch, monkeypatch, attempts_before_sweep, replies,
                                                             ledger_at_end):
    """J5 (a). E0 run 3 (kept-e0, 1cc9eca49) recorded a failed extraction in Phase 2, then in Phase 3 an
    extraction of 16 requirements, the judge and a rejudge, yet its findings said the ledger "did not
    run (1 extraction attempt(s) ...)". The warning must be written exactly when the sweep ends with no
    ledger, and count every attempt made."""
    orch._requirement_extraction_attempts = attempts_before_sweep
    calls = _extractions(monkeypatch, *replies)
    judged = []
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, *_a, **_k: judged.append(requirements) or [
        dict(item, status="missing") for item in requirements])

    if not attempts_before_sweep:
        orch._planner_instructions(REQUEST)
    notes = _ledger_notes(orch._collect_validation_issues())

    assert len(calls) == len(replies)
    assert orch._requirement_extraction_attempts == attempts_before_sweep + len(replies)
    if ledger_at_end:
        assert orch._requirements == EXPECTED
        assert judged and not notes
    else:
        assert orch._requirements is None
        assert len(notes) == 1 and f"({attempts_before_sweep + len(replies)} extraction attempt(s)" in notes[0]
