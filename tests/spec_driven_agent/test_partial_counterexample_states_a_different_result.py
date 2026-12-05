"""A ``partial`` verdict blocks only when its counterexample states a result that differs from the required one.

Live baseline (``harness-out/live/e0-clinic.jsonl`` row 4, Anthropic claude-sonnet-5-5, revision 1cc9eca49,
workspace ``kept-e0/clinic-claude-sonnet-5-5-4``): the judge answered R12 "partial" with a counterexample
that names a route the app declares (``PUT /appointment/{id}/``) but whose own outcome says the behaviour
is preserved and the requirement "judged implemented rather than partial". The route check passed, so the
run ended ``completed_with_blockers`` on it, and the repair attempt had nothing to change.

Before the merge with origin/development this branch's counterexample had separate ``expected`` and
``actual`` results that had to differ (0 false blockers in 7 live runs); the merge kept upstream's
``{operation, outcome}`` shape, whose tests pin the strict schema, and dropped that check. The check is
back as a third, optional part of the same object, ``expected``: a partial blocks only when the judge
states the result the requirement demands and an observed ``outcome`` that is a different result. The
schema's required parts stay ``operation`` and ``outcome``. A partial that does not state two different
results is not confirmed (``gap_not_shown``, a warning), like a partial that names no route or file.
"""
from __future__ import annotations

import pytest

from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import _strict_tool
from besser.spec_driven_agent.validation.issues import _classify_issue, is_completion_issue, is_not_confirmed

# The recorded requirement and verdict (.besser_recipe.json of the kept workspace), as the judge gave them.
R12 = {"id": 12, "text": "Existing CRUD API and model must be preserved.", "kind": "", "met_by": "check"}
R12_VERDICT = {
    **R12,
    "status": "partial",
    "evidence": [{"path": "backend/routers/appointment.py",
                  "line": "@router.delete(\"/appointment/{appointment_id}/\", response_model=None, "
                          "tags=[\"Appointment\"])"}],
    "note": "CRUD routes remain present; the model is unchanged.",
    "inspection_paths": [],
    ledger.COUNTEREXAMPLE: {
        "operation": "PUT /appointment/{id}/",
        "outcome": ("The update_appointment path checks overlap, but the original CRUD preserved; no removal "
                    "observed. Note: the appointment_delete_conflict stub returns None, so deletion behaves as "
                    "before. The CRUD surface appears preserved, so this is judged implemented rather than partial."),
    },
}

# The recorded app declares both routes this way (backend/routers/appointment.py, lines 14 and 300).
ROUTER = '''from fastapi import APIRouter

router = APIRouter()


@router.put("/appointment/{appointment_id}/", response_model=None, tags=["Appointment"])
def update_appointment(appointment_id: int, appointment_data: dict):
    return appointment_data


@router.delete("/appointment/{appointment_id}/", response_model=None, tags=["Appointment"])
def delete_appointment(appointment_id: int):
    return None
'''


@pytest.fixture
def app(tmp_path):
    router = tmp_path / "backend" / "routers" / "appointment.py"
    router.parent.mkdir(parents=True)
    router.write_text(ROUTER, encoding="utf-8")
    return tmp_path


def _checked(app, verdict):
    [checked] = ledger.verify_evidence([verdict], str(app))
    return checked


def _with(counterexample: dict) -> dict:
    return {**R12_VERDICT, ledger.COUNTEREXAMPLE: counterexample}


def test_the_recorded_partial_that_names_a_real_route_but_no_failing_result_does_not_block(app):
    checked = _checked(app, R12_VERDICT)
    assert checked["status"] == "unverified" and checked[ledger.GAP_NOT_SHOWN]
    [message] = ledger.ledger_issues([checked])
    assert message.startswith("requirement unverified: R12 — Existing CRUD API and model must be preserved."
                              " — judged partial, but the gap is not shown")
    issue = _classify_issue(message)
    assert issue.severity == "warning" and is_not_confirmed(issue) and not is_completion_issue(issue)


@pytest.mark.parametrize("expected, outcome", [
    pytest.param("", "answers 200 and changes the appointment", id="no-expected-result"),
    pytest.param("answers 200 and keeps the CRUD behaviour", "answers 200 and keeps the CRUD behaviour",
                 id="same-result"),
    pytest.param("Answers 200 and keeps the CRUD behaviour.", "answers 200  and keeps the CRUD behaviour",
                 id="same-result-but-for-case-spacing-and-full-stop"),
])
def test_a_partial_whose_outcome_is_no_different_result_is_not_confirmed(app, expected, outcome):
    counterexample = {"operation": "PUT /appointment/{id}/", "outcome": outcome}
    if expected:
        counterexample["expected"] = expected
    checked = _checked(app, _with(counterexample))
    assert checked["status"] == "unverified" and checked[ledger.GAP_NOT_SHOWN]


def test_a_counterexample_sent_as_a_string_states_no_expected_result(app):
    # Was a blocking case of test_partial_verdict_counterexample.py before the expected result was required.
    checked = _checked(app, _with("PUT /appointment/{appointment_id}/ answers 404 for an appointment that exists"))
    assert checked["status"] == "unverified" and checked[ledger.GAP_NOT_SHOWN]


def test_a_partial_that_states_a_different_observed_result_blocks(app):
    counterexample = {"operation": "PUT /appointment/{id}/", "expected": "answers 200 and stores the new start",
                      "outcome": "answers 404 for an appointment that exists"}
    checked = _checked(app, _with(counterexample))
    assert checked["status"] == "partial" and checked[ledger.COUNTEREXAMPLE] == counterexample
    [message] = ledger.ledger_issues([checked])
    assert message.startswith("requirement partial: R12")
    assert "answers 404 for an appointment that exists" in message
    assert _classify_issue(message).severity == "blocker"


def test_a_different_result_on_a_route_the_app_does_not_declare_still_shows_no_gap(app):
    counterexample = {"operation": "PATCH /appointment/{id}/", "expected": "answers 200",
                      "outcome": "answers 405"}
    assert _checked(app, _with(counterexample))["status"] == "unverified"


def test_the_judge_is_asked_for_the_expected_result_without_changing_the_required_parts():
    item = ledger._SUBMIT_VERDICTS_TOOL["input_schema"]["properties"]["verdicts"]["items"]
    counterexample = item["properties"][ledger.COUNTEREXAMPLE]
    assert set(counterexample["properties"]) == {"operation", "expected", "outcome"}
    assert counterexample["required"] == ["operation", "outcome"], "upstream's pinned strict schema"
    strict = _strict_tool(ledger._SUBMIT_VERDICTS_TOOL)
    nested = strict["input_schema"]["properties"]["verdicts"]["items"]["properties"][ledger.COUNTEREXAMPLE]
    assert nested["additionalProperties"] is False and nested["required"] == ["operation", "outcome"]
    assert "expected" in ledger._JUDGE_SYSTEM_PROMPT


def test_a_missing_verdict_is_asked_for_the_expected_result_too():
    # A focused round's "missing" that settles a partial which showed no gap is checked as a partial
    # (orchestrator._rejudge_unknown), so its counterexample needs an expected result as well.
    prompt = ledger._JUDGE_SYSTEM_PROMPT
    start = prompt.index("For a partial/missing verdict, the counterexample")
    assert "(expected)" in prompt[start:prompt.index(".", start)]


def test_the_judge_answer_keeps_the_expected_result():
    assert ledger._parse_counterexample({"operation": "PUT /a/", "expected": "409", "outcome": "201"}) == {
        "operation": "PUT /a/", "expected": "409", "outcome": "201"}
    # A counterexample without one parses as before.
    assert ledger._parse_counterexample({"operation": "PUT /a/", "outcome": "201"}) == {
        "operation": "PUT /a/", "outcome": "201"}
