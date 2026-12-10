"""The judge may set aside a sentence that tells the builder how to work, never a requirement on the app.

Live runs after the counterexample change (4 December 2026, Sonnet, ``harness-out/live/after-cx.jsonl``,
workspaces ``live/kept-cx/``): "Verify the behavior by exercising the API." still gave
``requirement unverified: R8/R15/R16 ... the cited evidence '' does not verify it`` in 9 of 10 runs.
The extraction left its kind empty (``met_by: check``), so it was judged as a requirement; the first
judge and the focused re-judge answered ``unverified``, and their notes called it "a process
instruction", "a runtime/test activity", "a harness/runtime concern" every time.

Now the judge has an ``instruction`` status, defined narrowly in its prompt. Its answer takes the same
path as the extraction's ``instruction`` kind: recorded in the ledger, never judged, no finding, and
counted in the run record. A deterministic guard refuses it for an item the extraction gave a behaviour
kind, one traced to the model, one naming a route, method, status code or model element, and one with
no word about working or verifying; such an item stays ``unverified`` as before.

The replays below send each recorded requirement and the judge's recorded note with the ``instruction``
status the new prompt offers (the recorded runs predate it and answered ``unverified``).
"""
from __future__ import annotations

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.run_report import _outcome_summary
from besser.spec_driven_agent.validation.issues import is_not_confirmed
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import verification_states
from tests.spec_driven_agent.test_requirement_partial_counterexample import _ToolClient

VERIFY = "Verify the behavior by exercising the API."
# Recorded requirement and the judges' notes (kept-cx/<run>/.besser_recipe.json).
RECORDED = {
    "shelf-1 R8": ({"id": 8, "text": VERIFY, "kind": "", "met_by": "check"},
                   "Exercising the API is a runtime/test activity that a static code review cannot establish; the "
                   "application code contains no verification artifacts either way. This is tracked separately by "
                   "the harness, so no code defect is claimed."),
    "clinic-4 R15": ({"id": 15, "text": VERIFY, "kind": "", "met_by": "check"},
                     "Exercising the API at runtime is a harness verification concern and cannot be established from "
                     "code review."),
    "clinic-1 R16": ({"id": 16, "text": VERIFY, "kind": ""},
                     "Verifying behavior by exercising the API is a process instruction; no tests or verification "
                     "scripts are in the supplied code, so a code review cannot establish it."),
}
OVERLAP = {"id": 1, "text": ("Creating an appointment must be refused with HTTP 409 or 422 when it overlaps another "
                             "non-cancelled appointment of the same doctor."), "kind": "", "met_by": "check"}
DATABASE = {"id": 2, "text": "Read values from the database.", "kind": ""}
CRUD = {"id": 3, "text": "Preserve the existing CRUD API and model of the generated application.", "kind": ""}
ELEMENTS = frozenset({"Appointment", "Doctor", "Patient"})
CODE = "### backend/routers/appointment.py\n..."


def _judged(requirement: dict, answer: dict, element_names=ELEMENTS) -> dict:
    client = _ToolClient([{"verdicts": [{"id": requirement["id"], **answer}]}])
    verdict, = ledger.judge_coverage([requirement], CODE, client, element_names=element_names)
    return verdict


def _orchestrator(tmp_path, requirement: dict, *answers: dict) -> LLMOrchestrator:
    """The orchestrator's own judge path, first judgment and focused round, with scripted answers."""
    (tmp_path / "backend" / "routers").mkdir(parents=True)
    (tmp_path / "backend" / "routers" / "appointment.py").write_text(
        "def create_appointment(data, database):\n    database.add(data)\n", encoding="utf-8")
    orch = LLMOrchestrator(llm_client=_ToolClient([{"verdicts": [{"id": requirement["id"], **answer}]}
                                                   for answer in answers]),
                           domain_model=DomainModel(name="Clinic", types={Class(name="Appointment")}),
                           output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orch._instructions = f"Refuse overlapping appointments. {VERIFY}"
    orch._requirements = [dict(requirement)]
    return orch


# --------------------------------------------------------------------------- accepted


@pytest.mark.parametrize("name", list(RECORDED))
def test_a_recorded_process_sentence_the_judge_calls_an_instruction_gives_no_finding(name):
    requirement, note = RECORDED[name]
    verdict = _judged(requirement, {"status": "instruction", "evidence": [], "note": note})

    assert (verdict["id"], verdict["kind"], verdict["status"]) == (requirement["id"], ledger.INSTRUCTION_KIND,
                                                                   "out_of_scope")
    assert note in verdict["note"]
    assert ledger.ledger_issues([verdict]) == []
    assert all(item.id != f"R{requirement['id']}" for items in verification_states(
        {"requirements": [verdict]}).values() for item in items)


@pytest.mark.parametrize("name", list(RECORDED))
def test_the_focused_round_that_recognises_it_sets_it_aside_and_it_is_counted(tmp_path, name):
    """kept-cx: the first judge answered unverified, the focused round recognised the sentence."""
    requirement, note = RECORDED[name]
    first = {"status": "unverified", "evidence": [], "note": "no code shows the API was exercised",
             "inspection_paths": ["backend/routers/appointment.py"]}
    orch = _orchestrator(tmp_path, requirement, first, {"status": "instruction", "evidence": [], "note": note})

    assert orch._collect_requirement_issues() == []
    assert orch.client.payloads == [], "the first judgment and the focused round both ran"
    verdict, = orch._requirement_verdicts
    assert (verdict["kind"], verdict["status"]) == (ledger.INSTRUCTION_KIND, "out_of_scope")
    assert run_record._instruction_count(orch) == {"instructions": 1}


def test_the_first_judgment_that_recognises_it_needs_no_focused_round(tmp_path):
    requirement, note = RECORDED["shelf-1 R8"]
    orch = _orchestrator(tmp_path, requirement, {"status": "instruction", "evidence": [], "note": note})

    assert orch._collect_requirement_issues() == []
    assert orch.client.payloads == [] and len(orch.client.calls) == 1
    assert run_record._instruction_count(orch) == {"instructions": 1}


def test_the_count_is_absent_while_zero_and_shown_in_the_outcome():
    assert run_record._instruction_count(type("Orch", (), {"_requirement_verdicts": []})()) == {}
    summary = _outcome_summary({"run": {"outcome": "completed", "counts": {"not_confirmed": 0, "instructions": 2}}})
    assert summary["instructions"] == 2
    assert _outcome_summary({"run": {"counts": {}}})["instructions"] is None


# --------------------------------------------------------------------------- refused


@pytest.mark.parametrize("requirement, reason", [
    (OVERLAP, "it names a route, an HTTP method or a status code a check can test"),
    ({**OVERLAP, "text": "Refuse overlapping appointments."}, "it names the model element Appointment"),
    (DATABASE, "it does not tell the builder how to work or verify"),
    (CRUD, "it does not tell the builder how to work or verify"),
    ({"id": 4, "text": "Verify each booking before it is stored.", "kind": "rule"},
     "the extraction labelled it a 'rule' requirement"),
    ({"id": 5, "text": VERIFY, "kind": "", "ref": "req-7"}, "it is traced to the model"),
])
def test_a_requirement_on_the_app_is_never_set_aside_by_the_first_judgment(requirement, reason):
    assert ledger.instruction_refused(requirement, ELEMENTS) == reason
    verdict = _judged(requirement, {"status": "instruction", "evidence": [], "note": "a process step"})

    assert verdict["status"] == "unverified" and verdict["kind"] == requirement["kind"]
    assert f"not accepted: {reason}" in verdict["note"]
    message, = ledger.ledger_issues([verdict])
    assert message.startswith(f"requirement unverified: R{requirement['id']}") and is_not_confirmed(message)


@pytest.mark.parametrize("requirement", [OVERLAP, DATABASE], ids=["409", "database"])
def test_a_requirement_on_the_app_is_never_set_aside_by_the_focused_round(tmp_path, requirement):
    first = {"status": "unverified", "evidence": [], "note": "not shown",
             "inspection_paths": ["backend/routers/appointment.py"]}
    orch = _orchestrator(tmp_path, requirement, first, {"status": "instruction", "evidence": [], "note": "a step"})

    message, = orch._collect_requirement_issues()
    assert orch.client.payloads == []
    assert message.startswith(f"requirement unverified: R{requirement['id']}")
    verdict, = orch._requirement_verdicts
    assert verdict["status"] == "unverified" and verdict["kind"] != ledger.INSTRUCTION_KIND
    assert run_record._instruction_count(orch) == {}


def test_the_process_sentence_is_accepted_and_its_text_names_no_model_element():
    assert ledger.instruction_refused(RECORDED["clinic-1 R16"][0], ELEMENTS) == ""
    assert ledger.instruction_refused({"id": 8, "text": "The behavior of the new endpoints is verified by "
                                       "exercising the API.", "kind": ""}, frozenset({"Book", "Shelf"})) == ""
