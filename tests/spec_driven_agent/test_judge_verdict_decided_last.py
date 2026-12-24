"""A requirement blocker rests on a verdict the judge reached after its evidence, and on two judgments.

Live evidence, ``harness-out/live/b5-clinic.jsonl`` run 4 (workspace ``kept-b5/clinic-claude-sonnet-5-5-4``,
commit ``b10a8ffd7``): the scorer accepted the app and every create path refuses an overlap, yet the
run ended ``completed_with_blockers`` on R5. The judge wrote ``"status": "partial"`` first, then argued
in the counterexample's outcome until it concluded "flush is visible in same session, so this path
enforces", and closed its note with "Changing verdict to implemented below." The status was already
written. J1 could not catch it: its expected and outcome texts differ. The repair attempt read the
router, ran ``validate_app`` and a passing ``test_api`` scenario of the very route the counterexample
named, edited nothing, and the loop ended on the same cached verdict.

Three structural changes:

- the judge tool lists each verdict's ``status`` last, after the citations, the note and the
  counterexample, and bounds the outcome to one observed result;
- a partial that would block is judged once more by the focused re-judge, shown the gap it claims:
  it blocks only when the second judgment agrees, so a real gap still blocks;
- a fix attempt facing only requirement blockers that edits nothing has its observations (the API
  scenarios it ran, with the answers the app gave) sent to a re-judge of those requirements, once per
  source revision, instead of ending the loop on the verdict it could not change.
"""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from besser.BUML.metamodel.structural import DomainModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, ValidationIssue, _classify_issue
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker, _anthropic_tools_to_openai, _strict_tool

# backend/routers/appointment.py of the kept workspace, cut to the overlap rule and its two create paths.
ROUTER = '''import logging
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from database import get_db

router = APIRouter()


def find_overlapping_appointment(database, doctor_id, start, duration_minutes, status_name, exclude_id=None):
    """Return a non-cancelled appointment of the same doctor overlapping the given slot, else None."""
    if status_name == "cancelled":
        return None
    for other in database.query(Appointment).filter(Appointment.doctor_id == doctor_id).all():
        if other.start < start + duration_minutes and start < other.start + other.durationMinutes:
            return other
    return None


@router.post("/appointment/", response_model=None, tags=["Appointment"])
async def create_appointment(appointment_data: AppointmentCreate, database: Session = Depends(get_db)) -> Appointment:
    if find_overlapping_appointment(database, appointment_data.doctor, appointment_data.start,
                                    appointment_data.durationMinutes, appointment_data.status.name):
        raise HTTPException(status_code=409, detail="Appointment overlaps another non-cancelled appointment of this doctor")
    db_appointment = Appointment(start=appointment_data.start, doctor_id=appointment_data.doctor)
    database.add(db_appointment)
    database.commit()
    return db_appointment


@router.post("/appointment/bulk/", response_model=None, tags=["Appointment"])
async def bulk_create_appointment(items: list[AppointmentCreate], database: Session = Depends(get_db)) -> dict:
    created_items = []
    for idx, item_data in enumerate(items):
        if find_overlapping_appointment(database, item_data.doctor, item_data.start,
                                        item_data.durationMinutes, item_data.status.name):
            database.rollback()
            raise HTTPException(status_code=409, detail=f"Item {idx} overlaps another non-cancelled appointment of this doctor")
        db_appointment = Appointment(start=item_data.start, doctor_id=item_data.doctor)
        database.add(db_appointment)
        database.flush()
        created_items.append(db_appointment.id)
    database.commit()
    return {"created_ids": created_items}
'''
R5 = {"id": 5, "kind": "", "met_by": "check",
      "text": ("Creating an appointment must be refused with HTTP 409 or 422 when it overlaps another "
               "non-cancelled appointment of the same doctor.")}
CITATIONS = [
    {"path": "backend/routers/appointment.py",
     "line": "if find_overlapping_appointment(database, appointment_data.doctor, appointment_data.start,"},
    {"path": "backend/routers/appointment.py",
     "line": ('raise HTTPException(status_code=409, detail="Appointment overlaps another non-cancelled '
              'appointment of this doctor")')},
]
# The recorded verdict (.besser_recipe.json, requirements[4]), as the judge gave it.
RECORDED_R5 = {
    "status": "partial",
    "evidence": CITATIONS,
    "note": ("Single create enforces overlap via find_overlapping_appointment. Bulk create also enforces it. "
             "However, PUT /appointment/{id}/ also checks overlap. Coverage appears complete; reporting "
             "implemented on the evidence. Changing verdict to implemented below."),
    "inspection_paths": [],
    ledger.COUNTEREXAMPLE: {
        "operation": "POST /appointment/bulk/",
        "outcome": ("The bulk endpoint calls find_overlapping_appointment and rolls back on conflict, but the 409 "
                    "raised inside the try block is not a ValueError or IntegrityError, so it propagates; however, "
                    "overlaps between items within the same bulk request are checked only against flushed rows, "
                    "which is handled. The concrete gap: in the bulk path, a conflict raises 409 after "
                    "database.rollback() discarding all prior items, which is acceptable; the real defect is that "
                    "the overlap check in bulk does not exclude overlaps against items in the same batch only if "
                    "flush is not visible — flush is visible in same session, so this path enforces."),
        "expected": "Overlapping creation refused with 409/422 on every create path.",
    },
}
IMPLEMENTED = {"status": "implemented", "evidence": CITATIONS, "inspection_paths": [],
               "note": "Both create paths call find_overlapping_appointment and answer 409."}
# A gap a tester could run: an app that stores the overlapping booking.
REAL_GAP = {"operation": "POST /appointment/bulk/", "expected": "refused with 409",
            "outcome": "answers 200 and stores both overlapping appointments"}


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - judge_coverage is replaced
        raise AssertionError("no LLM call expected")


@pytest.fixture
def orch(tmp_path):
    path = tmp_path / "backend" / "routers" / "appointment.py"
    path.parent.mkdir(parents=True)
    path.write_text(ROUTER, encoding="utf-8")
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="Clinic"),
                                   output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False,
                                   auto_fix_issues=True)
    orchestrator._instructions = R5["text"]
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(R5)]
    return orchestrator


def _judge(monkeypatch, *answers):
    """``judge_coverage`` answering R5 with each of ``answers`` in turn; returns what each call was sent."""
    sent = []
    script = list(answers)

    def judge(requirements, digest, client, previous_verdicts=None, **kwargs):
        sent.append(previous_verdicts)
        return [dict(R5, **script.pop(0))]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    return sent


def _blockers(issues):
    return [issue for issue in issues if _classify_issue(issue).severity == "blocker"]


# ------------------------------------------------------------ the tool: status decided last


def test_the_judge_writes_the_status_after_the_evidence_it_rests_on():
    tool = ledger._SUBMIT_VERDICTS_TOOL
    item = tool["input_schema"]["properties"]["verdicts"]["items"]
    order = list(item["properties"])
    assert order[0] == "id" and order[-1] == "status"
    assert order.index("evidence") < order.index("note") < order.index(ledger.COUNTEREXAMPLE) < order.index("status")
    assert item["required"] == ["id", "status"]
    # Both provider paths send the properties in this order.
    strict = _strict_tool(tool)
    assert list(strict["input_schema"]["properties"]["verdicts"]["items"]["properties"])[-1] == "status"
    [converted] = _anthropic_tools_to_openai([tool])
    assert list(converted["function"]["parameters"]["properties"]["verdicts"]["items"]["properties"])[-1] == "status"


def test_the_outcome_is_one_observed_result_not_an_argument():
    counterexample = ledger._SUBMIT_VERDICTS_TOOL["input_schema"]["properties"]["verdicts"]["items"][
        "properties"][ledger.COUNTEREXAMPLE]
    outcome = counterexample["properties"]["outcome"]
    # No longer than the expected result it is compared with; the recorded argument does not fit.
    assert outcome["maxLength"] <= counterexample["properties"]["expected"]["maxLength"]
    assert len(RECORDED_R5[ledger.COUNTEREXAMPLE]["outcome"]) > outcome["maxLength"]
    assert counterexample["required"] == ["operation", "outcome"], "upstream's pinned strict schema"


def test_the_judge_is_shown_the_gap_it_is_asked_to_confirm_and_what_a_fix_attempt_observed():
    previous = [{**R5, **RECORDED_R5, ledger.ATTEMPT_OBSERVED: "POST /appointment/bulk/ answered 409"}]
    prompt = ledger.judge_prompt([R5], "### backend/routers/appointment.py", previous_verdicts=previous)
    feedback = json.loads(prompt.split("## Previous citation verification (diagnostic data, not application "
                                       "code)\n\n")[1].split("\n\n")[0])
    assert feedback[0]["claimed_gap"]["operation"] == "POST /appointment/bulk/"
    assert feedback[0]["fix_attempt"] == "POST /appointment/bulk/ answered 409"
    # A verdict with neither sends what it sent before.
    plain = ledger.judge_prompt([R5], "x", previous_verdicts=[{**R5, "status": "unverified", "note": "n"}])
    assert "claimed_gap" not in plain and "fix_attempt" not in plain


# ------------------------------------------------------------ a blocking partial needs two judgments


def test_the_recorded_r5_partial_is_judged_again_and_does_not_block(orch, monkeypatch):
    sent = _judge(monkeypatch, RECORDED_R5, IMPLEMENTED)
    issues = orch._collect_requirement_issues()
    assert len(sent) == 2
    [confirming] = sent[1]
    assert confirming[ledger.COUNTEREXAMPLE]["operation"] == "POST /appointment/bulk/"
    assert orch._requirement_verdicts[0]["status"] == "implemented"
    assert not _blockers(issues), issues


def test_a_partial_the_second_judgment_does_not_repeat_is_a_warning(orch, monkeypatch):
    _judge(monkeypatch, RECORDED_R5, {"status": "unverified", "evidence": "", "note": "cannot tell"})
    issues = orch._collect_requirement_issues()
    assert orch._requirement_verdicts[0]["status"] == "unverified"
    assert issues and not _blockers(issues), issues


@pytest.mark.parametrize("second", [
    {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP},
    {"status": "missing", "evidence": "", "note": "bulk never checks"},
])
def test_a_real_gap_both_judgments_report_still_blocks(orch, monkeypatch, second):
    first = {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP}
    sent = _judge(monkeypatch, first, second)
    [blocker] = _blockers(orch._collect_requirement_issues())
    assert len(sent) == 2
    assert blocker.startswith("requirement partial: R5") and "stores both overlapping appointments" in blocker


def test_a_second_partial_that_shows_no_gap_does_not_confirm_the_first(orch, monkeypatch):
    _judge(monkeypatch, RECORDED_R5, {"status": "partial", "evidence": "", "note": "not sure about bulk"})
    issues = orch._collect_requirement_issues()
    assert orch._requirement_verdicts[0]["status"] == "unverified" and not _blockers(issues), issues


# ------------------------------------------------------------ a fix attempt that edits nothing


SCENARIO = {"method": "POST", "path": "/appointment/bulk/", "expected_status": [409, 422],
            "json": [{"doctor": 1, "start": "2030-01-01T10:00:00"}, {"doctor": 1, "start": "2030-01-01T10:15:00"}]}


def _cycle(orch, *, edits=0, run_scenario=True, write_refused=False):
    """The real repair cycle on the real ledger; the fix attempt reads the router and, with
    ``run_scenario``, runs a test_api scenario of the bulk route, as run 4's attempt did; with
    ``write_refused``, it also tries an edit of the router that is refused."""
    def attempt(blockers, is_first_attempt):
        orch.tool_calls_log += [{"turn": 10, "tool": "read_file", "success": True,
                                 "input": {"path": "backend/routers/appointment.py"}},
                                {"turn": 11, "tool": "validate_app", "success": True, "input": {}}]
        if write_refused:
            orch.tool_calls_log.append({"turn": 13, "tool": "modify_file", "success": False,
                                        "input": {"path": "backend/routers/appointment.py"}})
        if run_scenario:
            orch.tool_calls_log.append({"turn": 12, "tool": "test_api", "success": True,
                                        "input": {"scenario_id": "bulk_overlap"}})
            orch._api_scenarios["named:bulk_overlap"] = {
                "scenario_id": "bulk_overlap", "scenario": {"requests": [SCENARIO], "backend": None},
                "revision": "rev", "report": {"status": "passed", "boot": "ok", "responses": [
                    {"index": 0, "method": "POST", "path": "/appointment/bulk/", "status": 409, "failures": []}]}}
        return edits

    def collect():
        return [_classify_issue(message) for message in orch._collect_requirement_issues()]

    with patch.object(orch, "_collect_validation_issues", side_effect=collect), \
            patch.object(orch, "_create_snapshot", return_value=True), \
            patch.object(orch, "_workspace_revision", return_value="rev"), \
            patch.object(orch, "_invoke_phase3_fix_loop", side_effect=attempt) as fix:
        orch._run_phase3_repair_cycle()
    return fix.call_count


def test_a_no_edit_attempt_sends_what_it_observed_to_a_rejudge_that_settles_the_finding(orch, monkeypatch):
    first = {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP}
    sent = _judge(monkeypatch, first, first, IMPLEMENTED)
    assert _cycle(orch) == 1
    assert len(sent) == 3
    [observed] = sent[2]
    assert "POST /appointment/bulk/" in observed[ledger.ATTEMPT_OBSERVED]
    assert "409" in observed[ledger.ATTEMPT_OBSERVED]
    assert orch._phase3_exit_reason == "all blockers fixed"
    assert not [issue for issue in orch._validation_issues if issue.severity == "blocker"]


def test_a_finding_the_rejudge_confirms_after_a_no_edit_attempt_still_blocks(orch, monkeypatch):
    first = {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP}
    sent = _judge(monkeypatch, first, first, first)
    assert _cycle(orch) == 1
    assert len(sent) == 3
    [blocker] = [issue.message for issue in orch._validation_issues if issue.severity == "blocker"]
    assert blocker.startswith("requirement partial: R5")
    assert "judged again with what attempt 1 observed" in orch._phase3_exit_reason


def test_a_read_only_attempt_is_evidence_too(orch, monkeypatch):
    # No scenario ran: the attempt's outcome (it read the file the finding names and changed nothing) is sent.
    first = {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP}
    sent = _judge(monkeypatch, first, first, IMPLEMENTED)
    assert _cycle(orch, run_scenario=False) == 1
    assert "backend/routers/appointment.py" in sent[2][0][ledger.ATTEMPT_OBSERVED]
    assert orch._phase3_exit_reason == "all blockers fixed"


def test_the_evidence_rejudge_runs_once_per_source_revision(orch, monkeypatch):
    first = {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP}
    sent = _judge(monkeypatch, first, first, first)
    _cycle(orch)
    blockers = [ValidationIssue("blocker", m) for m in ledger.ledger_issues(orch._requirement_verdicts)]
    # Asked again on the same source, it sends nothing: the third judgment stands.
    assert orch._rejudge_on_attempt_evidence(1, blockers, [{"tool": "read_file", "input": {}}], {}) is False
    assert len(sent) == 3


def test_a_scenario_this_attempt_did_not_run_is_not_reported_as_its_observation(orch, monkeypatch):
    first = {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP}
    sent = _judge(monkeypatch, first, first, first)
    # Run before the attempt (an earlier tree), so not what this attempt observed.
    orch._api_scenarios["named:earlier"] = {
        "scenario_id": "earlier", "scenario": {"requests": [{"method": "GET", "path": "/doctor/"}], "backend": None},
        "revision": "old", "report": {"status": "passed", "boot": "ok", "responses": [
            {"index": 0, "method": "GET", "path": "/doctor/", "status": 200, "failures": []}]}}
    _cycle(orch)
    observed = sent[2][0][ledger.ATTEMPT_OBSERVED]
    assert "bulk_overlap" in observed and "earlier" not in observed and "/doctor/" not in observed


def test_the_evidence_rejudge_needs_requirement_blockers_only_and_a_tool_call(orch, monkeypatch):
    first = {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP}
    sent = _judge(monkeypatch, first, first, IMPLEMENTED)
    requirement = [ValidationIssue("blocker", m) for m in _blockers(orch._collect_requirement_issues())]
    read = [{"tool": "read_file", "success": True, "input": {"path": "backend/routers/appointment.py"}}]
    other = ValidationIssue("blocker", "runtime probe: POST /doctor/ answered 500")
    # Another blocker is a defect an attempt that edits nothing leaves standing: no re-judge.
    assert orch._rejudge_on_attempt_evidence(1, [*requirement, other], read, {}) is False
    # An attempt that called no tool observed nothing.
    assert orch._rejudge_on_attempt_evidence(1, requirement, [], {}) is False
    assert len(sent) == 2
    assert orch._rejudge_on_attempt_evidence(1, requirement, read, {}) is True
    assert len(sent) == 3


def test_an_attempt_whose_edit_was_refused_is_retried_not_rejudged(orch, monkeypatch):
    # It tried to change the code: that is no evidence the finding is wrong, and the next attempt is told why.
    first = {"status": "partial", "evidence": "", "note": "bulk stores overlaps", ledger.COUNTEREXAMPLE: REAL_GAP}
    sent = _judge(monkeypatch, first, first, IMPLEMENTED)
    assert _cycle(orch, run_scenario=False, write_refused=True) == 2
    assert len(sent) == 2
    assert orch._phase3_exit_reason.startswith("no successful edit")
