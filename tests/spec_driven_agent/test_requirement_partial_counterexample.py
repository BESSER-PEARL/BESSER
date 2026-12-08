"""A ``partial`` verdict blocks only with a counterexample a tester could run.

Live Clinic runs (4 December 2026, Anthropic, ``benchmark_shelf --live``): the independent HTTP
scorer accepted 15 of 15 apps, yet 6 ended ``completed_with_blockers`` on ``requirement partial``
verdicts whose own notes said "leaning implemented", "no concrete regression is proven", "marked
partial only because a file was omitted". Showing the omitted file to a focused re-judge did not
change the rate (``test_requirement_partial_omitted_stdlib``): the re-judge still answered partial.
No repair can retire such a partial: there is nothing to make pass, and an attempt without an edit
is never judged again. Each one cost a repair attempt and still blocked.

Now the judge must give, with every partial, a counterexample: the route or file that shows the gap
and what it does wrong (``operation``, ``outcome``: the shape origin/development gave the same rule,
which this branch had built with four parts). It is checked in code (``verify_evidence``): a partial
whose counterexample names no route or file of the app, or whose outcome only may happen, is
``requirement unverified:``, not confirmed (counted in ``notConfirmedCount``, never a blocker, never
repaired); one with a counterexample blocks as before and the counterexample reaches the fix prompt.
``missing`` is unchanged.

Every Shelf live run (9 of 9) also carried ``requirement unverified: R8`` for "The behavior of the
new endpoints is verified by exercising the API.", a sentence telling the builder how to work. Such
a sentence is now extracted as kind ``instruction``: recorded, never judged, no finding.
"""
from __future__ import annotations

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.pipeline.phase3_repair import _fix_prompt_blocker_lines
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.issues import (
    _classify_issue,
    is_completion_issue,
    is_not_confirmed,
    requirement_status,
)
from besser.spec_driven_agent.validation.user_wording import user_sentence
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import verification_states

SPEC = ("Extend this generated FastAPI application while preserving its existing CRUD API and model. "
        "Creating an appointment must be refused with HTTP 409 or 422 when it overlaps another non-cancelled "
        "appointment of the same doctor. Verify the behavior by exercising the API.")

# Recorded requirements and verdicts (.besser_recipe.json) of the kept live workspaces, as the judge gave them.
CRUD = "The existing CRUD API and model must keep working as they do now."
RECORDED = {
    # harness-out/live/kept/clinic-claude-sonnet-5-5-3
    "R12 status stored as .name": (
        {"id": 12, "text": "The appointment status is one of scheduled, cancelled or completed.", "kind": "",
         "met_by": "type"},
        {"status": "partial",
         "evidence": [{"path": "backend/sql_alchemy.py",
                       "line": "status: Mapped_[AppointmentStatus] = mapped_column(Enum(AppointmentStatus))"}],
         "note": ("The enum has the three values, but create_appointment stores status=appointment_data.status.name, "
                  "which is a valid name. However the update path and cancel path are fine; the create path uses "
                  "the pydantic enum so invalid values are rejected by validation. Mostly implemented; leaning "
                  "implemented but evidence is only the column declaration.")}),
    "R15 existing CRUD": (
        {"id": 15, "text": CRUD, "kind": "", "met_by": "check"},
        {"status": "partial",
         "evidence": [{"path": "backend/routers/appointment.py",
                       "line": "setattr(db_appointment, 'status', appointment_data.status.name)"}],
         "note": ("Existing CRUD appears intact. Note the appointment delete path (appointment_delete_conflict) "
                  "returns None, so no behavior change; I could not find a clear regression. Marked partial only "
                  "because bal_stdlib.py was omitted and the update path bypasses the overlap check on attach-only "
                  "moves is not a CRUD regression. Treat as implemented if unchanged behavior is accepted.")}),
    # harness-out/live/kept-after/clinic-claude-sonnet-5-5-1 (after the focused re-judge saw bal_stdlib.py)
    "R14 existing CRUD": (
        {"id": 14, "text": CRUD, "kind": "", "met_by": "check"},
        {"status": "partial",
         "evidence": [{"path": "backend/routers/appointment.py", "line": "status=appointment_data.status.name,"}],
         "note": ("Existing CRUD routes for Patient, Doctor and Appointment (list, count, paginated, search, get by "
                  "id, create, bulk create, update, delete, bulk delete) are still present and the model in "
                  "sql_alchemy.py is unchanged. The only intended behaviour change is that create/bulk/update now "
                  "refuse overlapping bookings (requirement a). However, the generated appointment_delete_conflict "
                  "is a stub returning None, and the overlap check is only applied on create/update/bulk paths, "
                  "which is the intended change. database.py and main_api.py route wiring were omitted from the "
                  "digest, so their continued operation cannot be fully confirmed from the shown code. Marking "
                  "partial because the preserved behaviour of omitted modules is unverified.")}),
    # harness-out/live/kept-after/clinic-claude-sonnet-5-5-2
    "R1 race window": (
        {"id": 1, "text": ("Creating an appointment must be refused with HTTP 409 or 422 when it overlaps another "
                           "non-cancelled appointment of the same doctor."), "kind": "", "met_by": "check"},
        {"status": "partial",
         "evidence": [{"path": "backend/routers/appointment.py",
                       "line": "assert_no_overlap(database, appointment_data.doctor, start_value,"},
                      {"path": "backend/scheduling.py",
                       "line": "if _overlaps(start, duration_minutes, other.start, other.durationMinutes):"}],
         "note": ("create_appointment calls assert_no_overlap, which raises 409 for overlaps with non-cancelled "
                  "appointments of the same doctor. However, the create path stores status=appointment_data.status"
                  ".name, and the check compares _status_name(status) against 'cancelled'; that is fine. Overlap "
                  "check itself is applied. Marked partial because bulk create and update also call it, but the "
                  "overlap check uses a Python loop without a DB-level guard; race conditions are not guarded. "
                  "Functionally the create path is enforced, so this could be implemented; the core behaviour is "
                  "present.")}),
}

# Scripted (not recorded): a partial with a case a tester could run.
OVERLAP = RECORDED["R1 race window"][0]
REAL_COUNTEREXAMPLE = {
    "operation": "POST /appointment/",
    "expected": "refused with 409 or 422",
    "outcome": ("answers 201 Created and stores an appointment from 09:30 to 10:00 while doctor 1 has a "
                "scheduled one from 09:00 to 10:00"),
}
RENDERED = ("POST /appointment/: answers 201 Created and stores an appointment from 09:30 to 10:00 while "
            "doctor 1 has a scheduled one from 09:00 to 10:00")



def counterexample(operation: str, outcome: str, expected: str) -> dict:
    """A verdict's counterexample, to merge into a scripted ``partial`` verdict (shared by the
    tests that pin a partial blocker). It blocks once ``verify_evidence`` finds the route or file
    and the outcome is another result than the expected one."""
    return {ledger.COUNTEREXAMPLE: {"operation": operation, "expected": expected, "outcome": outcome}}


# The two process sentences of the live tasks: the Shelf run's extracted R8, the Clinic request's own words.
SHELF_R8 = "The behavior of the new endpoints is verified by exercising the API."
CLINIC_VERIFY = "Verify the behavior by exercising the API."


class _ToolClient:
    """A real provider to the ledger: answers each forced tool call with the next payload."""

    model = "tool-model"

    def __init__(self, payloads):
        self.usage = UsageTracker("tool-model")
        self._client = object()
        self.payloads = list(payloads)
        self.calls = []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls.append((force_tool, messages[-1]["content"]))
        block = type("B", (), {"type": "tool_use", "name": force_tool, "input": self.payloads.pop(0)})()
        return {"stop_reason": "tool_use", "content": [block]}


def _judged(requirement: dict, answer: dict) -> list[dict]:
    """The verdicts the judge path gives for one scripted ``submit_verdicts`` answer."""
    client = _ToolClient([{"verdicts": [{"id": requirement["id"], **answer}]}])
    verdicts = ledger.judge_coverage([requirement], "### backend/routers/appointment.py\n...", client,
                                     original_spec=SPEC)
    assert len(client.calls) == 1
    return verdicts


def _blockers(messages: list[str]) -> list[str]:
    return [m for m in messages if is_completion_issue(_classify_issue(m))]


# ------------------------------------------------- partial without a counterexample


@pytest.mark.parametrize("name", list(RECORDED))
def test_a_recorded_partial_without_a_counterexample_is_not_confirmed(name):
    requirement, answer = RECORDED[name]
    verdict, = _judged(requirement, answer)
    assert verdict["status"] == "partial" and ledger.COUNTEREXAMPLE not in verdict

    message, = ledger.ledger_issues([verdict])
    assert message.startswith(f"requirement unverified: R{requirement['id']} — {requirement['text']}"
                              " — judged partial, but the gap is not shown")
    issue = _classify_issue(message)
    assert issue.severity == "warning" and is_not_confirmed(issue) and not is_completion_issue(issue)
    assert requirement_status(message) is None, "never a requirement blocker the repair loop compares"
    assert user_sentence(message) == f"Requirement R{requirement['id']} could not be confirmed in the code: " \
                                     f"{requirement['text']}"


# Each object states an expected result that differs from its outcome, so it fails only for the reason
# its id names (test_partial_counterexample_states_a_different_result).
@pytest.mark.parametrize("counterexample", [
    pytest.param({"operation": "backend/routers/appointment.py", "expected": "refused with 409",
                  "outcome": "two overlapping appointments may both be created in the race window"},
                 id="hedged-outcome"),
    pytest.param({"operation": "n/a", "expected": "409", "outcome": "201"}, id="placeholder-operation"),
    pytest.param({"operation": "the scheduling code", "expected": "refused with 409",
                  "outcome": "stores an overlapping appointment"},
                 id="names-nothing-of-the-app"),
    pytest.param({"operation": "backend/routers/booking.py", "expected": "refused with 409",
                  "outcome": "stores an overlapping appointment"},
                 id="no-such-file"),
    pytest.param("201 Created", id="not-an-object"),
])
def test_a_counterexample_that_shows_no_gap_does_not_make_a_partial_block(tmp_path, counterexample):
    (tmp_path / "backend" / "routers").mkdir(parents=True)
    (tmp_path / "backend" / "routers" / "appointment.py").write_text(
        "def create_appointment(data, database):\n    database.add(data)\n", encoding="utf-8")
    _, answer = RECORDED["R1 race window"]
    verdict, = ledger.verify_evidence(_judged(OVERLAP, {**answer, ledger.COUNTEREXAMPLE: counterexample}),
                                      str(tmp_path))
    assert verdict["status"] == "unverified" and verdict[ledger.GAP_NOT_SHOWN]
    message, = ledger.ledger_issues([verdict])
    assert message.startswith("requirement unverified:") and _blockers([message]) == []


def test_a_run_whose_only_findings_are_partials_without_a_counterexample(tmp_path, monkeypatch):
    """The outcome the not-confirmed policy gives: no blocker, one not-confirmed finding per partial.
    No backend is in the tree, so no other check class (runtime, build) has a gap to report."""
    orch = LLMOrchestrator(llm_client=_ToolClient([]), domain_model=DomainModel(name="Clinic", types={
        Class(name="Appointment")}), output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orch._instructions = SPEC
    recorded = [RECORDED["R12 status stored as .name"], RECORDED["R15 existing CRUD"]]
    orch._requirements = [dict(requirement) for requirement, _ in recorded]
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, digest, client, **kwargs: [
        dict(requirement, **answer) for requirement, answer in recorded])

    findings = orch._collect_requirement_issues()
    orch._validation_issues = [_classify_issue(message) for message in findings]

    assert [m.split(" — ", 1)[0] for m in findings] == ["requirement unverified: R12", "requirement unverified: R15"]
    assert [i for i in orch._validation_issues if i.severity == "blocker"] == [], "nothing reaches the fix loop"
    not_confirmed = sum(1 for issue in orch._validation_issues if is_not_confirmed(issue))
    gaps = orch.verification_gaps()
    assert gaps == []
    facts = run_record.RunFacts()
    facts.stop(stop_reason="completed", cancelled=False, cap_breach=False, timed_out=False, incomplete=False,
               blocker_count=sum(map(is_completion_issue, orch._validation_issues)), cost=0.3,
               not_confirmed=not_confirmed, gaps=gaps)
    assert (facts.outcome, facts.blocker_count, facts.not_confirmed) == ("completed", 0, 2)
    assert facts.stop_message == "The app was generated; 2 finding(s) could not be confirmed and are listed for review."

    report = verification_states({
        "requirements": orch._requirement_verdicts,
        "validation_issues": [{"severity": i.severity, "message": i.message} for i in orch._validation_issues]})
    assert [(item.id, item.why) for item in report["notVerified"] if item.kind == "requirement"] == [
        ("R12", "the check judged it partly implemented but named no failing case to test"),
        ("R15", "the check judged it partly implemented but named no failing case to test")]
    assert report["shippedUnenforced"] == []


# ---------------------------------------------------------- partial with a counterexample


def test_a_partial_with_a_counterexample_blocks_and_the_fix_prompt_names_the_case():
    _, answer = RECORDED["R1 race window"]
    verdict, = _judged(OVERLAP, {**answer, ledger.COUNTEREXAMPLE: REAL_COUNTEREXAMPLE})
    assert ledger.render_counterexample(verdict[ledger.COUNTEREXAMPLE]) == RENDERED

    message, = ledger.ledger_issues([verdict])
    assert message.startswith(f"requirement partial: R1 — {OVERLAP['text']}{ledger.COUNTEREXAMPLE_MARKER}{RENDERED}")
    issue = _classify_issue(message)
    assert issue.severity == "blocker" and is_completion_issue(issue) and requirement_status(message) == (1, 1)
    assert user_sentence(message) == f"Requirement R1 is only partly implemented: {OVERLAP['text']}"

    # The note is long; the bullet keeps its head and tail, and the counterexample is in the head.
    bullet, = _fix_prompt_blocker_lines([issue], [OVERLAP])
    assert bullet.startswith(f"- requirement partial: R1{ledger.COUNTEREXAMPLE_MARKER}{RENDERED}")

    report = verification_states({"requirements": [verdict]})
    unenforced, = report["shippedUnenforced"]
    assert unenforced.id == "R1" and unenforced.why.startswith(
        "the delivered code implements it only partly; POST /appointment/")


@pytest.mark.parametrize("counterexample", [None, REAL_COUNTEREXAMPLE], ids=["without", "with"])
def test_a_missing_verdict_still_blocks(counterexample):
    answer = {"status": "missing", "evidence": [], "note": "no overlap check found"}
    if counterexample:
        answer[ledger.COUNTEREXAMPLE] = counterexample
    verdict, = _judged(OVERLAP, answer)
    message, = ledger.ledger_issues([verdict])
    shown = f"{ledger.COUNTEREXAMPLE_MARKER}{RENDERED}" if counterexample else ""
    assert message == f"requirement: R1 — {OVERLAP['text']} is not implemented{shown} (no overlap check found)"
    assert _blockers([message]) == [message]


def test_the_focused_round_partial_carries_its_own_counterexample(tmp_path, monkeypatch):
    """A first partial naming an omitted file is judged again; the re-judge's partial is kept on its
    own note, so it blocks on the re-judge's counterexample."""
    (tmp_path / "backend" / "routers").mkdir(parents=True)
    (tmp_path / "backend" / "routers" / "appointment.py").write_text(
        "def create_appointment(data, database):\n    database.add(data)\n", encoding="utf-8")
    (tmp_path / "backend" / "bal_stdlib.py").write_text("def link_target(link):\n    return link\n",
                                                        encoding="utf-8")
    orch = LLMOrchestrator(llm_client=_ToolClient([]), domain_model=DomainModel(name="Clinic", types={
        Class(name="Appointment")}), output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orch._instructions = SPEC
    orch._requirements = [dict(OVERLAP)]
    answers = [{"status": "partial", "evidence": [], "note": "bal_stdlib.py was omitted"},
               {"status": "partial", "evidence": [], "note": "no overlap check in create_appointment",
                ledger.COUNTEREXAMPLE: dict(REAL_COUNTEREXAMPLE)}]
    monkeypatch.setattr(ledger, "judge_coverage", lambda requirements, digest, client, **kwargs: [
        dict(OVERLAP, **answers.pop(0))])

    message, = orch._collect_requirement_issues()
    assert answers == [], "the partial about an omitted file was judged once more"
    assert message.startswith(f"requirement partial: R1 — {OVERLAP['text']}{ledger.COUNTEREXAMPLE_MARKER}{RENDERED}")


def test_an_edit_judges_a_blocking_partial_again_and_no_edit_does_not(tmp_path, monkeypatch):
    """The judgment cache is keyed on the judged source's bytes: an attempt that edits the code
    is judged again, one that does not reuses the judgment without a call."""
    router = tmp_path / "backend" / "routers" / "appointment.py"
    router.parent.mkdir(parents=True)
    router.write_text("def create_appointment(data, database):\n    database.add(data)\n", encoding="utf-8")
    orch = LLMOrchestrator(llm_client=_ToolClient([]), domain_model=DomainModel(name="Clinic", types={
        Class(name="Appointment")}), output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orch._instructions = SPEC
    orch._requirements = [dict(OVERLAP)]
    judged = []

    def judge(requirements, digest, client, **kwargs):
        judged.append([item["id"] for item in requirements])
        return [dict(OVERLAP, status="partial", evidence=[], note="no overlap check",
                     **{ledger.COUNTEREXAMPLE: dict(REAL_COUNTEREXAMPLE)})]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    first = orch._collect_requirement_issues()
    # Each judgment of a blocking partial is two calls: the judge and the focused re-judge that confirms it.
    assert orch._collect_requirement_issues() == first and judged == [[1], [1]]
    router.write_text("def create_appointment(data, database):\n    assert_no_overlap(data)\n    database.add(data)\n",
                      encoding="utf-8")
    orch._collect_requirement_issues()
    assert judged == [[1], [1], [1], [1]]


# ------------------------------------------------------------------- process sentences


@pytest.mark.parametrize("text", [SHELF_R8, CLINIC_VERIFY])
def test_an_instruction_to_the_builder_is_recorded_and_gives_no_finding(text):
    extracted = ledger._requirement_items([
        {"text": OVERLAP["text"], "kind": "rule", "met_by": "check"},
        {"text": text, "kind": ledger.INSTRUCTION_KIND, "met_by": "check"},
    ])
    assert [item["kind"] for item in extracted] == ["rule", ledger.INSTRUCTION_KIND]

    client = _ToolClient([{"verdicts": [{"id": 1, "status": "implemented", "evidence": [], "note": ""}]}])
    verdicts = ledger.judge_coverage(extracted, "### backend/routers/appointment.py\n...", client, original_spec=SPEC)
    (_, prompt), = client.calls
    assert "R1. " in prompt and text not in prompt.split("## Requirements", 1)[1], "never sent to the judge"
    instruction = verdicts[1]
    assert (instruction["id"], instruction["text"], instruction["status"]) == (2, text, "out_of_scope")

    checked = ledger.verify_evidence(verdicts, ".")
    assert not any(message.startswith("requirement") and "R2" in message for message in ledger.ledger_issues(checked))
    report = verification_states({"requirements": checked})
    assert all(item.id != "R2" for items in report.values() for item in items)


def test_an_instruction_alone_needs_no_judge_call():
    client = _ToolClient([])
    verdicts = ledger.judge_coverage([{"id": 1, "text": SHELF_R8, "kind": ledger.INSTRUCTION_KIND}], "", client)
    assert client.calls == [] and [v["status"] for v in verdicts] == ["out_of_scope"]
    assert ledger.ledger_issues(verdicts) == []


def test_the_extraction_is_asked_to_label_instructions():
    kinds = ledger._SUBMIT_REQUIREMENTS_TOOL["input_schema"]["properties"]["requirements"]["items"]
    assert ledger.INSTRUCTION_KIND in kinds["properties"]["kind"]["enum"]
    assert "kind" not in kinds["required"], "kind stays optional: a required kind switches on citation rules"
    assert "'instruction'" in ledger._EXTRACT_SYSTEM_PROMPT and "verify the behavior by exercising the API" \
        in ledger._EXTRACT_SYSTEM_PROMPT
