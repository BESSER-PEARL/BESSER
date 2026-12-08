"""A partial verdict that rests on the never-shown BAL runtime library is judged once more with it.

Live Clinic runs (4 December 2026, Anthropic, ``benchmark_shelf --live``): the judge digest never
shows ``backend/bal_stdlib.py`` (``_DIGEST_SKIP_NAMES``) and lists it under "Omitted files", while
every generated router does ``from bal_stdlib import *``. Three of the six ``requirement partial``
blockers the scorer did not corroborate gave that omission as their reason, e.g. kept run
``clinic-claude-sonnet-5-5-3`` R15: "Marked partial only because bal_stdlib.py was omitted".

A partial about a file the digest left out already joins one focused re-judge with that file
shown (``test_rejudge_digest_gaps``, live run r11-p81). The skipped library was excluded from
those gaps, and a focused digest skipped it too, so the partial went straight to a Phase 3
repair attempt that could not retire it (no edit, same source, same cached verdict).

Now the skipped library counts as a gap, a focused digest shows it when asked to, and the note
may name it by its module name. As before, only a verified "implemented" from the focused round
replaces the verdict: a second partial keeps the blocker, and a partial naming no omitted file
(kept run R12) gets no extra call. A partial blocks only with a counterexample a tester could
run (``test_requirement_partial_counterexample``): the recorded verdicts name none and are not
confirmed; scripted ones with a counterexample keep the blocker.
"""
import pytest

from besser.BUML.metamodel.structural import Class, DomainModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.issues import is_not_confirmed
from tests.spec_driven_agent.test_requirement_partial_counterexample import counterexample

SPEC = "Extend this generated FastAPI application while preserving its existing CRUD API and model."
# Recorded requirement and first verdicts of kept run clinic-claude-sonnet-5-5-3 (.besser_recipe.json).
R15 = {"id": 15, "text": "The existing CRUD API and model must keep working as they do now.", "kind": "",
       "met_by": "check"}
R15_PARTIAL = {
    "status": "partial",
    "evidence": [{"path": "backend/routers/appointment.py",
                  "line": "setattr(db_appointment, 'status', appointment_data.status.name)"}],
    "note": ("Existing CRUD appears intact. Note the appointment delete path (appointment_delete_conflict) "
             "returns None, so no behavior change; I could not find a clear regression. Marked partial only "
             "because bal_stdlib.py was omitted and the update path bypasses the overlap check on attach-only "
             "moves is not a CRUD regression. Treat as implemented if unchanged behavior is accepted."),
}
# Recorded note of the live Opus run's R15 (live.jsonl): the module named as imported, without ".py".
OPUS_NOTE = ("Existing CRUD appears intact and the new GET endpoint was added without changing existing routes. "
             "However, the create/update paths now pass through new overlap checks that change existing "
             "behavior (intended by the spec). bal_stdlib was omitted so full behavior is not verified; "
             "marked partial rather than fully confirmed.")
R12 = {"id": 12, "text": "The appointment status is one of scheduled, cancelled or completed.", "kind": "",
       "met_by": "type"}
R12_PARTIAL = {
    "status": "partial",
    "evidence": [{"path": "backend/sql_alchemy.py",
                  "line": "status: Mapped_[AppointmentStatus] = mapped_column(Enum(AppointmentStatus))"}],
    "note": ("The enum has the three values, but create_appointment stores status=appointment_data.status.name, "
             "which is a valid name. However the update path and cancel path are fine; the create path uses the "
             "pydantic enum so invalid values are rejected by validation. Mostly implemented; leaning "
             "implemented but evidence is only the column declaration."),
}
# Scripted (not recorded): what a focused round that saw the library could answer.
CREATE_LINE = "    return db_appointment"
R15_IMPLEMENTED = {"status": "implemented",
                   "evidence": [{"path": "backend/routers/appointment.py", "line": CREATE_LINE.strip()}],
                   "note": "The CRUD routes are unchanged apart from the requested overlap check."}

ROUTER = '''from fastapi import APIRouter, HTTPException
from sql_alchemy import *
from bal_stdlib import *

router = APIRouter()


@router.post("/appointment/")
async def create_appointment(appointment_data, database):
    db_appointment = Appointment(status=appointment_data.status.name)
    database.add(db_appointment)
    database.commit()
    return db_appointment


@router.put("/appointment/{appointment_id}/")
async def update_appointment(appointment_id: int, appointment_data, database):
    db_appointment = database.get(Appointment, appointment_id)
    if db_appointment is None:
        raise HTTPException(status_code=404, detail="Appointment not found")
    setattr(db_appointment, 'status', appointment_data.status.name)
    database.commit()
    return db_appointment
'''
STDLIB = '''"""BAL runtime helpers (generated)."""


def link_target(link):
    return link


def method_enum_param(enum_type, name, value):
    return enum_type[value]
'''
ORM = '''import enum
from sqlalchemy import Enum


class AppointmentStatus(enum.Enum):
    scheduled = "scheduled"
    cancelled = "cancelled"
    completed = "completed"


class Appointment:
    status: Mapped_[AppointmentStatus] = mapped_column(Enum(AppointmentStatus))
'''


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - judge_coverage is replaced
        raise AssertionError("no LLM call expected")


def _write(root, rel, text):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _orchestrator(tmp_path, requirement):
    _write(tmp_path, "backend/pydantic_classes.py", "class AppointmentCreate:\n    status: str\n")
    _write(tmp_path, "backend/sql_alchemy.py", ORM)
    _write(tmp_path, "backend/routers/appointment.py", ROUTER)
    _write(tmp_path, "backend/bal_stdlib.py", STDLIB)
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="Clinic", types={
        Class(name="Appointment")}), output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orchestrator._instructions = SPEC
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(requirement)]
    return orchestrator


def _judge(monkeypatch, requirement, *answers):
    """Replace the judge with scripted verdicts; returns the digests it was sent."""
    digests, script = [], list(answers)

    def judge(requirements, digest, client, **kwargs):
        digests.append(digest)
        return [dict(requirement, **script.pop(0))]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    return digests


def _partials(issues):
    return [issue for issue in issues if issue.startswith("requirement partial:")]


def test_the_whole_app_digest_lists_the_library_as_omitted_and_counts_it_as_a_gap(tmp_path):
    _orchestrator(tmp_path, R15)
    digest, gaps = ledger.build_app_digest_and_gaps(str(tmp_path))
    assert "### backend/bal_stdlib.py" not in digest
    assert "Omitted files: backend/bal_stdlib.py" in digest
    assert "backend/bal_stdlib.py" in gaps


def test_a_focused_digest_shows_the_library_when_asked_to(tmp_path):
    _orchestrator(tmp_path, R15)
    digest, _gaps, shown = ledger.build_app_digest_details(str(tmp_path), focus_paths=["backend/bal_stdlib.py"])
    assert "### backend/bal_stdlib.py" in digest and "backend/bal_stdlib.py" in shown


@pytest.mark.parametrize("note", [R15_PARTIAL["note"], OPUS_NOTE], ids=["file-name", "module-name"])
def test_a_partial_resting_on_the_omitted_library_is_judged_again_with_it(tmp_path, monkeypatch, note):
    orch = _orchestrator(tmp_path, R15)
    digests = _judge(monkeypatch, R15, {**R15_PARTIAL, "note": note}, R15_IMPLEMENTED)
    issues = orch._collect_requirement_issues()
    assert len(digests) == 2, "the recorded partial went straight to repair without a focused round"
    assert "### backend/bal_stdlib.py" not in digests[0]
    assert "### backend/bal_stdlib.py" in digests[1]
    assert _partials(issues) == [], issues
    assert orch._requirement_verdicts[0]["status"] != "partial"


# Scripted (not recorded): partials whose counterexample shows the gap, which block
# (test_requirement_partial_counterexample). The recorded verdicts above name none.
R15_CASE = counterexample("backend/routers/appointment.py", "update_appointment answers 500 for status completed",
                          "update_appointment answers 200 for status completed")
R12_CASE = counterexample("backend/routers/appointment.py", "create_appointment stores status 'archived'",
                          "create_appointment refuses a status other than scheduled, cancelled or completed")


def test_the_recorded_second_partial_with_the_library_shown_is_not_confirmed(tmp_path, monkeypatch):
    """Kept run R15 as recorded, twice: still one focused round, and without a counterexample no blocker."""
    orch = _orchestrator(tmp_path, R15)
    digests = _judge(monkeypatch, R15, R15_PARTIAL, R15_PARTIAL)
    issues = orch._collect_requirement_issues()
    assert len(digests) == 2
    assert _partials(issues) == []
    assert len(issues) == 1 and is_not_confirmed(issues[0])


def test_a_second_partial_with_a_counterexample_keeps_the_blocker(tmp_path, monkeypatch):
    orch = _orchestrator(tmp_path, R15)
    digests = _judge(monkeypatch, R15, {**R15_PARTIAL, **R15_CASE}, {**R15_PARTIAL, **R15_CASE})
    issues = orch._collect_requirement_issues()
    assert len(digests) == 2
    assert len(_partials(issues)) == 1


def test_the_recorded_partial_naming_no_omitted_file_gets_no_extra_call(tmp_path, monkeypatch):
    """Kept run R12 as recorded: the judge's objection names no file it was not shown and no
    counterexample, so it is judged once more (a partial that shows no gap, origin/development
    c1e3543a5); the same answer is not confirmed."""
    orch = _orchestrator(tmp_path, R12)
    digests = _judge(monkeypatch, R12, R12_PARTIAL, R12_PARTIAL)
    issues = orch._collect_requirement_issues()
    assert len(digests) == 2
    assert _partials(issues) == []
    assert len(issues) == 1 and is_not_confirmed(issues[0])


def test_a_partial_with_a_counterexample_naming_no_omitted_file_is_confirmed_by_one_more_call(tmp_path, monkeypatch):
    # A blocking partial is confirmed by the focused re-judge (test_judge_verdict_decided_last); two agree, it blocks.
    orch = _orchestrator(tmp_path, R12)
    digests = _judge(monkeypatch, R12, {**R12_PARTIAL, **R12_CASE}, {**R12_PARTIAL, **R12_CASE})
    issues = orch._collect_requirement_issues()
    assert len(digests) == 2
    assert len(_partials(issues)) == 1
