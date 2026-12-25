"""A gap the judge has shown is not taken back by a later answer that only says less.

Two recorded runs of a workshop booking app: its rules could be got round through
``PUT /machine/{machine_id}/``. In each recording the judge named that route in every call and gave the
expected result in one: the second of three, or the first of two. The later answer without it
replaced the complete one, so all three gaps ended as "judged partial, but the gap is not shown", which
blocks nothing.
"""
import json
from pathlib import Path

import pytest

from besser.BUML.metamodel.structural import DomainModel
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, _classify_issue
from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker

RECORDINGS = json.loads((Path(__file__).parent / "fixtures" / "run_workshop_judge" / "judge_answers.json")
                        .read_text(encoding="utf-8"))["recordings"]
FIRST, SHOWN, LESS = RECORDINGS[0]["answers"]
RULE = {"id": 3, "kind": "", "text": RECORDINGS[0]["requirement"]}
MACHINE = "web_app/backend/routers/machine.py"
ROUTER = '''from fastapi import APIRouter

router = APIRouter()


@router.put("/machine/{machine_id}/")
def update_machine(machine_id: int, machine_data: dict, database=None):
    database.query(Booking).filter(Booking.id.in_(machine_data["bookings"])).update({"machine_id": machine_id})
    database.commit()
'''
MAIN = """import importlib

from routers import machine

app.include_router(machine.router)
extensions = importlib.import_module("extensions") if importlib.util.find_spec("extensions") else None
"""
REFUSAL = "        raise HTTPException(status_code=409, detail='The machine is already booked at that time')"
# Makes the answer name a file the digest left out, which asks for one more round.
UNSEEN = "web_app/backend/rules.py"
CANNOT_TELL = {"status": "unverified", "evidence": [], "note": "cannot tell"}
SKIPPED = {"status": "unverified", "evidence": "", "note": ledger.NO_VERDICT_NOTE, ledger.NO_VERDICT: True}
IMPLEMENTED = {"status": "implemented", "note": "", "evidence": [{"path": UNSEEN, "line": REFUSAL.strip()}]}


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):  # pragma: no cover - judge_coverage is replaced
        raise AssertionError("no LLM call expected")


@pytest.fixture
def orch(tmp_path, monkeypatch):
    (tmp_path / MACHINE).parent.mkdir(parents=True)
    (tmp_path / MACHINE).write_text(ROUTER, encoding="utf-8")
    (tmp_path / "web_app/backend/main_api.py").write_text(MAIN, encoding="utf-8")
    (tmp_path / UNSEEN).write_text(f"def refuse_overlap(found):\n    if found:\n{REFUSAL}\n", encoding="utf-8")
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=DomainModel(name="Workshop"),
                                   output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orchestrator._instructions = RULE["text"]
    orchestrator._generator_used = "generate_fastapi_backend"
    orchestrator._requirements = [dict(RULE)]
    digest = ledger.judge_digest_details

    def without_the_rules(*args, **kwargs):
        text, gaps, shown = digest(*args, **kwargs)
        return text, gaps | {UNSEEN}, shown - {UNSEEN}

    monkeypatch.setattr(ledger, "judge_digest_details", without_the_rules)
    return orchestrator


def _answers(monkeypatch, *answers):
    """The judge gives these answers, call by call; returns what each call was told of the one before."""
    script, told = list(answers), []

    def judge(requirements, digest, client, previous_verdicts=None, **kwargs):
        told.append(previous_verdicts)
        answer = {key: value for key, value in script.pop(0).items() if key != "id"}
        # The last answer asks for no other file, so no further round follows it.
        return [{**requirements[0], "inspection_paths": [UNSEEN] if script else [], **answer}]

    monkeypatch.setattr(ledger, "judge_coverage", judge)
    return told


def _blockers(orch):
    return [issue for issue in orch._collect_requirement_issues() if _classify_issue(issue).severity == "blocker"]


@pytest.mark.parametrize("recording", RECORDINGS, ids=["complete-second", "complete-first", "maintenance-rule"])
def test_a_recorded_gap_blocks(orch, monkeypatch, recording):
    orch._requirements = [{**RULE, "text": recording["requirement"]}]
    told = _answers(monkeypatch, *recording["answers"])
    [blocker] = _blockers(orch)
    assert len(told) == len(recording["answers"])
    assert blocker.startswith("requirement partial: R3") and "PUT /machine/{machine_id}/" in blocker


@pytest.mark.parametrize("last", [
    CANNOT_TELL, SKIPPED, {"status": "partial", "evidence": [], "note": "not sure"},
    {"status": "implemented", "evidence": [], "note": "handled elsewhere"},
], ids=["cannot-tell", "no-verdict", "no-counterexample", "implemented-without-a-citation"])
def test_a_later_answer_without_evidence_does_not_take_a_shown_gap_back(orch, monkeypatch, last):
    told = _answers(monkeypatch, FIRST, SHOWN, last)
    [blocker] = _blockers(orch)
    assert len(told) == 3 and "PUT /machine/{machine_id}/" in blocker


def test_a_citation_that_verifies_refutes_a_shown_gap(orch, monkeypatch):
    _answers(monkeypatch, FIRST, SHOWN, IMPLEMENTED)
    assert not _blockers(orch)
    assert orch._requirement_verdicts[0]["status"] == "implemented"


def test_another_gap_shown_later_is_the_one_reported(orch, monkeypatch):
    other = {**SHOWN, ledger.COUNTEREXAMPLE: {**SHOWN[ledger.COUNTEREXAMPLE], "outcome": "answers 200 and stores both"}}
    _answers(monkeypatch, FIRST, SHOWN, other)
    [blocker] = _blockers(orch)
    assert "answers 200 and stores both" in blocker


def test_the_expected_result_is_only_taken_for_the_operation_it_was_claimed_for():
    claimed = {**RULE, **SHOWN, "id": 3}
    completed = ledger.with_claimed_expected({**RULE, **LESS}, claimed)[ledger.COUNTEREXAMPLE]
    assert completed["expected"] == SHOWN[ledger.COUNTEREXAMPLE]["expected"]
    assert completed["outcome"] == LESS[ledger.COUNTEREXAMPLE]["outcome"]
    for outcome in ("refuses the overlapping booking with HTTP 409, as it must", "it depends"):
        other = {**RULE, **LESS, ledger.COUNTEREXAMPLE: {**LESS[ledger.COUNTEREXAMPLE], "outcome": outcome}}
        assert ledger.with_claimed_expected(other, claimed) is other
    elsewhere = {**RULE, **LESS, ledger.COUNTEREXAMPLE: {"operation": "POST /booking/", "outcome": "answers 200"}}
    assert ledger.with_claimed_expected(elsewhere, claimed) is elsewhere
    assert ledger.with_claimed_expected({**RULE, **CANNOT_TELL}, claimed) == {**RULE, **CANNOT_TELL}
    # A claim that was itself not shown vouches for nothing.
    assert ledger.with_claimed_expected({**RULE, **LESS}, {**claimed, "status": "unverified"}) == {**RULE, **LESS}


def _edit(orch, rel, text):
    path = Path(orch.output_dir) / rel
    path.write_text((path.read_text(encoding="utf-8") if path.exists() else "") + text, encoding="utf-8")


@pytest.mark.parametrize("repaired", [
    "web_app/backend/services/calendar.py", "web_app/backend/triggers.sql", "web_app/frontend/src/pages/Machine.tsx"])
@pytest.mark.parametrize("answer", [
    CANNOT_TELL, {**IMPLEMENTED, "evidence": [{"path": UNSEEN, "line": "raise Misquoted('line')"}]},
], ids=["cannot-tell", "misquoted"])
def test_a_repair_in_a_file_the_gap_does_not_name_is_not_undone(orch, monkeypatch, repaired, answer):
    """No list of files says where a rule may be repaired. Kept across the edit, the old gap was the same
    blocker after the repair as before it, and the attempt was rolled back."""
    _answers(monkeypatch, FIRST, SHOWN, LESS, answer, answer, answer)
    assert _blockers(orch)
    (Path(orch.output_dir) / repaired).parent.mkdir(parents=True, exist_ok=True)
    _edit(orch, repaired, "refuse_overlap = True\n")
    assert not _blockers(orch)
    assert orch._requirement_verdicts[0]["status"] == "unverified"  # reported, as a warning


def test_a_gap_judged_again_after_an_edit_blocks_again(orch, monkeypatch):
    told = _answers(monkeypatch, FIRST, SHOWN, LESS, FIRST, SHOWN, LESS)
    assert _blockers(orch)
    _edit(orch, "web_app/backend/routers/person.py", '@router.get("/person/")\ndef people():\n    return []\n')
    before = _blockers(orch)
    asked = len(told)
    assert before and _blockers(orch) == before and len(told) == asked  # the same revision again: no call


def test_what_an_attempt_observed_takes_a_shown_gap_back(orch, monkeypatch):
    """A blocker no edit can retire is judged again with what the attempt saw; that answer stands."""
    _answers(monkeypatch, FIRST, SHOWN, LESS, CANNOT_TELL, CANNOT_TELL)
    issues = [_classify_issue(issue) for issue in orch._collect_requirement_issues()]
    calls = [{"tool": "read_file", "input": {"path": MACHINE}}]
    assert orch._rejudge_on_attempt_evidence(1, issues, calls, {})
    assert not _blockers(orch)


def test_a_shown_gap_is_refuted_by_a_citation_although_its_code_is_unchanged(orch, monkeypatch):
    _answers(monkeypatch, FIRST, SHOWN, LESS, IMPLEMENTED)
    assert _blockers(orch)
    _edit(orch, "web_app/backend/routers/person.py", '@router.get("/person/")\ndef people():\n    return []\n')
    assert not _blockers(orch)


@pytest.mark.parametrize("repaired", [MACHINE, "web_app/backend/extensions.py"])
def test_a_repaired_gap_does_not_come_back(orch, monkeypatch, repaired):
    """Repaired in the file the gap names, or beside it in a new one: the old gap says nothing of that code."""
    _answers(monkeypatch, FIRST, SHOWN, LESS, LESS, CANNOT_TELL, CANNOT_TELL)
    assert _blockers(orch)
    _edit(orch, repaired, "\n\ndef refuse_overlap(mapper, connection, booking):\n    raise ValueError(booking)\n")
    assert not _blockers(orch)


def test_the_next_run_does_not_carry_a_gap_repaired_beside_the_named_file(orch):
    """An edit run keeps an unmet verdict without a call only while a repair cannot have been made."""
    recorded = [{**RULE, **SHOWN, "id": 3, "inspection_paths": [MACHINE]}]
    previous = ledger.previous_run_verdicts(recorded, orch.output_dir)
    assert set(ledger.about_unchanged_code(previous, orch.output_dir)) == {3}
    _edit(orch, "web_app/backend/routers/person.py", '@router.get("/person/")\ndef people():\n    return []\n')
    assert set(ledger.about_unchanged_code(previous, orch.output_dir)) == {3}
    _edit(orch, "web_app/backend/extensions.py", "from sqlalchemy import event\n")
    assert not ledger.about_unchanged_code(previous, orch.output_dir)
