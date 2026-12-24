"""The extraction says who each item asks to act: the app, the app's existing behaviour, or the builder.

Every live run recorded so far (418 extracted items in ``harness-out/live/kept*/``, December 2026) has an
empty ``kind``: the field is optional in the extraction tool, and the model never filled it, while the
required ``met_by`` was filled on 384 of the 418. So neither class the ledger has for these sentences
ever came from the extraction:

- "Verify the behavior by exercising the API." (an ``instruction`` to the builder) was left to the
  judge's own ``instruction`` answer, which it did not always give: E0 Clinic run 2
  (``e0-clinic.jsonl`` row 2, ``kept-e0/clinic-claude-sonnet-5-5-2``) answered ``unverified`` and the
  run carried ``requirement unverified: R16``.
- "Preserve the existing CRUD API and model." (a ``preservation``) was judged as new behaviour: b3
  Clinic runs 2 and 4 (``b3-clinic.jsonl``, ``kept-b3/``) carried ``requirement unverified: R15/R14``
  after the judge cited route decorators and the citation check refused them, with a repair hint to
  cite the whole decorator line. The apps kept their CRUD (the Clinic ``starter_crud`` check passed on
  both, ``harness-baselines/s04-e0/RESULT.md``), and no cited line can show a preservation: it is
  settled as ``requirement not provable:`` (``test_uncitable_requirements.py``).

A required ``subject`` in the extraction tool now puts an item in one of the two classes; ``kind``
stays optional, so the citation rules a behaviour kind switches on stay off as before.
"""
from __future__ import annotations

import pytest

from besser.spec_driven_agent.planning import requirements_ledger as ledger
from besser.spec_driven_agent.providers.llm_client import UsageTracker

ITEM_SCHEMA = ledger._SUBMIT_REQUIREMENTS_TOOL["input_schema"]["properties"]["requirements"]["items"]
OVERLAP = ("Creating an appointment must be refused with HTTP 409 or 422 when it overlaps another "
           "non-cancelled appointment of the same doctor.")
VERIFY = "Verify the behavior by exercising the API."
PRESERVE = "Preserve the existing CRUD API and model."

# E0 Clinic run 2 (kept-e0/clinic-claude-sonnet-5-5-2, .besser_recipe.json R16): the judge's own answer.
E0_R16_ANSWER = {"status": "unverified", "evidence": "",
                 "note": ("Verifying behaviour by exercising the API is a runtime/harness activity, not something "
                          "a code review can establish. No code defect identified.")}
# b3 Clinic run 4 (kept-b3/clinic-claude-sonnet-5-5-4, .besser_recipe.json R14): the judge's own answer.
B3_R14_ANSWER = {
    "status": "implemented",
    "evidence": [{"path": "backend/routers/appointment.py",
                  "line": f'@router.{method}("{path}", response_model=None, tags=["Appointment"])'}
                 for method, path in (("get", "/appointment/"), ("put", "/appointment/{appointment_id}/"),
                                      ("delete", "/appointment/{appointment_id}/"), ("post", "/appointment/"))],
    "note": ("The existing list, get, paginated, search, create, bulk, update, delete and cancel routes are "
             "retained alongside the new overlap check and schedule endpoint. Existing CRUD routes are present "
             "in the code."),
}
# The routes the b3 run 4 citations quote, as the delivered router declares them.
ROUTER = """from fastapi import APIRouter, Depends

router = APIRouter()


@router.get("/appointment/", response_model=None, tags=["Appointment"])
def get_all_appointment(detailed: bool = False, database: Session = Depends(get_db)) -> list:
    return database.query(Appointment).all()


@router.post("/appointment/", response_model=None, tags=["Appointment"])
async def create_appointment(appointment_data: AppointmentCreate, database: Session = Depends(get_db)):
    assert_no_overlap(database, appointment_data)
    database.add(Appointment(**appointment_data.model_dump()))


@router.put("/appointment/{appointment_id}/", response_model=None, tags=["Appointment"])
async def update_appointment(appointment_id: int, appointment_data: AppointmentCreate, database=Depends(get_db)):
    database.commit()


@router.delete("/appointment/{appointment_id}/", response_model=None, tags=["Appointment"])
async def delete_appointment(appointment_id: int, database: Session = Depends(get_db)):
    database.commit()
"""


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


def _requirement_findings(verdicts: list[dict]) -> list[str]:
    return [message for message in ledger.ledger_issues(verdicts) if message.startswith("requirement")]


def test_the_extraction_must_say_who_each_item_asks_to_act():
    assert ledger.SUBJECT_FIELD in ITEM_SCHEMA["required"]
    assert ITEM_SCHEMA["properties"][ledger.SUBJECT_FIELD]["enum"] == ["app", "existing", "builder"]
    assert "kind" not in ITEM_SCHEMA["required"], "kind stays optional: a required kind switches on citation rules"
    assert f"{ledger.SUBJECT_FIELD}:" in ledger._EXTRACT_SYSTEM_PROMPT


@pytest.mark.parametrize("item, kind", [
    ({"text": VERIFY, "subject": "builder", "met_by": "check"}, ledger.INSTRUCTION_KIND),
    ({"text": PRESERVE, "subject": "existing", "met_by": "check"}, ledger.PRESERVATION_KIND),
    ({"text": OVERLAP, "subject": "app", "met_by": "check"}, ""),
    # A behaviour kind the extraction gave wins: the subject never relabels it.
    ({"text": OVERLAP, "kind": "rule", "subject": "builder", "met_by": "check"}, "rule"),
    ({"text": PRESERVE, "kind": ledger.ABSENCE_KIND, "subject": "existing"}, ledger.ABSENCE_KIND),
    # An answer outside the enum, or none (an item recorded before the field), is no subject.
    ({"text": VERIFY, "subject": "tester"}, ""),
    ({"text": VERIFY}, ""),
])
def test_the_subject_gives_an_item_without_a_kind_its_class(item, kind):
    requirement, = ledger._requirement_items([item])
    assert requirement["kind"] == kind
    assert ledger.SUBJECT_FIELD not in requirement


def test_e0_run_2_the_process_sentence_is_an_instruction_and_never_judged():
    client = _ToolClient([
        {"requirements": [{"text": OVERLAP, "subject": "app", "met_by": "check"},
                          {"text": VERIFY, "subject": "builder"}]},
        {"verdicts": [{"id": 1, "status": "implemented", "evidence": [], "note": ""},
                      {"id": 2, **E0_R16_ANSWER}]},
    ])
    extracted = ledger.extract_requirements(VERIFY, client)
    assert [item["kind"] for item in extracted] == ["", ledger.INSTRUCTION_KIND]

    verdicts = ledger.judge_coverage(extracted, "### backend/routers/appointment.py\n...", client)
    (_, judged_prompt) = client.calls[1]
    assert VERIFY not in judged_prompt.split("## Requirements", 1)[1], "never sent to the judge"
    assert verdicts[1]["status"] == "out_of_scope" and verdicts[1]["kind"] == ledger.INSTRUCTION_KIND
    assert not any("R2" in message for message in _requirement_findings(verdicts))


# Review: the subject is required, so every extracted item now carries a label that can set it aside
# unjudged. The judge's own ``instruction`` answer is refused for an item a check ties to the app
# (``instruction_refused``); the extraction's label must be refused the same way, or one mislabelled
# requirement leaves the ledger with no verdict and no finding.
@pytest.mark.parametrize("item, element_names", [
    ({"text": OVERLAP, "subject": "builder", "met_by": "check"}, frozenset()),
    ({"text": OVERLAP, "kind": ledger.INSTRUCTION_KIND, "subject": "builder"}, frozenset()),
    ({"text": "Verify that a patient cannot book two overlapping appointments.", "subject": "builder"},
     frozenset({"Appointment", "Doctor", "Patient"})),
    ({"text": "Store each visit's reason in the database.", "subject": "builder"}, frozenset()),
], ids=["status code", "kind instruction", "model element", "no process word"])
def test_a_requirement_on_the_app_labelled_builder_is_still_judged(item, element_names):
    client = _ToolClient([
        {"requirements": [item]},
        {"verdicts": [{"id": 1, "status": "missing", "evidence": [], "note": "no such check"}]},
    ])
    extracted = ledger.extract_requirements(item["text"], client,
                                            **({"element_names": element_names} if element_names else {}))
    assert extracted[0]["kind"] == ""

    verdicts = ledger.judge_coverage(extracted, "### backend/routers/appointment.py\n...", client)
    assert len(client.calls) == 2, "sent to the judge"
    finding, = _requirement_findings(verdicts)
    assert finding.startswith(f"requirement: R1 — {item['text']} is not implemented")


def test_a_follow_up_requirement_on_the_app_labelled_builder_is_still_judged():
    client = _ToolClient([{"requirements": [{"text": OVERLAP, "subject": "builder"}],
                           "replaces": [], "continues_earlier_work": False}])
    previous = [{"id": 1, "text": PRESERVE, "kind": ""}]
    follow_up = ledger.extract_follow_up(previous, f"Build a clinic.{ledger.LATER_REQUEST_MARKER}{OVERLAP}",
                                         "Build a clinic.", client)
    assert [item["kind"] for item in follow_up["requirements"]] == [""]


def test_b3_run_4_the_kept_crud_is_not_provable_not_a_citation_to_repair(tmp_path):
    router = tmp_path / "backend" / "routers" / "appointment.py"
    router.parent.mkdir(parents=True)
    router.write_text(ROUTER, encoding="utf-8")
    client = _ToolClient([
        {"requirements": [{"text": PRESERVE, "subject": "existing", "met_by": "check"}]},
        {"verdicts": [{"id": 1, **B3_R14_ANSWER}]},
    ])
    extracted = ledger.extract_requirements(PRESERVE, client)
    assert extracted[0]["kind"] == ledger.PRESERVATION_KIND

    judged = ledger.judge_coverage(extracted, "### backend/routers/appointment.py\n...", client)
    checked = ledger.verify_evidence(judged, str(tmp_path))
    assert checked[0]["status"] == "unverified", "route decorators do not show the CRUD still works"
    settled = ledger.settle_uncitable(checked, str(tmp_path), None, {})

    finding, = _requirement_findings(settled)
    assert finding.startswith(f"requirement not provable: R1 — {PRESERVE}")
    assert "cannot be shown by citing code" in finding and "cite the whole line" not in finding


def test_the_run_refuses_the_label_for_an_item_naming_a_model_element(tmp_path):
    from besser.BUML.metamodel.structural import Class, DomainModel
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    text = "Verify that a patient cannot book two overlapping appointments."
    orch = LLMOrchestrator(llm_client=_ToolClient([{"requirements": [{"text": text, "subject": "builder"}]}]),
                           domain_model=DomainModel(name="Clinic", types={Class(name="Patient")}),
                           output_dir=str(tmp_path), enable_tracing=False, enable_checkpointing=False)
    orch._extract_requirements(text)
    assert [(item["text"], item["kind"]) for item in orch._requirements] == [(text, "")]
