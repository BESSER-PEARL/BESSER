"""A planned task that names an invariant the generated schemas already enforce is annotated.

The planner is told to skip what the generator provided and sees file names. Real plans of
25 December 2026 (bench case 2: a web app with a GUI model; the request adds two booking rules):
"Enforce model constraint endAfterStart ... in pydantic_classes.py BookingCreate and in the update
path; add it only if missing", and the same for positiveRate, in two of the four runs made before
the inventory named them, while ``validate_endAfterStart`` was in the generated schema that create,
bulk create and update all read. The agent then read the schema and the routers to find it there.

This is the fifth "already present" family of ``gap_analyzer``: the evidence is the validator in
the generated ``pydantic_classes.py`` (``prompt_builder.enforced_invariants``), the match is the
invariant's own name. A task is annotated, never dropped; a name the generator rejected is left
alone.
"""

from __future__ import annotations

import json

from besser.spec_driven_agent.agent.prompt_builder import enforced_invariants
from besser.spec_driven_agent.planning.gap_analyzer import _note_enforced_invariants, analyze_gaps_via_llm
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from tests.spec_driven_agent.shelf_app import shelf_model

SCHEMAS = '''from pydantic import BaseModel, field_validator, model_validator


class BookingCreate(BaseModel):
    startsAt: str
    endsAt: str

    @model_validator(mode='after')
    def validate_endAfterStart(self):
        """OCL Constraint: endAfterStart"""
        if not (self.endsAt > self.startsAt):
            raise ValueError("Constraint 'endAfterStart' violated: self.endsAt > self.startsAt")
        return self

    # OCL constraint 'noOverlappingBookings' is not enforced here: it needs other records.


class MachineCreate(BaseModel):
    hourlyRate: float

    @field_validator('hourlyRate')
    @classmethod
    def validate_hourlyRate_1(cls, v):
        """OCL Constraint: positiveRate"""
        return v
'''
ENFORCED = {"web_app/backend/pydantic_classes.py": ["endAfterStart", "positiveRate"]}
# Tasks as the planner wrote them in the recorded runs.
END_AFTER_START = (
    "Enforce model constraint endAfterStart (context Booking: self.endsAt > self.startsAt) in "
    "web_app/backend/pydantic_classes.py BookingCreate and in the update path of "
    "web_app/backend/routers/booking.py, returning a 422 validation error when endsAt is not after "
    "startsAt; verify the scaffold does not already do this and add it only if missing.")
POSITIVE_RATE = (
    "Enforce model constraint positiveRate (context Machine: self.hourlyRate >= 0) in "
    "web_app/backend/pydantic_classes.py MachineCreate and in the update path of "
    "web_app/backend/routers/machine.py; add the check only if the scaffold does not already provide it.")
OVERLAP = (
    "In web_app/backend/routers/booking.py create_booking, reject a new Booking when another Booking "
    "of the same Machine overlaps it, returning HTTP 409 with a clear message.")
NOTE = "the generated request schemas already enforce the model invariant"


def test_the_validators_are_read_from_the_generated_schemas(tmp_path):
    (tmp_path / "web_app" / "backend").mkdir(parents=True)
    (tmp_path / "web_app" / "backend" / "pydantic_classes.py").write_text(SCHEMAS, encoding="utf-8")

    found = enforced_invariants(str(tmp_path), ["web_app/backend/main_api.py", "web_app/backend/pydantic_classes.py"])

    assert found == ENFORCED, "an invariant left as a comment is not enforced and must not be listed"


def test_a_task_that_names_an_enforced_invariant_is_annotated_and_kept():
    [first, second, third] = _note_enforced_invariants([END_AFTER_START, POSITIVE_RATE, OVERLAP], ENFORCED, None)

    assert first.startswith(END_AFTER_START) and NOTE in first and "'endAfterStart'" in first
    assert "web_app/backend/pydantic_classes.py" in first and "drop this task as already done" in first
    assert second.startswith(POSITIVE_RATE) and "'positiveRate'" in second
    assert third == OVERLAP, "a rule the model does not carry is the run's real work"


def test_a_task_that_names_two_is_annotated_once_with_both():
    task = "Check that endAfterStart and positiveRate hold on create and update."

    [noted] = _note_enforced_invariants([task], ENFORCED, None)

    assert noted.count("NOTE:") == 1 and "'endAfterStart', 'positiveRate'" in noted


def test_the_name_must_be_the_invariants_own_word():
    """``positiveRateLimit`` is another thing, and a task's wording alone ("ends after it starts") names nothing."""
    tasks = ["Add a positiveRateLimit setting to the machine page.",
             "Refuse a booking that ends before it starts."]

    assert _note_enforced_invariants(tasks, ENFORCED, None) == tasks


def test_no_generated_validator_means_no_note():
    assert _note_enforced_invariants([END_AFTER_START], {}, None) == [END_AFTER_START]


def test_a_task_is_not_annotated_twice():
    once = _note_enforced_invariants([END_AFTER_START], ENFORCED, None)

    assert _note_enforced_invariants(once, ENFORCED, None) == once
    already = END_AFTER_START + " (NOTE: Booking.endsAt already carries the OCL invariant 'endAfterStart'; ...)"
    assert _note_enforced_invariants([already], ENFORCED, None) == [already]


class _Planner:
    """Looks like a real provider (has ``_client``); returns a fixed list."""
    _client = object()
    model = "capture-model"

    def __init__(self, tasks):
        self.usage = UsageTracker("capture-model")
        self._reply = tasks

    def chat(self, system, messages, tools):
        return {"content": [{"type": "text", "text": json.dumps(self._reply)}]}


FILES = ["web_app/backend/pydantic_classes.py", "web_app/backend/routers/booking.py",
         "web_app/backend/routers/machine.py"]


def _plan(**more):
    return analyze_gaps_via_llm(
        instructions="Bookings of the machines of a workshop.", generator_used="generate_web_app",
        domain_model=shelf_model(), inventory="web_app/backend/routers/booking.py 13252",
        llm_client=_Planner([END_AFTER_START, OVERLAP]), workspace_files=FILES, **more)


def test_the_planner_applies_it():
    tasks = _plan(enforced_invariants=ENFORCED)

    assert any(task.startswith(END_AFTER_START) and NOTE in task for task in tasks)
    assert any(task.startswith(OVERLAP) and NOTE not in task for task in tasks)


def test_a_run_whose_schemas_enforce_nothing_plans_as_before():
    assert not any(NOTE in task for task in _plan())
