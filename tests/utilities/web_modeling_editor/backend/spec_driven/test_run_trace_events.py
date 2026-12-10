"""What the stream carries for the run card's trace view (#649).

* Each ``phase`` event carries the run's cost, turns and elapsed time when the
  phase started, so the card can show what each phase cost and how long it took.
* Each Phase 3 validation round becomes a ``findings`` event; the tool calls
  between two of them are that fix attempt's repairs.
* Each Phase 3 step (a check, a judge call, a fix attempt) becomes a ``step``
  event, so the card names what runs now rather than a finished phase's line.
* A fix attempt's tool calls stay under the ``validate`` row. A run whose
  Phase 2 was skipped used to open a "customize" row in the middle of validation
  at the first fix-loop call, so the repairs were listed as customization.
"""

from __future__ import annotations

import asyncio
import time

from besser.spec_driven_agent.pipeline.orchestrator import ValidationIssue
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    runner as runner_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartGenerationRunner,
)
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_modify_seed import (
    _FakeClient,
    _StubOrchestrator,
    _build_request,
    _collect_frames,
    _parse,
)


class _RepairingOrchestrator(_StubOrchestrator):
    """Skips Phase 2, finds two blockers, repairs one per attempt."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._on_progress = kwargs["on_progress"]
        self._on_findings = kwargs["on_findings"]

    def run(self, instructions: str) -> str:
        progress, findings = self._on_progress, self._on_findings
        progress(0, "generate_fastapi_backend", "generating")
        progress(0, "__customize_skipped__", "the scaffold covers the request")
        self.client.usage.estimated_cost = 0.25
        self.total_turns = 0
        progress(0, "__validating__", "")
        # Spend that lands after Phase 3 started; the pause lets the consumer
        # serialize the validate event first, so a late stamp would pick it up.
        self.client.usage.estimated_cost = 0.9
        time.sleep(0.2)
        progress(0, "__validation_step__", "First check: checking 2 requirements against the code")
        progress(0, "validation", "2 blockers / 3 total")
        findings(0, [
            ValidationIssue("blocker", "import [backend/main.py]: " + "x" * 600),
            ValidationIssue("blocker", "Syntax error in backend/models.py line 3: invalid syntax"),
            ValidationIssue("warning", "ruff: unused import"),
        ])
        self.total_turns = 1
        progress(1, "__validation_step__", "Fix attempt 1: fixing 2 blockers")
        progress(1, "read_file", "executing", "path=backend/main.py")
        progress(1, "modify_file", "executing", "path=backend/main.py")
        findings(1, [ValidationIssue("blocker", "Syntax error in backend/models.py line 3: invalid syntax")])
        self.total_turns = 2
        progress(2, "modify_file", "executing", "path=backend/models.py")
        findings(2, [])
        return self._finish("run")


def _events(monkeypatch) -> list[dict]:
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _RepairingOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    try:
        return [_parse(frame) for frame in asyncio.run(_collect_frames(runner))]
    finally:
        async def _clear():
            import shutil

            async with current_runtime().registry._lock:
                for entry in list(current_runtime().registry._entries.values()):
                    shutil.rmtree(entry.temp_dir, ignore_errors=True)
                current_runtime().registry._entries.clear()

        asyncio.run(_clear())


def test_each_validation_round_is_a_findings_event(monkeypatch):
    findings = [e for e in _events(monkeypatch) if e.get("event") == "findings"]
    assert [f["attempt"] for f in findings] == [0, 1, 2]
    first = findings[0]
    assert first["blockerCount"] == 2 and first["issueCount"] == 3
    assert len(first["blockers"]) == 2
    # A long message is clipped, and says so.
    assert len(first["blockers"][0]) < 400 and first["blockers"][0].endswith("[truncated]")
    assert findings[1]["blockers"] == ["Syntax error in backend/models.py line 3: invalid syntax"]
    assert findings[2]["blockerCount"] == 0 and findings[2]["restored"] is False


def test_findings_list_is_capped_but_counts_are_true(monkeypatch):
    class _Many(_StubOrchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._on_findings = kwargs["on_findings"]

        def run(self, instructions: str) -> str:
            self._on_findings(0, [ValidationIssue("blocker", f"tsc: error {n}") for n in range(45)])
            return self._finish("run")

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Many)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    events = [_parse(frame) for frame in asyncio.run(_collect_frames(runner))]
    [event] = [e for e in events if e.get("event") == "findings"]
    assert event["blockerCount"] == 45
    assert len(event["blockers"]) == runner_module._MAX_FINDINGS_LISTED


def test_findings_count_blockers_as_the_done_event_does(monkeypatch):
    # Live run f84c0f93 (2026-11-18): the last round said 4 blockers, the done event 5; the fifth was
    # "validation unverified: frontend build ... did not run". Not confirmed: neither counts it now.
    unverified = "validation unverified: frontend build [frontend] did not run completely"

    class _Unverified(_StubOrchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._on_findings = kwargs["on_findings"]

        def run(self, instructions: str) -> str:
            self._on_findings(0, [ValidationIssue("blocker", "import [backend/main.py]: boom"),
                                  ValidationIssue("warning", unverified),
                                  ValidationIssue("warning", "ruff: unused import")])
            return self._finish("run")

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Unverified)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    events = [_parse(frame) for frame in asyncio.run(_collect_frames(runner))]
    [event] = [e for e in events if e.get("event") == "findings"]
    assert event["blockerCount"] == 1 and event["issueCount"] == 3
    assert unverified not in event["blockers"]


def test_repairs_stay_under_the_validate_row(monkeypatch):
    events = _events(monkeypatch)
    phases = [e["phase"] for e in events if e.get("event") == "phase"]
    assert phases[-1] == "validate"
    # The skipped customize row is the only one: no second one opened by the fix loop.
    assert phases.count("customize") == 1
    last_phase = max(i for i, e in enumerate(events) if e.get("event") == "phase")
    tool_calls = [i for i, e in enumerate(events) if e.get("event") == "tool_call"]
    assert tool_calls and min(tool_calls) > last_phase


def test_validate_row_opens_before_the_first_check_and_carries_its_result(monkeypatch):
    """The first check can take minutes; announced only after it, that time read as customization."""
    events = _events(monkeypatch)
    opened = next(i for i, e in enumerate(events) if e.get("event") == "phase" and e["phase"] == "validate")
    assert events[opened]["message"] == "Validating"
    result = next(i for i, e in enumerate(events) if e.get("event") == "phase_update" and e["phase"] == "validate")
    assert result > opened and events[result]["message"] == "2 blockers / 3 total"
    first_findings = next(i for i, e in enumerate(events) if e.get("event") == "findings")
    assert first_findings > opened


def test_phase_events_carry_the_run_totals_at_their_start(monkeypatch):
    phases = [e for e in _events(monkeypatch) if e.get("event") == "phase"]
    for phase in phases:
        assert isinstance(phase["elapsedSeconds"], (int, float)) and phase["elapsedSeconds"] >= 0
        assert isinstance(phase["turns"], int)
        assert isinstance(phase["usd"], (int, float))
    select, validate = phases[0], phases[-1]
    assert select["phase"] == "select" and select["usd"] == 0 and select["turns"] == 0
    # The totals when the phase started, not when the frame was sent (run on Linux CI: 0.01).
    assert validate["phase"] == "validate" and validate["usd"] == 0.25
    elapsed = [p["elapsedSeconds"] for p in phases]
    assert elapsed == sorted(elapsed)


def test_each_validation_step_is_a_step_event_on_the_validate_row(monkeypatch):
    events = _events(monkeypatch)
    opened = next(i for i, e in enumerate(events) if e.get("event") == "phase" and e["phase"] == "validate")
    steps = [(i, e) for i, e in enumerate(events) if e.get("event") == "step"]
    assert [e["message"] for _, e in steps] == [
        "First check: checking 2 requirements against the code", "Fix attempt 1: fixing 2 blockers"]
    assert all(i > opened and e["phase"] == "validate" for i, e in steps)
    # Stamped when the step started, so the card can show how long it has been running.
    assert steps[0][1]["elapsedSeconds"] >= events[opened]["elapsedSeconds"]
    # A step is not a tool call: the fix attempt's calls are its repairs, nothing else.
    assert [e["tool"] for e in events if e.get("event") == "tool_call"] == ["read_file", "modify_file", "modify_file"]


class _WorkingOrchestrator(_StubOrchestrator):
    """Plans, then works: the planning and work steps the orchestrator reports."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._on_progress = kwargs["on_progress"]

    def run(self, instructions: str) -> str:
        progress = self._on_progress
        progress(0, "gap_analysis", "analyzing")
        progress(0, "__planning_step__", "Planning the work: making a checklist from the request")
        progress(0, "__work_step__", "Starting the work")
        self.total_turns = 1
        progress(1, "__work_step__", "Editing backend/main.py")
        progress(1, "modify_file", "executing", "path=backend/main.py")
        progress(1, "__validating__", "")
        return self._finish("run")


def test_planning_and_work_steps_are_step_events_on_their_own_rows(monkeypatch):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _WorkingOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    events = [_parse(frame) for frame in asyncio.run(_collect_frames(runner))]
    rows = [(i, e["phase"]) for i, e in enumerate(events) if e.get("event") == "phase"]
    steps = [(i, e["phase"], e["message"]) for i, e in enumerate(events) if e.get("event") == "step"]
    assert [(phase, message) for _, phase, message in steps] == [
        ("gap", "Planning the work: making a checklist from the request"),
        ("customize", "Starting the work"), ("customize", "Editing backend/main.py")]
    # Each step comes after the row it belongs to opened; the first work step opens the customize row.
    for index, phase, _ in steps:
        assert max(i for i, p in rows if i < index and p in ("gap", "customize")) == next(
            i for i, p in reversed(rows) if i < index and p == phase)
    assert [p for _, p in rows].count("customize") == 1


def test_an_early_llm_step_and_model_switch_reach_the_card_in_the_select_row(monkeypatch):
    """Routing / model sync run before any phase of their own: their step and an
    outage fallback during them must arrive then, on the select row."""
    class _Early(_StubOrchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._on_progress = kwargs["on_progress"]

        def run(self, instructions: str) -> str:
            self._on_progress(0, "__llm_step__", "Routing the request")
            self._on_progress(0, "__model_switch__", "fallback-model")
            self._on_progress(0, "__llm_step__", "Syncing the model")
            return self._finish("run")

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Early)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    events = [_parse(frame) for frame in asyncio.run(_collect_frames(runner))]
    steps = [(e["phase"], e["message"]) for e in events if e.get("event") == "step"]
    assert steps == [("select", "Routing the request"), ("select", "Syncing the model")]
    updates = [e for e in events if e.get("event") == "model_update"]
    assert [e["model"] for e in updates] == ["fallback-model"]


def test_the_checklist_is_a_checklist_event(monkeypatch):
    class _Listing(_StubOrchestrator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._on_checklist = kwargs["on_checklist"]

        def run(self, instructions: str) -> str:
            self._on_checklist([{"id": 1, "text": "Add a stats route.", "state": "done"},
                                {"id": 2, "text": "Add a footer.", "state": "open"}])
            return self._finish("run")

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _Listing)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    events = [_parse(frame) for frame in asyncio.run(_collect_frames(runner))]
    [event] = [e for e in events if e.get("event") == "checklist"]
    assert event["items"] == [{"id": 1, "text": "Add a stats route.", "state": "done"},
                              {"id": 2, "text": "Add a footer.", "state": "open"}]
