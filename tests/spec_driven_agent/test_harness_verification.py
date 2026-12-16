"""Regressions from an audit of the harness's verification honesty and self-repair.

Each test names the defect it pins and failed against the code at the time of the audit, except
the three outcome tests, which pin the upstream outcome policy and what such a run must still say.
"""
from __future__ import annotations

import json
import os
from collections import Counter

from besser.spec_driven_agent import run_report
from besser.spec_driven_agent.pipeline.orchestrator import (
    _PHASE3_FIX_CALLS,
    LLMOrchestrator,
    ValidationIssue,
)
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state import agent_trace
from besser.spec_driven_agent.validation.issues import (
    RUNTIME_NOT_CHECKABLE,
    is_completion_issue,
    is_configured_off,
    is_not_confirmed,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record


# ---------------------------------------------------------------------------
# 1. Status vocabulary: what a finished run that is not fully checked says, and where
# ---------------------------------------------------------------------------
# The outcome policy is the maintainer's: such a run stays ``completed``. These tests pin that
# what was not checked is still stated, in the stop message and in machine-readable fields.

def _stop(**overrides) -> run_record.RunFacts:
    facts = run_record.RunFacts()
    arguments = dict(stop_reason="completed", cancelled=False, cap_breach=False, timed_out=False,
                     incomplete=False, blocker_count=0, cost=0.0)
    arguments.update(overrides)
    facts.stop(**arguments)
    return facts


def _section(facts: run_record.RunFacts) -> dict:
    return run_record.run_section(facts, object(), provider="free", models=[], request_chars=0)


def test_a_runtime_no_check_can_start_is_completed_and_says_its_runtime_was_not_checked():
    """No edit can give a server no check starts any evidence, so the run is ``completed``; its
    stop message says the runtime could not be checked and ``runtime`` is listed as a check off."""
    # Policy owner: test_runtime_not_checkable.py::test_a_generated_server_no_check_starts_gets_a_runtime_note
    facts = _stop(gaps=[("runtime", RUNTIME_NOT_CHECKABLE, True)])

    assert facts.outcome == "completed"
    assert facts.stop_message == f"The app was generated, but its runtime could not be checked: {RUNTIME_NOT_CHECKABLE}."
    # A limit of the program's kind, not a check the operator turned off (origin/development 585ffc4b1).
    assert _section(facts)["not_verified"] == [{"check": "runtime", "reason": RUNTIME_NOT_CHECKABLE,
                                                "configured_off": False, "kind_limit": True}]
    assert " not_checkable=runtime " in run_record.end_line("r1", facts)


def test_findings_that_could_not_be_confirmed_are_completed_and_counted():
    """Findings that are not confirmed never block: the run is ``completed``, its stop message says
    how many could not be confirmed, and the count is in the record (the done event's
    ``notConfirmedCount``)."""
    # Policy owner: test_done_verdict.py::test_findings_that_are_not_confirmed_never_block_or_count
    facts = _stop(not_confirmed=3)

    assert facts.outcome == "completed"
    assert facts.stop_message == "The app was generated; 3 finding(s) could not be confirmed and are listed for review."
    assert facts.not_confirmed == 3 and _section(facts)["counts"]["not_confirmed"] == 3
    assert " not_confirmed=3 " in run_record.end_line("r1", facts)


def test_a_requirements_check_the_operator_switched_off_is_completed_and_named_as_off():
    """The Shelf benchmark's warning: required verification was SKIPPED and the output "is not
    verified complete", because the server runs with the ledger off. A class the server has
    switched off is the same on every run there, so the run stays ``completed``; the record marks
    the class ``configured_off`` and the done event's ``checksOff`` names it."""
    # Policy owner: test_not_verified_state.py::test_a_check_switched_off_on_the_server_is_reported_apart
    message = ("validation unverified: original-specification coverage did not run completely "
               "(requirements ledger is disabled) - required verification was SKIPPED; "
               "generated output is not verified complete")
    issue = ValidationIssue("warning", message)
    assert is_not_confirmed(issue) and is_configured_off(issue) and not is_completion_issue(issue)

    facts = _stop(gaps=[("requirements", "the requirements check is off on this server", True)])

    assert facts.outcome == "completed"
    assert _section(facts)["not_verified"] == [{"check": "requirements", "reason": "the requirements check is off on "
                                                "this server", "configured_off": True}]
    assert " checks_off=requirements " in run_record.end_line("r1", facts)


# ---------------------------------------------------------------------------
# 2. run_report never says how the run ended
# ---------------------------------------------------------------------------

def test_run_report_states_the_runs_outcome_and_why_it_stopped(tmp_path):
    """``python -m besser.spec_driven_agent.run_report`` reads the recipe but ignores its ``run``
    section, so a run stopped by its cost limit prints "0 issues" and no outcome."""
    recipe = {"validation_issues": [], "run": {
        "outcome": "budget_stop", "stopped_by": "cost limit",
        "stop_message": "The run reached its cost limit and was stopped before it finished.",
        "not_verified": [{"check": "runtime", "reason": "it was never started", "configured_off": False}]}}
    (tmp_path / ".besser_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")

    text = run_report.format_report(run_report.build_report(str(tmp_path)))

    assert "budget_stop" in text and "cost limit" in text
    assert "never started" in text.split("Validation issues")[1] or "not verified" in text.lower()


def test_run_report_lists_what_a_completed_run_did_not_check(tmp_path):
    """A ``completed`` run's report still says what was not confirmed and which checks were off."""
    recipe = {"validation_issues": [], "run": {
        "outcome": "completed", "stopped_by": "finished",
        "stop_message": f"The app was generated, but its runtime could not be checked: {RUNTIME_NOT_CHECKABLE}.",
        "counts": {"not_confirmed": 2},
        "not_verified": [{"check": "runtime", "reason": RUNTIME_NOT_CHECKABLE, "configured_off": True},
                         {"check": "requirements", "reason": "the requirements check is off on this server",
                          "configured_off": True}]}}
    (tmp_path / ".besser_recipe.json").write_text(json.dumps(recipe), encoding="utf-8")

    outcome = run_report.format_report(run_report.build_report(str(tmp_path))).split("\nPhases")[0]

    assert "outcome: completed" in outcome and "could not be checked" in outcome
    assert "findings not confirmed: 2" in outcome
    assert f"not checked (checks off): runtime ({RUNTIME_NOT_CHECKABLE})" in outcome
    assert "not checked (checks off): requirements (the requirements check is off on this server)" in outcome


# ---------------------------------------------------------------------------
# 3. Phase 3 fix loop: identical successful calls are not a no-progress signal
# ---------------------------------------------------------------------------

class _Usage:
    estimated_cost = 0.0


class _Block:
    def __init__(self, block_type, **kwargs):
        self.type = block_type
        for key, value in kwargs.items():
            setattr(self, key, value)


class _SameReadClient:
    """A model that re-reads the same file forever: same call, same result, no edit."""
    model = "mock-model"
    max_tokens = 4096

    def __init__(self) -> None:
        self.usage = UsageTracker("mock-model")
        self.calls = 0

    def chat(self, system, messages, tools, **kwargs):
        self.calls += 1
        return {"stop_reason": "tool_use", "content": [
            _Block("tool_use", id=f"r{self.calls}", name="read_file", input={"path": "app/main.py"})]}


def test_the_fix_loop_stops_a_model_repeating_one_identical_read(tmp_path, simple_library_book_model):
    """Phase 2 ends a stretch of calls with no new result (``_PHASE2_STAGNANT_CALLS``); the Phase 3
    fix attempt has no such rule, so 40 byte-identical reads (``_PHASE3_FIX_CALLS``) are paid for
    in every attempt. ``_is_stuck`` only sees FAILED repeats."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "main.py").write_text("x = 1\n", encoding="utf-8")
    client = _SameReadClient()
    orch = LLMOrchestrator(llm_client=client, domain_model=simple_library_book_model, output_dir=str(tmp_path),
                           enable_checkpointing=False, enable_tracing=False, max_cost_usd=10.0)

    orch._invoke_phase3_fix_loop([ValidationIssue("blocker", "Syntax error in app/main.py line 1: bad")], True)

    assert client.calls < _PHASE3_FIX_CALLS // 2, f"{client.calls} identical reads were allowed"


# ---------------------------------------------------------------------------
# 4. Attribution
# ---------------------------------------------------------------------------

def _kinds(workspace: str, rel: str) -> Counter:
    state = agent_trace.AttributionState.load(workspace)
    _, owners = state.files[rel]
    return Counter(state.contributors[i]["kind"] for i in owners)


def test_two_edits_in_a_large_generated_file_do_not_turn_the_lines_between_into_ai_lines(tmp_path):
    """Over ``_MAX_DIFF_LINES`` only the unchanged first and last lines are matched, so a model
    that edits line 5 and line 5990 of a 6,000-line generated file is credited with all of it."""
    lines = [f"line {i}" for i in range(6000)]
    path = tmp_path / "seed.sql"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    agent_trace.record_generated_files(str(tmp_path), ["seed.sql"], "generate_fastapi_backend", "1")

    lines[5], lines[5990] = "AI top", "AI bottom"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    agent_trace.reconcile_workspace(str(tmp_path), agent_trace.ai_contributor("m", "run1"))

    assert _kinds(str(tmp_path), "seed.sql")["ai"] == 2


def test_a_deterministic_dependency_pin_in_a_generated_file_is_not_credited_to_the_ai(
        tmp_path, simple_library_book_model):
    """The Phase 3 sweep rewrites ``requirements.txt`` (``pin_requirements_file``) outside
    ``harness_writes``, and the packaging reconcile then gives every changed line to the AI."""
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("fastapi\npasslib\nuvicorn\n", encoding="utf-8")
    agent_trace.record_generated_files(str(tmp_path), ["requirements.txt"], "generate_fastapi_backend", "1")
    orch = LLMOrchestrator(llm_client=_SameReadClient(), domain_model=simple_library_book_model,
                           output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False,
                           enable_import_smoke_check=False, enable_requirements_ledger=False)

    orch._verify_workspace(sweep=True)
    assert "bcrypt==4.0.1" in requirements.read_text(encoding="utf-8")
    agent_trace.reconcile_workspace(str(tmp_path), agent_trace.ai_contributor("m", "run1"))

    assert _kinds(str(tmp_path), "requirements.txt")["ai"] == 0
    assert os.path.isfile(requirements)


def test_a_long_file_with_no_line_unique_to_both_sides_is_matched_at_its_ends(tmp_path):
    """Over ``_MAX_DIFF_LINES`` a stretch with no unique anchor line stays unmatched; it must not
    be retried forever. Its unchanged first and last lines still keep their owners."""
    old = [str(i % 4) for i in range(20_000)]
    new = list(old)
    new[100], new[19_900] = "AI", "AI"

    blocks = agent_trace.matching_lines(old, new)

    assert blocks[-1] == (len(old), len(new), 0)
    assert blocks[0] == (0, 0, 100) and blocks[-2] == (19_901, 19_901, 99)
    for a, b, size in blocks:
        assert old[a:a + size] == new[b:b + size]


def _staircase(pairs: int, with_new_lines: bool) -> list[str]:
    """``d0, d1, d0, d2, d1, ...``: every line twice, so each split finds one anchor near an end and
    the patience diff re-examines almost the whole file each time (quadratic: 13 s at 24k lines)."""
    lines = ["NEW HEAD"] if with_new_lines else []
    lines.append("d0")
    for i in range(pairs):
        lines += [f"d{i + 1}", f"d{i}"]
        if with_new_lines:
            lines.append(f"new {i}")
    return lines


def test_the_large_file_diff_does_a_bounded_amount_of_work_on_a_staircase_file():
    """A model write or an imported repository can hold such a file (the 2 MB cap allows ~250k
    lines: tens of minutes on a shared executor thread). The work is capped at a constant multiple
    of the input; what is left over stays unmatched, so it is credited as changed, never as kept."""
    import time

    for pairs, limit in ((12_000, 2.0), (125_000, 15.0)):
        old, new = _staircase(pairs, False), _staircase(pairs, True)
        started = time.monotonic()
        blocks, work = agent_trace._matching_blocks_and_work(old, new)
        elapsed = time.monotonic() - started

        size = len(old) + len(new)
        # The last stretch examined may cross the budget by at most the whole input.
        assert work <= (agent_trace._DIFF_WORK_FACTOR + 1) * size, (pairs, work, size)
        assert elapsed < limit, f"{len(old)} lines took {elapsed:.1f} s"
        assert blocks == agent_trace.matching_lines(old, new)
        for a, b, block_size in blocks:
            assert old[a:a + block_size] == new[b:b + block_size]


def test_a_typical_50000_line_file_with_a_few_edits_keeps_every_unchanged_line():
    """The work budget must not cost the usual large file anything: unique lines, a few edits."""
    old = [f"row {i}" for i in range(50_000)]
    new = list(old)
    for i in (10, 12_345, 30_000, 49_990):
        new[i] = f"edited {i}"
    new.insert(25_000, "inserted")

    blocks, work = agent_trace._matching_blocks_and_work(old, new)

    assert sum(size for _, _, size in blocks) == len(old) - 4
    assert work <= 2 * (len(old) + len(new))


def _dockerfile_orchestrator(tmp_path, model, generator=None) -> LLMOrchestrator:
    orch = LLMOrchestrator(llm_client=_SameReadClient(), domain_model=model, output_dir=str(tmp_path),
                           enable_checkpointing=False, enable_tracing=False,
                           enable_import_smoke_check=False, enable_requirements_ledger=False)
    orch._generator_used = generator
    return orch


def test_the_deterministic_dockerfile_repairs_are_not_credited_to_the_ai(tmp_path, simple_library_book_model):
    """The ``npm ci`` -> ``npm install`` rewrite and the strip of a COPY of a lock file that does
    not exist are the sweep's own writes: the packaging reconcile must not give them to the AI."""
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("FROM node:20\nCOPY package.json package-lock.json ./\nRUN npm ci\n", encoding="utf-8")
    agent_trace.record_generated_files(str(tmp_path), ["Dockerfile", "package.json"], "generate_web_app", "1")

    _dockerfile_orchestrator(tmp_path, simple_library_book_model)._verify_workspace(sweep=True)
    content = dockerfile.read_text(encoding="utf-8")
    assert "RUN npm install" in content and "package-lock.json" not in content
    agent_trace.reconcile_workspace(str(tmp_path), agent_trace.ai_contributor("m", "run1"))

    assert _kinds(str(tmp_path), "Dockerfile")["ai"] == 0


def test_a_restored_scaffold_requirements_file_is_not_credited_to_the_ai(tmp_path, simple_library_book_model):
    """A requirements.txt the model deleted from a FastAPI scaffold is put back by the harness."""
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "Dockerfile").write_text(
        "FROM python:3.12\nCOPY requirements.txt .\nRUN pip install -r requirements.txt\n", encoding="utf-8")
    agent_trace.record_generated_files(str(tmp_path), ["backend/Dockerfile"], "generate_fastapi_backend", "1")

    _dockerfile_orchestrator(tmp_path, simple_library_book_model, "generate_fastapi_backend")._verify_workspace(
        sweep=True)
    assert (tmp_path / "backend" / "requirements.txt").is_file()
    agent_trace.reconcile_workspace(str(tmp_path), agent_trace.ai_contributor("m", "run1"))

    assert _kinds(str(tmp_path), "backend/requirements.txt")["ai"] == 0
