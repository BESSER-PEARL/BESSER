"""How a run ended is one typed record, ``RunOutcome``, and its callers read nothing else.

Before it, the backend runner derived the end of a run from the orchestrator's private state
with ``getattr(orchestrator, "_phase2_stop_reason", "completed")`` and nine more private
names, and the Shelf benchmark copied the derivation: renaming any of them silently reported
every run ``completed``. A resumed run's trace also ended without its cost and its Phase 3
exit without the unresolved blocker count a fresh run records.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from besser.spec_driven_agent.outcome import RunOutcome, StopReason
from besser.spec_driven_agent.pipeline.constants import _CALLS_PER_TURN
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
from besser.spec_driven_agent.validation.issues import is_completion_issue
from tests.spec_driven_agent.test_resume import _end_turn, _KilledWorker, _ScriptedClient, _tool_use

ROOT = Path(__file__).resolve().parents[2]
READERS = (
    ROOT / "besser/utilities/web_modeling_editor/backend/services/spec_driven/runner.py",
    ROOT / "tests/spec_driven_agent/scripts/benchmark_shelf.py",
)
ORCHESTRATOR_NAMES = {"orchestrator", "orch"}
STOP_VALUES = {"completed", "cancelled", "context_window", "api_error", "validation_required", "output_limit",
               "max_turns", "timeout", "cost_cap", "stuck_edit_loop", "harness_unavailable"}


def _is_orchestrator(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return node.id in ORCHESTRATOR_NAMES
    return (isinstance(node, ast.Attribute) and node.attr == "_t_orchestrator"
            and isinstance(node.value, ast.Name) and node.value.id == "self")


def _private_reads(path: Path) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_") and _is_orchestrator(node.value):
            found.append(f"{path.name}:{node.lineno} .{node.attr}")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
              and len(node.args) >= 2 and _is_orchestrator(node.args[0])
              and isinstance(node.args[1], ast.Constant) and str(node.args[1].value).startswith("_")):
            found.append(f"{path.name}:{node.lineno} getattr {node.args[1].value!r}")
    return found


@pytest.mark.parametrize("path", READERS, ids=lambda p: p.name)
def test_the_readers_of_a_run_read_no_private_orchestrator_state(path):
    assert _private_reads(path) == []


def _stop_literals() -> dict[str, list[str]]:
    """Every string literal assigned to ``_phase2_stop_reason`` in the engine, with where."""
    found: dict[str, list[str]] = {}
    for path in sorted((ROOT / "besser/spec_driven_agent").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assign):
                pairs = []
                for target in node.targets:
                    if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                        pairs += zip(target.elts, node.value.elts)
                    else:
                        pairs.append((target, node.value))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                pairs = [(node.target, node.value)]
            else:
                continue
            for target, value in pairs:
                if (isinstance(target, ast.Attribute) and target.attr == "_phase2_stop_reason"
                        and isinstance(value, ast.Constant) and isinstance(value.value, str)):
                    found.setdefault(value.value, []).append(f"{path.name}:{node.lineno}")
    return found


def test_every_stop_reason_the_engine_assigns_is_a_member_of_the_closed_set():
    assert {member.value for member in StopReason} == STOP_VALUES
    literals = _stop_literals()
    # "" is the documented "Phase 2 has not ended" value; ``RunOutcome.stop`` is then None.
    assert set(literals) - {""} == STOP_VALUES, literals


@pytest.fixture
def blog_model():
    from besser.BUML.metamodel.structural import Class, DomainModel, PrimitiveDataType, Property

    user = Class(name="User")
    user.attributes = {Property(name="name", type=PrimitiveDataType("str"))}
    return DomainModel(name="Blog", types={user})


def _run_to_the_turn_cap(model, workspace: Path) -> LLMOrchestrator:
    """A scripted run that spends its one turn: Phase 2 stops at ``max_turns``."""
    orchestrator = LLMOrchestrator(
        llm_client=_ScriptedClient([_tool_use(f"c{n}") for n in range(_CALLS_PER_TURN)]),
        domain_model=model, output_dir=str(workspace), max_turns=1, use_streaming=False,
    )
    orchestrator.run("Build a blog")
    return orchestrator


def test_a_scripted_runs_outcome_is_its_real_stop(blog_model, tmp_path):
    outcome = _run_to_the_turn_cap(blog_model, tmp_path).run_outcome()

    assert isinstance(outcome, RunOutcome)
    assert outcome.stop is StopReason.MAX_TURNS and outcome.phase2_clean is False
    assert outcome.phase3_exit != "not reached"
    with pytest.raises(AttributeError):
        outcome.stop = StopReason.COMPLETED  # frozen


def test_a_renamed_stop_attribute_fails_instead_of_reading_completed(blog_model, tmp_path):
    """The getattr default this replaces turned a rename into a run reported ``completed``."""
    orchestrator = _run_to_the_turn_cap(blog_model, tmp_path)
    assert orchestrator.run_outcome().stop is StopReason.MAX_TURNS
    orchestrator.__dict__["_phase2_stop_cause"] = orchestrator.__dict__.pop("_phase2_stop_reason")

    with pytest.raises(AttributeError, match="_phase2_stop_reason"):
        orchestrator.run_outcome()


def test_a_stop_reason_outside_the_closed_set_fails(blog_model, tmp_path):
    orchestrator = _run_to_the_turn_cap(blog_model, tmp_path)
    orchestrator._phase2_stop_reason = "turn_cap"

    with pytest.raises(ValueError):
        orchestrator.run_outcome()


def _trace_records(workspace: Path, event: str, **match) -> list[dict]:
    records = [json.loads(line) for line in (workspace / TRACE_FILENAME).read_text(encoding="utf-8").splitlines()]
    return [r.get("payload") or {} for r in records if r.get("event") == event
            and all((r.get("payload") or {}).get(key) == value for key, value in match.items())]


def test_a_resumed_run_ends_its_trace_with_cost_and_unresolved_blockers_like_a_fresh_run(blog_model, tmp_path):
    fresh_dir, resumed_dir = tmp_path / "fresh", tmp_path / "resumed"
    LLMOrchestrator(llm_client=_ScriptedClient([_tool_use("c1"), _end_turn()]), domain_model=blog_model,
                    output_dir=str(fresh_dir), max_turns=10, use_streaming=False).run("Build a blog")
    crashed = LLMOrchestrator(llm_client=_KilledWorker([_tool_use("c1")]), domain_model=blog_model,
                              output_dir=str(resumed_dir), max_turns=10, use_streaming=False)
    with pytest.raises(KeyboardInterrupt):
        crashed.run("Build a blog")
    resumed = LLMOrchestrator(llm_client=_ScriptedClient([_end_turn()]), domain_model=blog_model,
                              output_dir=str(resumed_dir), max_turns=10, use_streaming=False)
    resumed.resume("Build a blog")

    [fresh_end], [resumed_end] = _trace_records(fresh_dir, "run_end"), _trace_records(resumed_dir, "run_end")
    assert resumed_end["resumed"] is True
    assert set(resumed_end) - {"resumed"} == set(fresh_end) >= {"estimated_cost_usd", "unresolved_blockers"}
    assert resumed_end["estimated_cost_usd"] == float(resumed.client.usage.estimated_cost)
    assert resumed_end["total_turns"] == resumed.total_turns
    assert resumed_end["unresolved_blockers"] == sum(map(is_completion_issue, resumed.run_outcome().findings))

    [fresh_exit] = _trace_records(fresh_dir, "phase_exit", phase="phase3")
    [resumed_exit] = _trace_records(resumed_dir, "phase_exit", phase="phase3")
    assert set(resumed_exit) == set(fresh_exit) >= {"unresolved_blockers", "not_confirmed", "exit_reason"}
    assert isinstance(resumed_exit["unresolved_blockers"], int)
