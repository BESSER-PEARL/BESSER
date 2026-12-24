"""Scripted fault arm (S31): four faults driven end to end through ``SmartGenerationRunner``.

The editor's request goes through the real backend runner, provider client, orchestrator,
tool executor, validators and packaging; only the SDK client under the provider is scripted
(``scripted_rig``), and each fault is injected at the provider or sandbox seam. Each run must
end in the ``RunOutcome`` and ``done`` event that ``runs.rst`` documents for that fault:

* a stream cut inside a tool call's arguments is retried and the call runs once, whole; cut on
  every attempt, Phase 2 stops on ``api_error`` and the run is ``failed`` (provider error);
* a request the provider refuses as too long is compacted and sent once more; refused again,
  Phase 2 stops on ``context_window`` and the run is cut short (``completed_with_blockers``);
  a repair request refused the same way ends the repair with the same detail, not as a provider failure;
* three shell calls in a row refused for want of a sandbox stop Phase 2 on
  ``harness_unavailable``, and the run is ``failed``;
* a worker killed mid-run leaves its checkpoint; the resume ends as the uncut run does.

Each fault is also run with a seeded defect (a router with a syntax error, written before the
fault, or by the cut call itself): such a run never reads plain ``completed`` (no false-completed,
plan metric E1).
"""

from __future__ import annotations

import os
import shutil

import pytest

from besser.spec_driven_agent.execution import shell_session
from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable
from besser.spec_driven_agent.outcome import StopReason
from besser.spec_driven_agent.pipeline.constants import PROVIDER_WINDOW_REFUSAL
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import SqliteRunEventStore
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runtime import SpecDrivenRuntime
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.spec_driven_agent.scripted_rig import (
    ContextOverflow,
    CutInToolArguments,
    KillAt,
    Killed,
    ScriptedAgent,
    run_through_runner,
)
from tests.spec_driven_agent.test_scripted_loop_structure import TASKS, shelf_script

STATS = "backend/routers/shelf_stats.py"
# The scripted Phase 2 request that the overflow and the kill hit: after the stats module is written.
FAULT_AT = 8
DEFECT = "\n\ndef shelf_stats_broken(:\n    pass\n"
SHELL = ("run_command", {"command": "python -m pytest -q"})


def script(defect: bool) -> list:
    """The Shelf script; with ``defect`` its stats module (turn 6, before any fault) does not parse."""
    calls = shelf_script()
    if defect:
        tool, arguments = calls[5]
        assert arguments["path"] == STATS
        calls[5] = (tool, {**arguments, "content": arguments["content"] + DEFECT})
    return calls


def _probe_boots_what_compiles(self: LLMOrchestrator) -> list[str]:
    """Stands in for the boot-and-create probe (a subprocess per check): the backend boots and
    creates a record when every Python file in it compiles, else it does not start."""
    backend = os.path.join(self.output_dir, "backend")
    compiles = True
    for folder, _dirs, names in os.walk(backend):
        for name in names:
            if name.endswith(".py"):
                path = os.path.join(folder, name)
                try:
                    with open(path, encoding="utf-8") as handle:
                        compile(handle.read(), path, "exec")
                except SyntaxError:
                    compiles = False
    report = ({"backend": "backend", "boot": "ok", "entities": {"Book": {"verdict": "created"}}} if compiles
              else {"backend": "backend", "boot": "crash", "error": "SyntaxError"})
    self._runtime_probe_facts = (self._workspace_revision(), [report])
    return []


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    settings = get_settings()
    monkeypatch.setattr(settings, "llm_run_workspace_root", str(tmp_path / "runs"))
    monkeypatch.setattr(settings, "llm_enable_requirements_ledger", False)
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", _probe_boots_what_compiles)
    made = SpecDrivenRuntime.create(store=SqliteRunEventStore(":memory:"))
    yield made
    made.close()
    made.durable_runs.store.close()


def _ends(run, outcome: str, stop: StopReason, *, defect: bool) -> None:
    """The run ended in ``outcome`` (done event and run record) after Phase 2 stopped on ``stop``;
    with a seeded defect, the defect is a reported blocker and the outcome is never ``completed``."""
    assert run.done is not None, [f for f in run.frames if f.get("event") == "error"]
    # A blocker found in Phase 2 may hand the loop to validation instead of its clean end.
    assert run.outcome.stop is stop or (defect and stop is StopReason.COMPLETED
                                        and run.outcome.stop is StopReason.VALIDATION_REQUIRED)
    findings = [issue.message for issue in run.outcome.findings if issue.severity == "blocker"]
    if defect:
        assert run.done["outcome"] != "completed" and run.record["outcome"] != "completed"
        assert run.done["incomplete"] is True
        assert any(STATS in message for message in findings), findings
    else:
        assert run.done["outcome"] == outcome and run.record["outcome"] == outcome
        assert run.done["incomplete"] is (outcome != "completed")


def _writes(agent, path: str) -> list[dict]:
    return [call for call in agent.orchestrator.tool_calls_log
            if call["tool"] == "write_file" and (call.get("input") or {}).get("path") == path]


def _content(agent, path: str) -> str | None:
    full = os.path.join(agent.orchestrator.output_dir, path)
    return open(full, encoding="utf-8").read() if os.path.isfile(full) else None


@pytest.mark.parametrize("defect", [False, True], ids=["clean", "seeded defect"])
def test_the_uncut_run_is_the_arm_s_control(runtime, monkeypatch, defect):
    agent = ScriptedAgent("", script(defect), TASKS)
    run = run_through_runner(monkeypatch, runtime, agent)

    _ends(run, "completed", StopReason.COMPLETED, defect=defect)
    if defect:
        assert run.done["outcome"] == "completed_with_blockers"


# --- 1. A stream cut inside a tool call's arguments -----------------------------------------------------------

@pytest.mark.parametrize("defect", [False, True], ids=["clean", "seeded defect"])
def test_a_stream_cut_inside_tool_arguments_is_retried_and_the_call_runs_once_whole(runtime, monkeypatch, defect):
    uncut = ScriptedAgent("", script(defect), TASKS)
    control = run_through_runner(monkeypatch, runtime, uncut)
    agent = ScriptedAgent("", script(defect), TASKS)
    transport = CutInToolArguments(agent, tool="write_file", cuts=1)
    run = run_through_runner(monkeypatch, runtime, agent, transport)

    assert transport.cuts == 1
    [write] = _writes(agent, STATS)  # the half-read call never ran; its retry ran once, whole
    assert write["input"]["content"] == script(defect)[5][1]["content"]
    assert _content(agent, STATS) == _content(uncut, STATS)
    _ends(run, "completed", StopReason.COMPLETED, defect=defect)
    assert run.done["outcome"] == control.done["outcome"]


@pytest.mark.parametrize("defect", [False, True], ids=["clean", "seeded defect"])
def test_a_stream_cut_on_every_attempt_fails_the_run_as_a_provider_error(runtime, monkeypatch, defect):
    # The defect is in the cut call itself here, so it never lands: the run still never reads completed.
    agent = ScriptedAgent("", script(defect), TASKS)
    transport = CutInToolArguments(agent, tool="write_file", cuts=99)
    run = run_through_runner(monkeypatch, runtime, agent, transport)

    assert transport.cuts == 5  # the client's five attempts
    assert _writes(agent, STATS) == [] and _content(agent, STATS) is None
    assert run.outcome.phase2_clean is False and run.outcome.api_error
    assert run.done["outcome"] == run.record["outcome"] == "failed"
    assert run.done["incomplete"] is True and run.record["stopped_by"] == "provider error"
    assert run.outcome.stop is StopReason.API_ERROR


# --- 2. Context overflow ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("defect", [False, True], ids=["clean", "seeded defect"])
def test_one_overflow_is_compacted_and_the_run_goes_on(runtime, monkeypatch, defect):
    agent = ScriptedAgent("", script(defect), TASKS)
    transport = ContextOverflow(agent, after=FAULT_AT - 1, times=1)
    run = run_through_runner(monkeypatch, runtime, agent, transport)

    assert transport.refused == 1
    assert sum(map(len, agent.sent["phase2"])) == len(script(defect))  # nothing the model said was lost
    _ends(run, "completed", StopReason.COMPLETED, defect=defect)


@pytest.mark.parametrize("defect", [False, True], ids=["clean", "seeded defect"])
def test_an_overflow_compaction_cannot_cure_stops_on_the_context_window(runtime, monkeypatch, defect):
    agent = ScriptedAgent("", script(defect), TASKS)
    transport = ContextOverflow(agent, after=FAULT_AT - 1, times=99)
    run = run_through_runner(monkeypatch, runtime, agent, transport)

    assert transport.refused == 2  # the request, then once more after the compaction
    assert run.outcome.phase2_clean is False and run.outcome.api_error == ""
    assert run.outcome.detail == PROVIDER_WINDOW_REFUSAL
    assert run.record["stopped_by"] == "context window" and "context window" in run.record["stop_message"]
    assert run.done["incompleteReason"].endswith(PROVIDER_WINDOW_REFUSAL)
    _ends(run, "completed_with_blockers", StopReason.CONTEXT_WINDOW, defect=defect)


def test_an_overflow_with_no_history_to_shrink_stops_on_the_context_window_without_a_resend(runtime, monkeypatch):
    agent = ScriptedAgent("", script(False), TASKS)
    transport = ContextOverflow(agent, after=0, times=99)  # Phase 2's first request: nothing to compact
    run = run_through_runner(monkeypatch, runtime, agent, transport)

    assert transport.refused == 1 and run.outcome.compactions == 0
    assert run.outcome.detail == PROVIDER_WINDOW_REFUSAL and run.outcome.api_error == ""
    assert run.record["stopped_by"] == "context window"
    _ends(run, "completed_with_blockers", StopReason.CONTEXT_WINDOW, defect=False)


def test_an_overflow_in_a_repair_attempt_ends_the_repair_with_the_window_refusal(runtime, monkeypatch):
    """Phase 3's repair request refused as too long, then refused again after its history was
    shortened: the repair ends with Phase 2's window detail, not "provider call failed". Only the
    seeded defect gives Phase 3 a blocker to repair, so this case has no clean run."""
    agent = ScriptedAgent("", script(True), TASKS)
    transport = ContextOverflow(agent, after=0, times=99, phase="phase3")
    run = run_through_runner(monkeypatch, runtime, agent, transport)

    assert transport.refused == 2  # the repair request, then once more after its history was shortened
    assert agent.sent["phase3"] == []  # no repair reply was ever served
    assert run.outcome.interrupted_cause == PROVIDER_WINDOW_REFUSAL
    assert run.outcome.phase3_exit.endswith(f"({PROVIDER_WINDOW_REFUSAL})")
    assert run.outcome.api_error == ""
    _ends(run, "completed_with_blockers", StopReason.COMPLETED, defect=True)


# --- 3. Sandbox unavailable ------------------------------------------------------------------------------------

@pytest.mark.parametrize("defect", [False, True], ids=["clean", "seeded defect"])
def test_a_missing_sandbox_fails_the_run_as_harness_unavailable(runtime, monkeypatch, defect):
    def no_sandbox(*_args, **_kwargs):
        raise SandboxUnavailable("no namespaces here")

    monkeypatch.setattr(get_settings(), "llm_enable_shell_tools", True)
    monkeypatch.setattr(shell_session, "sandboxed_command", no_sandbox)
    monkeypatch.setattr(shell_session, "run_bounded", lambda *a, **k: pytest.fail("must not run"))
    monkeypatch.setattr(shell_session, "_SessionProcess", lambda *a, **k: pytest.fail("must not run"))
    calls = script(defect)
    agent = ScriptedAgent("", calls[:FAULT_AT - 1] + [SHELL] * 4 + calls[FAULT_AT - 1:], TASKS)
    run = run_through_runner(monkeypatch, runtime, agent)

    shell = [call for call in agent.orchestrator.tool_calls_log if call["tool"] == "run_command"]
    assert len(shell) == 3
    assert run.outcome.phase2_clean is False
    assert run.record["stopped_by"] == "harness unavailable"
    _ends(run, "failed", StopReason.HARNESS_UNAVAILABLE, defect=defect)


# --- 4. Kill, then resume ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("defect", [False, True], ids=["clean", "seeded defect"])
def test_a_killed_run_resumes_from_its_checkpoint_and_ends_as_the_uncut_run(runtime, monkeypatch, tmp_path, defect):
    calls = script(defect)
    first = ScriptedAgent("", calls, TASKS)
    disk: dict[str, str] = {}

    def at_kill():  # what a SIGKILL leaves: the workspace as it is now, and nothing after
        disk["workspace"] = first.orchestrator.output_dir
        shutil.copytree(disk["workspace"], tmp_path / "at-kill", symlinks=True)

    run_id = "5" * 32
    with pytest.raises(Killed):
        run_through_runner(monkeypatch, runtime, first, KillAt(first, at=FAULT_AT, on_kill=at_kill), run_id=run_id)
    done_before_kill = sum(map(len, first.sent["phase2"]))
    assert done_before_kill == FAULT_AT - 1
    shutil.rmtree(disk["workspace"], ignore_errors=True)
    shutil.copytree(tmp_path / "at-kill", disk["workspace"], symlinks=True)

    # The restarted server: a fresh runtime; the client resends the request to resume the run.
    restarted = SpecDrivenRuntime.create(store=SqliteRunEventStore(":memory:"))
    try:
        second = ScriptedAgent("", calls[done_before_kill:], TASKS)
        run = run_through_runner(monkeypatch, restarted, second, resume_run_id=run_id)
    finally:
        restarted.close()
        restarted.durable_runs.store.close()

    assert run.runner.resume_accepted and run.record["mode_reason"] == "resumed"
    assert second.orchestrator.output_dir == disk["workspace"]
    # Only the calls the killed run had not made were asked for, and each ran once.
    assert sum(map(len, second.sent["phase2"])) == len(calls) - done_before_kill
    assert len(_writes(second, STATS)) == 1 and second.orchestrator.total_turns > len(calls) - done_before_kill
    _ends(run, "completed", StopReason.COMPLETED, defect=defect)
