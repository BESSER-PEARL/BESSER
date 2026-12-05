""""Finish now": the user tells a run to stop working and go to its final checks.

A run spent five minutes after its asked edits writing and running its own test scripts;
the user could only cancel it, and a cancelled run is not checked. Finish now ends Phase 2
at its next turn boundary through the same handoff the edit-handoff rule uses, so Phase 3
still checks and packages what the run made, and the record says the user asked for it.
"""

from __future__ import annotations

from besser.spec_driven_agent.pipeline.orchestrator import FINISH_NOW_DETAIL
from tests.spec_driven_agent.scripted_rig import ScriptedAgent, run_scripted
from tests.spec_driven_agent.test_scripted_loop_structure import TASKS, _no_app_boot, shelf_script


def _run(tmp_path, finish_after_turns: int | None, finish_in_phase3: bool = False):
    attempts: list[int] = []
    agent = ScriptedAgent(str(tmp_path), shelf_script(), TASKS)

    def should_finish() -> bool:
        if finish_in_phase3:
            return agent.orchestrator.phase3_started_at is not None
        return finish_after_turns is not None and len(agent.sent["phase2"]) >= finish_after_turns

    run_scripted(tmp_path, agent, max_turns=30, should_finish=should_finish,
                 on_findings=lambda attempt, issues, restored=False: attempts.append(attempt))
    return agent, attempts


def test_finish_now_ends_phase2_at_the_next_turn_and_phase3_still_runs(tmp_path, monkeypatch):
    _no_app_boot(monkeypatch)

    agent, attempts = _run(tmp_path, finish_after_turns=5)
    orchestrator = agent.orchestrator

    # The fifth turn's calls ran; no sixth request was answered with work.
    assert len(agent.sent["phase2"]) == 5 and sum(map(len, agent.sent["phase2"])) == 5
    assert orchestrator._phase2_stop_reason == "validation_required"
    assert orchestrator._phase2_stop_detail == FINISH_NOW_DETAIL
    # Phase 3 checked what the run had made.
    assert orchestrator.phase3_started_at is not None and attempts and attempts[0] == 0
    assert orchestrator._phase3_exit_reason != "not reached"


def test_finish_now_before_the_first_turn_hands_off_without_a_work_call(tmp_path, monkeypatch):
    _no_app_boot(monkeypatch)

    agent, attempts = _run(tmp_path, finish_after_turns=0)

    assert agent.sent["phase2"] == []
    assert agent.orchestrator._phase2_stop_detail == FINISH_NOW_DETAIL and attempts[0] == 0


def test_finish_now_checks_and_packages_without_repairing_the_open_work(tmp_path, monkeypatch):
    """An open item whose deterministic check fails (as action-contract items have) is a
    ``task incomplete`` blocker; with auto-fix on, Phase 3 used to send it to a repair turn
    that implemented it, so the run kept working after the user asked it to stop."""
    _no_app_boot(monkeypatch)
    agent = ScriptedAgent(str(tmp_path), shelf_script(), TASKS)
    requests_at_first_check: list[int] = []
    findings: list[str] = []

    def should_finish() -> bool:
        if len(agent.sent["phase2"]) < 3:
            return False
        for task in agent.orchestrator.executor._tasks:
            if task["id"] == 1:
                task["verify"] = lambda: False
        return True

    def on_findings(attempt, issues, restored=False):
        requests_at_first_check.append(len(agent.transport.requests))
        findings.extend(str(getattr(issue, "message", issue)) for issue in issues)

    run_scripted(tmp_path, agent, max_turns=30, auto_fix=True, should_finish=should_finish,
                 on_findings=on_findings)
    orchestrator = agent.orchestrator

    assert orchestrator._phase2_stop_detail == FINISH_NOW_DETAIL
    assert any(f.startswith("task incomplete: task 1") for f in findings)  # still reported
    assert agent.sent["phase3"] == []
    assert len(agent.transport.requests) == requests_at_first_check[0]  # no LLM request after the check
    assert orchestrator._phase3_exit_reason == FINISH_NOW_DETAIL


def test_finish_now_once_phase3_has_started_changes_nothing(tmp_path, monkeypatch):
    _no_app_boot(monkeypatch)

    agent, _ = _run(tmp_path, finish_after_turns=None, finish_in_phase3=True)

    assert agent.orchestrator._phase2_stop_reason == "completed"
    assert agent.orchestrator._phase2_stop_detail != FINISH_NOW_DETAIL
