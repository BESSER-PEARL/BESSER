"""A resume continues the interrupted run's loop allowances (ticket S24).

Before, a resume started Phase 2 with fresh counters: a run cut while stalling got
a new 20-call no-progress allowance, two more end_turn nudges and four more output
truncation retries before the same handoff, and a resumed repair forgot the blocker
sets it had already reached. The checkpoint now carries them (schema 3; schema 2
still loads, with fresh counters).
"""

from __future__ import annotations

import json

import pytest

from besser.spec_driven_agent.pipeline import orchestrator as orchestrator_module
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator, ValidationIssue
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.state.checkpoint import (
    CHECKPOINT_FILENAME,
    load_checkpoint,
    save_checkpoint,
)
from tests.spec_driven_agent.test_checkpoint import _make_checkpoint
from tests.spec_driven_agent.test_phase3_stall_guards import _Client, _drive, _pin_probe_facts
from tests.spec_driven_agent.test_resume import _MockBlock, simple_model  # noqa: F401 - fixture


class _Killed(BaseException):
    """Ends a leg like a killed worker: Phase 2 does not catch it."""


class _ScriptedReader:
    """Answers each call with the next scripted step: ``"read:<path>"``, ``"truncated"`` or ``"end"``.
    Past the script it reads ``repeat`` forever, or dies when ``repeat`` is None."""

    model = "mock"

    def __init__(self, script: list[str], repeat: str | None = None):
        self.script, self.repeat, self.calls = list(script), repeat, 0
        self.usage = UsageTracker("mock")

    def chat(self, system, messages, tools):
        self.calls += 1
        step = self.script.pop(0) if self.script else self.repeat
        if step is None:
            raise _Killed("worker killed")
        if step == "truncated":
            return {"stop_reason": "max_tokens", "content": []}
        if step == "end":
            return {"stop_reason": "end_turn", "content": []}
        return {"stop_reason": "tool_use", "content": [
            _MockBlock("tool_use", id=f"call{self.calls}", name="read_file", input={"path": step[5:]})]}


def _orchestrator(model, output_dir, client, monkeypatch) -> LLMOrchestrator:
    orch = LLMOrchestrator(llm_client=client, domain_model=model, output_dir=str(output_dir),
                           max_turns=60, use_streaming=False)
    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm", lambda **kw: None)
    monkeypatch.setattr(orch, "_deterministic_gap_tasks", lambda: [])
    monkeypatch.setattr(orch, "_validate_app", lambda: {"issues": [], "blocker_count": 0})
    monkeypatch.setattr(orch, "_maybe_compact", lambda messages, **kwargs: messages)
    monkeypatch.setattr(orch, "_collect_validation_issues", lambda: [])
    return orch


def _workspace(path):
    path.mkdir()
    for number in range(1, 6):
        (path / f"file{number}.py").write_text(f"value = {number}\n", encoding="utf-8")
    return path


def test_a_resumed_stalled_run_hands_off_after_the_calls_it_had_left(simple_model, tmp_path, monkeypatch):  # noqa: F811
    """Reading one unchanged file over and over: the uncut run is reminded at 20 calls
    without new information and handed off one call later. Cut after 15 of those 20,
    the resumed run hands off at the same total, not after a fresh 20."""
    uncut = _ScriptedReader([], repeat="read:file1.py")
    _orchestrator(simple_model, _workspace(tmp_path / "uncut"), uncut, monkeypatch).run("Build a blog")
    assert uncut.calls == 22

    cut_dir = _workspace(tmp_path / "cut")
    first = _ScriptedReader(["read:file1.py"] * 16)  # 1 new read, then 15 without new information
    with pytest.raises(_Killed):
        _orchestrator(simple_model, cut_dir, first, monkeypatch).run("Build a blog")
    saved = load_checkpoint(str(cut_dir))
    assert saved.turn == 16 and saved.loop_state["no_information_progress"] == 15

    second = _ScriptedReader([], repeat="read:file1.py")
    resumed = _orchestrator(simple_model, cut_dir, second, monkeypatch)
    resumed.resume("Build a blog")
    assert resumed._phase2_stop_detail.startswith("inspection handoff")
    assert 16 + second.calls == uncut.calls, "the resumed run got a fresh no-progress allowance"


def test_a_run_cancelled_during_a_turn_resumes_with_that_turn_counted(simple_model, tmp_path, monkeypatch):  # noqa: F811
    """A cancel lands after a turn's tools ran: the checkpoint keeps that turn's results, so its
    loop state must count that turn too, or the resumed run gets those calls back."""
    uncut = _ScriptedReader([], repeat="read:file1.py")
    _orchestrator(simple_model, _workspace(tmp_path / "uncut"), uncut, monkeypatch).run("Build a blog")

    cut_dir = _workspace(tmp_path / "cut")
    first = _ScriptedReader([], repeat="read:file1.py")
    cancelled = _orchestrator(simple_model, cut_dir, first, monkeypatch)
    execute = cancelled._execute_tool_blocks

    def cancel_on_the_sixteenth_call(*args, **kwargs):
        results = execute(*args, **kwargs)
        if first.calls == 16:
            cancelled.deadline.cancel()
        return results

    monkeypatch.setattr(cancelled, "_execute_tool_blocks", cancel_on_the_sixteenth_call)
    cancelled.run("Build a blog")
    saved = load_checkpoint(str(cut_dir))
    assert saved.turn == 16 and saved.loop_state["no_information_progress"] == 15

    second = _ScriptedReader([], repeat="read:file1.py")
    resumed = _orchestrator(simple_model, cut_dir, second, monkeypatch)
    resumed.resume("Build a blog")
    assert resumed._phase2_stop_detail.startswith("inspection handoff")
    assert 16 + second.calls == uncut.calls, "the cancelled turn's calls were given back"


def test_output_truncation_retries_are_a_run_total_across_a_resume(simple_model, tmp_path, monkeypatch):  # noqa: F811
    """Three truncated turns before the cut leave one retry, not four."""
    first = _ScriptedReader(["truncated", "read:file1.py", "truncated", "read:file2.py",
                             "truncated", "read:file3.py"])
    with pytest.raises(_Killed):
        _orchestrator(simple_model, _workspace(tmp_path / "run"), first, monkeypatch).run("Build a blog")
    assert load_checkpoint(str(tmp_path / "run")).loop_state["truncation_retries"] == 3

    second = _ScriptedReader([], repeat="truncated")
    resumed = _orchestrator(simple_model, tmp_path / "run", second, monkeypatch)
    resumed.resume("Build a blog")
    assert resumed._phase2_stop_reason == "output_limit"
    assert second.calls == 2, "the resumed run got four fresh truncation retries"


def test_end_turn_nudges_are_a_run_total_across_a_resume(simple_model, tmp_path, monkeypatch):  # noqa: F811
    """An open checklist item gets two end_turn nudges per run. One spent before the cut
    leaves one: the resumed run is released on its second end_turn, not its third."""
    def orchestrator(client):
        orch = _orchestrator(simple_model, tmp_path / "run", client, monkeypatch)
        monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm",
                            lambda **kw: [{"text": "Add a search endpoint for posts"}])
        return orch

    _workspace(tmp_path / "run")
    first = _ScriptedReader(["read:file1.py", "end", "read:file2.py"])
    with pytest.raises(_Killed):
        orchestrator(first).run("Build a blog")
    assert load_checkpoint(str(tmp_path / "run")).loop_state["end_turn_task_nudges"] == 1

    second = _ScriptedReader([], repeat="end")
    resumed = orchestrator(second)
    resumed.resume("Build a blog")
    assert resumed._phase2_stop_detail == "end_turn with unfinished checklist items"
    assert second.calls == 2, "the resumed run got fresh end_turn nudges"


def test_a_resumed_repair_remembers_the_blocker_sets_it_reached(simple_library_book_model, tmp_path):
    """Two blockers swap back and forth (the existing repeated-set rule ends that on
    the second attempt). The repair is cut after its first attempt; the resumed one
    reaches the set seen before the cut and ends there instead of after another round."""
    def orchestrator():
        return LLMOrchestrator(llm_client=_Client(), domain_model=simple_library_book_model,
                               output_dir=str(tmp_path), enable_checkpointing=False,
                               enable_tracing=False, auto_fix_issues=True)

    first = [ValidationIssue("blocker", "api scenario: orders - expected 201, got 400"),
             ValidationIssue("blocker", "api scenario: customers - expected 201, got 400")]
    swapped = [first[0], ValidationIssue("blocker", "api scenario: invoices - expected 201, got 400")]

    before_cut = orchestrator()
    _pin_probe_facts(before_cut)

    def cut_before_the_next_attempt(attempt):
        # Only the check at the top of the loop stops: the first attempt is validated and kept.
        before_cut._phase3_stop_requested = lambda check_turn_budget=True: "cancelled" if check_turn_budget else None

    _drive(before_cut, [(0, False, True, swapped)], entry=first, calls=[[("test_api", True)]],
           after_round=cut_before_the_next_attempt)
    assert before_cut._phase3_exit_reason == "cancelled"
    saved = json.loads(json.dumps(before_cut._repair_progress))  # as the checkpoint stores it
    assert saved["attempts_run"] == 1 and len(saved["seen_states"]) == 2

    resumed = orchestrator()
    _pin_probe_facts(resumed)
    resumed._repair_progress = saved
    attempts = _drive(resumed, [(0, False, True, [swapped, first][i % 2]) for i in range(8)],
                      entry=first, calls=[[("test_api", True)]])
    assert resumed._phase3_exit_reason == "repeated blocker set"
    assert attempts == 1, "the resumed repair forgot the blocker set it reached before the cut"


def test_a_schema_2_checkpoint_loads_with_fresh_loop_state(tmp_path):
    """Older runs wrote other keys into ``repair_progress`` (the shape of the run report's
    real fixture, ``run_report_fcdh0s9k``): they are dropped, the attempt count kept."""
    data = _make_checkpoint(phase="phase3", messages=[], repair_progress={
        "attempts_run": 2, "no_progress_streak": 1, "seen_states": [["sha", "obligations", ["ruff: F811"]]],
        "last_validated_revision": "sha"}).to_dict()
    data["schema_version"] = 2
    data.pop("loop_state")
    (tmp_path / CHECKPOINT_FILENAME).write_text(json.dumps(data), encoding="utf-8")

    loaded = load_checkpoint(str(tmp_path))
    assert loaded is not None and loaded.schema_version == 2
    assert loaded.loop_state == {} and loaded.repair_progress == {"attempts_run": 2}


@pytest.mark.parametrize("invalid", [
    {"loop_state": []},
    {"loop_state": {"truncation_retries": -1}},
    {"loop_state": {"no_information_progress": "15"}},
    {"loop_state": {"quiet_calls": -2}},
    {"loop_state": {"inspection_nudged": "yes"}},
    {"loop_state": {"inspected": [["file1.py"]]}},
    {"loop_state": {"observed_results": [1]}},
    {"repair_progress": {"seen_states": [["sha", "obligations", ["syntax error"]]]}},
])
def test_a_malformed_loop_state_is_refused(tmp_path, invalid):
    data = _make_checkpoint().to_dict()
    data.update(invalid)
    (tmp_path / CHECKPOINT_FILENAME).write_text(json.dumps(data), encoding="utf-8")
    assert load_checkpoint(str(tmp_path)) is None


def test_loop_state_round_trips(tmp_path):
    state = {"truncation_retries": 2, "end_turn_task_nudges": 1, "no_source_progress": 7,
             "no_information_progress": 5, "inspection_nudged": True, "progress_revision": "rev",
             "inspected": [["file1.py", "ab"]], "observed_results": ["cd"], "observed_plans": ["obl"],
             "quiet_calls": None, "quiet_reminded": False, "quiet_read": []}
    assert save_checkpoint(str(tmp_path), _make_checkpoint(loop_state=state))
    assert load_checkpoint(str(tmp_path)).loop_state == state
