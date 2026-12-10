"""The run card says what the agent is doing while it plans and works, not only while it validates.

An edit run finished its styling in three minutes and spent five more writing and running
its own test scripts; the card showed "Working..." and a file name the whole time. Phase 2
now names each step from the tool calls it makes: reading the code, editing a named file
(and the checklist item that names it), running the app's checks, running a command the
agent wrote. No sentence quotes the model's own text.
"""

from __future__ import annotations

from besser.spec_driven_agent.pipeline import orchestrator as module
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.pipeline.run_progress import (
    PLANNING_STEP,
    STARTING_STEP,
    StepThrottle,
    batch_step,
)
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from tests.spec_driven_agent.test_modify_quiet_handoff import PAGES, STYLES, TASKS, _Block, _Shell, _workspace

OPEN = [{"id": 2, "text": f"Restyle {STYLES}.", "files": [STYLES]}, {"id": 3, "text": "Add a footer.", "files": []}]


def test_an_edit_names_the_file_and_the_checklist_item_that_names_it():
    assert batch_step([("modify_file", {"path": STYLES})], OPEN) == f"Editing {STYLES} (checklist item 2)"
    assert batch_step([("write_file", {"path": "frontend/td1.mjs"})], OPEN) == "Editing frontend/td1.mjs"


def test_several_edits_and_what_runs_after_them_are_one_sentence():
    calls = [("write_file", {"path": "a.py"}), ("modify_file", {"path": "./b.py"}), ("modify_file", {"path": "a.py"}),
             ("validate_app", {})]
    assert batch_step(calls, []) == "Editing a.py and 1 more file, then running the app's checks"
    assert batch_step([("write_file", {"path": p}) for p in "abc"], []) == "Editing a and 2 more files"


def test_what_runs_names_its_kind_never_its_text():
    command = ("run_command", {"command": "node rendercheck.mjs --all"})
    assert batch_step([command], OPEN) == "Running a command the agent wrote"
    assert batch_step([("test_api", {"scenario": {"name": "orders"}})], OPEN) == "Testing the app through its API"
    assert batch_step([("validate_app", {})], OPEN) == "Running the app's checks"
    assert batch_step([("generate_fastapi_backend", {})], OPEN) == "Running a BESSER generator"
    assert batch_step([("read_file", {"path": "x"}), ("search_in_files", {"pattern": "y"})], OPEN) == "Reading the code"


def test_bookkeeping_alone_changes_nothing():
    assert batch_step([("task_list", {"done": [2]})], OPEN) is None
    assert batch_step([], OPEN) is None


def test_a_long_path_keeps_its_end():
    path = "frontend/src/" + "nested/" * 12 + "Card.jsx"
    step = batch_step([("modify_file", {"path": path})], [])
    assert step.endswith("nested/Card.jsx") and len(step) < 80


class _Clock:
    now = 0.0

    def __call__(self):
        return self.now


def test_the_throttle_holds_a_fast_change_back_until_the_shown_step_has_had_its_time():
    clock, sent = _Clock(), []
    throttle = StepThrottle(sent.append, min_seconds=2.0, clock=clock)
    throttle.say("Reading the code")
    clock.now = 0.5
    throttle.say("Editing a.py")
    throttle.say("Editing b.py")
    throttle.flush()
    assert sent == ["Reading the code"]
    clock.now = 2.5
    throttle.flush()
    throttle.say("Editing b.py")
    clock.now = 9.0
    throttle.say("Editing b.py")
    throttle.flush()
    assert sent == ["Reading the code", "Editing b.py"]


def test_a_step_back_to_the_shown_one_drops_the_held_one():
    clock, sent = _Clock(), []
    throttle = StepThrottle(sent.append, min_seconds=2.0, clock=clock)
    throttle.say("Reading the code")
    throttle.say("Editing a.py")
    throttle.say("Reading the code")
    clock.now = 5.0
    throttle.flush()
    assert sent == ["Reading the code"]


def _phase2(model, tmp_path, monkeypatch, turns, checklists=None):
    """Phase 2 on ``turns``; the ``(tool, status)`` progress it reported. Each checklist it
    reported is appended to ``checklists``."""
    _workspace(tmp_path)
    reported: list[tuple[str, str]] = []
    calls = {"n": 0}

    class Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, system, messages, tools):
            calls["n"] += 1
            if calls["n"] > len(turns):
                return {"stop_reason": "end_turn", "content": []}
            return {"stop_reason": "tool_use", "content": [
                _Block(name=name, input=args, id=f"t{calls['n']}c{n}") for n, (name, args) in enumerate(turns[calls["n"] - 1])]}

    def plan(**kw):
        kw["on_progress"](0, "gap_analysis", "analyzing")
        return list(TASKS)

    orch = LLMOrchestrator(llm_client=Client(), domain_model=model, output_dir=str(tmp_path), max_turns=60,
                           enable_tracing=False, enable_checkpointing=False, allow_shell_tools=True,
                           on_progress=lambda turn, tool, status, *rest: reported.append((tool, status)),
                           on_checklist=None if checklists is None else checklists.append)
    orch.executor._shell = _Shell(tmp_path)
    orch._work_steps._min = 0  # every change is sent; the throttle has its own tests
    monkeypatch.setattr(module, "analyze_gaps_via_llm", plan)
    monkeypatch.setattr(orch, "_deterministic_gap_tasks", lambda: [])
    monkeypatch.setattr(orch, "_validate_app", lambda: {"issues": [], "blocker_count": 0})
    monkeypatch.setattr(orch, "_build_system_prompt", lambda **kw: "Edit the app")
    monkeypatch.setattr(orch, "_maybe_compact", lambda messages, **kwargs: messages)
    orch._run_phase2("Make the pages nicer.")
    return reported


def test_phase2_names_its_planning_and_each_step_of_its_work(simple_library_book_model, tmp_path, monkeypatch):
    turns = [[("read_file", {"path": STYLES}), ("read_file", {"path": PAGES[0]})],
             [("modify_file", {"path": STYLES, "old_text": "body {}", "new_text": "body { margin: 0 }"})],
             [("task_list", {"done": [1]})],
             [("run_command", {"command": "printf check > frontend/check.mjs"})],
             [("read_file", {"path": PAGES[1]})]]

    reported = _phase2(simple_library_book_model, tmp_path, monkeypatch, turns)

    planning = [status for tool, status in reported if tool == "__planning_step__"]
    work = [status for tool, status in reported if tool == "__work_step__"]
    assert planning == [PLANNING_STEP]
    assert reported.index(("__planning_step__", PLANNING_STEP)) == reported.index(("gap_analysis", "analyzing")) + 1
    assert work == [STARTING_STEP, "Reading the code", f"Editing {STYLES} (checklist item 1)",
                    "Running a command the agent wrote", "Reading the code"]
    # Each step is said before the calls it describes run.
    assert reported.index(("__work_step__", "Running a command the agent wrote")) < reported.index(
        ("run_command", "executing"))


def test_the_checklist_is_reported_when_planning_seeds_it_and_each_time_a_turn_changes_it(
        simple_library_book_model, tmp_path, monkeypatch):
    turns = [[("read_file", {"path": STYLES})],
             [("task_list", {"done": [1], "drop": [{"id": 5, "reason": "not asked for"}]})],
             [("read_file", {"path": PAGES[0]})],
             [("task_list", {"blocked": [{"id": 2, "reason": "the page has no list"}]})]]
    checklists: list = []

    _phase2(simple_library_book_model, tmp_path, monkeypatch, turns, checklists)

    states = [[item["state"] for item in checklist] for checklist in checklists]
    assert states == [["open"] * 5,
                      ["done", "open", "open", "open", "dropped"],
                      ["done", "blocked", "open", "open", "dropped"]]
    assert [item["text"] for item in checklists[0]] == TASKS
    assert [item["id"] for item in checklists[0]] == [1, 2, 3, 4, 5]


def test_a_long_item_is_clipped_for_the_card():
    from besser.spec_driven_agent.pipeline.run_progress import MAX_CHECKLIST_TEXT, checklist_items

    [item] = checklist_items([{"id": 1, "text": "x" * 1000, "done": False, "blocked": False}])
    assert len(item["text"]) == MAX_CHECKLIST_TEXT and item["text"].endswith("...")


def test_a_validation_round_reports_the_items_it_settled(simple_library_book_model, tmp_path):
    checklists: list = []
    orch = LLMOrchestrator(llm_client=object(), domain_model=simple_library_book_model, output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False, on_checklist=checklists.append)
    orch.executor.set_tasks(["Add a stats route.", "Add a footer."])
    orch._report_findings(0, [])
    orch._report_findings(1, [])
    orch.executor._tasks[0]["done"] = True  # a round closes an item whose check now passes
    orch._report_findings(2, [])

    assert [[item["state"] for item in checklist] for checklist in checklists] == [["open", "open"],
                                                                                   ["done", "open"]]
