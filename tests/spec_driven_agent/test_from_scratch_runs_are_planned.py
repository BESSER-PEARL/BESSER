"""A run no generator started is planned with one call, and keeps its general item without a plan.

Only a scaffolded run was planned: one with no generator got the single item
"Build the ... from scratch", however long its requirements were.
"""
import json

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.planning import gap_analyzer
from besser.spec_driven_agent.planning.target import Target
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from tests.spec_driven_agent.shelf_app import shelf_model

CLI = Target("other", "Go command line tool", False)
GENERAL = "No BESSER generator was used. Build the Go command line tool from scratch"


class _Planner:
    model = "mock"
    _client = object()
    planning_model = None

    def __init__(self, tasks):
        self.usage, self.tasks, self.calls, self.tools = UsageTracker("mock"), tasks, [], None

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls.append((system, messages[0]["content"]))
        self.tools = tools
        if self.tasks is None:
            raise RuntimeError("down")
        return {"stop_reason": "tool_use", "content": [
            {"type": "tool_use", "name": "submit_tasks", "input": {"tasks": self.tasks}}]}


def _plan(tasks, **options):
    planner = _Planner(tasks)
    return planner, gap_analyzer.analyze_gaps_via_llm(**{**dict(
        instructions="Build a Go CLI for my shelf. R1. Books can be listed.", generator_used=None,
        domain_model=shelf_model(), inventory="", llm_client=planner, target=CLI, routed_stack="Go"), **options})


def _task(text, kind="change"):
    return {"task": text, "kind": kind}


def test_one_call_plans_the_target_in_the_named_stack():
    planner, tasks = _plan([_task("Create go.mod and main.go"), _task("Add the list command")])
    assert tasks == ["Create go.mod and main.go", "Add the list command"]
    [(system, prompt)] = planner.calls
    assert "R1. Books can be listed." in prompt and '"Book"' in prompt
    assert "WHAT THE USER WANTS BUILT: Go command line tool" in prompt and "STACK THE USER NAMED: Go" in prompt
    assert "scaffold's framework is FIXED" not in system and "GENERATOR THAT RAN" not in prompt


def test_the_plan_is_a_few_steps_that_cite_their_requirements():
    """A recorded plan had 16 items, one per struct and command, beside the 11 requirements it restated."""
    planner, tasks = _plan([
        {**_task("Create the module, the data file and the book commands"), "requirements": [2, "R1", "x"]},
        _task("Tidy up")])
    assert tasks == [{"text": "Create the module, the data file and the book commands", "requirements": [1, 2]},
                     "Tidy up"]
    [tool] = planner.tools
    steps = tool["input_schema"]["properties"]["tasks"]
    assert steps["maxItems"] == 6 and "requirements" in steps["items"]["required"]
    # The tool of a scaffolded run is another one.
    assert "requirements" not in str(gap_analyzer._SUBMIT_TASKS_TOOL)


def test_a_requirement_two_steps_cite_confirms_neither():
    _, tasks = _plan([{**_task("Add the author commands"), "requirements": [1, 2]},
                      {**_task("Add the CSV export"), "requirements": [1]},
                      {**_task("Add lending"), "requirements": [3]}])
    assert tasks == ["Add the author commands", "Add the CSV export", {"text": "Add lending", "requirements": [3]}]


def test_a_step_past_the_asked_number_is_kept():
    assert len(_plan([_task(f"Step {n}") for n in range(9)])[1]) == 9


# The requirements, the judge's evidence and the code lines of a recorded Go run.
JUDGED = [
    ("The application can add an author.", "main.go", "a, err := s.AddAuthor(*name, *nat)"),
    ("The application can add a member.", "store.go", "s.Members = append(s.Members, m)"),
    ("The application can lend a book to a member.", "store.go", "s.Loans = append(s.Loans, l)"),
]
CODE = {"main.go": "package main\n\nfunc add(s *Store) {\n\ta, err := s.AddAuthor(*name, *nat)\n}\n",
        "store.go": ("package main\n\nfunc (s *Store) AddMember(m Member) {\n\ts.Members = append(s.Members, m)\n}\n\n"
                     "func (s *Store) Lend(l Loan) {\n\ts.Loans = append(s.Loans, l)\n}\n")}


def _judged_run(tmp_path, steps, missing=()):
    for name, text in CODE.items():
        (tmp_path / name).write_text(text)
    orch = LLMOrchestrator(llm_client=_Planner([]), domain_model=shelf_model(), output_dir=str(tmp_path),
                           enable_tracing=False, enable_checkpointing=False)
    orch.target, orch._instructions = CLI, "a Go CLI"
    orch._requirements = [{"id": n, "text": text, "kind": "action"} for n, (text, _, _) in enumerate(JUDGED, 1)]
    orch._requirement_judgments[orch._requirement_cache_key(orch._requirements_to_judge())] = [
        {**item, "status": "missing" if item["id"] in missing else "implemented", "note": "",
         "evidence": [{"path": path, "line": line}]}
        for item, (_, path, line) in zip(orch._requirements, JUDGED)]
    orch.executor.set_tasks(steps)
    return orch


STEPS = [{"text": "Create the module and the people commands", "requirements": [1, 2]},
         {"text": "Add lending, then build and try it", "requirements": [3]}]


def test_closed_steps_whose_requirements_are_in_the_source_are_confirmed(tmp_path):
    orch = _judged_run(tmp_path, STEPS)
    orch.executor._task_list({"done": [1, 2]})
    assert orch._collect_task_issues() == []
    assert {task["verification"] for task in orch.executor.task_snapshot()} == {"evidence_checked"}


def test_a_step_the_agent_left_open_is_not_confirmed(tmp_path):
    """It may hold work no requirement names."""
    orch = _judged_run(tmp_path, [{"text": "Create the people commands and the CSV export", "requirements": [1]}])
    [issue] = orch._collect_task_issues()
    assert "was not confirmed: Create the people commands and the CSV export" in issue
    assert [task["done"] for task in orch.executor.task_snapshot()] == [False]


@pytest.mark.parametrize("state", [{"blocked": True}, {"done": True}])  # the second: closed by a later deletion
def test_a_blocked_step_keeps_its_reason(tmp_path, state):
    reason = "go is not installed: nothing was built or run"
    orch = _judged_run(tmp_path, STEPS)
    orch.executor._task_list({"done": [1]})
    orch.executor._tasks[1].update(state, blocked_reason=reason)
    [issue] = orch._collect_task_issues()
    assert reason in issue
    step = orch.executor.task_snapshot()[1]
    assert (step["blocked_reason"], step["verification"]) == (reason, "unverified")


def test_a_step_no_judge_confirmed_is_still_said(tmp_path):
    orch = _judged_run(tmp_path, [*STEPS, "Tidy up"], missing=(3,))
    orch.executor._task_list({"done": [1, 2, 3]})
    [issue] = orch._collect_task_issues()
    assert "2 checklist items were closed with no check: 2, 3." in issue
    # A verdict is read again on each sweep: what an edit broke is no longer confirmed.
    (tmp_path / "main.go").write_text("package main\n")
    [issue] = orch._collect_task_issues()
    assert "3 checklist items were closed with no check: 1, 2, 3." in issue


def test_a_step_keeps_its_requirements_through_a_resume(tmp_path):
    executor = _judged_run(tmp_path, STEPS).executor
    executor.restore_tasks(json.loads(json.dumps(executor.task_snapshot())))
    assert [task["requirements"] for task in executor.task_snapshot()] == [[1, 2], [3]]


def test_the_plan_cannot_bring_in_a_rival_framework():
    _, tasks = _plan([_task("Create go.mod"), _task("Set up a FastAPI server", "switches_framework")])
    assert tasks == ["Create go.mod"]


@pytest.mark.parametrize("reply", [None, [], [_task("Set up a FastAPI server", "switches_framework")]])
def test_without_a_usable_plan_the_general_item_stays(reply):
    planner, tasks = _plan(reply)
    assert len(planner.calls) == 1 and len(tasks) == 1 and tasks[0].startswith(GENERAL)


def test_a_stopped_run_sends_no_call():
    planner, tasks = _plan([_task("x")], can_call=lambda: False)
    assert planner.calls == [] and tasks[0].startswith(GENERAL)


@pytest.mark.parametrize("options, start", [
    ({"generator_failure": "generate_fastapi_backend: boom"}, "The deterministic generator failed"),
    ({"modify_mode": True}, "An existing application is already present"),
])
def test_a_failed_generator_and_an_imported_app_are_not_planned(options, start):
    planner, tasks = _plan([_task("x")], **options)
    assert planner.calls == [] and tasks[0].startswith(start)


def test_no_note_points_at_generated_code_that_is_not_there():
    text = "Add a 'title' attribute to the Book class in the domain model"
    assert _plan([_task(text)])[1] == [text]


# -- a modify run that turns the app into something else ----------------------------

REPLACE = [_task("Write the Vue pages"), _task("Delete the React frontend", "removes_scaffold"),
           _task("Move the pages to Vue", "switches_framework")]


@pytest.mark.parametrize("previous, target, kept", [
    (None, Target("web_app", "web app", True), 1),
    (Target("web_app", "web app", True), Target("web_app", "web app with Vue", True), 3),
    # New software beside the project: the project itself stays.
    (Target("web_app", "web app", True), Target("other", "Flutter app", True), 2),
])
def test_only_a_requested_replacement_may_be_planned(previous, target, kept):
    planner, tasks = _plan(REPLACE, generator_used="generate_web_app", modify_mode=True, target=target,
                           previous_target=previous, inventory="frontend/src/App.tsx")
    assert len(tasks) == kept
    assert ("scaffold's framework is FIXED" in planner.calls[0][0]) is (previous is None)
