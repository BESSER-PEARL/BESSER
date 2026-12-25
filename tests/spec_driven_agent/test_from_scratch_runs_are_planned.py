"""A run no generator started is planned with one call, and keeps its general item without a plan.

Only a scaffolded run was planned: one with no generator got the single item
"Build the ... from scratch", however long its requirements were.
"""
import pytest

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
        self.usage, self.tasks, self.calls = UsageTracker("mock"), tasks, []

    def chat(self, system, messages, tools, force_tool=None, model_override=None):
        self.calls.append((system, messages[0]["content"]))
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
