"""The harness's replay of the agent's own workflows is the passing check a closed item waits for.

An item closed on the model's word is verified by a passing ``validate_app`` or ``test_api`` on
the source it was closed on. Only the model's own calls counted, although the harness runs the
same workflows without being asked: every ``validate_app``, every end-of-turn gate and the final
check replay the run's ``test_api`` workflows on changed source. So after a last edit or a clean-up
command the close was answered with "no passing check ran on the source as it is now", and the
model spent a turn re-running a workflow the harness had just replayed.

Real run of 25 December 2026 (bench case 1, Sonnet 5.5): ``test_api`` passed, a command removed
``node_modules``, ``validate_app`` ran (and with it the replay) but listed advisories, so nothing
was credited; the close was answered with ``check_needed`` and the model re-ran the same workflow:
one turn, 53,132 of the run's 480,668 loop prompt tokens. And 16 recorded reports say "closed with
no check" while every workflow the run kept passes on the delivered source.

A gate that passes with no workflow of the agent's credits nothing, as before: the finding says
that the agent checked nothing itself.
"""

from __future__ import annotations

import pytest

from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker

ROUTER = "backend/routers/order.py"
ROUTER_SOURCE = (
    "from fastapi import APIRouter\n\nrouter = APIRouter()\n\n\n"
    '@router.get("/order/")\ndef list_orders():\n    return []\n'
)
ITEM = "Make the order list easier to scan"
WORD_ONLY = "closed with no check"
SCENARIO = {"requests": [{"method": "GET", "path": "/order/"}]}


@pytest.fixture
def orchestrator(simple_library_book_model, tmp_path):
    class Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, **kwargs):
            raise AssertionError("no LLM call expected")

    (tmp_path / "backend" / "routers").mkdir(parents=True)
    (tmp_path / ROUTER).write_text(ROUTER_SOURCE, encoding="utf-8")
    orchestrator = LLMOrchestrator(
        llm_client=Client(), domain_model=simple_library_book_model,
        output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False,
    )
    orchestrator.replays = []
    orchestrator.workflow = {"status": "passed", "boot": "ok", "responses": []}

    def replay(args):
        orchestrator.replays.append(args.get("scenario_id"))
        return dict(orchestrator.workflow)
    orchestrator._test_api = replay
    orchestrator.executor.set_tasks([ITEM])
    return orchestrator


def _tool(orchestrator, tool, **tool_input):
    return orchestrator.executor.execute_typed(tool, tool_input).payload


def _edit(orchestrator):
    _tool(orchestrator, "read_file", path=ROUTER)
    assert "error" not in _tool(orchestrator, "modify_file", path=ROUTER, old_text="    return []",
                                new_text="    return []  # sorted by date")


def _close(orchestrator):
    return _tool(orchestrator, "task_list", done=[1])["results"]["done"]


def _retain(orchestrator, revision="the source before the last edit"):
    """The agent's workflow, as ``test_api`` keeps it once it ran."""
    orchestrator._api_scenarios["named:orders"] = {
        "scenario": dict(SCENARIO), "scenario_id": "orders", "revision": revision,
        "report": {"status": "passed", "boot": "ok", "responses": []}}


def _word_only(orchestrator):
    return [issue for issue in orchestrator._collect_task_issues() if WORD_ONLY in issue]


def _verification(orchestrator):
    [task] = orchestrator.executor.task_snapshot()
    return task["verification"]


def test_a_workflow_replayed_on_the_edited_source_is_the_passing_check(orchestrator):
    """The live order: test_api passes, the source changes, validate_app or the gate replays it."""
    _retain(orchestrator)
    _edit(orchestrator)

    assert orchestrator._collect_api_scenario_issues() == []
    result = _close(orchestrator)

    assert orchestrator.replays == ["orders"]
    assert result["verified_ids"] == [1] and "check_needed" not in result
    assert _word_only(orchestrator) == []


def test_a_replay_after_the_close_credits_it_too(orchestrator):
    """Closed in the turn of the last edit: the final check's replay is the check that was asked for."""
    _retain(orchestrator)
    _edit(orchestrator)
    assert "check_needed" in _close(orchestrator)

    orchestrator._collect_api_scenario_issues()

    assert _verification(orchestrator) == "verified"
    assert _word_only(orchestrator) == []


def test_a_replay_that_fails_credits_nothing_and_is_reported(orchestrator):
    _retain(orchestrator)
    _edit(orchestrator)
    orchestrator.workflow = {"status": "failed", "boot": "ok", "responses": [],
                             "assertion_failures": ["GET /order/ returned 500"]}

    [issue] = orchestrator._collect_api_scenario_issues()

    assert issue.startswith("api scenario: orders failed")
    assert "check_needed" in _close(orchestrator)
    assert _verification(orchestrator) == "unverified"


def test_one_failing_workflow_among_passing_ones_credits_nothing(orchestrator):
    _retain(orchestrator)
    orchestrator._api_scenarios["named:stock"] = {
        "scenario": dict(SCENARIO), "scenario_id": "stock", "revision": orchestrator._workspace_revision(),
        "report": {"status": "failed", "boot": "ok", "responses": [], "assertion_failures": ["x"]}}

    orchestrator._collect_api_scenario_issues()

    assert "check_needed" in _close(orchestrator)


def test_a_workflow_that_did_not_run_credits_nothing(orchestrator):
    """A stopped run replays nothing: the workflow keeps its old source and proves nothing of this one."""
    _retain(orchestrator)
    _edit(orchestrator)
    orchestrator._checks_allowed = lambda: False

    orchestrator._collect_api_scenario_issues()

    assert orchestrator.replays == []
    assert "check_needed" in _close(orchestrator)


def test_a_run_with_no_workflow_gets_no_credit_from_the_replay(orchestrator):
    """Nothing of the agent's ran: the finding stays, whatever the harness's other checks say."""
    _edit(orchestrator)

    assert orchestrator._collect_api_scenario_issues() == []

    assert "check_needed" in _close(orchestrator)
    assert len(_word_only(orchestrator)) == 1


def test_the_previous_versions_workflows_are_not_the_agents_own(orchestrator):
    """An edit run inherits the workflows of the version it edits. They are kept apart from the
    ones this run's agent ran (a replay of one as it is does not make it the agent's), so an edit
    run whose agent ran none gets no credit from them."""
    orchestrator._seed_workflows = [{"scenario_id": "orders", "scenario": dict(SCENARIO), "status": "passed"}]
    orchestrator._seed_replay_reports = {(orchestrator._workspace_revision(), "orders"): {"status": "passed"}}
    _edit(orchestrator)

    assert orchestrator._collect_api_scenario_issues() == []

    assert orchestrator.replays == []
    assert "check_needed" in _close(orchestrator)
    assert len(_word_only(orchestrator)) == 1


def test_an_edit_after_the_replay_takes_the_credit_back(orchestrator):
    """As for the agent's own check: the source that ships was edited after its last check."""
    _retain(orchestrator)
    _edit(orchestrator)
    orchestrator._collect_api_scenario_issues()
    _close(orchestrator)
    assert _verification(orchestrator) == "verified"

    assert "error" not in _tool(orchestrator, "modify_file", path=ROUTER, old_text="# sorted by date",
                                new_text="# sorted by date, newest first")

    assert _verification(orchestrator) == "unverified"
