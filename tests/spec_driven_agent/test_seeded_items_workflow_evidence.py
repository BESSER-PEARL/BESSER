"""A seeded checklist item no other check covers is verified by what a passing workflow showed.

Live evidence: the item asking to compute the model's derived attributes, and the item
reporting a modeled rule the generators could not enforce, always ended "could not be
confirmed ... No other check covers this item", although a passing workflow read the
derived value after it changed, or got the refusal naming the rule. Every edit also
seeded the rule item again, whatever it asked for.
"""
import json

import pytest

from besser.BUML.metamodel.structural import (
    Class, Constraint, DomainModel, PrimitiveDataType, Property,
)
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker

RULE = "lines_at_least_1"
RULE_ITEM = (f"Report the modeled rule '{RULE}' of Order - OCL: context Order inv {RULE}: "
             "self.lines->size() >= 1. Show an Order below it as incomplete.")


class _Client:
    model = "mock-model"
    max_tokens = 4096

    def __init__(self):
        self.usage = UsageTracker("mock-model")

    def chat(self, **kwargs):
        raise AssertionError("no LLM call expected")


def _model():
    order = Class(name="Order")
    order.attributes = {Property(name="id", type=PrimitiveDataType("int"), is_id=True),
                        Property(name="quantity", type=PrimitiveDataType("int")),
                        Property(name="isLate", type=PrimitiveDataType("bool"), is_derived=True)}
    model = DomainModel(name="Shop", types={order})
    model.constraints = {Constraint(name=RULE, context=order, expression="self.lines->size() >= 1",
                                    language="OCL")}
    return model


@pytest.fixture
def orch(tmp_path, monkeypatch):
    orchestrator = LLMOrchestrator(llm_client=_Client(), domain_model=_model(), output_dir=str(tmp_path),
                                   enable_tracing=False, enable_checkpointing=False)
    orchestrator._generator_used = "generate_fastapi_backend"
    monkeypatch.setattr(orchestrator, "_unenforced_rule_tasks", lambda: [RULE_ITEM])
    return orchestrator


def _seed_and_close(orch):
    tasks = [task for task in orch._deterministic_gap_tasks()
             if isinstance(task, dict) and task.get("unchecked")]
    orch.executor.set_tasks(tasks)
    orch.executor.execute_typed("task_list", {"action": "done", "ids": [t["id"] for t in orch.executor._tasks]})
    return {task["text"][:7]: task for task in orch.executor._tasks}


def _workflow(orch, requests, responses):
    orch._api_scenarios["named:flow"] = {
        "scenario": {"requests": requests}, "scenario_id": "flow", "revision": orch._workspace_revision(),
        "report": {"status": "passed", "boot": "ok",
                   "responses": [{"index": i, **response} for i, response in enumerate(responses)]}}


def _unconfirmed(orch):
    return [issue for issue in orch._collect_task_issues() if issue.startswith("task unverified:")]


def test_without_a_workflow_both_items_stay_unconfirmed(orch):
    _seed_and_close(orch)
    assert len(_unconfirmed(orch)) == 2


def test_a_derived_value_a_workflow_read_after_it_changed_verifies_the_item(orch):
    tasks = _seed_and_close(orch)
    _workflow(orch, [{"method": "POST", "path": "/order/", "json": {"quantity": 2}, "expected_status": 200},
                     {"method": "GET", "path": "/order/1/"}],
              [{"method": "POST", "path": "/order/", "status": 200, "json": {"id": 1, "isLate": False}},
               {"method": "GET", "path": "/order/1/", "status": 200, "json": {"order": {"id": 1, "isLate": True}}}])
    issues = _unconfirmed(orch)
    assert tasks["Compute"]["verification"] == "verified"
    assert not any("derived attribute" in issue for issue in issues), issues


@pytest.mark.parametrize("requests,read", [
    # Only the default was ever read: nothing shows the value is computed.
    ([{"method": "GET", "path": "/order/1/"}], {"id": 1, "isLate": False}),
    # The client sent it: the value read back proves nothing about a computation.
    ([{"method": "POST", "path": "/order/", "json": {"isLate": True}}], {"id": 1, "isLate": True}),
])
def test_a_default_or_client_sent_value_does_not_verify_the_derived_item(orch, requests, read):
    _seed_and_close(orch)
    _workflow(orch, requests, [{"method": requests[0]["method"], "path": requests[0]["path"], "status": 200,
                                "json": read}])
    assert any("derived attribute" in issue for issue in _unconfirmed(orch))


def test_the_refusal_naming_the_rule_verifies_the_rule_item_even_left_open(orch):
    tasks = [task for task in orch._deterministic_gap_tasks()
             if isinstance(task, dict) and task.get("unchecked") and task["text"] == RULE_ITEM]
    orch.executor.set_tasks(tasks)  # the agent never closed it
    _workflow(orch, [{"method": "POST", "path": "/order/7/submit/", "expected_status": 400}],
              [{"method": "POST", "path": "/order/7/submit/", "status": 400,
                "json": {"detail": f"Order 7 is incomplete: rule {RULE} needs a line"}}])
    assert _unconfirmed(orch) == []
    assert orch.executor._tasks[0]["verification"] == "verified"


@pytest.mark.parametrize("request_,body", [
    ({"method": "POST", "path": "/order/7/submit/"}, {"detail": f"{RULE} violated"}),  # not asserted
    ({"method": "POST", "path": "/order/7/submit/", "expected_status": 400}, {"detail": "quantity is required"}),
])
def test_a_refusal_that_was_not_expected_or_does_not_name_the_rule_verifies_nothing(orch, request_, body):
    _seed_and_close(orch)
    _workflow(orch, [request_], [{"method": "POST", "path": "/order/7/submit/", "status": 400, "json": body}])
    assert any(RULE in issue for issue in _unconfirmed(orch))


@pytest.mark.parametrize("verification,seeded", [("verified", False), ("unverified", True)])
def test_an_edit_does_not_seed_again_a_rule_item_the_previous_run_verified(orch, tmp_path, verification, seeded):
    (tmp_path / ".besser_recipe.json").write_text(json.dumps({"tasks": [
        {"id": 1, "text": RULE_ITEM, "done": True, "verification": verification}]}), encoding="utf-8")
    orch._modify_mode = True
    texts = [task["text"] for task in orch._deterministic_gap_tasks() if isinstance(task, dict)]
    assert (RULE_ITEM in texts) is seeded


def test_an_item_an_edit_did_not_seed_again_stays_settled_for_the_next_edit(orch, tmp_path):
    (tmp_path / ".besser_recipe.json").write_text(json.dumps({"tasks": [
        {"id": 1, "text": RULE_ITEM, "done": True, "verification": "verified"}]}), encoding="utf-8")
    orch._modify_mode = True
    orch._deterministic_gap_tasks()
    orch._save_recipe("rename a field", elapsed=1.0)
    recipe = json.loads((tmp_path / ".besser_recipe.json").read_text(encoding="utf-8"))
    assert RULE_ITEM not in [task["text"] for task in recipe["tasks"]]
    assert recipe["settled_checklist_items"] == [RULE_ITEM]
    assert RULE_ITEM not in [task["text"] for task in orch._deterministic_gap_tasks() if isinstance(task, dict)]
