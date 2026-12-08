"""A checklist item closes on a passing check or on the model's own word, never on bookkeeping.

An item nothing closed is "not confirmed": a warning in the verification
report, never a blocker or part of the blocker count. Its warning says whether
the files it names were edited, which is a fact about the run, not proof that
the item is done. Only an item whose deterministic check runs and fails stays a
blocker. A harness item that no other check covers says so when the model
closes it on its word.
"""

import pytest

import besser.spec_driven_agent.pipeline.orchestrator as orchestrator_module
import besser.spec_driven_agent.pipeline.requirement_checks as requirement_checks_module
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from besser.spec_driven_agent.validation.issues import (
    ValidationIssue, _classify_issue, _hard_blockers, is_completion_issue, unresolved_defects,
)
from besser.spec_driven_agent.validation.user_wording import user_sentence
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    build_verification_report,
)

ROUTER = "backend/routers/order.py"
SERVICE = "backend/services/totals.py"
ROUTER_SOURCE = (
    "from fastapi import APIRouter\n\nrouter = APIRouter()\n\n\n"
    '@router.get("/order/")\ndef list_orders():\n    return []\n'
)


class _Block:
    def __init__(self, name, tool_input):
        self.type = "tool_use"
        self.name = name
        self.input = tool_input
        self.id = "b1"


@pytest.fixture
def orchestrator(simple_library_book_model, tmp_path):
    class Client:
        model = "mock-model"
        usage = UsageTracker("mock-model")

        def chat(self, **kwargs):
            raise AssertionError("no LLM call expected")

    (tmp_path / "backend" / "routers").mkdir(parents=True)
    (tmp_path / ROUTER).write_text(ROUTER_SOURCE, encoding="utf-8")
    return LLMOrchestrator(
        llm_client=Client(), domain_model=simple_library_book_model,
        output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False,
    )


def _run(orchestrator, tool, **tool_input):
    return orchestrator._execute_single_tool(_Block(tool, tool_input), turn=1)


def _read_and_edit(orchestrator, path, old, new):
    _run(orchestrator, "read_file", path=path)
    return _run(orchestrator, "modify_file", path=path, old_text=old, new_text=new)


def _task(orchestrator, text):
    return next(t for t in orchestrator.executor.task_snapshot() if t["text"] == text)


def _task_findings(orchestrator):
    return [_classify_issue(message) for message in orchestrator._collect_task_issues()]


TWO_FILES = f"Add an order total to {ROUTER} computed by {SERVICE}"


def test_an_edit_to_the_named_file_does_not_close_the_item(orchestrator):
    """One comment in a shared router file closed every item naming that file."""
    other = f"Paginate the order list in {ROUTER}"
    orchestrator.executor.set_tasks([TWO_FILES, other])

    result = _read_and_edit(orchestrator, ROUTER, "    return []", "    return []  # reviewed")
    _run(orchestrator, "write_file", path=SERVICE, content="def total(order):\n    return 0\n")

    assert "checklist_closed" not in result["content"]
    assert len(orchestrator.executor.open_tasks()) == 2
    findings = _task_findings(orchestrator)
    assert [f.severity for f in findings] == ["warning", "warning"]
    assert "Every file it names was edited" in findings[0].message


def test_the_warning_says_which_named_files_were_not_touched(orchestrator, tmp_path):
    (tmp_path / "backend" / "services").mkdir()
    (tmp_path / SERVICE).write_text("def total(order):\n    return 0\n", encoding="utf-8")
    orchestrator.executor.set_tasks([TWO_FILES, "Make the order list easier to scan"])
    _read_and_edit(orchestrator, ROUTER, "    return []", "    return [{'total': 0}]")

    partial, no_files = _task_findings(orchestrator)

    assert f"Edited: {ROUTER}; not touched: {SERVICE}." in partial.message
    assert "edited" not in no_files.message.lower() and "touched" not in no_files.message
    assert all(f.severity == "warning" and not is_completion_issue(f) for f in (partial, no_files))
    assert user_sentence(partial.message).endswith("(some of its files were edited)")


def test_a_named_path_that_is_no_workspace_file_is_said_to_be_absent(orchestrator):
    """The modeled-rule item names ``routers/<class>.py``; the scaffold's file is under ``backend/``."""
    orchestrator.executor.set_tasks(["Enforce the rule in the create endpoint of routers/order.py"])

    [finding] = _task_findings(orchestrator)

    assert "No workspace file is at routers/order.py." in finding.message
    assert "touched" not in finding.message


def test_an_identical_rewrite_is_not_an_edit(orchestrator):
    orchestrator.executor.set_tasks([f"Paginate {ROUTER}"])
    _run(orchestrator, "read_file", path=ROUTER)
    _run(orchestrator, "write_file", path=ROUTER, content=ROUTER_SOURCE)

    [finding] = _task_findings(orchestrator)
    assert "written" not in _task(orchestrator, f"Paginate {ROUTER}")
    assert "The files it names were not touched" in finding.message


def test_a_refused_or_failed_write_is_not_an_edit(orchestrator):
    orchestrator.executor.set_tasks([f"Add an order total to {ROUTER}"])

    _run(orchestrator, "read_file", path=ROUTER)
    refused = _run(orchestrator, "modify_file", path=ROUTER, old_text="text that is not there",
                   new_text="x")
    failed = _run(orchestrator, "write_file", path="../outside.py", content="x = 1\n")

    assert '"error"' in refused["content"] and '"error"' in failed["content"]
    assert "written" not in _task(orchestrator, f"Add an order total to {ROUTER}")


def test_an_edit_before_the_item_existed_is_not_counted(orchestrator):
    _read_and_edit(orchestrator, ROUTER, "    return []", "    return [{'total': 0}]")
    orchestrator.executor.execute_typed("task_list", {"action": "add", "text": f"Paginate {ROUTER}"})
    assert "written" not in _task(orchestrator, f"Paginate {ROUTER}")

    _read_and_edit(orchestrator, ROUTER, "[{'total': 0}]", "[{'total': 0, 'page': 1}]")
    assert _task(orchestrator, f"Paginate {ROUTER}")["written"] == [ROUTER]
    assert not _task(orchestrator, f"Paginate {ROUTER}")["done"]


def test_an_edit_a_rollback_discarded_is_forgotten(orchestrator):
    orchestrator.executor.set_tasks([TWO_FILES])
    _read_and_edit(orchestrator, ROUTER, "    return []", "    return [{'total': 0}]")
    assert orchestrator._create_snapshot()
    _run(orchestrator, "write_file", path=SERVICE, content="def total(order):\n    return 0\n")
    assert _task(orchestrator, TWO_FILES)["written"] == [ROUTER, SERVICE]

    assert orchestrator._restore_snapshot()

    assert _task(orchestrator, TWO_FILES)["written"] == [ROUTER]


def test_a_model_close_needs_no_evidence_quotes(orchestrator):
    orchestrator.executor.set_tasks(["Make the order list easier to scan"])
    task_id = _task(orchestrator, "Make the order list easier to scan")["id"]

    result = orchestrator.executor.execute_typed("task_list", {"action": "done", "id": task_id})

    assert result.status == "ok" and result.payload["done_ids"] == [task_id]
    assert orchestrator.executor.open_tasks() == []
    # Closed on its word: no check confirmed it, so it is listed, never a blocker.
    [finding] = _task_findings(orchestrator)
    assert finding.severity == "warning" and "closed with no check" in finding.message


def test_a_word_close_of_an_item_nothing_else_checks_is_reported(orchestrator):
    """A modeled rule the generators could not enforce: only this item holds it."""
    rule = "Enforce the modeled rule 'positivePages' of Book"
    orchestrator.executor.set_tasks([{"text": rule, "unchecked": True}, "Make the order list easier to scan"])
    orchestrator.executor.execute_typed("task_list", {"action": "done", "ids": [1, 2]})

    finding, word_only = _task_findings(orchestrator)

    assert word_only.message.startswith("task unverified: 1 checklist item was closed with no check: 2.")
    assert finding.severity == "warning"
    assert finding.message.startswith("task unverified: task 1 was closed by the agent, not checked:")
    assert user_sentence(finding.message) == ("A planned change could not be confirmed as done: "
                                              f"{rule} (the agent marked it done)")


def test_the_mark_survives_a_resume_and_an_old_checkpoint_has_none(orchestrator):
    orchestrator.executor.set_tasks([{"text": "Compute the derived total", "unchecked": True}])
    orchestrator.executor.execute_typed("task_list", {"action": "done", "id": 1})
    snapshot = orchestrator.executor.task_snapshot()
    assert snapshot[0]["unchecked"] is True

    orchestrator.executor.restore_tasks(snapshot)
    [finding] = _task_findings(orchestrator)
    assert finding.message.startswith("task unverified: task 1 was closed by the agent, not checked:")
    orchestrator.executor.restore_tasks([{k: v for k, v in snapshot[0].items() if k != "unchecked"}])
    [finding] = _task_findings(orchestrator)
    assert finding.message.startswith("task unverified: 1 checklist item was closed with no check")


def test_the_rule_and_derived_attribute_items_are_seeded_unchecked(orchestrator, monkeypatch):
    monkeypatch.setattr(orchestrator, "_unenforced_rule_tasks", lambda: ["rule item"])
    orchestrator._generator_used = "generate_fastapi_backend"
    monkeypatch.setattr(requirement_checks_module, "derived_attribute_tasks", lambda model: ["derived item"])

    seeded = {t["text"]: t.get("unchecked") for t in orchestrator._deterministic_gap_tasks()
              if isinstance(t, dict) and t["text"].endswith("item")}

    assert seeded == {"rule item": True, "derived item": True}


def test_the_derived_enum_initial_state_item_is_seeded_unchecked(orchestrator, monkeypatch):
    """The planner list carries it as text; Phase 2 marks it when it seeds the checklist."""
    enum_item = "Order.status is a derived, required Status attribute with no default"
    monkeypatch.setattr(orchestrator_module, "_note_derived_enum_initial_state", lambda model, request: [enum_item])
    monkeypatch.setattr(orchestrator_module, "analyze_gaps_via_llm", lambda **kwargs: [enum_item, "planner item"])
    orchestrator._generator_used = "generate_fastapi_backend"
    monkeypatch.setattr(orchestrator.client, "chat", lambda **kwargs: {
        "stop_reason": "end_turn", "content": [{"type": "text", "text": "done"}]}, raising=False)

    orchestrator._run_phase2("Build the order API.", extra_issues=[])

    marks = {t["text"]: t.get("unchecked", False) for t in orchestrator.executor.task_snapshot()}
    assert marks[enum_item] is True and marks["planner item"] is False


def test_an_item_whose_check_fails_stays_a_blocker(orchestrator):
    orchestrator.executor.set_tasks([{"text": "Implement cancel", "verify": lambda: False},
                                     {"text": "Implement close", "verify": lambda: True}])

    findings = _task_findings(orchestrator)

    assert [f.message.split(":")[0] for f in findings] == ["task incomplete"]
    assert findings[0].severity == "blocker"
    assert _task(orchestrator, "Implement close")["done"] is True


ACTION = ("backend/routers/order.py", "execute_order_cancel", "POST", "/order/{order_id}/methods/cancel/")
ACTION_CONTRACT = (f"action contract: {ACTION[0]} line 12: {ACTION[2]} {ACTION[3]} ({ACTION[1]}): "
                   "HTTP 501 placeholder. Implement this route and prove it with test_api.")


def test_an_action_stub_is_reported_once(orchestrator, monkeypatch):
    orchestrator.executor.set_tasks([{"text": "Implement POST cancel", "verify": lambda: False,
                                      "_action_contract": ACTION}])

    monkeypatch.setattr(requirement_checks_module, "action_implementation_issues", lambda *a: [ACTION_CONTRACT])
    assert _task_findings(orchestrator) == []
    monkeypatch.setattr(requirement_checks_module, "action_implementation_issues", lambda *a: [])
    assert [f.message.split(":")[0] for f in _task_findings(orchestrator)] == ["task incomplete"]


def test_a_failing_check_is_a_defect_but_not_a_hard_blocker():
    incomplete = ValidationIssue("blocker", "task incomplete: task 3 is not done: Add GET /stats. Its check fails.")
    assert unresolved_defects([incomplete]) == [incomplete]
    assert _hard_blockers([incomplete]) == []


def test_a_blocked_item_is_reported_not_repaired(orchestrator):
    orchestrator.executor.set_tasks(["Send a reminder email"])
    orchestrator.executor.execute_typed("task_list", {"action": "blocked", "id": 1, "reason": "no mail server"})

    [finding] = _task_findings(orchestrator)

    assert finding.severity == "warning" and "no mail server" in finding.message


def test_the_user_reads_both_states_and_only_the_known_gap_is_unenforced():
    not_confirmed = "task unverified: task 2 was not confirmed: Show open orders. Nothing settled it."
    not_done = "task incomplete: task 3 is not done: Add the requested endpoint GET /stats. Its check fails."
    report = build_verification_report({"validation_issues": [
        {"severity": "warning", "message": not_confirmed},
        {"severity": "blocker", "message": not_done},
    ]})

    assert user_sentence(not_confirmed) == "A planned change could not be confirmed as done: Show open orders"
    assert user_sentence(not_done) == ("A planned change is not done: Add the requested endpoint GET /stats")
    assert [i.what for i in report.notVerified if "planned change" in i.what] == [user_sentence(not_confirmed)]
    assert [i.what for i in report.shippedUnenforced] == [user_sentence(not_done)]


STUB_METHODS = "".join(f'''
@router.post("/order/{{order_id}}/methods/{action}/")
async def execute_order_{action}(order_id: int):
    raise HTTPException(status_code=501)
''' for action in ("cancel", "remove"))


def _passed_scenario(orchestrator, *paths):
    orchestrator._api_scenarios["named:flow"] = {
        "scenario": {}, "scenario_id": "flow", "revision": orchestrator._workspace_revision(),
        "report": {"status": "passed", "backend": "backend", "responses": [
            {"method": "POST", "path": path, "status": 200, "json": {"id": 1}} for path in paths]},
    }


def test_an_action_item_is_verified_only_by_a_test_that_called_its_route(orchestrator, tmp_path):
    """Live run (new_year_resolution_tracker, 8.10.1): every action item read "done,
    verified" with attempts 0 once its handler was no longer a 501 stub. Each item asks
    for a test_api scenario; no request ever reached POST .../methods/remove/, whose
    handler deleted nothing."""
    methods = tmp_path / "backend" / "routers" / "order_methods.py"
    methods.write_text(STUB_METHODS, encoding="utf-8")
    seeded = [task for task in orchestrator._deterministic_gap_tasks()
              if isinstance(task, dict) and task.get("_action_contract")]
    orchestrator.executor.set_tasks(seeded)
    assert orchestrator.executor.autoclose_verified_tasks() == []

    methods.write_text(STUB_METHODS.replace("raise HTTPException(status_code=501)", "return {}"), encoding="utf-8")
    assert len(orchestrator.executor.autoclose_verified_tasks()) == 2
    _passed_scenario(orchestrator, "/order/7/methods/cancel/")

    [finding] = _task_findings(orchestrator)

    cancel, remove = orchestrator.executor.task_snapshot()
    assert cancel["done"] and cancel["verification"] == "verified"
    assert remove["done"] and remove["verification"] == "unverified"
    assert finding.severity == "warning"
    assert finding.message.startswith("task unverified: task 2 was implemented, not tested: Implement POST")
    assert "No passing test_api scenario called POST /order/{order_id}/methods/remove/" in finding.message
    assert user_sentence(finding.message).endswith("(implemented; no test called it)")

    _passed_scenario(orchestrator, "/order/7/methods/cancel/", "/order/7/methods/remove/")
    assert _task_findings(orchestrator) == []
    assert orchestrator.executor.task_snapshot()[1]["verification"] == "verified"


def test_a_model_close_of_an_action_item_is_not_verified_without_a_test(orchestrator, tmp_path):
    methods = tmp_path / "backend" / "routers" / "order_methods.py"
    methods.write_text(STUB_METHODS, encoding="utf-8")
    seeded = [task for task in orchestrator._deterministic_gap_tasks()
              if isinstance(task, dict) and task.get("_action_contract")]
    orchestrator.executor.set_tasks(seeded)
    methods.write_text(STUB_METHODS.replace("raise HTTPException(status_code=501)", "return {}"), encoding="utf-8")

    result = orchestrator.executor.execute_typed("task_list", {"action": "done", "ids": [1, 2]})

    assert result.payload["done_ids"] == [1, 2] and result.payload["unverified_ids"] == [1, 2]
    orchestrator.executor.restore_tasks(orchestrator.executor.task_snapshot(), seeded)  # a resume keeps the rule
    assert len(_task_findings(orchestrator)) == 2


def test_items_closed_on_the_agents_word_alone_are_listed_once_as_not_confirmed(orchestrator):
    """Planner items the agent closed without any check (one it deliberately left undone among them)
    were not reported: only the seeded rule and derived items were."""
    orchestrator.executor.set_tasks(["Enforce the minimum in the create handler", "Show totals on the list",
                                     {"text": "Add GET /order/", "verify": lambda: True},
                                     "Rename the page title"])
    orchestrator.executor.execute_typed("task_list", {"done": [1, 2, 3]})
    orchestrator.executor.execute_typed("task_list", {"drop": [{"id": 4, "reason": "not asked"}]})

    [finding] = _task_findings(orchestrator)

    assert finding.severity == "warning" and not is_completion_issue(finding)
    assert finding.message.startswith("task unverified: 2 checklist items were closed with no check: 1, 2.")
    assert user_sentence(finding.message) == ("2 planned changes were marked done and confirmed by no check "
                                              "(items 1, 2).")
    # Never merged into the count of single items not confirmed, which would hide those.
    from besser.spec_driven_agent.validation.user_wording import user_finding
    assert user_finding(finding.message).group == ""


def test_items_the_agent_added_are_not_counted_as_planned_changes(orchestrator):
    """The model re-added the planned items in its own words and closed all of them with no check:
    the report counted twice as many unconfirmed planned changes as had been planned."""
    orchestrator.executor.set_tasks(["Show totals on the list", "Rename the page title"])
    orchestrator.executor.execute_typed("task_list", {"add": ["Totals on list", "Page title"]})
    orchestrator.executor.execute_typed("task_list", {"done": [1, 2, 3, 4]})

    planned, added = _task_findings(orchestrator)

    assert planned.message.startswith("task unverified: 2 checklist items were closed with no check: 1, 2.")
    assert user_sentence(planned.message) == ("2 planned changes were marked done and confirmed by no check "
                                              "(items 1, 2).")
    assert added.severity == "warning" and not is_completion_issue(added)
    assert added.message.startswith(
        "task unverified: 2 checklist items the agent added were closed with no check: 3, 4.")
    assert user_sentence(added.message) == ("2 items the agent added to its own checklist were marked done and "
                                            "confirmed by no check (items 3, 4).")


def test_an_added_item_stays_the_agents_across_a_resume(orchestrator):
    orchestrator.executor.set_tasks(["Show totals on the list"])
    orchestrator.executor.execute_typed("task_list", {"add": ["Totals on list"], "done": [1]})
    orchestrator.executor.execute_typed("task_list", {"done": [2]})

    orchestrator.executor.restore_tasks(orchestrator.executor.task_snapshot())

    planned, added = _task_findings(orchestrator)
    assert planned.message.startswith("task unverified: 1 checklist item was closed with no check: 1.")
    assert added.message.startswith(
        "task unverified: 1 checklist item the agent added was closed with no check: 2.")
