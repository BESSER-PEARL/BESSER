"""A checklist item the agent closed is credited by its own passing check of the source it closed.

Live evidence (J4): every one of the 12 Clinic rows on Sonnet at ``1cc9eca49``, ``91a53844d`` and
``a51ba2684`` (``harness-out/live/kept-e0``, ``kept-b3``, ``kept-b4``) ended with ``task unverified: N
checklist items were closed with no check ... No check showed their work.``, although each agent
edited, ran a passing ``test_api`` workflow and a ``validate_app`` with ``verified: true`` after its last
edit, then closed the items: nothing tied those checks to the items. An item closed on the model's
word is now verified by a passing ``validate_app`` or ``test_api`` that ran on the source it was closed
on, or later. An item closed after its source changed since the last passing check is still reported,
and the close's result asks once for the check.
"""

import pytest

from besser.spec_driven_agent.execution import shell_session
from besser.spec_driven_agent.execution.sandbox import SandboxedCommand
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.providers.llm_client import UsageTracker
from tests.spec_driven_agent.scripted_rig import ScriptedAgent, run_scripted

ROUTER = "backend/routers/order.py"
ROUTER_SOURCE = (
    "from fastapi import APIRouter\n\nrouter = APIRouter()\n\n\n"
    '@router.get("/order/")\ndef list_orders():\n    return []\n'
)
ITEM = "Make the order list easier to scan"
WORD_ONLY = "closed with no check"
PASSED = {"verified": True, "blocker_count": 0, "issues": []}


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
    orchestrator = LLMOrchestrator(
        llm_client=Client(), domain_model=simple_library_book_model,
        output_dir=str(tmp_path), enable_checkpointing=False, enable_tracing=False,
    )
    # The checks' verdicts are scripted; which source they ran on is the real workspace revision.
    orchestrator.verdict = dict(PASSED)
    orchestrator.executor.app_validator = lambda: dict(orchestrator.verdict)
    orchestrator.workflow = {"status": "passed", "boot": "ok", "responses": []}
    orchestrator.executor.api_tester = lambda args: dict(orchestrator.workflow)
    return orchestrator


def _run(orchestrator, tool, **tool_input):
    return orchestrator.executor.execute_typed(tool, tool_input).payload


def _edit(orchestrator):
    _run(orchestrator, "read_file", path=ROUTER)
    assert "error" not in _run(orchestrator, "modify_file", path=ROUTER, old_text="    return []",
                               new_text="    return []  # sorted by date")


def _close(orchestrator, *ids):
    """``task_list(done=ids)``; its ``done`` verb's own result."""
    return _run(orchestrator, "task_list", done=list(ids))["results"]["done"]


def _word_only(orchestrator):
    return [issue for issue in orchestrator._collect_task_issues() if WORD_ONLY in issue]


def _verification(orchestrator, text=ITEM):
    return next(t for t in orchestrator.executor.task_snapshot() if t["text"] == text)["verification"]


def test_a_close_after_a_passing_validate_app_on_the_same_source_is_checked(orchestrator):
    """The live order: edit, validate_app (verified), then task_list done."""
    orchestrator.executor.set_tasks([ITEM])
    _edit(orchestrator)
    _run(orchestrator, "validate_app")

    result = _close(orchestrator, 1)

    assert result["verified_ids"] == [1] and "check_needed" not in result
    assert _verification(orchestrator) == "verified"
    assert _word_only(orchestrator) == []


def test_a_passing_test_api_workflow_checks_the_close_too(orchestrator):
    orchestrator.executor.set_tasks([ITEM])
    _edit(orchestrator)
    _run(orchestrator, "test_api", scenario_id="orders", requests=[{"method": "GET", "path": "/order/"}])
    _close(orchestrator, 1)

    assert _word_only(orchestrator) == []


def test_a_close_with_no_check_since_the_last_edit_keeps_the_finding_and_asks_once(orchestrator):
    orchestrator.executor.set_tasks([ITEM, "Show the order count"])
    _run(orchestrator, "validate_app")          # passes, but before the edit
    _edit(orchestrator)

    first = _close(orchestrator, 1)
    again = _close(orchestrator, 1)

    assert first["unverified_ids"] == [1]
    assert "validate_app" in first["check_needed"] and "1" in first["check_needed"]
    assert "check_needed" not in again, "an item already closed is not asked about again"
    assert _verification(orchestrator) == "unverified"
    [finding] = _word_only(orchestrator)
    assert finding.startswith("task unverified: 1 checklist item was closed with no check: 1.")


def test_a_passing_check_after_the_close_credits_it(orchestrator):
    """Asked for the check, the agent runs it: the source it closed the item on passes."""
    orchestrator.executor.set_tasks([ITEM])
    _edit(orchestrator)
    _close(orchestrator, 1)
    assert _word_only(orchestrator)

    _run(orchestrator, "validate_app")

    assert _verification(orchestrator) == "verified"
    assert _word_only(orchestrator) == []


def test_a_failing_or_unconfirmed_check_credits_nothing(orchestrator):
    orchestrator.executor.set_tasks([ITEM])
    _edit(orchestrator)
    orchestrator.verdict = {"verified": False, "blocker_count": 1, "issues": ["runtime: create returned 500"]}
    _run(orchestrator, "validate_app")
    orchestrator.verdict = {"verified": False, "blocker_count": 0, "issues": ["validation unverified: no sandbox"]}
    _run(orchestrator, "validate_app")
    orchestrator.workflow = {"status": "failed", "boot": "ok", "responses": []}
    _run(orchestrator, "test_api", scenario_id="orders", requests=[{"method": "GET", "path": "/order/"}])

    _close(orchestrator, 1)

    assert _verification(orchestrator) == "unverified"
    assert len(_word_only(orchestrator)) == 1


def test_an_item_with_its_own_check_is_not_credited_by_the_app_check(orchestrator):
    """A seeded rule item needs its own evidence (a refusal a workflow saw), not a clean app."""
    rule = "Enforce the modeled rule 'positivePages' of Book"
    orchestrator.executor.set_tasks([{"text": rule, "unchecked": True}, ITEM])
    _run(orchestrator, "validate_app")
    _close(orchestrator, 1, 2)

    issues = orchestrator._collect_task_issues()

    assert [issue for issue in issues if issue.startswith("task unverified: task 1 was closed by the agent")]
    assert not [issue for issue in issues if WORD_ONLY in issue]


# ----------------------------------------------------------------------
# A whole scripted run: the real orchestrator, Phase 2 and Phase 3, the real validate_app
# ----------------------------------------------------------------------

TASKS = ["Add a GET /book/stats/ endpoint returning the total page count of all books",
         "Document the stats endpoint in the API guide"]
BOOK_ROUTER = "backend/routers/book.py"
SEARCH_ROUTE = '@router.get("/book/search/", response_model=None, tags=["Book"])'
STATS_ROUTE = (
    '@router.get("/book/stats/", response_model=None, tags=["Book"])\n'
    "def book_stats(database: Session = Depends(get_db)) -> dict:\n"
    '    return {"pages": sum(book.pages or 0 for book in database.query(Book).all())}\n\n\n'
)


def _close_all(agent: ScriptedAgent):
    return ("task_list", {"done": [t["id"] for t in agent.orchestrator.executor.task_snapshot()
                                   if t["text"] in TASKS]})


def _script(check: bool) -> list:
    return [("read_file", {"path": BOOK_ROUTER}),
            ("modify_file", {"path": BOOK_ROUTER, "old_text": SEARCH_ROUTE, "new_text": STATS_ROUTE + SEARCH_ROUTE}),
            *([("validate_app", {})] if check else []),
            _close_all]


@pytest.mark.parametrize("check", [True, False], ids=["checks-its-work", "no-check"])
def test_a_scripted_run_ends_without_the_warning_only_when_it_checked_its_work(tmp_path, monkeypatch, check):
    # The boot-and-create probe is a subprocess per validation; nothing here depends on it.
    monkeypatch.setattr(LLMOrchestrator, "_runtime_probe_issues", lambda self: [])
    agent = ScriptedAgent(str(tmp_path), _script(check), TASKS)

    orchestrator = run_scripted(tmp_path, agent, max_turns=8)

    sent = [tool for batch in agent.sent["phase2"] for tool, _ in batch]
    assert sent.count("validate_app") == (1 if check else 0) and "task_list" in sent
    assert orchestrator.executor.open_tasks() == []
    warnings = [issue.message for issue in orchestrator._validation_issues if WORD_ONLY in issue.message]
    if check:
        assert warnings == []
    else:
        [warning] = warnings
        assert warning.startswith("task unverified: 2 checklist items were closed with no check:")


def test_a_check_of_a_tree_the_run_discarded_credits_nothing(orchestrator):
    """A Phase 3 attempt's passing check ran on edits a rollback then discarded: the tree that ships
    was never checked, so the item closed on it stays reported."""
    orchestrator.executor.set_tasks([ITEM])
    _edit(orchestrator)
    _close(orchestrator, 1)
    assert orchestrator._create_snapshot()
    _run(orchestrator, "modify_file", path=ROUTER, old_text="# sorted by date", new_text="# sorted by date, newest first")
    _run(orchestrator, "validate_app")
    assert _verification(orchestrator) == "verified"

    assert orchestrator._restore_snapshot()

    assert _verification(orchestrator) == "unverified"
    assert len(_word_only(orchestrator)) == 1


def test_an_edit_after_the_credit_takes_it_back_until_a_check_passes_again(orchestrator):
    """Found in review: the item stayed verified after a later modify_file, so the tree that ships
    was edited after its last passing check and the finding was gone."""
    orchestrator.executor.set_tasks([ITEM])
    _edit(orchestrator)
    _run(orchestrator, "validate_app")
    _close(orchestrator, 1)
    assert _verification(orchestrator) == "verified"

    _run(orchestrator, "modify_file", path=ROUTER, old_text="# sorted by date", new_text="# sorted by date, newest first")

    assert _verification(orchestrator) == "unverified"
    assert len(_word_only(orchestrator)) == 1

    _run(orchestrator, "validate_app")

    assert _verification(orchestrator) == "verified"
    assert _word_only(orchestrator) == []


def test_a_command_that_edits_the_source_after_the_credit_takes_it_back(orchestrator, monkeypatch):
    """run_command edits the source as write_file does."""
    monkeypatch.setattr(shell_session, "sandboxed_command",
                        lambda argv, **_: SandboxedCommand(argv, False, "unconfined-platform"))
    orchestrator.executor.allow_shell = True
    orchestrator.executor.set_tasks([ITEM])
    _edit(orchestrator)
    _run(orchestrator, "validate_app")
    _close(orchestrator, 1)

    assert _run(orchestrator, "run_command", command=f"echo '# changed by a command' >> {ROUTER}")["exit_code"] == 0

    assert _verification(orchestrator) == "unverified"
    assert len(_word_only(orchestrator)) == 1


def test_a_credit_restored_from_a_checkpoint_holds_only_on_the_source_it_was_checked_on(orchestrator):
    """A resumed run has no record of which sources passed: the credit carries its own."""
    orchestrator.executor.set_tasks([ITEM])
    _edit(orchestrator)
    _run(orchestrator, "validate_app")
    _close(orchestrator, 1)
    snapshot = orchestrator.executor.task_snapshot()
    orchestrator.executor._passed_check_revisions.clear()  # a new process
    orchestrator.executor.restore_tasks(snapshot)

    assert _word_only(orchestrator) == []

    _run(orchestrator, "modify_file", path=ROUTER, old_text="# sorted by date", new_text="# sorted by date, newest first")

    assert len(_word_only(orchestrator)) == 1


def test_an_item_closed_by_its_deletion_keeps_its_own_line_after_a_passing_check(orchestrator):
    """A blocked item the harness closed because a file it names was deleted is reported with its
    reason; a later clean app check does not show the rest of its work."""
    orchestrator.executor.set_tasks([f"Retire {ROUTER} and its list route"])
    _edit(orchestrator)
    _run(orchestrator, "task_list", blocked=[{"id": 1, "reason": "the route is still linked from the UI"}])
    assert "error" not in _run(orchestrator, "delete_file", path=ROUTER)
    assert orchestrator.executor.close_finished_blocked_tasks()

    _run(orchestrator, "validate_app")

    assert _verification(orchestrator, f"Retire {ROUTER} and its list route") == "unverified"
    assert [issue for issue in orchestrator._collect_task_issues()
            if issue.startswith("task unverified: task 1 was not confirmed") and "deleted" in issue]
