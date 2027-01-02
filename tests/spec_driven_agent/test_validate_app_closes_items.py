"""``validate_app(done=[...])`` closes the named checklist items on the check it just ran.

It is ``task_list(done=[...])`` without the extra call: an item whose own check fails is refused, and
one without a check of its own is refused while ``validate_app`` reports a blocker.
"""

import pytest

from tests.spec_driven_agent.test_checked_task_close import _close, _edit, _run, _verification, _word_only
from tests.spec_driven_agent.test_checked_task_close import orchestrator  # noqa: F401  (fixture)

ITEM = "Make the order list easier to scan"
RED = {"verified": False, "blocker_count": 1, "issues": ["ruff: broken"]}


def _status(orchestrator):  # noqa: F811
    return {task["id"]: task["done"] for task in orchestrator.executor.task_snapshot()}


def test_a_passing_check_closes_the_named_items_as_verified(orchestrator):  # noqa: F811
    orchestrator.executor.set_tasks([ITEM, {"text": "Checked", "verify": lambda: True}, "Another"])
    _edit(orchestrator)
    result = _run(orchestrator, "validate_app", done=[1, 2])

    assert result["done"]["verified_ids"] == [1, 2] and "refused" not in result["done"]
    assert _status(orchestrator) == {1: True, 2: True, 3: False}
    assert [item["id"] for item in result["open_items"]] == [3]
    assert _verification(orchestrator, ITEM) == "verified" and _word_only(orchestrator) == []


def test_an_item_is_refused_while_its_check_fails(orchestrator):  # noqa: F811
    orchestrator.executor.set_tasks([{"text": "Checked", "verify": lambda: False}, ITEM])
    result = _run(orchestrator, "validate_app", done=[1, 2])

    assert result["done"]["refused"] == [{"id": 1, "reason": "its check still fails"}]
    assert result["done"]["done_ids"] == [2]
    assert _status(orchestrator) == {1: False, 2: True}


def test_a_blocker_refuses_an_item_without_its_own_check(orchestrator):  # noqa: F811
    orchestrator.verdict = dict(RED)
    orchestrator.executor.set_tasks([ITEM, {"text": "Checked", "verify": lambda: True}])
    result = _run(orchestrator, "validate_app", done=[1, 2])

    assert result["issues"] == RED["issues"]
    assert result["done"]["refused"] == [{"id": 1, "reason": "validate_app still reports a blocker"}]
    assert _status(orchestrator) == {1: False, 2: True}, "item 2 has a check of its own, which passes"
    alone = _run(orchestrator, "validate_app", done=[1])["done"]
    assert alone["status"] == "refused" and alone["done_ids"] == []


def test_a_check_that_could_not_run_closes_the_item_as_not_verified(orchestrator):  # noqa: F811
    orchestrator.verdict = {"verified": False, "blocker_count": 0, "issues": ["not run: tsc"]}
    orchestrator.executor.set_tasks([ITEM])
    result = _run(orchestrator, "validate_app", done=[1])["done"]

    assert result["unverified_ids"] == [1] and "check_needed" not in result, "the check just ran"


@pytest.mark.parametrize("done, closed", [
    ([], None), (None, None), ([9], []), (["1"], [1]), ([1, 1], [1]), (["x"], []), ([1, "x"], [1])])
def test_odd_ids_are_answered_not_raised(orchestrator, done, closed):  # noqa: F811
    orchestrator.executor.set_tasks([ITEM])
    result = _run(orchestrator, "validate_app", done=done)

    assert result["verified"] is True
    assert result.get("done", {}).get("done_ids", [] if closed == [] else None) == closed


def test_task_list_still_closes_items_after_the_check(orchestrator):  # noqa: F811
    orchestrator.executor.set_tasks([ITEM])
    assert "done" not in _run(orchestrator, "validate_app")
    assert _close(orchestrator, 1)["verified_ids"] == [1]
