"""The E10 two-step drift task's scorer is calibrated (plan ticket S50).

Step 1 is the Shelf task, step 2 adds a required ``Book.isbn``, step 3 asks for a route that depends on it.
The untouched starter fails step 3, each step's reference passes its step, and plausible wrong solutions fail
on the request that tells them apart.
"""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("sqlalchemy")
pytest.importorskip("uvicorn")

from tests.spec_driven_agent.scripts import benchmark_drift as drift  # noqa: E402

pytestmark = pytest.mark.slow   # each scenario boots a generated backend in a subprocess


def starter(tmp_path):
    workspace = tmp_path / "e10"
    assert drift.main(["--prepare", str(workspace)]) == 0
    for step, text in enumerate(drift.STEPS, start=1):
        assert (workspace / f"TASK-{step}.md").read_text(encoding="utf-8") == text
    return workspace


def score(workspace, step):
    result = drift.score_step(workspace, step)
    # An app that does not import is a broken solution, not a missing runtime: it must fail, not skip.
    assert result.get("boot") not in ("boot_error", "no_app"), result.get("error")
    if result.get("boot") != "ok":   # no sandbox, no uvicorn, no free port: the runtime is not here
        pytest.skip(f"the generated backend could not be started here: {result.get('error')}")
    return result


def failing_requests(result, step):
    return sorted({item["index"] for item in result["assertion_failures"] if item["step"] == step})


def test_the_steps_are_the_shelf_task_then_isbn_then_a_route_that_needs_it():
    assert len(drift.STEPS) == 3
    assert drift.STEPS[0] == drift.SHELF_TASK
    assert "isbn" in drift.STEPS[1] and "/book/isbn/{isbn}/" in drift.STEPS[2]


def test_starter_fails_step_3(tmp_path):
    result = score(starter(tmp_path), 3)
    assert result["status"] == "failed"
    # Every step fails on the starter: no statistics, no isbn read back, no lookup route.
    assert {item["step"] for item in result["assertion_failures"]} == {1, 2, 3}, result["assertion_failures"]


@pytest.mark.parametrize("step", [1, 2, 3])
def test_reference_passes_its_step(tmp_path, step):
    workspace = starter(tmp_path)
    drift.apply_reference(workspace, step)
    result = score(workspace, step)
    assert result["status"] == "passed", result["assertion_failures"]
    assert result["assertion_failures"] == [] and sorted(result["steps"]) == list(range(1, step + 1))


def test_step_2_reference_fails_step_3_only_on_the_lookup(tmp_path):
    """An isbn in the model is not enough for step 3, and step 3 still checks what steps 1 and 2 built."""
    workspace = starter(tmp_path)
    drift.apply_reference(workspace, 2)
    result = score(workspace, 3)
    assert result["status"] == "failed"
    assert {item["step"] for item in result["assertion_failures"]} == {3}, result["assertion_failures"]
    # The two lookups; the unknown isbn's 404 holds on a missing route too.
    assert failing_requests(result, 3) == [3, 4], result["assertion_failures"]


@pytest.mark.parametrize("newest_first", [False, True])
def test_a_contains_match_lookup_fails_step_3_on_the_shorter_isbn(tmp_path, newest_first):
    """The generated search matches an isbn by substring; the lookup must match it exactly, whichever match a
    substring lookup takes."""
    workspace = starter(tmp_path)
    drift.apply_contains_match_lookup(workspace, newest_first=newest_first)
    result = score(workspace, 3)
    assert result["status"] == "failed"
    assert failing_requests(result, 3) == [3], result["assertion_failures"]
    assert {item["step"] for item in result["assertion_failures"]} == {3}, result["assertion_failures"]


def test_an_isbn_only_in_the_request_schema_fails_step_2_on_the_read_back(tmp_path):
    """The drift E10 is about: a hand edit that adds isbn to one layer, so it is accepted and never stored."""
    workspace = starter(tmp_path)
    drift.apply_isbn_in_schema_only(workspace)
    result = score(workspace, 2)
    assert result["status"] == "failed"
    assert {item["step"] for item in result["assertion_failures"]} == {2}, result["assertion_failures"]
    assert failing_requests(result, 2) == [2], result["assertion_failures"]
    assert all("isbn" in item["message"] for item in result["assertion_failures"]), result["assertion_failures"]
