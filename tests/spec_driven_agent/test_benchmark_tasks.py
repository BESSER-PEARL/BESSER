"""The comparison tasks' scorers are calibrated: the untouched starter fails, a reference solution passes."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("sqlalchemy")
pytest.importorskip("uvicorn")

from tests.spec_driven_agent.scripts import benchmark_shelf as bench  # noqa: E402
from tests.spec_driven_agent.scripts.benchmark_clinic import apply_reference  # noqa: E402

pytestmark = pytest.mark.slow   # each scorer boots a generated backend in a subprocess


def starter(tmp_path, task):
    workspace = tmp_path / task
    assert bench.main(["--prepare", str(workspace), "--task", task]) == 0
    assert (workspace / "TASK.md").read_text(encoding="utf-8") == bench.BENCH_TASKS[task].text
    return workspace


def score(workspace, task):
    result = bench.BENCH_TASKS[task].score(workspace)
    if result.get("boot") != "ok":   # no sandbox, no uvicorn, no free port: the runtime is not here
        pytest.skip(f"the generated backend could not be started here: {result.get('error')}")
    return result


def test_shelf_starter_fails(tmp_path):
    result = score(starter(tmp_path, "shelf"), "shelf")
    assert result["status"] == "failed" and result["assertion_failures"]


def test_clinic_starter_fails_and_reference_passes(tmp_path):
    workspace = starter(tmp_path, "clinic")
    before = score(workspace, "clinic")
    assert before["status"] == "failed"
    messages = " | ".join(item["message"] for item in before["assertion_failures"])
    # The three requirements each fail on their own, not through a boot problem.
    assert "overlap starting inside" in messages and "`date` query parameter" in messages and "cancel:" in messages
    # What the starter already does right is not reported: adjacent and cancelled-slot appointments are accepted.
    assert "adjacent" not in messages and "on a cancelled one" not in messages

    apply_reference(workspace)
    after = score(workspace, "clinic")
    assert after["status"] == "passed", after["assertion_failures"]
    assert after["assertion_failures"] == []


def test_clinic_scorer_catches_partial_solutions(tmp_path):
    """An overlap rule that also blocks adjacent or cancelled slots must fail, not pass."""
    workspace = starter(tmp_path, "clinic")
    apply_reference(workspace)
    router = workspace / "backend" / "routers" / "appointment.py"
    text = router.read_text(encoding="utf-8")
    broken = text.replace("start < _end(other.start, other.durationMinutes) and other.start < _end(start, minutes)",
                          "start <= _end(other.start, other.durationMinutes) and other.start <= _end(start, minutes)")
    assert broken != text
    router.write_text(broken, encoding="utf-8")
    result = score(workspace, "clinic")
    assert result["status"] == "failed"
    assert any("adjacent" in item["message"] for item in result["assertion_failures"])
