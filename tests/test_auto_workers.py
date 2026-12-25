"""``pytest -n auto`` starts as many workers as fit in memory, at most one per core."""
import pytest

from tests import conftest

GB = 1024 ** 3


def _workers(monkeypatch, cores, free):
    monkeypatch.setattr(conftest, "_free_memory", lambda: free)
    hook = conftest.pytest_xdist_auto_num_workers()
    next(hook)
    with pytest.raises(StopIteration) as answer:
        hook.send(cores)
    return answer.value.value


@pytest.mark.parametrize("cores, free, workers", [
    (4, 14 * GB, 4),    # a CI runner: one per core, as before
    (10, 15 * GB, 7),   # one suite on a laptop
    (10, 3 * GB, 1),    # the same laptop with other suites running
    (10, GB // 2, 1),
    (10, None, 10),     # not known: one per core
])
def test_the_workers_fit_in_memory(monkeypatch, cores, free, workers):
    monkeypatch.delenv("PYTEST_XDIST_AUTO_NUM_WORKERS", raising=False)
    assert _workers(monkeypatch, cores, free) == workers


def test_a_number_you_set_is_used(monkeypatch):
    monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", "10")
    assert _workers(monkeypatch, 10, GB) == 10


def test_the_free_memory_of_this_machine_is_plausible():
    free = conftest._free_memory()
    assert free is None or 0 < free < 2 ** 50
