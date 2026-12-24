"""``assert_scales_linearly`` (``conftest.py``) on a made-up clock, where the test decides which runs are slow."""

import gc
import time

import pytest


@pytest.fixture
def machine(monkeypatch):
    """``machine(seconds, every, stall)``: a ``make`` for the check, whose work takes ``seconds(size)``. Each time the
    machine did ``every`` seconds of work, the clock also counts a ``stall``, as on a busy CI host."""
    monkeypatch.setattr(gc, "collect", lambda: 0)  # slow in a large process, and nothing real is timed

    def build(seconds, every=1.0, stall=0.0):
        worked = 0.6 * every

        def make(size):
            def work():
                nonlocal worked
                worked += seconds(size)
            return work

        monkeypatch.setattr(time, "thread_time", lambda: worked + worked // every * stall)
        return make
    return build


def linear(size):
    return size * 0.0071 / 256_000


def quadratic(size):
    return size ** 2 * 1e-9


STALLS = pytest.mark.parametrize("every, stall", [
    (1.0, 0.0),
    # As in CI on 2026-12-24: "4x the input (256000) took 13.6x as long (0.007s -> 0.096s)".
    (0.0284, 0.068),
    # A run of 0.05 s fits between two stalls, a run of four times that input does not.
    (0.2, 0.6),
], ids=["quiet", "many stalls", "long stalls"])


FACTORS = pytest.mark.parametrize("factor", [4, 16])


@FACTORS
@STALLS
def test_linear_work_passes(assert_scales_linearly, machine, every, stall, factor):
    assert_scales_linearly(machine(linear, every, stall), 1000, factor=factor)


@FACTORS
@STALLS
def test_quadratic_work_fails(assert_scales_linearly, machine, every, stall, factor):
    with pytest.raises(AssertionError, match="not linear"):
        assert_scales_linearly(machine(quadratic, every, stall), 1000, factor=factor)


def test_one_slow_run_does_not_change_the_size_that_is_measured(assert_scales_linearly, machine):
    def sizes(slow_run=None):
        run = []

        def seconds(size):
            run.append(size)
            return linear(size) + (len(run) - 1 == slow_run)

        assert_scales_linearly(machine(seconds), 1000)
        return run

    quiet = sizes()
    assert {max(sizes(slow_run)) for slow_run in range(len(quiet))} == {max(quiet)}
