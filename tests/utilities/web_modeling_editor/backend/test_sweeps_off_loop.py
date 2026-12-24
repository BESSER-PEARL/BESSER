"""Retention sweeps run off the event loop, so a slow disk does not stall every request.

``cleanup_old_temp_files`` (at startup and every hour) and the durable run
store's ``sweep_expired`` (every minute) walk and delete on disk. Each test
makes the sweep block for 1.5 s and measures how long a heartbeat task on the
same loop waits between ticks while the sweep runs.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time

from fastapi import FastAPI

from besser.utilities.web_modeling_editor.backend import backend
from besser.utilities.web_modeling_editor.backend.services import cleanup
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import (
    DurableRunManager,
    SqliteRunEventStore,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings

_BLOCK_SECONDS = 1.5
_MAX_STALL_SECONDS = 0.5


class _SlowSweep:
    """A sweep that blocks its thread for ``_BLOCK_SECONDS`` on the first call only."""

    def __init__(self) -> None:
        self.calls = 0
        self.started_at: float | None = None
        self.finished = threading.Event()

    def __call__(self, *args, **kwargs) -> int:
        self.calls += 1
        if self.calls == 1:
            self.started_at = time.monotonic()
            time.sleep(_BLOCK_SECONDS)
            self.finished.set()
        return 0


async def _heartbeat(sweep: _SlowSweep) -> list[float]:
    """Tick every 10 ms until the sweep has finished; return the tick times."""
    ticks = [time.monotonic()]
    deadline = ticks[0] + 10
    while not sweep.finished.is_set() and ticks[-1] < deadline:
        await asyncio.sleep(0.01)
        ticks.append(time.monotonic())
    return ticks


def _longest_stall_after(ticks: list[float], start: float | None) -> float:
    """The longest gap between heartbeat ticks that ends after the sweep began."""
    assert start is not None, "the sweep never ran"
    gaps = [later - earlier for earlier, later in zip(ticks, ticks[1:]) if later >= start]
    assert gaps, "no heartbeat tick while the sweep ran"
    return max(gaps)


def test_periodic_temp_cleanup_does_not_block_the_loop(monkeypatch):
    sweep = _SlowSweep()
    monkeypatch.setattr(cleanup, "cleanup_old_temp_files", sweep)
    monkeypatch.setattr(cleanup, "_CLEANUP_INTERVAL_SECONDS", 0.01)

    async def scenario() -> list[float]:
        task = asyncio.create_task(cleanup._periodic_cleanup(max_age_hours=1))
        try:
            return await _heartbeat(sweep)
        finally:
            task.cancel()

    ticks = asyncio.run(scenario())

    assert sweep.finished.is_set()
    assert _longest_stall_after(ticks, sweep.started_at) < _MAX_STALL_SECONDS


def test_startup_temp_cleanup_does_not_block_the_loop(tmp_path, monkeypatch):
    sweep = _SlowSweep()
    monkeypatch.setattr(backend, "cleanup_old_temp_files", sweep)
    monkeypatch.setattr(backend, "schedule_cleanup", lambda: asyncio.create_task(asyncio.sleep(3600)))
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", str(tmp_path / "runs"))
    monkeypatch.setattr(get_settings(), "llm_run_store_path", str(tmp_path / "runs.sqlite3"))
    monkeypatch.setattr(get_settings(), "oauth_sessions_path", str(tmp_path / "oauth_states.enc"))
    monkeypatch.setattr(get_settings(), "user_tokens_path", str(tmp_path / "user_tokens.enc"))
    app = FastAPI(lifespan=backend.lifespan)

    async def scenario() -> list[float]:
        heartbeat = asyncio.create_task(_heartbeat(sweep))
        await asyncio.sleep(0)  # the heartbeat takes its first tick before startup begins
        try:
            async with app.router.lifespan_context(app):
                # The startup sweep is awaited: done before the app serves.
                assert sweep.finished.is_set()
        finally:
            runtime = getattr(app.state, "spec_driven", None)
            if runtime is not None:
                runtime.durable_runs.store.close()
        return await heartbeat

    ticks = asyncio.run(scenario())

    assert _longest_stall_after(ticks, sweep.started_at) < _MAX_STALL_SECONDS


def test_durable_run_sweep_does_not_block_the_loop():
    sweep = _SlowSweep()

    async def scenario() -> list[float]:
        store = SqliteRunEventStore(":memory:")
        store.sweep_expired = sweep
        manager = DurableRunManager(store)
        task = asyncio.create_task(manager.periodic_sweep(60, interval_seconds=0))
        try:
            return await _heartbeat(sweep)
        finally:
            task.cancel()
            store.close()

    ticks = asyncio.run(scenario())

    assert sweep.finished.is_set()
    assert _longest_stall_after(ticks, sweep.started_at) < _MAX_STALL_SECONDS


def test_sweep_errors_are_logged_and_the_loops_keep_going(monkeypatch, caplog):
    calls = {"cleanup": 0, "durable": 0}

    def failing(name):
        def sweep(*args, **kwargs):
            calls[name] += 1
            raise OSError("disk gone")
        return sweep

    monkeypatch.setattr(cleanup, "cleanup_old_temp_files", failing("cleanup"))
    monkeypatch.setattr(cleanup, "_CLEANUP_INTERVAL_SECONDS", 0)

    async def scenario() -> None:
        store = SqliteRunEventStore(":memory:")
        store.sweep_expired = failing("durable")
        tasks = [
            asyncio.create_task(cleanup._periodic_cleanup(max_age_hours=1)),
            asyncio.create_task(DurableRunManager(store).periodic_sweep(60, interval_seconds=0)),
        ]
        try:
            deadline = time.monotonic() + 5
            while min(calls.values()) < 2 and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            store.close()

    with caplog.at_level(logging.ERROR):
        asyncio.run(scenario())

    assert calls["cleanup"] >= 2 and calls["durable"] >= 2
    assert "Error during periodic temp-file cleanup" in caplog.text
    assert "Could not sweep durable spec-driven runs" in caplog.text
