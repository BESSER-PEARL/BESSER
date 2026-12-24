"""Typed shutdown cause (S23).

A deploy sends the backend SIGTERM. Before, uvicorn then waited for every open
run stream, which never ended, until the container was killed; the next start
ended each lost run with a plain ``INTERNAL`` frame, the same as a crash. Now a
SIGTERM refuses new run starts with 503 and ``Retry-After``, and ends each live
run at once with its terminal ``error`` frame plus ``cause: "shutdown"`` and
``resumeAvailable``. A run the process lost without that frame (SIGKILL, an
OOM kill) gets ``cause: "worker_lost"`` at the next start.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi import Request
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import spec_driven_router as router_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_manager as run_manager_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import (
    DurableRunManager,
    SqliteRunEventStore,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.sse_events import (
    ErrorEvent,
    StartEvent,
    format_sse,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_durable_runs import (
    _SpendsUntilCancelled,
    _TEST_OVER,
    _done,
    _use_spending_orchestrator,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _build_request
from tests.utilities.web_modeling_editor.backend.spec_driven.test_spec_driven_router import (
    _build_project_body,
    _parse_sse_stream,
)

# A direct call of the route has no connection: no peer, no forwarded header.
_DIRECT_CALL_REQUEST = Request({"type": "http", "headers": []})

ROOT = Path(__file__).resolve().parents[5]
_SERVER_SCRIPT = Path(__file__).with_name("_sigterm_backend.py")
# The error codes an editor built before S23 knows (its ``SpecDrivenErrorCode``).
_OLD_EDITOR_ERROR_CODES = {
    "INVALID_KEY", "UPSTREAM_LLM", "COST_CAP", "TIMEOUT", "INCOMPLETE", "INTERNAL", "BAD_REQUEST", "CANCELLED",
}


def _start(run_id: str) -> bytes:
    return format_sse(StartEvent(runId=run_id, provider="openai", llmModel="m", maxCost=1.0, maxRuntime=60))


def _assert_old_editor_reads(payload: dict, *, resumable: bool) -> None:
    """The fields an editor from before the cause existed reads off a terminal error frame."""
    assert payload["event"] == "error"
    assert payload["code"] in _OLD_EDITOR_ERROR_CODES
    assert payload["code"] not in {"COST_CAP", "TIMEOUT", "INCOMPLETE"}, "must be terminal for an old editor"
    assert isinstance(payload["message"], str) and payload["message"]
    assert payload["resumeAvailable"] is resumable


def test_shutdown_ends_a_live_run_with_cause_shutdown(tmp_path):
    path = str(tmp_path / "runs.sqlite3")
    run_id = "a" * 32

    async def exercise() -> list[dict]:
        store = SqliteRunEventStore(path)
        manager = DurableRunManager(store)
        release = asyncio.Event()
        cancelled = []

        async def source():
            yield _start(run_id)
            await release.wait()
            # What a cancelled worker sends on its way out: dropped, the shutdown frame is the outcome.
            yield format_sse(ErrorEvent(code="CANCELLED", message="cancelled by user request"))

        await manager.start(run_id, source(), cancel=lambda: cancelled.append(True),
                            resume_available=lambda: True)
        subscription = manager.subscribe(run_id)
        frames = [_payload_of(await anext(subscription))]

        assert await manager.shut_down() == 1
        frames += [_payload_of(frame) async for frame in subscription]
        assert cancelled == [True], "the run's worker was not cancelled"

        release.set()
        await manager.wait(run_id)
        record = manager.get_run(run_id)
        stored = [e.payload for e in store.events_after(run_id, 0)]
        assert record.status == "interrupted"
        assert record.terminal_event == "shutdown"
        assert record.resume_available is True
        assert [e["event"] for e in stored] == ["start", "error"], "a frame after the shutdown frame was stored"
        assert await manager.shut_down() == 0
        with pytest.raises(run_manager_module.ServerStopping):
            await manager.start("b" * 32, source())
        store.close()
        return frames

    frames = asyncio.run(exercise())
    assert [f["event"] for f in frames] == ["start", "error"]
    assert frames[-1]["cause"] == "shutdown"
    _assert_old_editor_reads(frames[-1], resumable=True)

    # The next start adds no second terminal frame to a run the shutdown ended.
    restarted = SqliteRunEventStore(path, has_checkpoint=lambda _: True)
    replay = [e.payload for e in restarted.events_after(run_id, 0)]
    restarted.close()
    assert [e.get("cause") for e in replay] == [None, "shutdown"]


def test_shutdown_leaves_a_run_whose_terminal_frame_is_stored():
    """A run that already stored its ``done`` is finished, even while its task is still closing."""
    run_id = "c" * 32

    async def exercise() -> None:
        store = SqliteRunEventStore(":memory:")
        manager = DurableRunManager(store)
        release = asyncio.Event()

        async def source():
            yield _start(run_id)
            yield _done(run_id)
            await release.wait()

        await manager.start(run_id, source())
        for _ in range(100):
            if store.get_run(run_id).last_sequence == 2:
                break
            await asyncio.sleep(0.01)
        assert await manager.shut_down() == 0
        release.set()
        await manager.wait(run_id)
        assert [e.event_type for e in store.events_after(run_id, 0)] == ["start", "done"]
        assert manager.get_run(run_id).status == "succeeded"
        store.close()

    asyncio.run(exercise())


def test_a_store_error_on_one_run_does_not_stop_the_shutdown_of_the_others():
    """Review: the check for a stored terminal frame ran outside the guard, so one store
    error made ``shut_down`` raise; the other runs stayed live, and the lifespan's own
    call skipped the rest of its clean-up (background tasks, the runtime's executor)."""
    broken, healthy = "e" * 32, "f" * 32

    async def exercise() -> None:
        store = SqliteRunEventStore(":memory:")
        manager = DurableRunManager(store)
        release = asyncio.Event()
        cancelled: list[str] = []

        def source(run_id: str):
            async def frames():
                yield _start(run_id)
                await release.wait()
            return frames()

        for run_id in (broken, healthy):
            await manager.start(run_id, source(run_id), cancel=lambda r=run_id: cancelled.append(r))
        for _ in range(100):
            if all(store.get_run(r).last_sequence == 1 for r in (broken, healthy)):
                break
            await asyncio.sleep(0.01)
        real_get_run = store.get_run

        def get_run(run_id):
            if run_id == broken:
                raise sqlite3.OperationalError("database is locked")
            return real_get_run(run_id)

        store.get_run = get_run
        try:
            assert await manager.shut_down() == 1
        finally:
            store.get_run = real_get_run
            release.set()
        assert manager.stopping
        assert sorted(cancelled) == sorted([broken, healthy]), "a stopping server left a worker running"
        await manager.wait(healthy)
        assert manager.get_run(healthy).terminal_event == "shutdown"
        store.close()

    asyncio.run(exercise())


def test_a_start_that_loses_the_race_to_the_shutdown_gets_503(monkeypatch):
    """The shutdown begins after the route's ``stopping`` check: ``start`` refuses, the route
    answers 503 and gives back the slot, the run id and the ``Idempotency-Key``."""
    runtime = current_runtime()
    reserve = runtime.active_runs.reserve

    async def reserve_then_shut_down(run_id):
        event = await reserve(run_id)
        await runtime.durable_runs.shut_down()
        return event

    monkeypatch.setattr(runtime.active_runs, "reserve", reserve_then_shut_down)

    async def exercise() -> httpx.Response:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post("/besser_api/spec-driven/generate", json=_build_project_body(),
                                     headers={"Idempotency-Key": "race-key"})

    response = asyncio.run(exercise())
    assert response.status_code == 503
    assert int(response.headers["Retry-After"]) > 0
    assert isinstance(response.json()["detail"], str)
    assert runtime.slots._held == 0
    assert runtime.active_runs._events == {}
    assert "race-key" not in runtime.idempotent_runs


def test_restart_marks_a_lost_run_worker_lost(tmp_path):
    path = str(tmp_path / "runs.sqlite3")
    run_id = "d" * 32
    first = SqliteRunEventStore(path)
    first.begin_run(run_id)
    first.set_status(run_id, "running")
    first.append(run_id, _start(run_id))
    first.close()  # the process died: no shutdown frame

    restarted = SqliteRunEventStore(path, has_checkpoint=lambda _: False)
    last = restarted.events_after(run_id, 0)[-1].payload
    restarted.close()
    assert last["cause"] == "worker_lost"
    _assert_old_editor_reads(last, resumable=False)


async def _post(path: str, body: dict) -> httpx.Response:
    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(path, json=body)


@pytest.mark.parametrize("path", [
    "/besser_api/spec-driven/generate",
    "/besser_api/spec-driven/resume/0123456789abcdef0123456789abcdef",
])
def test_a_stopping_server_refuses_run_starts_with_503(path):
    runtime = current_runtime()

    async def exercise() -> httpx.Response:
        await runtime.durable_runs.shut_down()
        return await _post(path, _build_project_body())

    response = asyncio.run(exercise())
    assert response.status_code == 503
    assert int(response.headers["Retry-After"]) > 0
    assert isinstance(response.json()["detail"], str), "the editor shows a string detail as the reason"
    assert runtime.slots._held == 0
    assert runtime.active_runs._events == {}


def test_sigterm_ends_live_runs_then_hands_the_signal_on(monkeypatch):
    """The runtime's SIGTERM handler ends the runs and then calls the handler it replaced (uvicorn's)."""
    _use_spending_orchestrator(monkeypatch)
    runtime = current_runtime()
    handed_on = []
    original = signal.signal(signal.SIGTERM, lambda signum, frame: handed_on.append(signum))

    async def exercise() -> tuple[str, list[dict]]:
        restore = runtime.stop_runs_on_sigterm()
        try:
            response = await router_module.smart_generate(
                _build_request(), runtime, get_settings().model_copy(), _DIRECT_CALL_REQUEST, idempotency_key=None,
            )
            run_id = response.headers["X-BESSER-Run-Id"]
            for _ in range(500):
                if _SpendsUntilCancelled.running:
                    break
                await asyncio.sleep(0.01)
            signal.raise_signal(signal.SIGTERM)
            frames = [_payload_of(frame) async for frame in runtime.durable_runs.subscribe(run_id)]
            await runtime.durable_runs.wait(run_id)
            for _ in range(500):
                if not _SpendsUntilCancelled.running:
                    break
                await asyncio.sleep(0.01)
            assert _SpendsUntilCancelled.running is False, "the worker outlived the shutdown"
            refused = await _post("/besser_api/spec-driven/generate", _build_project_body())
            assert refused.status_code == 503
            return run_id, frames
        finally:
            restore()
            _TEST_OVER.set()

    try:
        run_id, frames = asyncio.run(exercise())
    finally:
        signal.signal(signal.SIGTERM, original)
    assert handed_on == [signal.SIGTERM]
    assert frames[-1]["cause"] == "shutdown"
    _assert_old_editor_reads(frames[-1], resumable=frames[-1]["resumeAvailable"])
    assert runtime.durable_runs.get_run(run_id).terminal_event == "shutdown"


def _payload_of(frame: bytes) -> dict:
    return _parse_sse_stream(frame)[0]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_healthy(base_url: str, proc: subprocess.Popen, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        assert proc.poll() is None, "the backend exited during startup"
        try:
            if httpx.get(f"{base_url}/health", timeout=1).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise AssertionError("the backend did not become healthy")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signum, cause", [(signal.SIGTERM, "shutdown"), (signal.SIGKILL, "worker_lost")])
def test_a_backend_process_signalled_mid_run(tmp_path, signum, cause):
    """Scripted: a real uvicorn backend with a fake orchestrator gets the signal while a run streams.

    SIGTERM: the stream ends with the shutdown frame and the process exits.
    SIGKILL: nothing is written then; the next start of the store adds ``worker_lost``.
    """
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    store_path = tmp_path / "store" / "runs.sqlite3"
    temp_dir = tmp_path / "tmp"
    temp_dir.mkdir()
    env = {
        **os.environ,
        "BESSER_LLM_RUN_STORE_PATH": str(store_path),
        # The backend's startup clean-up sweeps the temp directory: keep it to this test's.
        "TMPDIR": str(temp_dir),
        "PYTHONPATH": str(ROOT),
    }
    log_path = tmp_path / "backend.log"
    with open(log_path, "wb") as log:
        proc = subprocess.Popen([sys.executable, str(_SERVER_SCRIPT), str(port)], cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    seen: list[dict] = []
    run_id = ""
    try:
        _wait_healthy(base_url, proc)
        signalled_at = None
        try:
            with httpx.Client(base_url=base_url, timeout=30) as client:
                with client.stream("POST", "/besser_api/spec-driven/generate", json=_build_project_body()) as response:
                    assert response.status_code == 200
                    run_id = response.headers["X-BESSER-Run-Id"]
                    for line in response.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        seen.append(json.loads(line[5:]))
                        if signalled_at is None and seen[-1]["event"] == "tool_call":
                            os.kill(proc.pid, signum)
                            signalled_at = time.monotonic()
        except httpx.HTTPError:
            assert signum == signal.SIGKILL, "the stream broke instead of ending with the shutdown frame"
        assert signalled_at is not None, "the run never reached a tool call"
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert run_id, log_path.read_text(errors="replace")

    restarted = SqliteRunEventStore(str(store_path), has_checkpoint=lambda _: False)
    try:
        record = restarted.get_run(run_id)
        last = restarted.events_after(run_id, record.last_sequence - 1)[0].payload
        before = restarted.events_after(run_id, record.last_sequence - 2)[0].payload
    finally:
        restarted.close()
    assert record.status == "interrupted"
    assert last["event"] == "error" and last["cause"] == cause
    assert before["event"] != "error", "two terminal frames"
    _assert_old_editor_reads(last, resumable=last["resumeAvailable"])
    if signum == signal.SIGTERM:
        assert record.terminal_event == "shutdown"
        assert seen[-1] == last, "the open stream did not end with the stored shutdown frame"
