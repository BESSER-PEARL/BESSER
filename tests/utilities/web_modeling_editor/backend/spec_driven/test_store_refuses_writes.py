"""A run store that refuses writes for a while (a full disk, a held lock) neither ends a paid run
at once nor leaves it "running" for ever. SQLite itself refuses here: ``query_only`` is on."""

import asyncio
import json

import pytest

from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_manager
from besser.utilities.web_modeling_editor.backend.services.spec_driven.run_manager import (
    DurableRunManager,
    SqliteRunEventStore,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.sse_events import (
    DoneEvent,
    PhaseEvent,
    StartEvent,
    format_sse,
)

RUN_ID = "a" * 32
_START = format_sse(StartEvent(runId=RUN_ID, provider="anthropic", llmModel="m", maxCost=1, maxRuntime=60))
_DONE = format_sse(DoneEvent(runId=RUN_ID, downloadUrl="/x", fileName="x.zip", isZip=True))


@pytest.fixture
def store(monkeypatch):
    monkeypatch.setattr(run_manager, "_STORE_RETRY_INTERVAL_SECONDS", 0.02, raising=False)
    monkeypatch.setattr(run_manager, "_HEARTBEAT_SECONDS", 0.05)
    store = SqliteRunEventStore(":memory:", has_checkpoint=lambda run_id: True)
    yield store
    store.close()


def _refuse(store, on=True):
    store._conn.execute(f"PRAGMA query_only = {'ON' if on else 'OFF'}")


def _data(frame):
    return json.loads(frame.decode().split("data: ", 1)[1])


async def _follow(manager):
    return [_data(frame) async for frame in manager.subscribe(RUN_ID) if frame.startswith(b"id:")]


def test_a_run_goes_on_after_a_short_refusal(store):
    async def exercise():
        manager, cancelled = DurableRunManager(store), []

        async def source():
            yield _START
            _refuse(store)
            asyncio.get_running_loop().call_later(0.1, _refuse, store, False)
            yield format_sse(PhaseEvent(phase="validate", message="checking"))
            yield _DONE

        await manager.start(RUN_ID, source(), cancel=lambda: cancelled.append(True))
        await asyncio.wait_for(manager.wait(RUN_ID), 5)
        assert manager.get_run(RUN_ID).status == "succeeded"
        assert [event["event"] for event in await _follow(manager)] == ["start", "phase", "done"]
        assert not cancelled

    asyncio.run(exercise())


def test_a_run_the_store_lost_ends_for_its_reader_once_it_writes_again(store, monkeypatch):
    monkeypatch.setattr(run_manager, "_STORE_RETRY_SECONDS", 0.05, raising=False)

    async def exercise():
        manager, cancelled = DurableRunManager(store), []

        async def source():
            yield _START
            await asyncio.sleep(0.05)
            _refuse(store)
            yield _DONE

        await manager.start(RUN_ID, source(), cancel=lambda: cancelled.append(True))
        reader = asyncio.create_task(_follow(manager))
        await asyncio.wait_for(manager.wait(RUN_ID), 5)
        assert cancelled
        assert manager.get_run(RUN_ID).status == "running"  # still refused: the read answers what is stored
        await asyncio.sleep(0.1)
        assert not reader.done()

        _refuse(store, False)
        events = await asyncio.wait_for(reader, 5)
        assert [event["event"] for event in events] == ["start", "error"]
        assert (events[-1]["code"], events[-1]["cause"], events[-1]["resumeAvailable"]) == (
            "INTERNAL", "worker_lost", True)
        record = manager.get_run(RUN_ID)
        assert (record.status, record.resume_available) == ("interrupted", True)
        assert len(await _follow(manager)) == 2, "a second read adds nothing"

    asyncio.run(exercise())


def test_a_finished_run_whose_status_was_refused_is_read_as_finished(store, monkeypatch):
    async def exercise():
        manager = DurableRunManager(store)

        async def source():
            yield _START
            yield _DONE
            _refuse(store)

        await manager.start(RUN_ID, source())
        await asyncio.wait_for(manager.wait(RUN_ID), 5)
        _refuse(store, False)
        assert store.get_run(RUN_ID).status == "running"
        assert manager.get_run(RUN_ID).status == "succeeded"
        assert [event["event"] for event in await _follow(manager)] == ["start", "done"]

    asyncio.run(exercise())


def test_a_reader_can_follow_while_the_store_refuses(store):
    """Counting the reader is a write too."""
    async def exercise():
        manager = DurableRunManager(store)

        async def source():
            yield _START
            yield _DONE

        await manager.start(RUN_ID, source())
        await manager.wait(RUN_ID)
        _refuse(store)
        assert [event["event"] for event in await _follow(manager)] == ["start", "done"]

    asyncio.run(exercise())


def test_a_shutdown_during_the_wait_stays_the_runs_last_word(store):
    async def exercise():
        manager = DurableRunManager(store)

        async def source():
            yield _START
            _refuse(store)
            yield format_sse(PhaseEvent(phase="validate", message="checking"))
            yield _DONE

        await manager.start(RUN_ID, source())
        await asyncio.sleep(0.05)
        _refuse(store, False)
        assert await manager.shut_down() == 1
        await asyncio.sleep(0.1)
        events = await _follow(manager)
        assert [event["event"] for event in events] == ["start", "error"]
        assert events[-1]["cause"] == "shutdown"
        assert manager.get_run(RUN_ID).status == "interrupted"

    asyncio.run(exercise())
