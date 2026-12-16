"""Run lifecycle and multi-user checks of the spec-driven web worker.

Each test reproduces a defect found by executing the real router, runner and
durable run store with a scripted orchestrator (no provider, no API key), and
failed before its fix.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.spec_driven_agent.errors import CheckpointMismatchError
from besser.spec_driven_agent.state.checkpoint import CHECKPOINT_FILENAME
from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import SmartGenerationRunner
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import (
    _FakeClient,
    _FakeOrchestrator,
    _build_request,
    _clear_registry,
    _collect_frames,
    _parse_frame,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_spec_driven_router import (
    _build_project_body,
    _parse_sse_stream,
)

BASE_URL = "http://testserver"


@pytest.fixture(autouse=True)
def _clean_registry():
    asyncio.run(_clear_registry())
    yield
    asyncio.run(_clear_registry())


async def _sse(client: httpx.AsyncClient, method: str, url: str, **kwargs) -> tuple[int, list[dict]]:
    async with client.stream(method, url, **kwargs) as response:
        raw = b"".join([chunk async for chunk in response.aiter_bytes()])
    return response.status_code, _parse_sse_stream(raw)


# ---------------------------------------------------------------------------
# 1. Worker -> SSE queue saturation dropped lifecycle events silently
# ---------------------------------------------------------------------------

_BURST_CALLS = 5000  # 10000 tool events, well past the 2048-event bridge queue


class _BurstOrchestrator(_FakeOrchestrator):
    """A batch of many quick tool calls (e.g. a large parallel read/list batch)."""

    def run(self, instructions: str) -> str:
        for index in range(_BURST_CALLS):
            self.on_tool_activity(1, "read_file", f"burst-{index}", "executing", f"path=f{index}.py")
            self.on_tool_activity(1, "read_file", f"burst-{index}", "done", None)
        return super().run(instructions)


def _assert_every_burst_call_paired(events: list[dict]) -> None:
    started: dict[str, int] = {}
    finished: dict[str, int] = {}
    for position, event in enumerate(events):
        call_id = event.get("callId") or ""
        if not call_id.startswith("burst-"):
            continue
        if event["event"] == "tool_call":
            started[call_id] = position
        elif event["event"] == "tool_finished":
            finished[call_id] = position
    orphans = set(finished) - set(started)
    assert not orphans, f"{len(orphans)} tool_finished frames have no tool_call (dropped silently)"
    assert len(started) == _BURST_CALLS, f"only {len(started)} of {_BURST_CALLS} tool_call frames delivered"
    assert set(finished) == set(started), f"{len(set(started) - set(finished))} calls never finished"
    assert all(started[call] < finished[call] for call in started), "a tool finished before it started"


def test_a_burst_of_tool_events_reaches_the_stream_with_every_call_paired(monkeypatch):
    """runner.py ``_put_in_loop`` evicted the OLDEST queued event when the
    2048-slot queue was full, with no log, counter or frame. A ``tool_finished``
    then arrived for a ``tool_call`` the client never saw, and phase/findings
    events could vanish the same way. Observed: 5000 calls -> 1186 tool_call and
    2792 tool_finished frames delivered, nothing in the stream saying so."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _BurstOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    frames = asyncio.run(_collect_frames(SmartGenerationRunner(_build_request(), runtime=current_runtime())))
    events = [_parse_frame(frame) for frame in frames]

    assert events[-1]["event"] == "done"
    _assert_every_burst_call_paired(events)


async def _drain_slowly(runner: SmartGenerationRunner, *, pause_every: int = 25) -> list[bytes]:
    """A reader that falls behind: it yields to the loop and sleeps every few frames."""
    frames: list[bytes] = []
    async for frame in runner.generate_and_stream():
        frames.append(frame)
        if len(frames) % pause_every == 0:
            await asyncio.sleep(0.001)
    return frames


def test_a_slow_reader_gets_every_tool_event_in_order(monkeypatch):
    """With a queue of 8 the worker outruns the reader at once; it must wait
    for room instead of losing a start, a finish or a phase."""
    monkeypatch.setattr(runner_module, "_EVENT_QUEUE_MAXSIZE", 8)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _BurstOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    frames = asyncio.run(_drain_slowly(SmartGenerationRunner(_build_request(), runtime=current_runtime())))
    events = [_parse_frame(frame) for frame in frames]

    assert events[-1]["event"] == "done"
    _assert_every_burst_call_paired(events)
    assert [e["phase"] for e in events if e["event"] == "phase"][:1] == ["select"]


_TEXT_DELTAS = 5000
_BASE_TEXT_DELTAS = 2  # _FakeOrchestrator.run's own two deltas


class _ChattyOrchestrator(_FakeOrchestrator):
    """Streams many small text deltas, the one event a full queue may drop."""

    def run(self, instructions: str) -> str:
        for index in range(_TEXT_DELTAS):
            self.on_text(f"<{index}>")
        return super().run(instructions)


def test_dropped_text_deltas_are_counted_in_a_frame_and_the_log(monkeypatch, caplog):
    """Text deltas never make the worker wait; when the queue is full they are
    dropped, and the stream says how many (``cost.droppedEvents``)."""
    monkeypatch.setattr(runner_module, "_EVENT_QUEUE_MAXSIZE", 8)
    monkeypatch.setattr(get_settings(), "llm_cost_emitter_interval_seconds", 3600.0)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _ChattyOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    with caplog.at_level(logging.WARNING, logger=runner_module.__name__):
        frames = asyncio.run(_drain_slowly(SmartGenerationRunner(_build_request(), runtime=current_runtime())))
    events = [_parse_frame(frame) for frame in frames]

    delivered = sum(1 for e in events if e["event"] == "text")
    reported = [e["droppedEvents"] for e in events if e["event"] == "cost" and e.get("droppedEvents")]
    assert events[-1]["event"] == "done"
    assert reported, "text deltas were dropped without a frame saying so"
    assert delivered < _TEXT_DELTAS
    assert delivered + reported[-1] == _TEXT_DELTAS + _BASE_TEXT_DELTAS
    assert any("dropped" in record.getMessage() for record in caplog.records)


class _FewToolCallsOrchestrator(_FakeOrchestrator):
    calls = 3

    def run(self, instructions: str) -> str:
        for index in range(self.calls):
            self.on_tool_activity(1, "read_file", f"burst-{index}", "executing", None)
            self.on_tool_activity(1, "read_file", f"burst-{index}", "done", None)
        return super().run(instructions)


def test_an_event_that_went_in_late_is_not_counted_as_dropped(monkeypatch):
    """``future.cancel()`` on the ``run_coroutine_threadsafe`` future returns True while the put
    task has finished but its result has not reached the worker thread yet, so an event was
    delivered AND counted in ``droppedEvents``. Here the worker's view always lags, as it can."""
    import concurrent.futures

    real = asyncio.run_coroutine_threadsafe

    class _LaggingFuture:
        def __init__(self, inner):
            self._inner = inner

        def result(self, timeout=None):
            self._inner.result()  # the put has happened on the loop...
            raise concurrent.futures.TimeoutError  # ...but this thread has not seen it yet

        def cancel(self):
            return True

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", lambda coro, loop: _LaggingFuture(real(coro, loop)))
    monkeypatch.setattr(runner_module, "_EVENT_PUT_TIMEOUT_SECONDS", 0.5)
    monkeypatch.setattr(runner_module, "_EVENT_PUT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(get_settings(), "llm_cost_emitter_interval_seconds", 3600.0)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FewToolCallsOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    frames = asyncio.run(_collect_frames(SmartGenerationRunner(_build_request(), runtime=current_runtime())))
    events = [_parse_frame(frame) for frame in frames]

    assert events[-1]["event"] == "done"
    assert sum(1 for e in events if e.get("callId", "").startswith("burst-")) == 2 * _FewToolCallsOrchestrator.calls
    counted = [(e.get("droppedEvents"), e.get("lostEvents")) for e in events if e["event"] == "cost"]
    assert all(c == (None, None) for c in counted), f"delivered events were counted as left out: {counted}"


class _StalledReaderBurst(_FakeOrchestrator):
    calls = 20

    def run(self, instructions: str) -> str:
        for index in range(self.calls):
            self.on_tool_activity(1, "read_file", f"burst-{index}", "executing", None)
        return super().run(instructions)


def test_a_must_deliver_event_that_times_out_is_counted_as_lost_not_dropped(monkeypatch, caplog):
    """A tool, phase or findings event the reader did not take within the wait bound was counted
    in ``droppedEvents``, which the editor shows as harmless skipped live text. It is counted
    in ``lostEvents`` instead and logged at error with its kind."""
    monkeypatch.setattr(runner_module, "_EVENT_QUEUE_MAXSIZE", 4)
    monkeypatch.setattr(runner_module, "_EVENT_PUT_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(runner_module, "_EVENT_PUT_POLL_SECONDS", 0.01)
    monkeypatch.setattr(get_settings(), "llm_cost_emitter_interval_seconds", 3600.0)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _StalledReaderBurst)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    async def stall_then_drain(runner: SmartGenerationRunner) -> list[bytes]:
        frames: list[bytes] = []
        stalled = False
        async for frame in runner.generate_and_stream():
            frames.append(frame)
            if b"burst-0" in frame and not stalled:
                stalled = True
                await asyncio.sleep(1.0)  # still reading, just slow: not gone
        return frames

    with caplog.at_level(logging.WARNING, logger=runner_module.__name__):
        frames = asyncio.run(stall_then_drain(SmartGenerationRunner(_build_request(), runtime=current_runtime())))
    events = [_parse_frame(frame) for frame in frames]

    delivered_calls = sum(1 for e in events if e.get("callId", "").startswith("burst-"))
    delivered_text = sum(1 for e in events if e["event"] == "text")
    costs = [e for e in events if e["event"] == "cost"]
    assert events[-1]["event"] == "done"
    assert delivered_calls < _StalledReaderBurst.calls, "nothing timed out; the scenario did not stall"
    assert costs[-1].get("lostEvents") == _StalledReaderBurst.calls - delivered_calls, costs[-1]
    assert (costs[-1].get("droppedEvents") or 0) == _BASE_TEXT_DELTAS - delivered_text, costs[-1]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and all("ToolCallEvent" in r.getMessage() for r in errors), [r.getMessage() for r in errors]


class _EndlessBurstOrchestrator(_FakeOrchestrator):
    """Emits tool events with no regard for its reader, as a hung batch would."""

    emitted = 0

    def run(self, instructions: str) -> str:
        for index in range(20_000):
            self.on_tool_activity(1, "read_file", f"burst-{index}", "executing", None)
            type(self).emitted = index + 1
        return super().run(instructions)


def test_a_reader_that_goes_away_does_not_hang_the_worker(monkeypatch):
    """The worker waits for room while the reader reads; once the reader has
    stopped, closing the stream must stop the run promptly, not leave the
    worker waiting the full bound for each of thousands of events."""
    monkeypatch.setattr(runner_module, "_EVENT_QUEUE_MAXSIZE", 4)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _EndlessBurstOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    _EndlessBurstOrchestrator.emitted = 0

    async def scenario() -> float:
        stream = SmartGenerationRunner(_build_request(), runtime=current_runtime()).generate_and_stream()
        async for frame in stream:
            if b"burst-3" in frame:
                break
        await asyncio.sleep(0.3)  # the worker is now blocked on a full queue
        started = time.monotonic()
        await asyncio.wait_for(stream.aclose(), timeout=10)
        return time.monotonic() - started

    closed_in = asyncio.run(scenario())

    assert closed_in < 5, f"closing the stream waited {closed_in:.1f}s for the worker"
    assert _EndlessBurstOrchestrator.emitted == 20_000, "the worker did not run to its end"


# ---------------------------------------------------------------------------
# 2. A refused resume erased the previous attempt's outcome
# ---------------------------------------------------------------------------


class _PartialRunWithCheckpoint(_FakeOrchestrator):
    """Delivers a partial app and keeps its checkpoint (as an unfinished Phase 2 does);
    its resume is refused exactly as LLMOrchestrator.check_resumable refuses a changed project."""

    refusal: Exception = CheckpointMismatchError(
        "Checkpoint fingerprint does not match the supplied project/instructions — refusing to resume."
    )

    def run(self, instructions: str) -> str:
        out = super().run(instructions)
        self._phase2_exited_cleanly = False
        self._phase2_stop_reason = "turn_cap"
        with open(os.path.join(out, CHECKPOINT_FILENAME), "w", encoding="utf-8") as fh:
            json.dump({"schema_version": 1, "instructions": instructions, "phase": "phase2"}, fh)
        return out

    def check_resumable(self, instructions: str) -> None:
        raise self.refusal

    def resume(self, instructions: str) -> str:
        self.check_resumable(instructions)
        return self.output_dir


class _UnreadableCheckpoint(_PartialRunWithCheckpoint):
    """A checkpoint ``load_checkpoint`` cannot read: the real class raises FileNotFoundError."""

    refusal = FileNotFoundError("No checkpoint; nothing to resume")


class _ResumableRun(_PartialRunWithCheckpoint):
    """Accepts its checkpoint and finishes the app."""

    def check_resumable(self, instructions: str) -> None:
        return None

    def resume(self, instructions: str) -> str:
        with open(os.path.join(self.output_dir, "resumed.py"), "w", encoding="utf-8") as fh:
            fh.write("RESUMED = True\n")
        return self.output_dir


_STABLE_STATUS_FIELDS = ("status", "lastSequence", "terminalEvent", "error", "resumeAvailable")


async def _run_and_cleanup_done(runtime, run_id: str) -> None:
    """Wait until the run's producer has ended and its clean-up (``release_disk``,
    which rewrites the checkpoint) has finished and freed the run id."""
    await runtime.durable_runs.wait(run_id)
    await asyncio.gather(*runtime.background)


async def _partial_run_then_resume(resume_body: dict, *, drop_checkpoint: bool = False):
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as client:
        _, first = await _sse(client, "POST", "/besser_api/spec-driven/generate", json=_build_project_body())
        run_id = first[0]["runId"]
        # Before touching the checkpoint: the finished run's clean-up still rewrites it.
        await _run_and_cleanup_done(current_runtime(), run_id)
        before = (await client.get(f"/besser_api/spec-driven/runs/{run_id}")).json()
        _, replay_before = await _sse(client, "GET", f"/besser_api/spec-driven/runs/{run_id}/events")
        if drop_checkpoint:
            os.remove(os.path.join(runner_module._locate_run_temp_dir(run_id), CHECKPOINT_FILENAME))
        status, resumed = await _sse(client, "POST", f"/besser_api/spec-driven/resume/{run_id}", json=resume_body)
        after = (await client.get(f"/besser_api/spec-driven/runs/{run_id}")).json()
        _, replay_after = await _sse(client, "GET", f"/besser_api/spec-driven/runs/{run_id}/events")
    return first, before, replay_before, status, resumed, after, replay_after


@pytest.mark.parametrize("orchestrator", [_PartialRunWithCheckpoint, _UnreadableCheckpoint],
                         ids=["fingerprint mismatch", "unreadable checkpoint"])
def test_a_refused_resume_leaves_the_delivered_attempt_intact(monkeypatch, orchestrator):
    """``/spec-driven/resume/{id}`` called ``durable_runs.start(resume=True)``,
    whose ``begin_run`` DELETED the run's stored events and reset its status
    before the worker compared the checkpoint fingerprint. A resume with a
    changed project (by the owner, or by anyone holding the run id) was then
    refused, but the delivered run was already gone: status ``partial`` became
    ``failed`` and the replay no longer held its ``done`` frame (download link,
    report), while the download itself still existed."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", orchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    first, before, replay_before, _, refused, after, replay_after = asyncio.run(
        _partial_run_then_resume(_build_project_body(instructions="A different request")))

    assert first[-1]["event"] == "done" and before["status"] == "partial"
    assert any(e["event"] == "error" and e.get("code") == "BAD_REQUEST" for e in refused)
    assert all("sequence" not in e for e in refused), "the refusal was stored as the run's events"

    assert after["status"] == "partial", f"a refused resume rewrote the outcome to {after['status']!r}"
    assert {k: after[k] for k in _STABLE_STATUS_FIELDS} == {k: before[k] for k in _STABLE_STATUS_FIELDS}
    assert replay_after == replay_before
    assert any(e["event"] == "done" for e in replay_after), [e["event"] for e in replay_after]


def _workspace_bytes(workspace: str) -> dict[str, bytes]:
    found = {}
    for root, _, files in os.walk(workspace):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as fh:
                found[os.path.relpath(path, workspace)] = fh.read()
    return found


def _refuse_on_resume_assembly(original):
    def assemble(project, *args):
        if getattr(assemble, "refuse", False):
            raise ValueError("The project could not be converted")
        return original(project, *args)
    return assemble


@pytest.mark.parametrize("refusal", ["fingerprint mismatch", "assembly failure", "invalid key"])
def test_a_refused_resume_leaves_the_workspace_and_checkpoint_byte_identical(monkeypatch, refusal):
    """A refused resume ran ``_cleanup_temp_dir`` -> ``_drop_dependencies_of_kept_workspace``: it
    deleted the previous attempt's node_modules/venv/build output and rewrote its checkpoint
    (``mark_dependencies_removed``), on the event loop, for anyone holding the run id. The refused
    attempt installed nothing, so it must change nothing."""
    from besser.spec_driven_agent.state.checkpoint import Checkpoint, save_checkpoint

    orchestrator = _PartialRunWithCheckpoint if refusal == "fingerprint mismatch" else _ResumableRun
    monkeypatch.setattr(runner_module, "LLMOrchestrator", orchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", _refuse_bad_keys)
    assemble = _refuse_on_resume_assembly(runner_module.assemble_models_from_project)
    monkeypatch.setattr(runner_module, "assemble_models_from_project", assemble)
    runtime = current_runtime()
    resume_body = _build_project_body(api_key="sk-bad-0000000000" if refusal == "invalid key" else
                                      "sk-ant-happy-path-NEVER-LEAK")

    async def scenario():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as client:
            _, first = await _sse(client, "POST", "/besser_api/spec-driven/generate", json=_build_project_body())
            run_id = first[0]["runId"]
            await _settle(runtime)  # the packaged run's own release_disk
            workspace = runner_module._locate_run_temp_dir(run_id)
            save_checkpoint(workspace, Checkpoint(
                schema_version=1, run_id=run_id, instructions="Build", primary_kind="ClassDiagram", turn=3,
                total_turns=3, messages=[], tool_calls_log=[], validation_issues=[], inventory="",
                generator_used=None, estimated_cost_usd=0.0, compaction_count=0, project_fingerprint="f",
                saved_at=1.0))
            os.makedirs(os.path.join(workspace, "frontend", "node_modules", "react"))
            with open(os.path.join(workspace, "frontend", "node_modules", "react", "marker.js"), "w") as fh:
                fh.write("installed by the previous attempt\n")
            before = _workspace_bytes(workspace)
            assemble.refuse = refusal == "assembly failure"
            status, resumed = await _sse(client, "POST", f"/besser_api/spec-driven/resume/{run_id}",
                                         json=resume_body)
            await _settle(runtime)
            return before, status, resumed, _workspace_bytes(workspace)

    before, status, resumed, after = asyncio.run(scenario())

    assert status == 200 and resumed[-1]["event"] == "error", resumed
    assert after == before, sorted(set(before) ^ set(after)) or "a file was rewritten"


class _CorruptCheckpoint(_PartialRunWithCheckpoint):
    """Refused by the real ``LLMOrchestrator.check_resumable``: the checkpoint does not parse."""

    def check_resumable(self, instructions: str):
        from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

        with open(os.path.join(self.output_dir, CHECKPOINT_FILENAME), "w", encoding="utf-8") as fh:
            fh.write("{not json")
        return LLMOrchestrator.check_resumable(self, instructions)


class _MissingFileWhileChecking(_PartialRunWithCheckpoint):
    """An OS call that fails while checking: its FileNotFoundError carries the full path."""

    def check_resumable(self, instructions: str):
        with open(os.path.join(self.output_dir, "gone", "state.json"), encoding="utf-8"):
            return None


@pytest.mark.parametrize("orchestrator", [_CorruptCheckpoint, _MissingFileWhileChecking, _PartialRunWithCheckpoint],
                         ids=["corrupt checkpoint", "os error", "fingerprint mismatch"])
def test_a_refused_resume_names_no_server_path(monkeypatch, orchestrator):
    """``check_resumable`` raised ``FileNotFoundError(f"No checkpoint at {self.output_dir}...")``,
    which the runner streamed (and the event store kept) as the BAD_REQUEST message: the
    server's temp root and the run's workspace directory, to anyone holding the run id."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", orchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    import tempfile

    _, _, _, status, refused, _, _ = asyncio.run(_partial_run_then_resume(_build_project_body(
        instructions="A different request" if orchestrator is _PartialRunWithCheckpoint else
        "Build a simple backend for the library")))

    errors = [e for e in refused if e["event"] == "error"]
    assert status == 200 and errors and errors[-1]["code"] == "BAD_REQUEST", refused
    message = errors[-1]["message"]
    for fragment in (os.sep + "tmp", tempfile.gettempdir(), runner_module.LLM_TEMP_DIR_PREFIX, "state.json"):
        assert fragment not in message, message
    import re
    assert not re.search(r"(^|[\s'\"(])(/|[A-Za-z]:\\)", message), f"an absolute path in {message!r}"


class _WorkerFileNotFound(_FakeOrchestrator):
    """A fresh (non-resume) run whose worker hits a missing file: the error names its full path."""

    def run(self, instructions: str) -> str:
        with open(os.path.join(self.output_dir, "missing-dir", "spec.json"), encoding="utf-8"):
            return self.output_dir


def test_a_worker_file_not_found_in_a_fresh_run_names_no_server_path(monkeypatch, caplog):
    """The worker's FileNotFoundError was streamed as the BAD_REQUEST message via ``str(exc)``:
    the server's temp root and the run's workspace directory, to the client."""
    import re
    import tempfile

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _WorkerFileNotFound)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runner = SmartGenerationRunner(_build_request(), runtime=current_runtime())
    with caplog.at_level(logging.WARNING):
        frames = [_parse_frame(f) for f in asyncio.run(_collect_frames(runner))]

    errors = [e for e in frames if e.get("event") == "error"]
    assert errors and errors[-1]["code"] == "BAD_REQUEST", frames
    for frame in frames:
        text = json.dumps(frame)
        for fragment in (os.sep + "tmp", tempfile.gettempdir(), runner_module.LLM_TEMP_DIR_PREFIX, "missing-dir", "spec.json"):
            assert fragment not in text, text
        assert not re.search(r"(^|[\s'\"(])(/|[A-Za-z]:\\)", frame.get("message") or ""), text
    assert any("missing-dir" in record.getMessage() or "missing-dir" in str(record.exc_info)
               for record in caplog.records), "the detail must reach the server log"


def test_a_resume_without_a_checkpoint_is_refused_before_the_stream(monkeypatch):
    """A missing checkpoint is a 404 from the route: nothing is started or reset."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _ResumableRun)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    _, before, replay_before, status, _, after, replay_after = asyncio.run(
        _partial_run_then_resume(_build_project_body(), drop_checkpoint=True))

    assert status == 404
    assert {k: after[k] for k in _STABLE_STATUS_FIELDS} == {k: before[k] for k in _STABLE_STATUS_FIELDS}
    assert replay_after == replay_before


def test_a_resume_waits_for_the_previous_attempts_cleanup(monkeypatch):
    """The stream wrapper freed the run id BEFORE it spawned the packaged run's
    ``release_disk``, which deletes the installed dependencies and rewrites the
    checkpoint (``mark_dependencies_removed``: load, then save). A resume sent
    right after the run ended was accepted and ran on that workspace while the
    clean-up still wrote it; a checkpoint removed in between came back, so the
    route answered 200 instead of 404 (1 run in 4 on Linux). While the clean-up
    runs, the run id stays taken: 409, then a normal resume once it is done."""
    import threading

    monkeypatch.setattr(runner_module, "LLMOrchestrator", _ResumableRun)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    cleanup_started, finish_cleanup = threading.Event(), threading.Event()

    def slow_drop(workspace):
        cleanup_started.set()
        finish_cleanup.wait(10)

    monkeypatch.setattr(runner_module, "drop_installed_dependencies", slow_drop)
    runtime = current_runtime()

    async def scenario():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as client:
            _, first = await _sse(client, "POST", "/besser_api/spec-driven/generate", json=_build_project_body())
            run_id = first[0]["runId"]
            await runtime.durable_runs.wait(run_id)
            assert await asyncio.to_thread(cleanup_started.wait, 10), "the run's clean-up never started"
            during, during_events = await _sse(client, "POST", f"/besser_api/spec-driven/resume/{run_id}",
                                               json=_build_project_body())
            finish_cleanup.set()
            await _run_and_cleanup_done(runtime, run_id)
            status, resumed = await _sse(client, "POST", f"/besser_api/spec-driven/resume/{run_id}",
                                         json=_build_project_body())
        return during, during_events, status, resumed

    try:
        during, during_events, status, resumed = asyncio.run(scenario())
    finally:
        finish_cleanup.set()

    assert during == 409, f"a resume was let in while the previous attempt's clean-up ran: {during_events}"
    assert status == 200 and resumed[-1]["event"] == "done", resumed
    assert any(e["event"] == "step" and "checkpoint" in e["message"] for e in resumed)


def test_an_accepted_resume_replaces_the_previous_attempt(monkeypatch):
    """Once the checkpoint is accepted the stored run is the new attempt's: its
    frames continue the numbering, and the old ``done`` is no longer replayed."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _ResumableRun)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    _, before, replay_before, status, resumed, after, replay_after = asyncio.run(
        _partial_run_then_resume(_build_project_body()))

    assert status == 200
    assert resumed[0]["event"] == "start" and resumed[-1]["event"] == "done"
    assert any(e["event"] == "step" and "checkpoint" in e["message"] for e in resumed)
    assert all(e["sequence"] > before["lastSequence"] for e in resumed)
    assert replay_after == resumed, "the replay is not the resumed attempt"
    assert [e["event"] for e in replay_after].count("done") == 1
    assert after["lastSequence"] == resumed[-1]["sequence"]
    assert replay_before[-1]["sequence"] == before["lastSequence"]


# ---------------------------------------------------------------------------
# 3. The Idempotency-Key was a second, client-chosen capability for a run
# ---------------------------------------------------------------------------


async def _start(client: httpx.AsyncClient, body: dict, key: str) -> httpx.Response | list[dict]:
    async with client.stream("POST", "/besser_api/spec-driven/generate", json=body,
                             headers={"Idempotency-Key": key}) as response:
        raw = b"".join([chunk async for chunk in response.aiter_bytes()])
    if response.status_code != 200:
        return response.status_code, json.loads(raw)
    return response.status_code, _parse_sse_stream(raw)


def test_an_idempotency_key_does_not_attach_a_different_request_to_another_run(monkeypatch):
    """``smart_generate`` kept a process-global ``Idempotency-Key -> run_id`` map
    and replayed the mapped run to ANY request carrying the key: it never checked
    the request was the retry it claimed to be. A second client (another user,
    another key, another project) sending the same key received the first run's
    stream, run id and download URL. The key is client-chosen with no entropy
    floor (``"k1"`` is accepted); the editor's fallback when ``crypto.randomUUID``
    is unavailable (non-secure origins) is ``Date.now()`` + 32 bits of
    ``Math.random``."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())

    async def scenario():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as user_a, \
                httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as user_b:
            _, a_events = await _sse(user_a, "POST", "/besser_api/spec-driven/generate",
                                     json=_build_project_body(api_key="sk-ant-user-a-0000000000"),
                                     headers={"Idempotency-Key": "k1"})
            _, b_events = await _sse(user_b, "POST", "/besser_api/spec-driven/generate",
                                     json=_build_project_body(api_key="sk-ant-user-b-1111111111",
                                                              instructions="User B's own request"),
                                     headers={"Idempotency-Key": "k1"})
            return a_events, b_events

    a_events, b_events = asyncio.run(scenario())
    a_run = a_events[0]["runId"]
    leaked = [e for e in b_events if a_run in json.dumps(e)]
    assert not leaked, f"user B received user A's run {a_run} ({[e['event'] for e in leaked]})"


def test_an_idempotency_key_replays_only_the_exact_retry(monkeypatch):
    """The editor retries a failed start with the same body, API key and key:
    that replays the run. The same key with another API key or another body is
    refused with 422, names no run, and starts none."""
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    body = _build_project_body(api_key="sk-ant-user-a-0000000000")

    async def scenario():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as client:
            first = await _start(client, body, "editor-key-1")
            retry = await _start(client, body, "editor-key-1")
            other_key = await _start(client, {**body, "api_key": "sk-ant-user-b-1111111111"}, "editor-key-1")
            other_body = await _start(client, {**body, "instructions": "Something else"}, "editor-key-1")
        return first, retry, other_key, other_body

    first, retry, other_key, other_body = asyncio.run(scenario())
    run_id = first[1][0]["runId"]

    assert retry[0] == 200 and retry[1][0]["runId"] == run_id
    assert [e["event"] for e in retry[1]] == [e["event"] for e in first[1]]
    for status, payload in (other_key, other_body):
        assert status == 422, payload
        assert run_id not in json.dumps(payload)
        assert "Idempotency-Key" in payload["detail"]


def _refuse_bad_keys(**kwargs):
    """``create_llm_client`` as it refuses a malformed key: the run ends before any work."""
    if kwargs.get("api_key", "").startswith("sk-bad"):
        raise ValueError("Invalid API key")
    return _FakeClient()


async def _settle(runtime) -> None:
    """Let the work each finished stream spawned (``after_release``) run."""
    for _ in range(100):
        if not runtime.background:
            return
        await asyncio.sleep(0.01)


def test_a_flood_of_refused_starts_does_not_evict_a_live_idempotency_key(monkeypatch):
    """At the key bound the OLDEST key was evicted, so anyone could send instantly refused starts
    with fresh keys until a victim's key was pushed out; the victim's retry then started a second,
    paid run. Refused starts have nothing to replay and must not take a slot at all."""
    from besser.utilities.web_modeling_editor.backend.routers import spec_driven_router

    monkeypatch.setattr(spec_driven_router, "_IDEMPOTENCY_MAX_KEYS", 3)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", _refuse_bad_keys)
    runtime = current_runtime()
    body = _build_project_body(api_key="sk-ant-victim-0000000000")

    async def scenario():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as client:
            first = await _start(client, body, "victim-key")
            flood = []
            for index in range(10):
                flood.append(await _start(client, _build_project_body(api_key=f"sk-bad-{index:020d}"),
                                          f"flood-{index}"))
                await _settle(runtime)
            keys_after_flood = set(runtime.idempotent_runs)
            retry = await _start(client, body, "victim-key")
        return first, flood, keys_after_flood, retry

    first, flood, keys_after_flood, retry = asyncio.run(scenario())

    assert all(any(e.get("code") == "INVALID_KEY" for e in events) for _, events in flood)
    assert keys_after_flood == {"victim-key"}, "refused starts took idempotency slots"
    assert retry[0] == 200 and retry[1][0]["runId"] == first[1][0]["runId"], "the retry started a second run"


def test_a_full_idempotency_map_does_not_record_a_new_key_instead_of_evicting(monkeypatch, caplog):
    """With every slot held by a key inside its TTL, a new start still runs, without replay; no
    other caller's key is evicted, and the skip is logged at warning with a running count."""
    from besser.utilities.web_modeling_editor.backend.routers import spec_driven_router

    monkeypatch.setattr(spec_driven_router, "_IDEMPOTENCY_MAX_KEYS", 2)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runtime = current_runtime()

    async def scenario():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as client:
            held = [await _start(client, _build_project_body(instructions=f"Run {i}"), f"held-{i}") for i in range(2)]
            extra = [await _start(client, _build_project_body(instructions=f"Extra {i}"), f"extra-{i}")
                     for i in range(2)]
            await _settle(runtime)
            keys = dict(runtime.idempotent_runs)
            replays = [await _start(client, _build_project_body(instructions=f"Run {i}"), f"held-{i}")
                       for i in range(2)]
        return held, extra, keys, replays

    with caplog.at_level(logging.WARNING, logger=spec_driven_router.__name__):
        held, extra, keys, replays = asyncio.run(scenario())

    assert all(status == 200 and events[-1]["event"] == "done" for status, events in extra)
    assert set(keys) == {"held-0", "held-1"}
    assert [r[1][0]["runId"] for r in replays] == [h[1][0]["runId"] for h in held]
    warnings = [r.getMessage() for r in caplog.records if "Idempotency-Key" in r.getMessage()]
    assert len(warnings) == 1 and "2" in warnings[0], warnings
    assert runtime.idempotency_keys_not_recorded == 2


def test_an_expired_idempotency_key_frees_its_slot(monkeypatch):
    """TTL expiry, not pressure, is what frees a slot."""
    from besser.utilities.web_modeling_editor.backend.routers import spec_driven_router

    monkeypatch.setattr(spec_driven_router, "_IDEMPOTENCY_MAX_KEYS", 1)
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _FakeClient())
    runtime = current_runtime()

    async def scenario():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as client:
            await _start(client, _build_project_body(), "old-key")
            run_id, fingerprint, _ = runtime.idempotent_runs["old-key"]
            expired_at = time.time() - spec_driven_router._IDEMPOTENCY_TTL_SECONDS - 1
            runtime.idempotent_runs["old-key"] = (run_id, fingerprint, expired_at)
            await _start(client, _build_project_body(instructions="New"), "new-key")
        return set(runtime.idempotent_runs)

    assert asyncio.run(scenario()) == {"new-key"}
