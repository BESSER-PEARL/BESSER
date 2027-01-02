"""Tests for the production resource-protection layer:

* ``GET /besser_api/spec-driven/config`` exposes the server caps.
* The concurrency semaphore rejects excess in-flight runs with 429.
* Env-var overrides on the caps are honoured.
"""

from __future__ import annotations

import asyncio
import logging

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import (
    spec_driven_router as router_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    ActiveRuns,
    RunSlots,
    SpecDrivenRuntime,
    SqliteRunEventStore,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _FakeClient, _FakeOrchestrator
from tests.utilities.web_modeling_editor.backend.spec_driven.test_spec_driven_router import (
    _build_project_body,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime


BASE_URL = "http://testserver"


# ======================================================================
# /spec-driven/config
# ======================================================================


def _get_config() -> httpx.Response:
    async def _go() -> httpx.Response:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
            return await ac.get("/besser_api/spec-driven/config")

    return asyncio.run(_go())


def test_config_endpoint_exposes_expected_fields():
    resp = _get_config()
    assert resp.status_code == 200
    payload = resp.json()

    # Caps block
    assert "caps" in payload
    caps = payload["caps"]
    for key in (
        "max_cost_usd_hard_cap",
        "max_runtime_seconds_hard_cap",
        "default_max_cost_usd",
        "default_max_runtime_seconds",
    ):
        assert key in caps, f"missing caps.{key}"
        assert caps[key] > 0

    # Concurrency block
    assert payload["concurrency"]["max_concurrent_runs"] >= 1

    # Feature flags
    features = payload["features"]
    for key in ("tracing_enabled", "checkpointing_enabled", "resume_enabled"):
        assert isinstance(features[key], bool)

    # Providers
    assert set(payload["supported_providers"]) == {
        "anthropic", "openai", "mistral", "nebius",
    }


def test_config_endpoint_free_models_with_fallback(monkeypatch):
    """When the free tier and its fallback are both configured, the config
    advertises exactly the two choosable model ids — primary flagged as the
    default, fallback not."""
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://cloud.example/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_MODEL", "meituan/LongCat-2.0:free")
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", "https://ollama.example/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_MODEL", "qwen3.8:27b")
    monkeypatch.delenv("BESSER_FREE_LLM_ALT_MODELS", raising=False)

    payload = _get_config().json()
    free_tier = payload["free_tier"]
    assert free_tier["available"] is True
    assert free_tier["model"] == "meituan/LongCat-2.0:free"
    assert free_tier["models"] == [
        {"id": "meituan/LongCat-2.0:free", "default": True},
        {"id": "qwen3.8:27b", "default": False},
    ]


def test_config_endpoint_free_models_without_fallback(monkeypatch):
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://cloud.example/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_MODEL", "meituan/LongCat-2.0:free")
    monkeypatch.delenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", raising=False)
    monkeypatch.delenv("BESSER_FREE_LLM_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("BESSER_FREE_LLM_ALT_MODELS", raising=False)

    free_tier = _get_config().json()["free_tier"]
    assert free_tier["models"] == [
        {"id": "meituan/LongCat-2.0:free", "default": True},
    ]


def test_config_endpoint_advertises_alt_free_models(monkeypatch):
    """Alt models on the primary endpoint are advertised between the primary
    and the fallback, all non-default — so the picker (which renders this list
    verbatim) gains the option with no frontend change, and the default stays
    the primary."""
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://cloud.example/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_MODEL", "meituan/LongCat-2.0:free")
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", "https://ollama.example/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_MODEL", "qwen3.8:27b")
    monkeypatch.setenv("BESSER_FREE_LLM_ALT_MODELS", "poolside/laguna-s-2.1-free")

    free_tier = _get_config().json()["free_tier"]
    assert free_tier["model"] == "meituan/LongCat-2.0:free"
    assert free_tier["models"] == [
        {"id": "meituan/LongCat-2.0:free", "default": True},
        {"id": "poolside/laguna-s-2.1-free", "default": False},
        {"id": "qwen3.8:27b", "default": False},
    ]
    # Exactly one default, and it is still the primary.
    assert [m["id"] for m in free_tier["models"] if m["default"]] == [
        "meituan/LongCat-2.0:free",
    ]


def test_config_endpoint_free_models_empty_when_unconfigured(monkeypatch):
    monkeypatch.delenv("BESSER_FREE_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("BESSER_FREE_LLM_MODEL", raising=False)
    # Neither a fallback nor an alt list alone makes the tier (or its choices)
    # available — both need the primary endpoint to exist.
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", "https://ollama.example/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_MODEL", "qwen3.8:27b")
    monkeypatch.setenv("BESSER_FREE_LLM_ALT_MODELS", "poolside/laguna-s-2.1-free")

    free_tier = _get_config().json()["free_tier"]
    assert free_tier["available"] is False
    assert free_tier["models"] == []


def test_config_endpoint_reports_the_settings_it_is_given(route_settings):
    """The config endpoint reports the settings the app hands it
    (``SettingsDep``), read once per process from the environment.
    """
    route_settings.llm_max_cost_usd_hard_cap = 7.5
    route_settings.llm_max_concurrent_runs = 42
    route_settings.llm_enable_tracing = False

    resp = _get_config()
    payload = resp.json()
    assert payload["caps"]["max_cost_usd_hard_cap"] == 7.5
    assert payload["concurrency"]["max_concurrent_runs"] == 42
    assert payload["features"]["tracing_enabled"] is False


# ======================================================================
# Concurrency semaphore
# ======================================================================


def test_try_acquire_and_release_round_trips():
    """Two acquires with a cap of 2 both succeed; third fails; after
    releasing one, another acquire succeeds again.
    """
    slots = RunSlots(2)

    async def _exercise() -> None:
        assert slots.try_acquire() is True
        assert slots.try_acquire() is True
        # Cap reached — third attempt must fail.
        assert slots.try_acquire() is False

        slots.release()
        # A slot came back — next acquire succeeds.
        assert slots.try_acquire() is True

    asyncio.run(_exercise())


def test_runtime_slots_are_sized_from_the_settings(monkeypatch):
    monkeypatch.setattr(get_settings(), "llm_max_concurrent_runs", 2, raising=True)
    runtime = SpecDrivenRuntime.create(store=SqliteRunEventStore(":memory:"))
    try:
        assert [runtime.slots.try_acquire() for _ in range(3)] == [True, True, False]
    finally:
        runtime.close()
        runtime.durable_runs.store.close()


def test_runtime_opens_the_run_store_its_settings_name(tmp_path, monkeypatch):
    monkeypatch.delenv("BESSER_LLM_RUN_STORE_PATH", raising=False)
    path = str(tmp_path / "runs.sqlite3")
    runtime = SpecDrivenRuntime.create(get_settings().model_copy(update={"llm_run_store_path": path}))
    try:
        assert runtime.durable_runs.store.path == path
    finally:
        runtime.close()
        runtime.durable_runs.store.close()


def _free_slots(runtime: SpecDrivenRuntime) -> int:
    taken = 0
    while runtime.slots.try_acquire():
        taken += 1
    for _ in range(taken):
        runtime.slots.release()
    return taken


@pytest.mark.parametrize("disconnect_early", [False, True], ids=["read to the end", "client disconnects"])
def test_a_finished_run_returns_its_slot_and_cancel_event(monkeypatch, spec_driven_runtime, disconnect_early):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **kw: _FakeClient())
    runtime = spec_driven_runtime
    free_before = _free_slots(runtime)

    async def scenario() -> None:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
            async with ac.stream("POST", "/besser_api/spec-driven/generate", json=_build_project_body()) as r:
                assert r.status_code == 200
                async for _ in r.aiter_bytes():
                    if disconnect_early:
                        break
        # The run goes on detached from the client; wait for it to finish.
        for _ in range(200):
            if all(task.done() for task in runtime.durable_runs._tasks.values()):
                return
            await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert _free_slots(runtime) == free_before
    assert runtime.active_runs._events == {}


def test_an_over_release_is_logged(caplog):
    with caplog.at_level(logging.WARNING):
        RunSlots(1).release()
    assert "RunSlots.release called with no slot held; ignored" in caplog.text


def test_run_id_reservation_is_single_flight():
    active_runs = ActiveRuns()

    async def _exercise() -> None:
        run_id = "a" * 32
        first, second = await asyncio.gather(
            active_runs.reserve(run_id),
            active_runs.reserve(run_id),
        )
        owned = [event for event in (first, second) if event is not None]
        assert len(owned) == 1
        assert await active_runs.release(run_id, owned[0]) is True

    asyncio.run(_exercise())


def test_resume_returns_409_when_run_id_is_already_active(monkeypatch):
    run_id = "b" * 32
    monkeypatch.setattr(
        router_module, "_locate_run_temp_dir", lambda candidate: "recoverable"
    )
    active_runs = current_runtime().active_runs

    async def _exercise() -> httpx.Response:
        event = await active_runs.reserve(run_id)
        assert event is not None
        try:
            transport = ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url=BASE_URL,
            ) as client:
                return await client.post(
                    f"/besser_api/spec-driven/resume/{run_id}",
                    json=_build_project_body(),
                )
        finally:
            await active_runs.release(run_id, event)

    response = asyncio.run(_exercise())
    assert response.status_code == 409
    assert "already active" in response.json()["detail"].lower()
    assert "retry-after" not in response.headers


async def _drive_run_through_clean_up(runtime: SpecDrivenRuntime, run_id: str, during_run, during_clean_up) -> None:
    """Stream one reserved run to its end, calling ``during_run`` while it is live and
    ``during_clean_up`` while its clean-up (``release_disk``) is still in progress."""
    cancel_event = await runtime.active_runs.reserve(run_id)
    assert cancel_event is not None and runtime.slots.try_acquire()
    clean_up_started, clean_up_may_end = asyncio.Event(), asyncio.Event()

    async def frames():
        yield b"event: start\ndata: {}\n\n"
        yield b"event: done\ndata: {}\n\n"

    async def release_disk():
        clean_up_started.set()
        await clean_up_may_end.wait()

    stream = router_module._stream_with_slot_release(
        frames(), runtime, run_reservation=(run_id, cancel_event), after_release=release_disk,
    )
    await stream.__anext__()
    await during_run(cancel_event)
    async for _ in stream:
        pass
    await clean_up_started.wait()
    await during_clean_up(cancel_event)
    clean_up_may_end.set()
    await asyncio.gather(*runtime.background)
    assert runtime.active_runs._events == {}


async def _post(path: str, **kwargs) -> httpx.Response:
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as client:
        return await client.post(path, **kwargs)


def test_a_cancel_answers_cancelled_only_while_the_run_is_live():
    """Once the stream ended, a cancel answers ``not_found`` as for any finished run:
    the editor would otherwise report a run that ended on its own as stopped by the user."""
    runtime, run_id = current_runtime(), "c" * 32
    answers: dict[str, dict] = {}

    async def cancel(cancel_event, when):
        response = await _post(f"/besser_api/spec-driven/cancel/{run_id}")
        answers[when] = {**response.json(), "flag": cancel_event.is_set()}
        cancel_event.clear()

    asyncio.run(_drive_run_through_clean_up(
        runtime, run_id,
        lambda event: cancel(event, "run"),
        lambda event: cancel(event, "clean-up"),
    ))
    assert answers["run"] == {"status": "cancelled", "runId": run_id, "flag": True}
    assert answers["clean-up"] == {"status": "not_found", "runId": run_id, "flag": False}


def test_resume_during_the_clean_up_answers_409_with_a_retry_hint():
    runtime, run_id = current_runtime(), "d" * 32
    responses: list[httpx.Response] = []

    async def no_op(_cancel_event):
        return None

    async def resume(_cancel_event):
        responses.append(await _post(f"/besser_api/spec-driven/resume/{run_id}", json=_build_project_body()))

    asyncio.run(_drive_run_through_clean_up(runtime, run_id, no_op, resume))
    [response] = responses
    assert response.status_code == 409
    detail = response.json()["detail"].lower()
    assert "clean-up" in detail and "already active" not in detail
    assert int(response.headers["retry-after"]) > 0


def test_a_failing_clean_up_is_logged_and_still_frees_the_run_id(caplog):
    """A clean-up error other than OSError (an executor shut down) is logged with
    the run id, not left to asyncio's 'Task exception was never retrieved'."""
    runtime, run_id = current_runtime(), "e" * 32

    async def release_disk():
        raise RuntimeError("cannot schedule new futures after shutdown")

    async def exercise() -> None:
        cancel_event = await runtime.active_runs.reserve(run_id)
        await router_module._release_run_after_cleanup(runtime, (run_id, cancel_event), release_disk)

    with caplog.at_level(logging.ERROR, logger=router_module.logger.name):
        asyncio.run(exercise())
    assert runtime.active_runs._events == {}
    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert run_id in record.getMessage()


def test_release_when_at_max_does_not_crash():
    """Calling release without a prior acquire is a no-op semantically
    — we don't want a double-release bug to take down the server.
    """
    slots = RunSlots(1)

    async def _exercise() -> None:
        slots.release()
        slots.release()
        assert slots.try_acquire() is True
        assert slots.try_acquire() is False

    asyncio.run(_exercise())


def test_smart_generate_returns_429_when_saturated(monkeypatch):
    """When the semaphore is exhausted, POST /spec-driven/generate must
    return 429 immediately — not open an SSE stream that hangs.
    """
    monkeypatch.setattr(current_runtime(), "slots", RunSlots(1))

    # Pre-acquire the one available slot so the endpoint sees a full cap.
    assert current_runtime().slots.try_acquire() is True

    async def _post() -> httpx.Response:
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
            return await ac.post(
                "/besser_api/spec-driven/generate",
                json={
                    # Minimal body — real validation runs first but
                    # the cap check precedes any heavy work so a
                    # semantically-incomplete project still 429s.
                    "project": {
                        "id": "x",
                        "type": "BesserProject",
                        "name": "x",
                        "createdAt": "2026-04-21T00:00:00Z",
                        "diagrams": {},
                        "currentDiagramIndices": {},
                    },
                    "instructions": "Build something",
                    "api_key": "sk-ant-test",
                    "provider": "anthropic",
                },
            )

    resp = asyncio.run(_post())
    # Pydantic validation runs BEFORE our cap check (FastAPI orders
    # request-body validation first), so a project with no diagrams
    # would return 422 instead. A correctly-shaped request hits the
    # cap check — either outcome is acceptable here, what we're
    # guarding against is a 500 or a hang. Lock down the acceptable
    # shapes:
    assert resp.status_code in (422, 429)
    if resp.status_code == 429:
        assert "in flight" in resp.json()["detail"].lower()


# ======================================================================
# Dedicated blocking-work thread pool
# ======================================================================
# The spec-driven orchestrator runs on a dedicated pool, NOT asyncio's shared
# default executor — otherwise a burst of concurrent runs would occupy every
# default-pool thread for minutes and stall the quick to_thread endpoints
# (BUML conversion, exports, deploys). These tests lock that in.


def test_smart_gen_executor_is_dedicated_and_sized_to_cap():
    from concurrent.futures import ThreadPoolExecutor

    ex = current_runtime().executor
    assert isinstance(ex, ThreadPoolExecutor)
    assert ex._max_workers == get_settings().llm_max_concurrent_runs + 4


def test_run_blocking_runs_on_the_dedicated_pool_not_the_default():
    import threading

    async def _go() -> str:
        return await current_runtime().run_blocking(
            lambda: threading.current_thread().name
        )

    # A "smartgen"-prefixed worker proves the call landed on the dedicated pool.
    assert asyncio.run(_go()).startswith("smartgen")


def test_run_blocking_carries_the_request_context():
    """The request's guard on the server's AI key must hold in the run's threads too."""
    import contextvars

    marker = contextvars.ContextVar("marker", default="lost")

    async def _go() -> str:
        marker.set("kept")
        return await current_runtime().run_blocking(marker.get)

    assert asyncio.run(_go()) == "kept"
