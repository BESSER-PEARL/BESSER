"""The per-client cap on spec-driven runs (S18).

At most ``BESSER_LLM_MAX_CONCURRENT_RUNS_PER_CLIENT`` runs per client IP
(IPv6 by /64), on every tier. The client IP comes from ``X-Forwarded-For``
only when the connection comes from a proxy listed in
``BESSER_TRUSTED_PROXIES``. With no trusted proxy configured the cap is off:
behind an unknown proxy every user shares the proxy's address, so a cap on it
would turn the whole site away.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import threading

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import spec_driven_router as router_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    ClientRunSlots,
    SpecDrivenRuntime,
    SqliteRunEventStore,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runtime import trusted_proxy_networks
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings, get_settings
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import _FakeClient, _FakeOrchestrator
from tests.utilities.web_modeling_editor.backend.spec_driven.test_spec_driven_router import (
    _build_project_body,
)

BASE_URL = "http://testserver"
PROXY = "10.0.0.1"
USER_A = "198.51.100.7"
USER_B = "203.0.113.9"
UNTRUSTED_PEER = "192.0.2.50"


def _slots(trusted: str = PROXY, limit: int = 2) -> ClientRunSlots:
    return ClientRunSlots(limit, tuple(ipaddress.ip_network(entry) for entry in trusted.split(",") if entry))


# ======================================================================
# Who the client is
# ======================================================================


def test_the_cap_is_off_when_no_trusted_proxy_is_configured():
    slots = _slots(trusted="")
    assert slots.client_of(USER_A, None) is None
    assert slots.client_of(PROXY, USER_A) is None
    assert all(slots.try_acquire(None) for _ in range(5))


def test_a_trusted_proxy_names_the_client_in_x_forwarded_for():
    assert _slots().client_of(PROXY, USER_A) == USER_A


def test_entries_left_of_the_proxys_own_are_ignored():
    # The proxy appends the address it saw; whatever the client sent comes before it.
    assert _slots().client_of(PROXY, f"1.2.3.4, {USER_A}") == USER_A


def test_a_chain_of_trusted_proxies_is_walked_from_the_right():
    assert _slots(trusted="10.0.0.0/8").client_of(PROXY, f"1.2.3.4, {USER_A}, 10.0.0.2") == USER_A


def test_a_forged_header_from_an_untrusted_peer_is_ignored():
    assert _slots().client_of(UNTRUSTED_PEER, USER_A) == UNTRUSTED_PEER


def test_a_trusted_proxy_without_the_header_is_its_own_client():
    assert _slots().client_of(PROXY, None) == PROXY
    assert _slots().client_of(PROXY, "") == PROXY


def test_an_unparsable_hop_stops_the_walk():
    assert _slots().client_of(PROXY, f"{USER_A}, not-an-ip") == PROXY


@pytest.mark.parametrize("peer", [None, "", "testclient"])
def test_a_peer_that_is_not_an_address_is_not_capped(peer, caplog):
    # A Unix-socket connection has no peer address: counting all of them as one
    # client "" would cap the whole site at the per-client limit.
    with caplog.at_level(logging.WARNING):
        assert _slots().client_of(peer, USER_A) is None
    assert "per-client run cap" in caplog.text


def test_ipv6_clients_are_counted_by_their_64_prefix():
    slots = _slots(trusted="2001:db8::1")
    one = slots.client_of("2001:db8::1", "2001:db8:1:2::a")
    assert one == slots.client_of("2001:db8::1", "2001:db8:1:2:ffff::b")
    assert one != slots.client_of("2001:db8::1", "2001:db8:1:3::a")


def test_an_ipv4_mapped_address_counts_as_the_ipv4_address():
    assert _slots().client_of(PROXY, f"::ffff:{USER_A}") == USER_A


def test_each_client_gets_its_own_count():
    slots = _slots()
    assert [slots.try_acquire(USER_A) for _ in range(3)] == [True, True, False]
    assert slots.try_acquire(USER_B) is True
    slots.release(USER_A)
    assert slots.try_acquire(USER_A) is True


# ======================================================================
# Settings
# ======================================================================


def test_the_default_settings_leave_the_cap_off(monkeypatch):
    monkeypatch.delenv("BESSER_TRUSTED_PROXIES", raising=False)
    settings = BackendSettings()
    assert settings.trusted_proxies == ""
    assert settings.llm_max_concurrent_runs_per_client == 2
    runtime = SpecDrivenRuntime.create(settings, store=SqliteRunEventStore(":memory:"))
    try:
        assert runtime.client_slots.client_of(PROXY, USER_A) is None
    finally:
        runtime.close()
        runtime.durable_runs.store.close()


@pytest.mark.parametrize("raw, expected", [
    ("10.0.0.1", ("10.0.0.1/32",)),
    (" 10.0.0.0/8 , ::1 ", ("10.0.0.0/8", "::1/128")),
    ("10.0.0.1/8", ("10.0.0.0/8",)),
    ("", ()),
    (" , ", ()),
])
def test_trusted_proxies_are_read_from_the_environment(monkeypatch, raw, expected):
    monkeypatch.setenv("BESSER_TRUSTED_PROXIES", raw)
    networks = trusted_proxy_networks(BackendSettings())
    assert tuple(str(network) for network in networks) == expected


def test_one_bad_trusted_proxy_entry_trusts_none_and_says_so(monkeypatch, caplog):
    monkeypatch.setenv("BESSER_TRUSTED_PROXIES", "10.0.0.1, proxy.example")
    with caplog.at_level(logging.WARNING):
        assert trusted_proxy_networks(BackendSettings()) == ()
    assert "BESSER_TRUSTED_PROXIES" in caplog.text
    assert "per-client run cap is off" in caplog.text


# ======================================================================
# The cap on /spec-driven/generate
# ======================================================================


class _HeldOrchestrator(_FakeOrchestrator):
    """Stays in its run until the test lets it finish, so runs overlap."""

    release = threading.Event()

    def run(self, instructions: str) -> str:
        self.release.wait(timeout=30)
        return super().run(instructions)


@pytest.fixture
def held_runs(monkeypatch):
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _HeldOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **kw: _FakeClient())
    _HeldOrchestrator.release = threading.Event()
    yield _HeldOrchestrator.release
    _HeldOrchestrator.release.set()


def _install_runtime(trusted_proxies: str) -> SpecDrivenRuntime:
    """A runtime built from settings that name ``trusted_proxies``, as the lifespan would build it."""
    settings = get_settings().model_copy(update={"trusted_proxies": trusted_proxies})
    runtime = SpecDrivenRuntime.create(settings, store=SqliteRunEventStore(":memory:"))
    app.state.spec_driven = runtime
    return runtime


async def _start(peer: str, forwarded_for: str | None = None) -> httpx.Response:
    transport = ASGITransport(app=app, client=(peer, 40000))
    headers = {"X-Forwarded-For": forwarded_for} if forwarded_for else {}
    async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
        return await ac.post("/besser_api/spec-driven/generate", json=_build_project_body(), headers=headers)


async def _until(condition, what: str) -> None:
    for _ in range(400):
        if condition():
            return
        await asyncio.sleep(0.025)
    raise AssertionError(f"timed out waiting for {what}")


def _live_runs(runtime: SpecDrivenRuntime) -> int:
    return len(runtime.active_runs._events)


async def _finish(runtime: SpecDrivenRuntime, release: threading.Event, started: list) -> list[httpx.Response]:
    release.set()
    responses = await asyncio.wait_for(asyncio.gather(*started), timeout=30)
    await _until(lambda: all(task.done() for task in runtime.durable_runs._tasks.values()), "the runs to end")
    await _until(lambda: _live_runs(runtime) == 0, "the clean-up")
    return responses


def _run_scenario(runtime: SpecDrivenRuntime, scenario) -> None:
    try:
        asyncio.run(scenario())
    finally:
        runtime.close()
        runtime.durable_runs.store.close()


def test_a_third_start_from_one_forwarded_ip_is_refused_while_another_ip_starts(held_runs):
    runtime = _install_runtime(PROXY)

    async def scenario() -> None:
        started = [asyncio.create_task(_start(PROXY, USER_A)) for _ in range(2)]
        await _until(lambda: _live_runs(runtime) == 2, "two runs from one client")

        third = await _start(PROXY, USER_A)
        assert third.status_code == 429
        assert "runs in flight from your address" in third.json()["detail"]

        started.append(asyncio.create_task(_start(PROXY, USER_B)))
        await _until(lambda: _live_runs(runtime) == 3, "the other client's run")

        responses = await _finish(runtime, held_runs, started)
        assert [r.status_code for r in responses] == [200, 200, 200]
        # Every run gave its per-client slot back.
        assert [runtime.client_slots.try_acquire(USER_A) for _ in range(3)] == [True, True, False]

    _run_scenario(runtime, scenario)


def test_a_forged_header_from_an_untrusted_peer_does_not_open_more_runs(held_runs):
    runtime = _install_runtime(PROXY)

    async def scenario() -> None:
        started = [
            asyncio.create_task(_start(UNTRUSTED_PEER, "1.1.1.1")),
            asyncio.create_task(_start(UNTRUSTED_PEER, "2.2.2.2")),
        ]
        await _until(lambda: _live_runs(runtime) == 2, "two runs from one peer")

        third = await _start(UNTRUSTED_PEER, "3.3.3.3")
        assert third.status_code == 429

        responses = await _finish(runtime, held_runs, started)
        assert [r.status_code for r in responses] == [200, 200]

    _run_scenario(runtime, scenario)


def test_a_resume_counts_against_the_same_cap(monkeypatch):
    monkeypatch.setattr(router_module, "_locate_run_temp_dir", lambda candidate: "recoverable")
    runtime = _install_runtime(PROXY)
    run_id = "c" * 32
    assert runtime.client_slots.try_acquire(USER_A) and runtime.client_slots.try_acquire(USER_A)

    async def scenario() -> None:
        transport = ASGITransport(app=app, client=(PROXY, 40000))
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
            response = await ac.post(f"/besser_api/spec-driven/resume/{run_id}", json=_build_project_body(),
                                     headers={"X-Forwarded-For": USER_A})
        assert response.status_code == 429
        assert "runs in flight from your address" in response.json()["detail"]
        # The refused resume let go of the run id it had reserved.
        event = await runtime.active_runs.reserve(run_id)
        assert event is not None
        await runtime.active_runs.release(run_id, event)

    _run_scenario(runtime, scenario)


def _fill_global_slots(runtime: SpecDrivenRuntime) -> None:
    while runtime.slots.try_acquire():
        pass


def test_a_start_refused_by_the_global_cap_gives_the_clients_share_back():
    runtime = _install_runtime(PROXY)
    _fill_global_slots(runtime)

    async def scenario() -> None:
        response = await _start(PROXY, USER_A)
        assert response.status_code == 429
        assert "Too many spec-driven generation runs" in response.json()["detail"]
        assert runtime.client_slots._held == {}

    _run_scenario(runtime, scenario)


def test_a_resume_refused_by_the_global_cap_gives_the_clients_share_back(monkeypatch):
    monkeypatch.setattr(router_module, "_locate_run_temp_dir", lambda candidate: "recoverable")
    runtime = _install_runtime(PROXY)
    _fill_global_slots(runtime)

    async def scenario() -> None:
        transport = ASGITransport(app=app, client=(PROXY, 40000))
        async with httpx.AsyncClient(transport=transport, base_url=BASE_URL) as ac:
            response = await ac.post(f"/besser_api/spec-driven/resume/{'d' * 32}", json=_build_project_body(),
                                     headers={"X-Forwarded-For": USER_A})
        assert response.status_code == 429
        assert "Too many spec-driven generation runs" in response.json()["detail"]
        assert runtime.client_slots._held == {}

    _run_scenario(runtime, scenario)


def test_a_start_that_fails_to_register_gives_the_clients_share_back(monkeypatch):
    runtime = _install_runtime(PROXY)

    async def failing_start(*args, **kwargs):
        raise RuntimeError("the run store is unavailable")

    monkeypatch.setattr(runtime.durable_runs, "start", failing_start)

    async def scenario() -> None:
        with pytest.raises(RuntimeError, match="the run store is unavailable"):  # the transport re-raises it
            await _start(PROXY, USER_A)
        assert runtime.client_slots._held == {}

    _run_scenario(runtime, scenario)


def test_with_no_trusted_proxy_one_address_is_not_capped(held_runs):
    runtime = _install_runtime("")

    async def scenario() -> None:
        started = [asyncio.create_task(_start(PROXY, USER_A)) for _ in range(3)]
        await _until(lambda: _live_runs(runtime) == 3, "three runs from one address")

        responses = await _finish(runtime, held_runs, started)
        assert [r.status_code for r in responses] == [200, 200, 200]

    _run_scenario(runtime, scenario)
