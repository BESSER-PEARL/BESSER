"""
Tests for the live agent simulation router (/besser_api/simulation/*).

The simulator service is never contacted: HTTP calls go through an
``httpx.MockTransport`` installed on the router's transport seam, and the
simulator WebSocket is replaced by an in-memory fake. The frontend WebSocket
is driven by a small ASGI harness so the tests do not depend on the
installed starlette/httpx TestClient compatibility.
"""

import asyncio
import json
import uuid
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.constants.constants import AGENT_SIMULATOR_TOKEN_HEADER
from besser.utilities.web_modeling_editor.backend.routers import agent_simulator_router as asr
from besser.utilities.web_modeling_editor.backend.routers import auth as auth_module
from besser.utilities.web_modeling_editor.backend.services import agent_simulation
from besser.utilities.web_modeling_editor.backend.services.agent_simulation import (
    AgentSimulatorState,
    SimulationSessionRegistry,
    SlidingWindowRateLimiter,
)
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

BASE = "/besser_api/simulation"
SIM_TOKEN_ENV = "AGENT_SIMULATOR_API_TOKEN"
SIM_TOKEN = "test-simulator-token"
ALICE = "alice-session"
BOB = "bob-session"


def _run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Payloads
# ---------------------------------------------------------------------------

def _agent_model(actions: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Minimal v4 AgentDiagram: one initial state with optional inline action rows."""
    return {
        "version": "4.0.0",
        "type": "AgentDiagram",
        "nodes": [{
            "id": "state-1",
            "type": "AgentState",
            "position": {"x": 0, "y": 0},
            "width": 160,
            "height": 100,
            "data": {"name": "Greet", "initial": True, "bodies": list((actions or {}).values()),
                     "fallbackBodies": []},
        }],
        "edges": [],
        "components": {},
    }


def _text_reply_model() -> Dict[str, Any]:
    return _agent_model({"a1": {"id": "a1", "actionType": "TextReplyAction", "name": "Hello there"}})


def _custom_code_model(code: str) -> Dict[str, Any]:
    return _agent_model({"a1": {"id": "a1", "actionType": "CustomCodeAction", "name": code}})


def _session_payload(model: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return {"title": "Agent", "model": model or _text_reply_model()}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class _FakeSimulator:
    """Records every HTTP request the router sends to the simulator."""

    def __init__(self):
        self.requests: List[httpx.Request] = []
        self.create_status = 200
        self.running: List[str] = []  # ids of the sessions the simulator holds
        self.most_running = 0
        self.creating: Optional[asyncio.Event] = None  # set when a creation arrives, if given
        self.create_gate: Optional[asyncio.Event] = None  # a creation waits for it, if given

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/sessions":
            if self.creating:
                self.creating.set()
            if self.create_gate:
                await self.create_gate.wait()
            body = json.loads(request.content)
            if self.create_status == 200:
                self.running.append(body["session_id"])
                self.most_running = max(self.most_running, len(self.running))
            return httpx.Response(self.create_status, json={"session_id": body["session_id"], "port": 7700})
        if request.method == "GET" and path.endswith("/files"):
            return httpx.Response(200, json={"files": [{"path": "out.txt", "content": "hi"}], "directories": []})
        if request.method == "DELETE":
            session_id = path.rsplit("/", 1)[-1]
            self.running = [sid for sid in self.running if sid != session_id]
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404, json={"detail": "not found"})


@pytest.fixture
def simulator(monkeypatch, route_settings):
    """Fresh in-process state, a mocked simulator, sign-in on, custom code restricted."""
    fake = _FakeSimulator()
    monkeypatch.setenv(SIM_TOKEN_ENV, SIM_TOKEN)
    monkeypatch.setattr(asr, "_http_transport", httpx.MockTransport(fake.handler))
    app.state.agent_simulator = AgentSimulatorState(
        rate_limiter=SlidingWindowRateLimiter(60, 100, 1000), sessions=SimulationSessionRegistry(1, 900),
    )
    route_settings.agent_simulator_require_auth = True
    route_settings.agent_simulator_restrict_custom_code = True
    monkeypatch.setattr(auth_module, "get_user_token", lambda _sessions, s: "gh-token" if s in {ALICE, BOB} else None)
    return fake


@pytest.fixture
def fast_generation(monkeypatch):
    """Skip real BAF generation for tests that only exercise the router plumbing."""
    async def _fake_generate(diagram_data, config, config_yaml):
        return "print('agent')", "platforms: {}\n", ["ReceiveTextEvent"], {}, []

    monkeypatch.setattr(asr, "_generate_agent_code_and_config", _fake_generate)


async def _send(method: str, url: str, github_session: Optional[str] = None,
                client: Tuple[str, int] = ("127.0.0.1", 123), **kwargs) -> httpx.Response:
    headers = kwargs.pop("headers", {})
    if github_session:
        headers["X-GitHub-Session"] = github_session
    transport = ASGITransport(app=app, client=client)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
        return await ac.request(method, url, headers=headers, **kwargs)


def _request(method: str, url: str, github_session: Optional[str] = None, **kwargs) -> httpx.Response:
    return _run(_send(method, url, github_session, **kwargs))


def _create_session(github_session: Optional[str] = ALICE, **kwargs) -> httpx.Response:
    return _request("POST", f"{BASE}/sessions", github_session, json=_session_payload(), **kwargs)


# ---------------------------------------------------------------------------
# /limits and auth
# ---------------------------------------------------------------------------

def test_limits_requires_github_session(simulator):
    resp = _request("GET", f"{BASE}/limits")
    assert resp.status_code == 401
    assert "GitHub" in resp.json()["detail"]


def test_limits_rejects_expired_session(simulator):
    resp = _request("GET", f"{BASE}/limits", "unknown-session")
    assert resp.status_code == 401
    assert "expired" in resp.json()["detail"]


def test_limits_returns_configured_values(simulator, route_settings):
    route_settings.agent_simulator_memory_mb = 512
    route_settings.agent_simulator_cpu_cores = 0.5
    route_settings.agent_simulator_quota_enabled = True
    resp = _request("GET", f"{BASE}/limits", ALICE)
    assert resp.status_code == 200
    body = resp.json()
    assert body["memoryMb"] == 512
    assert body["cpuCores"] == 0.5
    assert body["editorQuotaEnabled"] is True


def test_auth_can_be_disabled(simulator, route_settings):
    route_settings.agent_simulator_require_auth = False
    assert _request("GET", f"{BASE}/limits").status_code == 200


# ---------------------------------------------------------------------------
# /validate
# ---------------------------------------------------------------------------

def test_validate_generates_agent_code(simulator):
    resp = _request("POST", f"{BASE}/validate", ALICE, json=_session_payload())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["valid"] is True
    assert body["errors"] == []
    assert "Greet" in body["agentCode"]
    # Validation never contacts the simulator.
    assert simulator.requests == []


@pytest.mark.parametrize("env_value, expected", [(None, True), ("false", False), ("1", True)])
def test_restrict_custom_code_defaults_to_true(monkeypatch, env_value, expected):
    if env_value is None:
        monkeypatch.delenv("AGENT_SIMULATOR_RESTRICT_CUSTOM_CODE", raising=False)
    else:
        monkeypatch.setenv("AGENT_SIMULATOR_RESTRICT_CUSTOM_CODE", env_value)
    assert BackendSettings().agent_simulator_restrict_custom_code is expected


def test_simulator_url_default_and_override(monkeypatch):
    monkeypatch.delenv("AGENT_SIMULATOR_URL", raising=False)
    assert BackendSettings().agent_simulator_url == "http://besser-wme-agent-simulator:8001"
    monkeypatch.setenv("AGENT_SIMULATOR_URL", "http://sim.internal:9001/")
    assert BackendSettings().agent_simulator_url == "http://sim.internal:9001"


def test_validate_reports_restricted_custom_code(simulator):
    model = _custom_code_model("def act(session):\n    session.reply('hi')\n")
    resp = _request("POST", f"{BASE}/validate", ALICE, json=_session_payload(model))
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is False
    assert "custom Python code" in body["errors"][0]


def test_validate_reports_custom_code_lint_errors_when_unrestricted(simulator, route_settings):
    route_settings.agent_simulator_restrict_custom_code = False
    model = _custom_code_model("def act(session):\n    import subprocess\n")
    resp = _request("POST", f"{BASE}/validate", ALICE, json=_session_payload(model))
    assert resp.status_code == 200
    body = resp.json()
    assert body["valid"] is False
    assert "subprocess" in body["errors"][0]


# ---------------------------------------------------------------------------
# /sessions
# ---------------------------------------------------------------------------

def test_create_session_sends_simulator_token(simulator, fast_generation):
    resp = _create_session()
    assert resp.status_code == 200, resp.text
    session_id = resp.json()["sessionId"]
    uuid.UUID(session_id)
    assert resp.json()["eventList"] == ["ReceiveTextEvent"]

    [sent] = simulator.requests
    assert sent.method == "POST"
    assert sent.headers[AGENT_SIMULATOR_TOKEN_HEADER] == SIM_TOKEN
    assert json.loads(sent.content)["session_id"] == session_id


def test_create_session_with_real_generation(simulator):
    resp = _create_session()
    assert resp.status_code == 200, resp.text
    payload = json.loads(simulator.requests[0].content)
    assert "Greet" in payload["agent_code"]
    assert payload["config_yaml"]


def test_create_session_forwards_credentials_as_env_vars(simulator, fast_generation):
    body = _session_payload()
    body["credentials"] = {"openAiApiKey": "sk-test", "huggingFaceToken": ""}
    resp = _request("POST", f"{BASE}/sessions", ALICE, json=body)
    assert resp.status_code == 200
    assert json.loads(simulator.requests[0].content)["env_vars"] == {"OPENAI_API_KEY": "sk-test"}


def test_create_session_without_simulator_token_is_503(simulator, fast_generation, monkeypatch):
    monkeypatch.delenv(SIM_TOKEN_ENV)
    resp = _create_session()
    assert resp.status_code == 503
    assert simulator.requests == []
    # The failed attempt does not hold the actor's session slot.
    monkeypatch.setenv(SIM_TOKEN_ENV, SIM_TOKEN)
    assert _create_session().status_code == 200


def test_create_session_requires_auth(simulator, fast_generation):
    assert _create_session(github_session=None).status_code == 401
    assert simulator.requests == []


def test_create_session_rejects_restricted_custom_code(simulator):
    model = _custom_code_model("def act(session):\n    session.reply('hi')\n")
    resp = _request("POST", f"{BASE}/sessions", ALICE, json=_session_payload(model))
    assert resp.status_code == 403
    assert simulator.requests == []


def _hybrid_model(**v4_actions) -> Dict[str, Any]:
    """v4 nodes plus a v3-style ``elements`` map; it passes the legacy-format guard
    because it has ``nodes``. The ``elements`` carry code that must never run."""
    model = _agent_model(v4_actions or None)
    model["elements"] = {
        "smuggled-code": {"id": "smuggled-code", "type": "AgentStateBody", "actionType": "CustomCodeAction",
                          "name": "def act(session):\n    SMUGGLED_MARKER = 1\n", "owner": "state-1"},
        "smuggled-tool": {"id": "smuggled-tool", "type": "AgentTool", "name": "smuggled_tool",
                          "code": "def smuggled_tool():\n    SMUGGLED_MARKER = 2\n"},
    }
    return model


def test_hybrid_payload_elements_never_reach_the_simulator(simulator):
    """The restriction checks v4 bodies only, so a v3 ``elements`` map next to
    ``nodes`` must not be read by the converter either."""
    resp = _request("POST", f"{BASE}/sessions", ALICE, json=_session_payload(_hybrid_model()))
    assert resp.status_code == 200, resp.text
    [sent] = simulator.requests
    assert "SMUGGLED_MARKER" not in sent.content.decode()


def test_converter_ignores_hybrid_payload_elements():
    """A v3 AgentTool in ``elements`` used to become a generated tool, whose code
    the custom-code restriction never checks."""
    from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.agent_diagram_processor import (
        process_agent_diagram,
    )
    agent = process_agent_diagram({"title": "Agent", "model": _hybrid_model()})
    assert [tool.name for tool in agent.tools] == []


def test_hybrid_payload_with_v4_custom_code_is_still_restricted(simulator):
    model = _hybrid_model(a1={"id": "a1", "actionType": "CustomCodeAction", "name": "def act(session): pass"})
    resp = _request("POST", f"{BASE}/sessions", ALICE, json=_session_payload(model))
    assert resp.status_code == 403
    assert simulator.requests == []


def test_create_session_maps_code_validation_error_to_400(simulator, route_settings):
    route_settings.agent_simulator_restrict_custom_code = False
    model = _custom_code_model("def act(ctx):\n    pass\n")
    resp = _request("POST", f"{BASE}/sessions", ALICE, json=_session_payload(model))
    assert resp.status_code == 400
    assert "first parameter must be named 'session'" in resp.json()["detail"]
    assert simulator.requests == []


def test_create_session_simulator_rejection_is_502_without_leaking_body(simulator, fast_generation):
    simulator.create_status = 500
    resp = _create_session()
    assert resp.status_code == 502
    assert resp.json()["detail"] == "Agent simulator service rejected session creation."
    # The slot is released on failure.
    simulator.create_status = 200
    assert _create_session().status_code == 200


def test_per_actor_session_cap(simulator, fast_generation, fake_ws_connect):
    """A simulation that is used in one tab is neither ended nor joined by a start in another."""
    async def _scenario():
        first = (await _start(ALICE)).json()["sessionId"]
        chat = await _open_chat(first, ALICE)
        second = await _start(ALICE)
        assert second.status_code == 429
        assert "active agent simulation session" in second.json()["detail"]
        # Another actor is not affected by Alice's cap.
        assert (await _start(BOB)).status_code == 200
        assert first in simulator.running and len(simulator.running) == 2

        await chat.send_text("still there?")
        assert await chat.receive_json() == {"echo": "still there?"}
        await chat.disconnect()

    _run(_scenario())


def test_session_cap_frees_up_after_stop(simulator, fast_generation):
    session_id = _create_session(ALICE).json()["sessionId"]
    assert _request("DELETE", f"{BASE}/sessions/{session_id}", ALICE).status_code == 200
    assert _create_session(ALICE).status_code == 200


def test_rate_limit_returns_429(simulator, fast_generation, monkeypatch):
    app.state.agent_simulator.rate_limiter = SlidingWindowRateLimiter(60, 2, 1000)
    for _ in range(2):
        assert _request("POST", f"{BASE}/validate", ALICE, json=_session_payload()).status_code == 200
    resp = _request("POST", f"{BASE}/validate", ALICE, json=_session_payload())
    assert resp.status_code == 429
    assert resp.headers["Retry-After"] == "60"
    # Budgets are per actor.
    assert _request("POST", f"{BASE}/validate", BOB, json=_session_payload()).status_code == 200


def test_rate_limiter_bounds_tracked_keys():
    limiter = SlidingWindowRateLimiter(window_seconds=60, max_requests=5, max_keys=3)
    for i in range(10):
        limiter.check(f"actor-{i}")
    assert len(limiter) == 3


def test_rate_limiter_prunes_idle_keys(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(agent_simulation.time, "monotonic", lambda: clock[0])
    limiter = SlidingWindowRateLimiter(window_seconds=10, max_requests=1, max_keys=100)
    for i in range(5):
        limiter.check(f"actor-{i}")
    assert len(limiter) == 5
    clock[0] += 11
    limiter.check("actor-new")
    assert len(limiter) == 1
    # An expired window lets the same actor through again.
    limiter.check("actor-0")


def test_session_registry_forgets_expired_sessions(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(agent_simulation.time, "monotonic", lambda: clock[0])
    registry = SimulationSessionRegistry(max_sessions_per_actor=1, ttl_seconds=900)
    session_id = registry.reserve("actor")
    assert registry.is_owner(session_id, "actor")
    clock[0] += 901
    assert not registry.is_owner(session_id, "actor")
    registry.reserve("actor")  # the expired session no longer counts toward the cap


# ---------------------------------------------------------------------------
# Ownership: files / delete
# ---------------------------------------------------------------------------

def test_owner_can_list_files(simulator, fast_generation):
    session_id = _create_session(ALICE).json()["sessionId"]
    resp = _request("GET", f"{BASE}/sessions/{session_id}/files", ALICE)
    assert resp.status_code == 200
    assert resp.json()["files"] == [{"path": "out.txt", "content": "hi"}]
    assert simulator.requests[-1].headers[AGENT_SIMULATOR_TOKEN_HEADER] == SIM_TOKEN


def test_other_actor_gets_404_on_files_and_delete(simulator, fast_generation):
    session_id = _create_session(ALICE).json()["sessionId"]
    requests_before = len(simulator.requests)

    assert _request("GET", f"{BASE}/sessions/{session_id}/files", BOB).status_code == 404
    assert _request("DELETE", f"{BASE}/sessions/{session_id}", BOB).status_code == 404
    # Nothing was forwarded to the simulator, and Alice still owns the session.
    assert len(simulator.requests) == requests_before
    assert _request("GET", f"{BASE}/sessions/{session_id}/files", ALICE).status_code == 200


def test_other_ip_gets_404_when_auth_is_off(simulator, fast_generation, route_settings):
    route_settings.agent_simulator_require_auth = False
    session_id = _create_session(None, client=("10.0.0.1", 1)).json()["sessionId"]
    url = f"{BASE}/sessions/{session_id}/files"
    assert _request("GET", url, client=("10.0.0.2", 1)).status_code == 404
    assert _request("GET", url, client=("10.0.0.1", 1)).status_code == 200


def test_unknown_session_is_404(simulator):
    resp = _request("DELETE", f"{BASE}/sessions/{uuid.uuid4()}", ALICE)
    assert resp.status_code == 404


def test_invalid_session_id_is_400(simulator):
    assert _request("GET", f"{BASE}/sessions/not-a-uuid/files", ALICE).status_code == 400


def test_delete_forwards_to_simulator_with_token(simulator, fast_generation):
    session_id = _create_session(ALICE).json()["sessionId"]
    resp = _request("DELETE", f"{BASE}/sessions/{session_id}", ALICE)
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
    last = simulator.requests[-1]
    assert last.method == "DELETE"
    assert last.url.path == f"/sessions/{session_id}"
    assert last.headers[AGENT_SIMULATOR_TOKEN_HEADER] == SIM_TOKEN


# ---------------------------------------------------------------------------
# CodeValidationError on the generation endpoint
# ---------------------------------------------------------------------------

def test_generate_output_maps_code_validation_error_to_400():
    body = {
        "title": "Agent",
        "generator": "agent",
        "model": _custom_code_model("def act(ctx):\n    pass\n"),
    }
    resp = _request("POST", "/besser_api/generate-output", json=body)
    assert resp.status_code == 400, resp.text
    assert "first parameter must be named 'session'" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# WebSocket relay
# ---------------------------------------------------------------------------

class _FakeSimulatorWS:
    """In-memory stand-in for the simulator WebSocket: echoes what it receives."""

    def __init__(self):
        self.sent: List[str] = []
        self.closed = False
        self._incoming: "asyncio.Queue[Optional[str]]" = asyncio.Queue()

    async def send(self, message: str) -> None:
        self.sent.append(message)
        await self._incoming.put(json.dumps({"echo": message}))

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            await self._incoming.put(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        message = await self._incoming.get()
        if message is None:
            raise StopAsyncIteration
        return message


class _WebSocketClient:
    """Minimal ASGI WebSocket client driving the real app."""

    def __init__(self, path: str, client: Tuple[str, int] = ("127.0.0.1", 5000)):
        self._to_app: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue()
        self._from_app: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue()
        self._scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "scheme": "ws",
            "path": path,
            "raw_path": path.encode(),
            "root_path": "",
            "query_string": b"",
            "headers": [(b"host", b"testserver")],
            "client": client,
            "server": ("testserver", 80),
            "subprotocols": [],
        }
        self._task: Optional[asyncio.Task] = None

    async def connect(self) -> None:
        await self._to_app.put({"type": "websocket.connect"})
        self._task = asyncio.create_task(app(self._scope, self._to_app.get, self._from_app.put))
        message = await self.receive()
        assert message["type"] == "websocket.accept", message

    async def send_json(self, data: Any) -> None:
        await self._to_app.put({"type": "websocket.receive", "text": json.dumps(data)})

    async def send_text(self, text: str) -> None:
        await self._to_app.put({"type": "websocket.receive", "text": text})

    async def receive(self) -> Dict[str, Any]:
        return await asyncio.wait_for(self._from_app.get(), timeout=5)

    async def receive_json(self) -> Any:
        message = await self.receive()
        assert message["type"] == "websocket.send", message
        return json.loads(message["text"])

    async def expect_close(self, code: int) -> Dict[str, Any]:
        error = await self.receive_json()
        assert error["type"] == "error"
        closing = await self.receive()
        assert closing == {"type": "websocket.close", "code": code, "reason": ""} or (
            closing["type"] == "websocket.close" and closing["code"] == code
        ), closing
        await asyncio.wait_for(self._task, timeout=5)
        return error

    async def disconnect(self) -> None:
        await self._to_app.put({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(self._task, timeout=5)


@pytest.fixture
def fake_ws_connect(monkeypatch):
    captured: Dict[str, Any] = {}

    async def _connect(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        captured["ws"] = _FakeSimulatorWS()
        return captured["ws"]

    monkeypatch.setattr(asr, "_ws_connect", _connect)
    return captured


def test_ws_relays_after_first_frame_auth(simulator, fast_generation, fake_ws_connect):
    session_id = _create_session(ALICE).json()["sessionId"]

    async def _scenario():
        ws = _WebSocketClient(f"{BASE}/{session_id}/ws")
        await ws.connect()
        await ws.send_json({"type": "auth", "githubSession": ALICE})
        assert await ws.receive_json() == {"type": "auth_ok"}

        await ws.send_text("hello agent")
        assert await ws.receive_json() == {"echo": "hello agent"}

        await ws.disconnect()
        await asyncio.gather(*list(app.state.agent_simulator.background_tasks))

    _run(_scenario())

    assert fake_ws_connect["url"].endswith(f"/sessions/{session_id}/ws")
    assert fake_ws_connect["url"].startswith("ws://")
    assert fake_ws_connect["kwargs"]["additional_headers"] == {AGENT_SIMULATOR_TOKEN_HEADER: SIM_TOKEN}
    assert fake_ws_connect["ws"].sent == ["hello agent"]
    assert fake_ws_connect["ws"].closed is True
    # The session is cleaned up on the simulator and forgotten locally.
    last = simulator.requests[-1]
    assert last.method == "DELETE" and last.headers[AGENT_SIMULATOR_TOKEN_HEADER] == SIM_TOKEN
    assert len(app.state.agent_simulator.background_tasks) == 0
    assert len(app.state.agent_simulator.sessions) == 0


@pytest.mark.parametrize(
    "first_frame",
    [
        {"type": "auth", "githubSession": ""},
        {"type": "auth", "githubSession": "unknown-session"},
        {"type": "auth"},
        {"type": "hello", "githubSession": ALICE},
        "not json",
    ],
)
def test_ws_bad_or_missing_auth_closes_4401(simulator, fast_generation, fake_ws_connect, first_frame):
    session_id = _create_session(ALICE).json()["sessionId"]

    async def _scenario():
        ws = _WebSocketClient(f"{BASE}/{session_id}/ws")
        await ws.connect()
        if isinstance(first_frame, str):
            await ws.send_text(first_frame)
        else:
            await ws.send_json(first_frame)
        await ws.expect_close(4401)

    _run(_scenario())
    assert "url" not in fake_ws_connect


def test_ws_auth_frame_timeout_closes_4401(simulator, fast_generation, fake_ws_connect, monkeypatch):
    monkeypatch.setattr(asr, "AGENT_SIMULATOR_WS_AUTH_TIMEOUT_SECONDS", 0.05)
    session_id = _create_session(ALICE).json()["sessionId"]

    async def _scenario():
        ws = _WebSocketClient(f"{BASE}/{session_id}/ws")
        await ws.connect()
        error = await ws.expect_close(4401)
        assert "in time" in error["message"]

    _run(_scenario())
    assert "url" not in fake_ws_connect


def test_ws_query_param_token_is_ignored(simulator, fast_generation, fake_ws_connect, monkeypatch):
    monkeypatch.setattr(asr, "AGENT_SIMULATOR_WS_AUTH_TIMEOUT_SECONDS", 0.05)
    session_id = _create_session(ALICE).json()["sessionId"]

    async def _scenario():
        ws = _WebSocketClient(f"{BASE}/{session_id}/ws")
        ws._scope["query_string"] = f"github_session={ALICE}".encode()
        await ws.connect()
        await ws.expect_close(4401)

    _run(_scenario())


def test_ws_other_actor_closes_4404(simulator, fast_generation, fake_ws_connect):
    session_id = _create_session(ALICE).json()["sessionId"]

    async def _scenario():
        ws = _WebSocketClient(f"{BASE}/{session_id}/ws")
        await ws.connect()
        await ws.send_json({"type": "auth", "githubSession": BOB})
        await ws.expect_close(4404)

    _run(_scenario())
    assert "url" not in fake_ws_connect
    # Alice's session survives Bob's attempt.
    assert len(app.state.agent_simulator.sessions) == 1


def test_ws_invalid_session_id_closes_4400(simulator, fake_ws_connect):
    async def _scenario():
        ws = _WebSocketClient(f"{BASE}/not-a-uuid/ws")
        await ws.connect()
        await ws.expect_close(4400)

    _run(_scenario())


# ---------------------------------------------------------------------------
# Starting again after the page was reloaded or closed during a start
# ---------------------------------------------------------------------------

async def _start(github_session: str) -> httpx.Response:
    return await _send("POST", f"{BASE}/sessions", github_session, json=_session_payload())


async def _start_and_leave(github_session: str, leave: asyncio.Event) -> None:
    """``POST /sessions`` from a client whose connection drops when ``leave`` is set."""
    body = [{"type": "http.request", "body": json.dumps(_session_payload()).encode(), "more_body": False}]

    async def _receive():
        if body:
            return body.pop()
        await leave.wait()
        return {"type": "http.disconnect"}

    async def _nobody_reads(_message):
        pass

    await app({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": f"{BASE}/sessions", "raw_path": f"{BASE}/sessions".encode(), "root_path": "", "query_string": b"",
        "headers": [(b"host", b"testserver"), (b"content-type", b"application/json"),
                    (b"x-github-session", github_session.encode())],
        "client": ("127.0.0.1", 123), "server": ("testserver", 80),
    }, _receive, _nobody_reads)


async def _open_chat(session_id: str, github_session: str) -> _WebSocketClient:
    chat = _WebSocketClient(f"{BASE}/{session_id}/ws")
    await chat.connect()
    await chat.send_json({"type": "auth", "githubSession": github_session})
    assert await chat.receive_json() == {"type": "auth_ok"}
    return chat


def _deleted(simulator) -> List[str]:
    return [request.url.path.rsplit("/", 1)[-1] for request in simulator.requests if request.method == "DELETE"]


def test_start_again_after_leaving_during_a_start(simulator, fast_generation):
    async def _scenario():
        simulator.creating, simulator.create_gate, leave = asyncio.Event(), asyncio.Event(), asyncio.Event()
        dropped = asyncio.create_task(_start_and_leave(ALICE, leave))
        await simulator.creating.wait()
        leave.set()
        again = asyncio.create_task(_start(ALICE))
        await asyncio.sleep(0.05)
        simulator.create_gate.set()
        await dropped
        return await again

    # Far longer than the test may take: this start is freed by its dropped connection.
    response = _run(asyncio.wait_for(_scenario(), timeout=2.5))
    assert response.status_code == 200, response.text
    assert simulator.running == [response.json()["sessionId"]]
    # The user never held more than the one session the cap allows.
    assert simulator.most_running == 1


def test_a_start_whose_client_left_before_the_simulator_was_asked_creates_nothing(simulator, monkeypatch):
    async def _scenario():
        generating, leave = asyncio.Event(), asyncio.Event()

        async def _slow_generation(*_args):
            generating.set()
            await asyncio.sleep(0.1)
            return "print('agent')", "platforms: {}\n", [], {}, []

        monkeypatch.setattr(asr, "_generate_agent_code_and_config", _slow_generation)
        dropped = asyncio.create_task(_start_and_leave(ALICE, leave))
        await generating.wait()
        leave.set()
        await dropped

    _run(_scenario())
    assert simulator.requests == []
    assert len(app.state.agent_simulator.sessions) == 0


def test_start_again_when_nobody_received_the_answer(simulator, fast_generation, monkeypatch):
    """The answer was on its way when the page went: the session is there, but no chat opens."""
    monkeypatch.setattr(agent_simulation, "CHAT_OPEN_GRACE_SECONDS", 0.2)
    lost = _create_session(ALICE).json()["sessionId"]
    response = _create_session(ALICE)
    assert response.status_code == 200, response.text
    assert simulator.running == [response.json()["sessionId"]]
    assert simulator.most_running == 1
    # The replaced session is not the user's any more, and its chat does not open.
    assert _request("GET", f"{BASE}/sessions/{lost}/files", ALICE).status_code == 404


def test_a_simulation_that_another_tab_is_opening_is_not_ended(simulator, fast_generation, fake_ws_connect):
    async def _scenario():
        first = (await _start(ALICE)).json()["sessionId"]
        second = asyncio.create_task(_start(ALICE))
        await asyncio.sleep(0.05)  # the second start arrives before the first tab's chat is open
        chat = await _open_chat(first, ALICE)
        response = await second
        assert response.status_code == 429
        assert simulator.running == [first] and _deleted(simulator) == []
        await chat.disconnect()

    _run(_scenario())


def test_start_again_when_the_chat_could_not_be_opened(simulator, fast_generation, monkeypatch):
    monkeypatch.setattr(agent_simulation, "CHAT_OPEN_GRACE_SECONDS", 0)

    async def _refuse(*_args, **_kwargs):
        raise OSError("simulator WebSocket is not reachable")

    monkeypatch.setattr(asr, "_ws_connect", _refuse)

    async def _scenario():
        first = (await _start(ALICE)).json()["sessionId"]
        chat = await _open_chat(first, ALICE)
        await chat.expect_close(1011)
        response = await _start(ALICE)
        assert response.status_code == 200, response.text
        assert simulator.running == [response.json()["sessionId"]]

    _run(_scenario())


def test_a_start_never_replaces_the_session_of_another_user(simulator, fast_generation, monkeypatch):
    monkeypatch.setattr(agent_simulation, "CHAT_OPEN_GRACE_SECONDS", 0)
    alices = _create_session(ALICE).json()["sessionId"]
    first = _create_session(BOB).json()["sessionId"]
    second = _create_session(BOB).json()["sessionId"]
    assert _deleted(simulator) == [first]
    assert simulator.running == [alices, second]
    assert _request("GET", f"{BASE}/sessions/{alices}/files", ALICE).status_code == 200


def test_with_room_for_two_only_the_abandoned_session_is_replaced(monkeypatch):
    monkeypatch.setattr(agent_simulation, "CHAT_OPEN_GRACE_SECONDS", 0)
    registry = SimulationSessionRegistry(max_sessions_per_actor=2, ttl_seconds=900)

    async def _scenario():
        used, replaced = await registry.reserve_or_replace("actor")
        assert replaced is None
        registry.mark_answered(used)
        assert registry.open_chat(used, "actor")
        assert not registry.open_chat(used, "somebody else")
        abandoned, replaced = await registry.reserve_or_replace("actor")
        assert replaced is None  # there was room
        registry.mark_answered(abandoned)

        newest, replaced = await registry.reserve_or_replace("actor")
        assert replaced == abandoned
        assert registry.is_owner(used, "actor") and registry.is_owner(newest, "actor")
        assert not registry.is_owner(abandoned, "actor")

    _run(_scenario())


@pytest.mark.parametrize("key", ["bodies", "actions", "fallbackBodies", "fallbackActions"])
def test_custom_code_is_restricted_under_every_action_row_key(simulator, key):
    """The converter reads ``actions`` / ``fallbackActions`` before the legacy
    ``bodies`` / ``fallbackBodies``; the gate must check all four keys."""
    model = _agent_model()
    data = model["nodes"][0]["data"]
    data["bodies"], data["fallbackBodies"] = [], []
    data[key] = [{"id": "c1", "actionType": "CustomCodeAction",
                  "code": "def act(session):\n    session.reply('CUSTOMMARK')\n"}]
    resp = _request("POST", f"{BASE}/sessions", ALICE, json=_session_payload(model))
    assert resp.status_code == 403
    assert simulator.requests == []
