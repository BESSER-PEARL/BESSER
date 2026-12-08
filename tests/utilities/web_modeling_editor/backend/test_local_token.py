"""The desktop sidecar's per-launch token (``BESSER_LOCAL_TOKEN``, header ``X-BESSER-Local-Token``)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap

import httpx
import pytest
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from besser.utilities.web_modeling_editor.backend.middleware import (
    LOCAL_TOKEN_HEADER,
    LocalTokenMiddleware,
)

TOKEN = "a" * 64
UNAUTHORIZED = {"detail": "missing or invalid local token"}


def _app(token: str | None) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/besser_api/stream")
    def stream():
        async def frames():
            for n in range(3):
                yield f"data: {n}\n\n"
        return StreamingResponse(frames(), media_type="text/event-stream")

    @app.post("/besser_api/echo")
    async def echo(body: dict):
        return body

    app.add_middleware(LocalTokenMiddleware, token=token)
    app.add_middleware(CORSMiddleware, allow_origins=["app://besser"], allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type", LOCAL_TOKEN_HEADER])
    return app


def _call(app, method: str, url: str, **kwargs) -> httpx.Response:
    async def go():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            return await client.request(method, url, **kwargs)
    return asyncio.run(go())


@pytest.mark.parametrize("token", [None, ""])
def test_without_a_token_nothing_changes(token):
    app = _app(token)
    assert _call(app, "GET", "/health").json() == {"status": "ok"}
    assert _call(app, "POST", "/besser_api/echo", json={"a": 1}).json() == {"a": 1}


@pytest.mark.parametrize(("method", "url", "kwargs"), [
    ("GET", "/health", {}),
    ("GET", "/besser_api/stream", {}),
    ("POST", "/besser_api/echo", {"json": {"a": 1}}),
])
@pytest.mark.parametrize("headers", [{}, {LOCAL_TOKEN_HEADER: "wrong"}, {LOCAL_TOKEN_HEADER: TOKEN[:-1]},
                                     {LOCAL_TOKEN_HEADER: ""}])
def test_a_request_without_the_token_is_refused(method, url, kwargs, headers):
    response = _call(_app(TOKEN), method, url, headers=headers, **kwargs)
    assert response.status_code == 401
    assert response.json() == UNAUTHORIZED


def test_a_request_with_the_token_goes_through_including_sse():
    app = _app(TOKEN)
    headers = {LOCAL_TOKEN_HEADER: TOKEN}
    assert _call(app, "GET", "/health", headers=headers).json() == {"status": "ok"}
    assert _call(app, "POST", "/besser_api/echo", headers=headers, json={"a": 1}).json() == {"a": 1}
    stream = _call(app, "GET", "/besser_api/stream", headers=headers)
    assert stream.status_code == 200
    assert stream.text == "data: 0\n\ndata: 1\n\ndata: 2\n\n"


def test_a_cors_preflight_needs_no_token_and_allows_the_header():
    response = _call(_app(TOKEN), "OPTIONS", "/besser_api/echo", headers={
        "Origin": "app://besser", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": LOCAL_TOKEN_HEADER.lower()})
    assert response.status_code == 200
    assert LOCAL_TOKEN_HEADER.lower() in response.headers["access-control-allow-headers"].lower()


def test_a_refusal_carries_cors_headers_so_the_editor_can_read_it():
    response = _call(_app(TOKEN), "GET", "/health", headers={"Origin": "app://besser"})
    assert response.status_code == 401
    assert response.headers["access-control-allow-origin"] == "app://besser"


def test_the_backend_app_enforces_the_variable():
    """The real app reads ``BESSER_LOCAL_TOKEN`` once at import, so check it in a fresh interpreter."""
    script = textwrap.dedent(f"""
        import asyncio, json, httpx
        from besser.utilities.web_modeling_editor.backend.backend import app

        async def call(method, url, headers):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
                r = await client.request(method, url, headers=headers)
                return [r.status_code, r.headers.get("access-control-allow-headers", "")]

        good = {{"{LOCAL_TOKEN_HEADER}": "{TOKEN}"}}
        preflight = {{"Origin": "app://besser", "Access-Control-Request-Method": "GET",
                      "Access-Control-Request-Headers": "{LOCAL_TOKEN_HEADER.lower()}"}}
        print(json.dumps({{
            "health": asyncio.run(call("GET", "/health", {{}}))[0],
            "health_ok": asyncio.run(call("GET", "/health", good))[0],
            "root": asyncio.run(call("GET", "/besser_api/", {{}}))[0],
            "root_ok": asyncio.run(call("GET", "/besser_api/", good))[0],
            "preflight": asyncio.run(call("OPTIONS", "/besser_api/", preflight)),
        }}))
    """)
    env = {**os.environ, "BESSER_LOCAL_TOKEN": TOKEN, "CORS_ORIGINS": "app://besser"}
    done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True,
                          timeout=300, check=True)
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["health"] == 401 and result["root"] == 401
    # Past the token, /health answers for itself: 503 here, since ASGITransport runs no lifespan
    # and so no spec-driven run store (backend._unavailable_reason).
    assert result["health_ok"] in (200, 503) and result["root_ok"] == 200
    assert result["preflight"][0] == 200
    assert LOCAL_TOKEN_HEADER.lower() in result["preflight"][1].lower()


def _websocket(token: str | None, query: bytes, extensions: dict | None = None) -> list[dict]:
    """Run one WebSocket handshake through the middleware; the inner app accepts and closes."""
    sent: list[dict] = []
    incoming = [{"type": "websocket.connect"}]

    async def inner(scope, receive, send):
        await receive()
        await send({"type": "websocket.accept"})
        await send({"type": "websocket.close", "code": 1000})

    async def receive():
        return incoming.pop(0) if incoming else {"type": "websocket.disconnect", "code": 1000}

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "path": "/besser_api/simulation/x/ws", "query_string": query,
             "headers": [], "extensions": extensions or {}}
    asyncio.run(LocalTokenMiddleware(inner, token=token)(scope, receive, send))
    return sent


def test_a_websocket_with_the_token_in_its_query_is_accepted():
    assert _websocket(TOKEN, b"token=" + TOKEN.encode())[0] == {"type": "websocket.accept"}
    assert _websocket(None, b"")[0] == {"type": "websocket.accept"}


@pytest.mark.parametrize("query", [b"", b"token=wrong", b"token=", b"other=" + TOKEN.encode()])
def test_a_websocket_without_the_token_is_closed_with_4401(query):
    assert _websocket(TOKEN, query) == [{"type": "websocket.close", "code": 4401}]


def test_a_websocket_without_the_token_gets_a_401_where_the_server_can_send_one():
    sent = _websocket(TOKEN, b"", extensions={"websocket.http.response": {}})
    assert sent[0]["type"] == "websocket.http.response.start" and sent[0]["status"] == 401
    assert json.loads(sent[1]["body"]) == UNAUTHORIZED


def test_a_websocket_may_also_send_the_header():
    sent: list[dict] = []

    async def inner(scope, receive, send):
        await send({"type": "websocket.accept"})

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "websocket", "query_string": b"",
             "headers": [(LOCAL_TOKEN_HEADER.lower().encode(), TOKEN.encode())]}
    asyncio.run(LocalTokenMiddleware(inner, token=TOKEN)(scope, receive, send))
    assert sent == [{"type": "websocket.accept"}]
