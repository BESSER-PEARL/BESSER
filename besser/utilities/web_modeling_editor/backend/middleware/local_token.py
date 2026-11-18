"""Per-launch token for a backend that runs as a local sidecar of the desktop app.

The desktop app starts this backend on ``127.0.0.1``, where every process of every user on the
machine can reach it. It draws a random token at each launch and passes it in
``BESSER_LOCAL_TOKEN``; with the variable set, every HTTP request, ``/health`` and the SSE streams
included, must carry it in the ``X-BESSER-Local-Token`` header or gets a 401. CORS preflights
(``OPTIONS``) carry no custom header, so they pass. A browser WebSocket cannot send a header either,
so a WebSocket handshake (the agent simulator's) may carry it as the ``token`` query parameter
instead of the header; without it the handshake is refused with 401 where the server supports that, else
closed with code 4401. Unset or empty, nothing changes: the hosted
deployment never sets it. The contract is shared with the desktop app and the modeling agent
(``LOCAL_TOKEN_ENV`` / ``LOCAL_TOKEN_HEADER`` in the editor's ``packages/desktop/src/backend/localToken.ts``).
"""

from __future__ import annotations

import hmac
import json
from urllib.parse import parse_qs

LOCAL_TOKEN_HEADER = "X-BESSER-Local-Token"
_HEADER_KEY = LOCAL_TOKEN_HEADER.lower().encode("latin-1")
_UNAUTHORIZED_BODY = json.dumps({"detail": "missing or invalid local token"}).encode()
_UNAUTHORIZED_HEADERS = [(b"content-type", b"application/json"),
                         (b"content-length", str(len(_UNAUTHORIZED_BODY)).encode())]
# Application close code for a refused WebSocket: 4000-4999 is free for applications, 4401 mirrors 401.
WEBSOCKET_UNAUTHORIZED_CLOSE_CODE = 4401


class LocalTokenMiddleware:
    """Refuse HTTP requests and WebSocket handshakes without the launch token, when one is configured.

    Pure ASGI (like ``RequestSizeLimitMiddleware``), so streaming responses pass through untouched.
    """

    def __init__(self, app, token: str | None = None):
        self.app = app
        self._token = token.encode("utf-8") if token else None

    async def __call__(self, scope, receive, send):
        kind = scope.get("type")
        if self._token is None or kind not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        if kind == "http":
            if scope.get("method") == "OPTIONS" or self._matches(self._header(scope)):
                return await self.app(scope, receive, send)
            await send({"type": "http.response.start", "status": 401, "headers": _UNAUTHORIZED_HEADERS})
            await send({"type": "http.response.body", "body": _UNAUTHORIZED_BODY})
            return None
        if self._matches(self._query_token(scope)) or self._matches(self._header(scope)):
            return await self.app(scope, receive, send)
        await receive()  # the websocket.connect message
        if "websocket.http.response" in (scope.get("extensions") or {}):
            await send({"type": "websocket.http.response.start", "status": 401, "headers": _UNAUTHORIZED_HEADERS})
            await send({"type": "websocket.http.response.body", "body": _UNAUTHORIZED_BODY})
        else:
            await send({"type": "websocket.close", "code": WEBSOCKET_UNAUTHORIZED_CLOSE_CODE})
        return None

    def _matches(self, presented: bytes) -> bool:
        return self._token is not None and hmac.compare_digest(presented, self._token)

    @staticmethod
    def _header(scope) -> bytes:
        return next((value for key, value in scope.get("headers") or [] if key == _HEADER_KEY), b"")

    @staticmethod
    def _query_token(scope) -> bytes:
        query = parse_qs((scope.get("query_string") or b"").decode("latin-1"))
        return (query.get("token") or [""])[0].encode("latin-1")
