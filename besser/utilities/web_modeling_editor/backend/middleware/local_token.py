"""Per-launch token for a backend that runs as a local sidecar of the desktop app.

The desktop app starts this backend on ``127.0.0.1``, where every process of every user on the
machine can reach it. It draws a random token at each launch and passes it in
``BESSER_LOCAL_TOKEN``; with the variable set, every HTTP request, ``/health`` and the SSE streams
included, must carry it in the ``X-BESSER-Local-Token`` header or gets a 401. CORS preflights
(``OPTIONS``) carry no custom header, so they pass. Unset or empty, nothing changes: the hosted
deployment never sets it. The contract is shared with the desktop app and the modeling agent
(``LOCAL_TOKEN_ENV`` / ``LOCAL_TOKEN_HEADER`` in the editor's ``packages/desktop/src/backend/localToken.ts``).

WebSockets are not covered: the only one, the agent simulator's, authenticates with its own first
frame, and the agent simulator is not part of the desktop runtime.
"""

from __future__ import annotations

import hmac
import json

LOCAL_TOKEN_HEADER = "X-BESSER-Local-Token"
_HEADER_KEY = LOCAL_TOKEN_HEADER.lower().encode("latin-1")
_UNAUTHORIZED_BODY = json.dumps({"detail": "missing or invalid local token"}).encode()


class LocalTokenMiddleware:
    """Refuse HTTP requests without the launch token, when one is configured.

    Pure ASGI (like ``RequestSizeLimitMiddleware``), so streaming responses pass through untouched.
    """

    def __init__(self, app, token: str | None = None):
        self.app = app
        self._token = token.encode("utf-8") if token else None

    async def __call__(self, scope, receive, send):
        if self._token is None or scope.get("type") != "http" or scope.get("method") == "OPTIONS":
            return await self.app(scope, receive, send)
        presented = next((value for key, value in scope.get("headers") or [] if key == _HEADER_KEY), b"")
        if hmac.compare_digest(presented, self._token):
            return await self.app(scope, receive, send)
        await send({
            "type": "http.response.start",
            "status": 401,
            "headers": [(b"content-type", b"application/json"),
                        (b"content-length", str(len(_UNAUTHORIZED_BODY)).encode())],
        })
        await send({"type": "http.response.body", "body": _UNAUTHORIZED_BODY})
