"""Use of the server's own OpenAI key on behalf of a request.

A request that brings its own key is not limited here. One that relies on the
server's ``OPENAI_API_KEY`` needs a GitHub session, an allowed model, an input
within the size limit and a place under the account's rate limit. An installation
without GitHub sign-in can drop the first condition only
(``BESSER_SERVER_AI_ALLOW_ANONYMOUS``); the rate limit then counts per client address.
``dependencies.guard_server_ai_key`` installs a :class:`ServerAIKeyGuard` on
every request, so a new route is covered without doing anything.
"""

from __future__ import annotations

from threading import Lock
from typing import Optional

from fastapi import HTTPException
from starlette.requests import HTTPConnection

from besser.generators.agents.agent_personalization import DEFAULT_OPENAI_MODEL
from besser.llm.environment_key import EnvironmentKeyRefused
from besser.utilities.web_modeling_editor.backend.services.agent_simulation import SlidingWindowRateLimiter
from besser.utilities.web_modeling_editor.backend.settings import BackendSettings, get_settings

#: Models a request may run on the server's key. Add one only while OpenAI serves it.
SERVER_KEY_MODELS = (DEFAULT_OPENAI_MODEL,)

# Accounts tracked at once; bounds the limiter's memory, not the use of the key.
_MAX_TRACKED_ACCOUNTS = 10_000

_OWN_KEY_HINT = "or send your own OpenAI API key with the request"


class ServerAIKeyRefused(HTTPException, EnvironmentKeyRefused):
    """A call that may not use the server's key, as the HTTP answer the client gets."""

    def __str__(self) -> str:
        return self.detail


class GitHubSessionExpired(ServerAIKeyRefused):
    """The request sent a GitHub session this server does not know (any more)."""


def server_ai_rate_limiter(settings: Optional[BackendSettings] = None) -> SlidingWindowRateLimiter:
    """The per-account limiter of one app, kept on ``app.state.server_ai_limiter``."""
    settings = settings or get_settings()
    return SlidingWindowRateLimiter(
        window_seconds=settings.server_ai_rate_limit_window_seconds,
        max_requests=settings.server_ai_rate_limit_max_requests,
        max_keys=_MAX_TRACKED_ACCOUNTS,
        subject="AI features on the server's key",
    )


class ServerAIKeyGuard:
    """Decides, for one request, whether its LLM and speech calls may use the server's key.

    The session and the rate limit are looked up at the first such call only: a
    request that never uses the key costs nothing and counts for nothing.
    """

    def __init__(self, connection: HTTPConnection, settings: BackendSettings):
        self._connection = connection
        self._settings = settings
        self._max_input_chars = settings.server_ai_max_input_chars
        self._admitted = False
        self._chars = 0
        self._lock = Lock()  # a spec-driven run calls generators from several threads

    def __call__(self, model: Optional[str], chars: int) -> None:
        with self._lock:
            account = None if self._admitted else self._account()
            if model is not None and model not in SERVER_KEY_MODELS:
                raise ServerAIKeyRefused(400, (
                    f"This model is not available on the server's key. Use {' or '.join(SERVER_KEY_MODELS)}, "
                    f"{_OWN_KEY_HINT}."))
            if self._chars + chars > self._max_input_chars:
                raise ServerAIKeyRefused(413, (
                    f"The request sends more than {self._max_input_chars} characters to the AI model. "
                    f"Send less content, {_OWN_KEY_HINT}."))
            if account is not None:
                self._count_request(account)
                self._admitted = True
            self._chars += chars

    def _account(self) -> str:
        """Who the request counts for: the GitHub account of its session, else its session, else its
        client address when the server allows that; refused otherwise."""
        session_id = self._connection.headers.get("X-GitHub-Session")
        session = self._connection.app.state.github_sessions.user_tokens.get(session_id) if session_id else None
        if session:
            # By account, so that signing in again does not reset the limit.
            user_id = session.get("user_id")
            return f"user:{user_id}" if user_id is not None else f"session:{session_id}"
        if self._settings.server_ai_allow_anonymous:
            client = self._connection.client
            return f"ip:{client.host}" if client else "anonymous"
        if not self._settings.github_client_id:
            # Not a 401: nobody can sign in here, so the editor must not ask for it.
            raise ServerAIKeyRefused(403, (
                "This AI feature needs GitHub sign-in, which is not set up on this server. Its operator can set "
                "BESSER_SERVER_AI_ALLOW_ANONYMOUS=true to allow it without. Your own OpenAI API key also works."))
        if session_id:
            raise GitHubSessionExpired(401, f"GitHub session expired. Please sign in again, {_OWN_KEY_HINT}.")
        raise ServerAIKeyRefused(401, f"Sign in with GitHub to use this AI feature, {_OWN_KEY_HINT}.")

    def _count_request(self, account: str) -> None:
        try:
            self._connection.app.state.server_ai_limiter.check(account)
        except HTTPException as limited:
            raise ServerAIKeyRefused(limited.status_code, limited.detail, limited.headers) from None
