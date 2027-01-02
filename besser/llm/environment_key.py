"""Who may use the OpenAI key found in this process's environment.

A library or command line user spends their own ``OPENAI_API_KEY``: nothing is
checked. A server that runs generators for other people installs a guard for
each request (:func:`guard_environment_key`), and every call about to use that
key asks it first (:func:`check_environment_key`), before a client is built.
"""

from __future__ import annotations

import os
from contextvars import ContextVar
from typing import Callable, Optional

OPENAI_API_KEY_ENV_VAR = "OPENAI_API_KEY"

#: ``guard(model, chars)`` returns when the call may use the key, else raises
#: :class:`EnvironmentKeyRefused`. ``model`` is None when the caller cannot choose it.
EnvironmentKeyGuard = Callable[[Optional[str], int], None]

_guard: ContextVar[Optional[EnvironmentKeyGuard]] = ContextVar("besser_environment_key_guard", default=None)


class EnvironmentKeyRefused(Exception):
    """The guard refused a call with the environment's key. Never replaced by a fallback result."""


def guard_environment_key(guard: Optional[EnvironmentKeyGuard]) -> None:
    """Ask ``guard`` before each use of the environment's key, in this context and those copied from it."""
    _guard.set(guard)


def check_environment_key(api_key: str, *, chars: int, model: Optional[str] = None) -> None:
    """Raise :class:`EnvironmentKeyRefused` when ``api_key`` is the environment's and the guard refuses it.

    Args:
        api_key: The key the call is about to use; any other key than the environment's passes.
        chars: Characters of input the call sends.
        model: The model, when the caller of the server can choose it.
    """
    guard = _guard.get()
    if guard is not None and api_key.strip() == os.getenv(OPENAI_API_KEY_ENV_VAR, "").strip():
        guard(model, chars)
