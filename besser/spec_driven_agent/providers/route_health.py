"""Fallback-chain routes that recently failed, remembered across the runs of one process.

Each run builds its own client, and what a client learns about its fallback
chain (a spent quota, a model that only times out) used to end with the run,
so every run walked the same dead steps again: 125-280 s per free-tier run on
experimental on 9 December 2026, between the primary's weekly-limit 429 and
the 524 of the next model (harness audit F1). A later client reads these marks
and starts past such a step.

A route is a model on one endpoint with one bearer (the bearer is kept as a
hash), so one user's key never decides for another's. A mark on the model
slot ``None`` covers the whole account behind that endpoint and bearer.

Marks are written only after a real failure of a call, never when a step is
skipped because of a mark, so a skip does not renew one. A spent quota is
marked at once; a timeout status or an unknown model needs a second failure
within the expiry. The record is per process: another worker process learns on
its own.
"""

from __future__ import annotations

import hashlib
import threading
import time

QUOTA = "quota"
UNAVAILABLE = "unavailable"
# Failures of one route within the expiry before it is marked unavailable.
STRIKES_TO_MARK = 2

# The clock of every mark; tests replace it.
_now = time.monotonic

_lock = threading.Lock()
_marks: dict[tuple, tuple[str, float]] = {}
_strikes: dict[tuple, list[float]] = {}


def _key(base_url: str | None, bearer: str | None, model: str | None) -> tuple:
    return (base_url or "", hashlib.sha256((bearer or "").encode()).hexdigest()[:16], model)


def _mark(key: tuple, state: str, seconds: float) -> None:
    """Mark ``key`` for ``seconds``; a later expiry already there is kept."""
    until = _now() + seconds
    current = _marks.get(key)
    if current is None or current[1] < until:
        _marks[key] = (state, until)


def mark_spent(base_url: str | None, bearer: str | None, model: str | None, seconds: float) -> None:
    """A spent quota of ``model`` (``None``: of the whole account), for ``seconds``."""
    with _lock:
        _mark(_key(base_url, bearer, model), QUOTA, seconds)


def strike_unavailable(base_url: str | None, bearer: str | None, model: str, seconds: float) -> bool:
    """One failed call of ``model`` that a later call would likely repeat (a gateway timeout, an
    unknown model). The ``STRIKES_TO_MARK``-th within ``seconds`` marks it for ``seconds``; True then."""
    key = _key(base_url, bearer, model)
    with _lock:
        now = _now()
        recent = [at for at in _strikes.get(key, ()) if now - at < seconds] + [now]
        _strikes[key] = recent
        if len(recent) < STRIKES_TO_MARK:
            return False
        _mark(key, UNAVAILABLE, seconds)
        return True


def known_down(base_url: str | None, bearer: str | None, model: str, *, account: bool = True) -> str | None:
    """``QUOTA`` or ``UNAVAILABLE`` while a mark on ``model`` (or, with ``account``, on its
    whole account) holds, else None."""
    keys = [_key(base_url, bearer, model)]
    if account:
        keys.append(_key(base_url, bearer, None))
    with _lock:
        now = _now()
        for key in keys:
            mark = _marks.get(key)
            if mark is None:
                continue
            if mark[1] <= now:
                del _marks[key]
                continue
            return mark[0]
    return None


def clear(base_url: str | None, bearer: str | None, model: str, *, account: bool = True) -> None:
    """``model`` answered: its mark (and, with ``account``, its account's) no longer holds."""
    with _lock:
        _marks.pop(_key(base_url, bearer, model), None)
        if account:
            _marks.pop(_key(base_url, bearer, None), None)


def reset() -> None:
    """Forget every mark and failure (tests)."""
    with _lock:
        _marks.clear()
        _strikes.clear()
