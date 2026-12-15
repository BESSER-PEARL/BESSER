"""Retries back off with +/-20% jitter, so clients throttled together do not retry together.

``backoff_seconds`` was ``INITIAL_BACKOFF * 2**attempt`` exactly: every run that
hit the same 503 or 429 at the same moment retried at the same instant, and hit
the provider together again. A server's ``Retry-After`` is the server's own
schedule and is honoured as given, never shortened.
"""

import types

import pytest

from besser.llm import retry


def _error(status=503, headers=None):
    return types.SimpleNamespace(status_code=status, response=types.SimpleNamespace(headers=headers or {}))


@pytest.mark.parametrize("status, attempt, base, cap", [
    (503, 0, retry.INITIAL_BACKOFF, retry.MAX_BACKOFF),
    (503, 1, 2 * retry.INITIAL_BACKOFF, retry.MAX_BACKOFF),
    (503, 10, retry.MAX_BACKOFF, retry.MAX_BACKOFF),
    (429, 10, retry.RATELIMIT_MAX_BACKOFF, retry.RATELIMIT_MAX_BACKOFF),
])
@pytest.mark.parametrize("factor", [0.8, 1.0, 1.2])
def test_exponential_backoff_with_capped_jitter(monkeypatch, status, attempt, base, cap, factor):
    def draw(low, high):
        assert (low, high) == pytest.approx((0.8, 1.2))
        return factor

    monkeypatch.setattr(retry, "_uniform", draw)
    assert retry.backoff_seconds(_error(status), attempt) == pytest.approx(min(base * factor, cap))


def test_a_retry_after_is_returned_unjittered(monkeypatch):
    def unexpected_draw(*args):
        pytest.fail("Retry-After should bypass jitter")

    monkeypatch.setattr(retry, "_uniform", unexpected_draw)
    assert retry.backoff_seconds(_error(429, {"retry-after": "7"}), attempt=2) == 7.0
