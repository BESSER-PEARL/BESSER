"""Retries back off with +/-20% jitter, so clients throttled together do not retry together.

``backoff_seconds`` was ``INITIAL_BACKOFF * 2**attempt`` exactly: every run that
hit the same 503 or 429 at the same moment retried at the same instant, and hit
the provider together again. A server's ``Retry-After`` is the server's own
schedule and is honoured as given, never shortened.
"""

import types

from besser.llm import retry


def _error(status=503, headers=None):
    return types.SimpleNamespace(status_code=status, response=types.SimpleNamespace(headers=headers or {}))


def test_the_exponential_backoff_is_jittered_by_twenty_percent_and_never_exceeds_the_cap():
    attempt = 1
    base = retry.INITIAL_BACKOFF * 2 ** attempt
    draws = [retry.backoff_seconds(_error(), attempt) for _ in range(100)]

    assert min(draws) <= base * 0.85 and max(draws) >= base * 1.15
    assert all(base * 0.8 <= d <= base * 1.2 for d in draws)
    assert all(d <= retry.MAX_BACKOFF for d in draws)


def test_a_backoff_at_the_cap_is_jittered_below_it_never_above():
    draws = [retry.backoff_seconds(_error(), attempt=10) for _ in range(100)]
    assert all(retry.MAX_BACKOFF * 0.8 <= d <= retry.MAX_BACKOFF for d in draws)
    assert min(draws) < retry.MAX_BACKOFF
    rate_limited = [retry.backoff_seconds(_error(429), attempt=10) for _ in range(100)]
    assert all(d <= retry.RATELIMIT_MAX_BACKOFF for d in rate_limited)


def test_a_retry_after_is_returned_unjittered():
    draws = {retry.backoff_seconds(_error(429, {"retry-after": "7"}), attempt=2) for _ in range(100)}
    assert draws == {7.0}
