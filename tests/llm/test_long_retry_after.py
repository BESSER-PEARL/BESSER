"""A 429 that asks for more than a minute is a spent quota, not a throttle.

A 429 may carry a Retry-After of an hour: no retry inside a call's backoff
(30 s cap) outlasts it, so the fallback chain should move on at once, and
later runs skip the model for that long (open-models research R6, 9 December 2026).
"""

from datetime import datetime, timedelta, timezone

import httpx
import openai
import pytest

from besser.llm import retry

_REQUEST = httpx.Request("POST", "https://gateway.example.org/v1/chat/completions")


def _429(message: str = "Too many requests", headers: dict | None = None):
    return openai.RateLimitError(f"Error code: 429 - {{'error': {{'message': {message!r}}}}}",
                                 response=httpx.Response(429, request=_REQUEST, headers=headers or {}), body=None)


def _iso(delta: timedelta) -> str:
    return (datetime.now(timezone.utc) + delta).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


@pytest.mark.parametrize("headers, long_wait", [
    ({"retry-after": "3600"}, True),
    ({"retry-after-ms": "61000"}, True),
    ({"retry-after": "60"}, False),
    ({"retry-after": "5"}, False),
    ({}, False),
])
def test_a_429_asking_for_more_than_a_minute_is_a_long_wait(headers, long_wait):
    assert retry.asks_long_wait(_429(headers=headers)) is long_wait


def test_a_long_retry_after_on_another_status_is_no_quota():
    error = openai.InternalServerError("Error code: 503", body=None,
                                       response=httpx.Response(503, request=_REQUEST, headers={"retry-after": "600"}))
    assert retry.asks_long_wait(error) is False


def test_a_long_retry_after_is_the_expiry_when_the_message_names_no_time():
    assert retry.quota_reset_seconds(_429(headers={"retry-after": "3600"})) == 3600
