"""How long a spent quota lasts, read from the provider's message.

The free tier's gateway answered the primary's weekly limit with "Your limit
resets at 2026-12-10T17:10:31Z" (9 December 2026). Later runs skip that model
until then (harness audit F1).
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


def test_the_reset_time_in_the_message_is_the_expiry():
    seconds = retry.quota_reset_seconds(_429(
        f"You've reached your weekly usage limit for your plan. Your limit resets at {_iso(timedelta(hours=2))}."))
    assert 7190 < seconds <= 7200


@pytest.mark.parametrize("message", [
    "Daily quota exhausted for this model; quota resets at 00:00Z",  # no date: not a time to trust
    f"Your limit resets at {_iso(timedelta(hours=-1))}.",             # already past
    "Your limit resets at 2026-13-45T99:00:00Z.",                    # not a date
], ids=["no-date", "past", "not-a-date"])
def test_no_usable_reset_time_gives_none(message):
    assert retry.quota_reset_seconds(_429(message)) is None
