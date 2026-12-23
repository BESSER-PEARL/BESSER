"""The retry policy every LLM call in BESSER shares.

Which statuses are worth retrying, how long to wait, and which 429s are a
spent quota that no retry will fix. The functions read an error the way the
provider SDKs raise it: an HTTP status on the error or on its ``response``,
the response's headers, and the provider's message in ``str(error)``.
"""

from __future__ import annotations

import random
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

#: Statuses retried besides every 5xx.
RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}

INITIAL_BACKOFF = 0.5  # seconds
MAX_BACKOFF = 5.0  # seconds, cap for ordinary (5xx/timeout) retries
# Rate limits (429) need a longer ceiling: some providers (notably Mistral)
# throttle hard and only recover after several seconds. The same value caps a
# server's Retry-After.
RATELIMIT_MAX_BACKOFF = 30.0  # seconds
# A 429 asking to wait longer than this is a spent allowance, not a throttle: the
# retries of one call, at most RATELIMIT_MAX_BACKOFF apart, would not outlast it.
LONG_RETRY_AFTER_SECONDS = 60.0
# Spread of the exponential backoff (+/-20%), so clients throttled together do not all retry
# at the same instant and hit the provider together again. A server's Retry-After is not jittered.
BACKOFF_JITTER = 0.2

# The draw behind the jitter; a test pins it with ``monkeypatch.setattr(retry, "_uniform", ...)``.
_uniform = random.uniform

# A status in the text only counts next to a status word: a bare "401" or
# "500" also occurs inside token counts ("140133 tokens", "205000 tokens").
_STATUS_IN_TEXT_RE = re.compile(
    r"\b(?:error code|status(?: code)?|http(?:/[\d.]+)?)\s*[:=]?\s*([1-5]\d\d)\b",
    re.IGNORECASE,
)

# The HTTP status each provider documents for the word its error body carries as ``code`` or
# ``type``. ``insufficient_quota`` is left out: ``is_quota_exhausted`` reads it from the text.
_STATUS_OF_ERROR_WORD = {
    "invalid_request_error": 400, "context_length_exceeded": 400,
    "authentication_error": 401, "invalid_api_key": 401,
    "permission_error": 403,
    "not_found_error": 404, "model_not_found": 404,
    "request_too_large": 413,
    "rate_limit_error": 429, "rate_limit_exceeded": 429,
    "api_error": 500, "server_error": 500, "internal_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}


def status_code(error: Exception) -> int | None:
    """HTTP status of a provider error: SDK attribute first, then the body's ``code`` and ``type``, then the text.

    An error sent inside a stream after the 200 (``{"error": {"code": 502, ...}}``) has no status
    on the OpenAI SDK's error and the stream's own 200 on Anthropic's, so only the body tells it.
    A number outside 400-599 or an unknown word is a vendor's own.
    """
    for source in (error, getattr(error, "response", None)):
        status = getattr(source, "status_code", None)
        if isinstance(status, int) and status >= 400:
            return status
    body = getattr(error, "body", None)
    detail = body.get("error", body) if isinstance(body, dict) else None
    if isinstance(detail, dict):
        code = detail.get("code")
        if isinstance(code, (int, str)) and str(code).isdigit() and 400 <= int(code) <= 599:
            return int(code)
        for word in (code, detail.get("type")):
            if isinstance(word, str) and word in _STATUS_OF_ERROR_WORD:
                return _STATUS_OF_ERROR_WORD[word]
    match = _STATUS_IN_TEXT_RE.search(str(error))
    return int(match.group(1)) if match else None


def is_retryable_status(status: int) -> bool:
    """Every 5xx, as the SDKs' own retry did (529 and a tunnel's 52x are transient), and 408/409/429."""
    return status in RETRYABLE_STATUS_CODES or status >= 500


def is_rate_limit(error: Exception) -> bool:
    """True if the error is a provider rate-limit (HTTP 429)."""
    status = status_code(error)
    if status is not None:
        return status == 429
    s = str(error).lower()
    return (
        "rate limit" in s
        or "rate_limit" in s
        or "rate-limited" in s
        or "ratelimited" in s
    )


def is_quota_exhausted(error: Exception) -> bool:
    """True when a 429 is a DAILY/period quota exhaustion, not a transient throttle.

    E.g. Command Code's free LongCat returns ``429 "You've used all 100 free LongCat 2.0 requests for today. Your
    quota resets at …"``, and OpenAI ``429 insufficient_quota``. That will not recover inside a retry window, so the
    5-attempt backoff (0.5s → 30s cap) just burns ~15-40s per call before the
    fallback finally engages. Classify it so callers skip retries and fall back
    (or fail) immediately — and can tell the user *why*.
    """
    s = str(error).lower()
    # An exhausted prepaid balance (Command Code: 400 "insufficient credits").
    if "insufficient credits" in s or "purchase more credits" in s:
        return True
    if status_code(error) != 429 and "429" not in s and "quota" not in s and "limit" not in s:
        return False
    return any(marker in s for marker in (
        "used all", "requests for today", "quota resets", "daily limit",
        "daily quota", "per day", "insufficient_quota", "quota exceeded",
        "exceeded your current quota", "usage limit for your plan",
    ))


def is_account_quota_exhausted(error: Exception) -> bool:
    """True when a spent quota belongs to the key's account or plan, not to one model.

    Only Command Code's plan window ("usage limit for your plan") and its prepaid
    balance ("insufficient credits"), which every billed model on that gateway
    answered. Any other quota, or one whose text names a model, may be per model.
    """
    s = str(error).lower()
    return (is_quota_exhausted(error) and "model" not in s and any(marker in s for marker in (
        "usage limit for your plan", "insufficient credits", "purchase more credits",
    )))


# "Your limit resets at 2026-12-10T17:10:31.191Z" (Command Code's plan and weekly limits).
_RESET_AT_RE = re.compile(
    r"resets?\s+at\s+(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)",
    re.IGNORECASE)


def quota_reset_seconds(error: Exception) -> float | None:
    """Seconds until a spent quota resets: from the date and time the provider's message
    names, else from a Retry-After of more than ``LONG_RETRY_AFTER_SECONDS``.

    None when neither is given (a bare "resets at 00:00Z" is not taken as a date), or the
    time named is not a date or already past and no long Retry-After came with it.
    """
    named = named_reset_seconds(error)
    if named is not None:
        return named
    return retry_after_seconds(error) if asks_long_wait(error) else None


def named_reset_seconds(error: Exception) -> float | None:
    """Seconds until the reset time the provider's message names, or None (no date, not a
    date, already past). A Retry-After header is not read."""
    match = _RESET_AT_RE.search(str(error))
    try:
        when = datetime.fromisoformat(match.group(1)) if match else None
    except ValueError:
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    seconds = (when - datetime.now(timezone.utc)).total_seconds()
    return seconds if seconds > 0 else None


def asks_long_wait(error: Exception) -> bool:
    """True when a 429's Retry-After asks for more than ``LONG_RETRY_AFTER_SECONDS``.

    A gateway that meters each model's allowance may answer a spent one in words
    ``is_quota_exhausted`` does not know; a wait that long says the same.
    """
    if not is_rate_limit(error):
        return False
    wait = retry_after_seconds(error)
    return wait is not None and wait > LONG_RETRY_AFTER_SECONDS


def retry_after_seconds(error: Exception) -> float | None:
    """Extract a server-provided ``Retry-After`` hint (seconds), if any.

    The OpenAI/Mistral and Anthropic SDK error objects (and ``requests``'
    ``HTTPError``) carry the HTTP response, whose headers may include
    ``retry-after-ms`` (milliseconds, as OpenAI and Anthropic send it) or
    ``retry-after`` (delta-seconds or an HTTP-date). Returns ``None`` when no
    usable hint is present.
    """
    resp = getattr(error, "response", None)
    headers = getattr(resp, "headers", None)
    if not headers:
        return None
    for key, scale in (("retry-after-ms", 0.001), ("Retry-After-Ms", 0.001), ("retry-after", 1.0),
                       ("Retry-After", 1.0), ("x-ratelimit-reset-after", 1.0)):
        try:
            val = headers.get(key)
        except Exception:
            val = None
        if not val:
            continue
        try:
            secs = float(val) * scale
        except (TypeError, ValueError):
            secs = _seconds_until(val) if scale == 1.0 else None
        if secs is not None and secs >= 0:
            return secs
    return None


def _seconds_until(http_date: str) -> float | None:
    """Seconds from now to an HTTP-date ``Retry-After`` (0 when it is past), or None."""
    try:
        when = parsedate_to_datetime(http_date)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:  # an HTTP-date is GMT; "-0000" parses as naive
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def backoff_seconds(error: Exception, attempt: int) -> float:
    """Seconds to wait before the next retry.

    Honors a server-provided ``Retry-After`` above zero (capped, never
    shortened by jitter), otherwise uses exponential backoff with
    +/-``BACKOFF_JITTER``, never above the cap. Rate-limit (429) responses get
    a higher ceiling so a throttled provider isn't abandoned after a
    sub-second wait.
    """
    retry_after = retry_after_seconds(error)
    rate_limited = is_rate_limit(error)
    # A zero hint (an HTTP-date in the past from clock skew, or "0") would send the
    # retries back to back: back off as if there were none.
    if retry_after:
        return min(retry_after, RATELIMIT_MAX_BACKOFF)
    cap = RATELIMIT_MAX_BACKOFF if rate_limited else MAX_BACKOFF
    # Jitter the capped value, so retries at the cap are spread too (below it, never above).
    delay = min(INITIAL_BACKOFF * (2 ** attempt), cap)
    return min(delay * _uniform(1 - BACKOFF_JITTER, 1 + BACKOFF_JITTER), cap)
