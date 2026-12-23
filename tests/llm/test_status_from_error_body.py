"""The status of an error sent inside a stream comes from its body's ``code``.

An SSE chunk ``{"error": {"code": 502, "message": "..."}}`` (OpenRouter's Chat
Completions shape for a failure after the 200) is raised by the OpenAI SDK as an
``APIError`` with no ``status_code``. Without its code it was neither retried nor
moved to a fallback (night review of 9 December 2026, S1).

Most providers send a word there, not a number (OpenAI ``server_error``, Anthropic
``overloaded_error``), and the Anthropic SDK puts the stream's own 200 on the error,
so an overload in the middle of a run was still final (review of December 2026).
"""

import anthropic
import httpx
import openai
import pytest

from besser.llm import retry

_REQUEST = httpx.Request("POST", "https://gateway.example.org/v1/chat/completions")


def _in_stream(body):
    return openai.APIError("Provider disconnected unexpectedly", request=_REQUEST, body=body)


@pytest.mark.parametrize("body, status", [
    ({"code": 502, "message": "Provider disconnected unexpectedly"}, 502),
    ({"code": "429", "message": "Rate limit reached"}, 429),
    ({"error": {"code": 503, "message": "Overloaded"}}, 503),
    ({"code": "server_error", "message": "Provider disconnected unexpectedly"}, 500),
    ({"code": None, "type": "server_error", "message": "The server had an error"}, 500),
    ({"code": "internal_error", "message": "x"}, 500),
    ({"type": "overloaded_error", "message": "Overloaded"}, 529),
    # The code is more precise than the type OpenAI sends with it.
    ({"code": "invalid_api_key", "type": "invalid_request_error", "message": "x"}, 401),
    ({"code": "rate_limit_exceeded", "type": "tokens", "message": "x"}, 429),
    ({"code": "context_length_exceeded", "type": "invalid_request_error", "message": "too long"}, 400),
    ({"code": "context_length_exceeded", "type": "server_error", "message": "too long"}, 400),
    ({"code": "context_length_exceeded", "message": "too long"}, 400),
    # A code we do not know leaves the type to decide.
    ({"code": "vendor_word", "type": "server_error", "message": "x"}, 500),
    # Not an HTTP status: an unknown word, a spent quota, a vendor's own number, no code, no body.
    ({"code": "vendor_word", "message": "x"}, None),
    ({"code": "insufficient_quota", "type": "insufficient_quota", "message": "x"}, None),
    ({"code": 1113, "message": "Insufficient balance"}, None),
    ({"message": "no code"}, None),
    (None, None),
])
def test_an_in_stream_error_takes_its_status_from_the_body_code(body, status):
    assert retry.status_code(_in_stream(body)) == status


def test_the_http_status_wins_over_the_body_code():
    error = openai.APIStatusError("Error code: 400", response=httpx.Response(400, request=_REQUEST),
                                  body={"code": 502, "message": "x"})
    assert retry.status_code(error) == 400


@pytest.mark.parametrize("word, status", [
    ("overloaded_error", 529), ("api_error", 500), ("rate_limit_error", 429), ("timeout_error", 504),
    ("authentication_error", 401), ("permission_error", 403), ("not_found_error", 404),
    ("request_too_large", 413), ("invalid_request_error", 400),
])
def test_the_status_of_a_stream_that_opened_is_not_the_errors(word, status):
    """Anthropic's SDK raises an ``event: error`` as an APIStatusError with the response's 200."""
    body = {"type": "error", "error": {"type": word, "message": "x"}}
    error = anthropic.APIStatusError("x", response=httpx.Response(200, request=_REQUEST), body=body)
    assert error.status_code == 200
    assert retry.status_code(error) == status


def test_a_quota_spent_inside_a_stream_is_not_a_passing_rate_limit():
    error = openai.APIError("You exceeded your current quota, please check your plan.", request=_REQUEST,
                            body={"code": "insufficient_quota", "type": "insufficient_quota"})
    assert retry.is_quota_exhausted(error) and not retry.is_rate_limit(error)
