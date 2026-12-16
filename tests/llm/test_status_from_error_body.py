"""The status of an error sent inside a stream comes from its body's ``code``.

An SSE chunk ``{"error": {"code": 502, "message": "..."}}`` (OpenRouter's Chat
Completions shape for a failure after the 200) is raised by the OpenAI SDK as an
``APIError`` with no ``status_code``. Without its code it was neither retried nor
moved to a fallback (night review of 9 December 2026, S1).
"""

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
    # Not an HTTP status: a string code, a vendor's own number, no code, no body.
    ({"code": "context_length_exceeded", "message": "too long"}, None),
    ({"code": "server_error", "message": "Provider disconnected unexpectedly"}, None),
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
