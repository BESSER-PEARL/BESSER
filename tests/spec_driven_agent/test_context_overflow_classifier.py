"""A refusal of an over-long request is a context overflow whatever shape its body has.

Up to 8aa8cc9b7 only a dict body whose message started with one of four openings
(or whose code was ``context_length_exceeded``) counted. A text body, a gateway's
wrapped upstream error, or another server's wording became a plain "request
rejected", and the run's one-shot history recovery never ran (plan of
10 December 2026, P1; the wordings are OpenHands' provider-neutral list,
``openhands/sdk/llm/exceptions/classifier.py``). No campaign run hit one: Ollama
cuts an over-long prompt silently. This is insurance for gateway and
llama.cpp / vLLM routes.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import openai
import pytest

from besser.spec_driven_agent.errors import ContextWindowExceeded, UpstreamLLMError
from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.providers.llm_client import OpenAIProvider, _call_failed, _context_overflow

_REQUEST = httpx.Request("POST", "https://gateway.example.invalid/v1/chat/completions")


def _error(status: int, body, cls=openai.BadRequestError):
    """An SDK status error as the SDK builds it: the body is in the message as well."""
    return cls(f"Error code: {status} - {body}", response=httpx.Response(status, request=_REQUEST), body=body)


OVERFLOWS = {
    # llama.cpp server: a dict body, but the message opens with none of the four old openings.
    "llama.cpp": {"error": {"code": 400, "type": "exceed_context_size_error",
                            "message": "the request exceeds the available context size, try increasing it"}},
    # OpenRouter: the upstream answer wrapped as a string under metadata.raw.
    "wrapped": {"error": {"code": 400, "message": "Provider returned error", "metadata": {
        "raw": json.dumps({"error": {"message": "This model's maximum context length is 32768 tokens."}})}}},
    # LiteLLM proxy: the exception's class name leads the message.
    "litellm": {"error": {"message": "litellm.BadRequestError: litellm.ContextWindowExceededError: "
                                     "Input is too long for requested model.", "code": "400"}},
    # A gateway that answers with a FastAPI-style detail.
    "detail": {"detail": "Upstream said: input exceeds the context window of this model"},
    # A text body (no JSON at all).
    "text": "Bad Request: prompt is too long: 70122 tokens > 65536 maximum",
}


@pytest.mark.parametrize("shape", sorted(OVERFLOWS))
def test_an_overflow_in_any_body_shape_is_an_overflow(shape):
    error = _error(400, OVERFLOWS[shape])
    assert _context_overflow(error)
    assert isinstance(_call_failed("call failed", error), ContextWindowExceeded)


def test_an_overflow_sent_inside_a_stream_is_an_overflow():
    """No status; the words may sit only in the body the SDK attaches."""
    error = openai.APIError("An error occurred during streaming", request=_REQUEST,
                            body={"message": "MiniMax: context window exceeds limit (2013)"})
    assert _context_overflow(error)


@pytest.mark.parametrize("status, body", [
    (400, {"error": {"message": "tools[0].function.name: string does not match pattern"}}),
    (400, "Bad Request: unknown field 'foo'"),
    # A rate limit or an outage that mentions the window is not a refusal of this request.
    (429, {"error": {"message": "prompt is too long for your tokens-per-minute limit"}}),
    (503, "maximum context length reached on every replica, try later"),
])
def test_other_refusals_and_other_statuses_are_not_an_overflow(status, body):
    cls = {400: openai.BadRequestError, 429: openai.RateLimitError, 503: openai.InternalServerError}[status]
    assert not _context_overflow(_error(status, body, cls))


@pytest.fixture
def text_endpoint():
    """A loopback server that refuses every request with a 400 and a text/plain body."""
    sent: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            sent.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))))
            raw = b"the request exceeds the available context size, try increasing it"
            self.send_response(400)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", sent
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("streamed", [False, True])
def test_a_text_body_overflow_reaches_the_recovery_after_one_request(text_endpoint, monkeypatch, streamed):
    base_url, sent = text_endpoint
    monkeypatch.setattr(llm_client, "_sleep_before_retry", lambda seconds: None)
    client = OpenAIProvider(api_key="local", model="qwen4:35b-a3b", base_url=base_url)
    messages = [{"role": "user", "content": "go"}]

    with pytest.raises(UpstreamLLMError) as caught:
        if streamed:
            list(client.chat_stream("sys", messages, tools=[]))
        else:
            client.chat("sys", messages, tools=[])

    # The SDK's message is only "Error code: 400": the words are in the text body alone.
    assert isinstance(caught.value, ContextWindowExceeded)
    assert len(sent) == 1
