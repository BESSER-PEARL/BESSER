"""An error sent inside a stream takes the same path as the same error sent as an HTTP status.

Since gateway and self-hosted ``chat()`` calls stream (decf044f8), an upstream
failure that arrives after the 200 is an SSE chunk such as
``{"error": {"code": 502, "message": "Provider disconnected unexpectedly"}}``
(OpenRouter's Chat Completions shape). The SDK raises it as an ``APIError``
with no status, so it ended as ``RequestRejectedError`` after one request: no
retry, no fallback, and a context-length error was not a
``ContextWindowExceeded`` that the run's history recovery shrinks for (night
review of 9 December 2026, S1). The same error sent as HTTP 502 is retried.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from besser.spec_driven_agent.errors import ContextWindowExceeded
from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.providers.llm_client import OpenAIProvider

PRIMARY = "qwen4:35b-a3b"
FALLBACK = "qwen4:8b"
UPSTREAM = {"code": 502, "message": "Provider disconnected unexpectedly"}
OVERFLOW = {"code": "context_length_exceeded",
            "message": "This model's maximum context length is 8192 tokens. However, you requested 9100 tokens."}


def _chunk(delta, finish=None):
    return {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def _failing(error):
    """Some text, then the error chunk with ``finish_reason: error``, as OpenRouter sends it."""
    return [_chunk({"role": "assistant", "content": "Hel"}),
            {**_chunk({}, "error"), "error": error}]


OK = [_chunk({"role": "assistant", "content": "ok"}), _chunk({}, "stop")]


@pytest.fixture
def gateway(monkeypatch):
    """A loopback gateway that streams ``answers[model]`` in turn (the last one repeats)."""
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    answers: dict[str, list] = {}
    seen: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            seen.append(body["model"])
            queue = answers[body["model"]]
            chunks = queue.pop(0) if len(queue) > 1 else queue[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for data in [*(json.dumps(c) for c in chunks), "[DONE]"]:
                raw = f"data: {data}\n\n".encode()
                self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.handle_error = lambda request, address: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", answers, seen
    server.shutdown()
    server.server_close()


def _ask(client, how):
    messages = [{"role": "user", "content": "fix it"}]
    if how == "chat":
        return "".join(b.text for b in client.chat("sys", messages, [])["content"] if b.type == "text")
    events = list(client.chat_stream("sys", messages, []))
    return "".join(b.text for b in events[-1]["content"] if b.type == "text")


@pytest.mark.parametrize("how", ["chat", "chat_stream"])
def test_an_upstream_error_in_the_stream_is_retried(gateway, how):
    url, answers, seen = gateway
    answers[PRIMARY] = [_failing(UPSTREAM), OK]
    client = OpenAIProvider(api_key="local", model=PRIMARY, base_url=url, max_retries=2)

    assert _ask(client, how) == "ok"
    assert seen == [PRIMARY, PRIMARY]


@pytest.mark.parametrize("how", ["chat", "chat_stream"])
def test_an_upstream_error_that_lasts_moves_to_the_fallback(gateway, how):
    url, answers, seen = gateway
    answers[PRIMARY] = [_failing(UPSTREAM)]
    answers[FALLBACK] = [OK]
    client = OpenAIProvider(api_key="local", model=PRIMARY, base_url=url, max_retries=1,
                            fallback=[(url, "local", FALLBACK)])

    assert _ask(client, how) == "ok"
    assert seen == [PRIMARY, PRIMARY, FALLBACK] and client.model == FALLBACK


@pytest.mark.parametrize("how", ["chat", "chat_stream"])
def test_a_context_length_error_in_the_stream_is_a_context_overflow(gateway, how):
    """``_infer_with_recovery`` shrinks the history on ``ContextWindowExceeded`` only."""
    url, answers, seen = gateway
    answers[PRIMARY] = [_failing(OVERFLOW)]
    answers[FALLBACK] = [OK]
    client = OpenAIProvider(api_key="local", model=PRIMARY, base_url=url, max_retries=2,
                            fallback=[(url, "local", FALLBACK)])

    with pytest.raises(ContextWindowExceeded):
        _ask(client, how)
    assert seen == [PRIMARY]  # as for an HTTP 400 with this body: neither retried nor moved on
