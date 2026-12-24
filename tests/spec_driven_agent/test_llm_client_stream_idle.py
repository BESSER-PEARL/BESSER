"""A stream that sends only keep-alive lines is stopped after the call's timeout and retried.

The SDK's read timeout restarts on every byte, and its SSE reader drops comment
lines, so a server or proxy that answered 200 and then sent only ``: keep-alive``
lines held the call until the run's deadline (night review of 9 December 2026,
N3; plan of 10 December 2026, P3). No provider is known to do it. The idle limit
is counted on data events, so a slow reply that keeps sending data is not cut.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.providers.llm_client import OpenAIProvider

MESSAGES = [{"role": "user", "content": "go"}]
# The call's timeout: the idle limit. Keep-alive lines come far more often than that.
TIMEOUT = 1.0
KEEPALIVE_SECONDS = 6.0


def _chunk(delta, finish=None):
    return {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "qwen4:35b-a3b",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@pytest.fixture
def server():
    """A self-hosted route: ``plan`` says, per request in turn, ``"keepalive"`` (only
    keep-alive lines for a bounded time, then the end of the body) or a delay between
    the data events of a normal reply."""
    plan: list = []
    requests: list[float] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send(self, raw: bytes) -> None:
            self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
            self.wfile.flush()

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            requests.append(time.monotonic())
            step = plan.pop(0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            if step == "keepalive":
                until = time.monotonic() + KEEPALIVE_SECONDS
                while time.monotonic() < until:
                    self._send(b": keep-alive\n\n")
                    time.sleep(0.05)
            else:
                parts = ["o", "k", " ", "s", "l", "o", "w"]
                for i, text in enumerate(parts):
                    self._send(f"data: {json.dumps(_chunk({'content': text}))}\n\n".encode())
                    if i < len(parts) - 1:
                        time.sleep(step)
                self._send(f"data: {json.dumps(_chunk({}, 'stop'))}\n\n".encode())
                self._send(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    # The client shuts an idle stream's socket down: the handler's next write fails, not an error.
    httpd.handle_error = lambda request, address: None
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1", plan, requests
    httpd.shutdown()
    httpd.server_close()


def _ask(client, streamed: bool) -> str:
    if streamed:
        return "".join(e["text"] for e in client.chat_stream("sys", MESSAGES, tools=[])
                       if e["type"] == "text_delta")
    return "".join(block.text for block in client.chat("sys", MESSAGES, tools=[])["content"])


@pytest.mark.parametrize("streamed", [False, True])
def test_a_keepalive_only_stream_is_stopped_and_retried(server, monkeypatch, streamed):
    base_url, plan, requests = server
    plan[:] = ["keepalive", 0.0]
    monkeypatch.setattr(llm_client, "_sleep_before_retry", lambda seconds: None)
    client = OpenAIProvider(api_key="local", model="qwen4:35b-a3b", base_url=base_url,
                            timeout=TIMEOUT, max_retries=1)

    started = time.monotonic()
    assert _ask(client, streamed) == "ok slow"

    assert len(requests) == 2
    # Stopped after about the timeout, not when the keep-alive lines ended.
    assert requests[1] - started < KEEPALIVE_SECONDS - 2


@pytest.mark.parametrize("streamed", [False, True])
def test_a_slow_reply_that_keeps_sending_data_is_not_cut(server, monkeypatch, streamed):
    base_url, plan, requests = server
    plan[:] = [TIMEOUT / 4]  # 6 gaps: the whole reply takes longer than the timeout
    client = OpenAIProvider(api_key="local", model="qwen4:35b-a3b", base_url=base_url,
                            timeout=TIMEOUT, max_retries=0)

    assert _ask(client, streamed) == "ok slow"
    assert len(requests) == 1
