"""A plain ``chat()`` call on a gateway or self-hosted route is read as a stream.

Phase 3's repair turn, the planning calls and every forced-tool call use the
non-streaming ``OpenAIProvider.chat``. Behind Cloudflare (the self-hosted
qwen4 on n10), a request that sends no byte for about 125 s is answered with a
524, so a repair reply that the model needs minutes to write could never
arrive (harness audit F6, open-models research R1, 9 December 2026). The
stand-in server below answers like that proxy: a streamed request gets its
reply chunk by chunk, a plain one gets the 524.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from besser.spec_driven_agent.providers.llm_client import MistralProvider, OpenAIProvider

TOOL = {"name": "write_file", "description": "Write a file.",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                         "required": ["path"]}}


def _chunks():
    """A streamed reply: text, one tool call in two argument pieces, the finish, then usage alone."""
    base = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "qwen4:35b-a3b"}

    def choice(delta, finish=None):
        return {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    return [
        choice({"role": "assistant", "content": "I will "}),
        choice({"content": "write it."}),
        choice({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                "function": {"name": "write_file", "arguments": '{"pa'}}]}),
        choice({"tool_calls": [{"index": 0, "function": {"arguments": 'th": "app.py"}'}}]}),
        choice({}, "tool_calls"),
        {**base, "choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
                                          "prompt_tokens_details": {"cached_tokens": 100}}},
    ]


@pytest.fixture
def proxy():
    """A loopback endpoint behind a stand-in for Cloudflare: plain requests get a 524."""
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            seen.append(body)
            if not body.get("stream"):
                raw = b"error code: 524"
                self.send_response(524)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for data in [*(json.dumps(c) for c in _chunks()), "[DONE]"]:
                raw = f"data: {data}\n\n".encode()
                self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    # The client closes a streamed response's connection once it has the reply: not an error.
    server.handle_error = lambda request, address: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", seen
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("force_tool", [None, "write_file"])
def test_a_self_hosted_chat_call_is_streamed_and_assembled(proxy, force_tool):
    base_url, seen = proxy
    client = OpenAIProvider(api_key="local", model="qwen4:35b-a3b", base_url=base_url, max_retries=0)

    result = client.chat("sys", [{"role": "user", "content": "fix it"}], [TOOL], force_tool=force_tool)

    assert seen[-1]["stream"] is True and seen[-1]["stream_options"] == {"include_usage": True}
    if force_tool:
        assert seen[-1]["tool_choice"] == {"type": "function", "function": {"name": "write_file"}}
    assert result["stop_reason"] == "tool_use" and result["provider_finish_reason"] == "tool_calls"
    text, call = result["content"]
    assert text.type == "text" and text.text == "I will write it."
    assert (call.type, call.id, call.name, call.input) == ("tool_use", "call_1", "write_file", {"path": "app.py"})
    usage = client.usage
    assert (usage.api_calls, usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (1, 20, 100, 30)
    assert usage.estimated_token_calls == 0 and usage.served_model == "qwen4:35b-a3b"


def test_a_planning_override_is_billed_as_itself_and_not_taken_as_the_served_model(proxy):
    base_url, _ = proxy
    client = OpenAIProvider(api_key="local", model="qwen4:35b-a3b", base_url=base_url, max_retries=0)

    client.chat("sys", [{"role": "user", "content": "plan"}], [TOOL], model_override="qwen4:8b")

    assert client.usage.served_model is None
    assert client.usage.summary()["by_model"]["qwen4:8b"]["api_calls"] == 1


def test_a_vendor_route_keeps_its_plain_request(proxy):
    """Mistral and OpenAI's own API are not behind such a proxy: their requests are unchanged."""
    base_url, seen = proxy
    client = MistralProvider(api_key="k", model="mistral-large-latest", base_url=base_url, max_retries=0)

    with pytest.raises(Exception, match="524"):
        client.chat("sys", [{"role": "user", "content": "hi"}], [TOOL])
    assert "stream" not in seen[-1]
