"""The usage record says how much reasoning text a route's replies carried.

Before reasoning is kept and replayed for open thinking models, we need to know
which routes return it at all; no code read a reasoning field up to 8aa8cc9b7
(plan of 10 December 2026, P2 and decision D7). The client now counts the
characters of ``reasoning_content`` / ``reasoning`` (OpenAI-compatible message
or stream delta) and of Anthropic ``thinking`` blocks, and the usage summary
gives them as ``reasoning_chars`` and ``reasoning_api_calls``. Nothing else
changes: the reply, its tokens and its cost are the same.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from besser.spec_driven_agent.providers.llm_client import ClaudeLLMClient, OpenAIProvider

MESSAGES = [{"role": "user", "content": "go"}]


def _completion(**message):
    return ChatCompletion.model_validate({
        "id": "c1", "object": "chat.completion", "created": 0, "model": "deepseek-reasoner",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": "done", **message}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 40, "total_tokens": 50}})


def _vendor_client(response):
    client = OpenAIProvider(api_key="sk-test", model="gpt-4o", max_retries=0)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **kwargs: response)))
    return client


def test_a_plain_reply_with_reasoning_content_is_counted():
    client = _vendor_client(_completion(reasoning_content="Let me think." * 3))

    result = client.chat("sys", MESSAGES, tools=[])

    assert [block.text for block in result["content"]] == ["done"]
    summary = client.usage.summary()
    assert (summary["reasoning_chars"], summary["reasoning_api_calls"]) == (39, 1)
    assert summary["output_tokens"] == 40


def test_a_reply_without_reasoning_leaves_the_summary_as_it_was():
    client = _vendor_client(_completion())

    client.chat("sys", MESSAGES, tools=[])

    summary = client.usage.summary()
    assert "reasoning_chars" not in summary and "reasoning_api_calls" not in summary


def _chunk(delta, finish=None):
    return {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "qwen4:35b-a3b",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


@pytest.fixture
def thinking_server():
    """A self-hosted route whose stream sends reasoning deltas before the answer; the
    second delta mirrors its text in both field names, as some gateways do."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            chunks = [_chunk({"role": "assistant", "reasoning": "The user wants "}),
                      _chunk({"reasoning": "a file.", "reasoning_content": "a file."}),
                      _chunk({"content": "ok"}), _chunk({}, "stop")]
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
    yield f"http://127.0.0.1:{server.server_address[1]}/v1"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("streamed", [False, True])
def test_streamed_reasoning_deltas_are_counted_once(thinking_server, streamed):
    client = OpenAIProvider(api_key="local", model="qwen4:35b-a3b", base_url=thinking_server, max_retries=0)

    if streamed:
        events = list(client.chat_stream("sys", MESSAGES, tools=[]))
        assert [e["text"] for e in events if e["type"] == "text_delta"] == ["ok"]
    else:
        result = client.chat("sys", MESSAGES, tools=[])
        assert [block.text for block in result["content"]] == ["ok"]

    summary = client.usage.summary()
    assert (summary["reasoning_chars"], summary["reasoning_api_calls"]) == (len("The user wants a file."), 1)


def test_claude_thinking_blocks_are_counted():
    anthropic = pytest.importorskip("anthropic")
    message = anthropic.types.Message.model_validate({
        "id": "m1", "type": "message", "role": "assistant", "model": "claude-sonnet-5",
        "stop_reason": "end_turn", "stop_sequence": None,
        "content": [{"type": "thinking", "thinking": "Plan the edit.", "signature": "sig"},
                    {"type": "text", "text": "done"}],
        "usage": {"input_tokens": 10, "output_tokens": 30}})
    client = ClaudeLLMClient(api_key="sk-ant-test", max_retries=0)
    client._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: message))

    result = client.chat("sys", MESSAGES, tools=[])

    assert [getattr(block, "type", None) for block in result["content"]] == ["thinking", "text"]
    summary = client.usage.summary()
    assert (summary["reasoning_chars"], summary["reasoning_api_calls"]) == (len("Plan the edit."), 1)
