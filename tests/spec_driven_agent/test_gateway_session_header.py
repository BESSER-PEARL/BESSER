"""The server-paid gateway needs one session id per conversation.

From 2026-12-23 it answers 400 ``session_id_required`` to a chat completion
without one, and our requests carried none. The SDK runs over a mock transport
that enforces the rule, so these read the header on the wire.
"""

import json

import httpx
import openai
import pytest

from besser.spec_driven_agent.providers import llm_client as lc

GATEWAY_URL = "https://api.commandcode.ai/provider/v1"
OTHER_URL = "https://gateway.example.invalid/v1"
HEADER = "CommandCode-Session-Id"
MESSAGES = [{"role": "user", "content": "Build it"}]


def _answer(request):
    chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m",
             "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
    if json.loads(request.content).get("stream"):
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
    return httpx.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 1, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})


@pytest.fixture
def wire(monkeypatch):
    """The requests sent, answered by a gateway that enforces the session id.

    ``wire.down`` holds the models that answer 404 (retired), which moves a run down its chain."""
    class Wire(list):
        down: set = set()

    sent = Wire()

    def handler(request):
        sent.append(request)
        if request.url.host == "api.commandcode.ai" and not request.headers.get(HEADER):
            return httpx.Response(400, json={"error": {
                "message": "This request has no session id.", "type": "invalid_request_error",
                "code": "session_id_required"}})
        if json.loads(request.content)["model"] in sent.down:
            return httpx.Response(404, json={"error": {"message": "model not found", "code": "model_not_found"}})
        return _answer(request)

    monkeypatch.setattr(lc, "openai_client", lambda **kwargs: openai.OpenAI(
        **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
    monkeypatch.setattr(lc.time, "sleep", lambda seconds: None)
    return sent


def _provider(base_url=GATEWAY_URL, **kwargs):
    return lc.OpenAIProvider(api_key="k", model="vendor/first", base_url=base_url, **kwargs)


def _ids(wire):
    return [request.headers.get(HEADER) for request in wire]


def test_every_call_of_a_run_carries_the_same_session_id(wire):
    provider = _provider(default_headers={"Authorization": "Bearer server-token"})
    provider.chat(system="s", messages=MESSAGES, tools=[])
    list(provider.chat_stream(system="s", messages=MESSAGES, tools=[]))

    assert len(wire) == 2
    assert len(set(_ids(wire))) == 1 and _ids(wire)[0]
    assert {r.headers["authorization"] for r in wire} == {"Bearer server-token"}


def test_two_runs_have_two_session_ids(wire):
    for _ in range(2):
        _provider().chat(system="s", messages=MESSAGES, tools=[])
    assert len(set(_ids(wire))) == 2


def test_a_fallback_on_the_gateway_keeps_the_session_id(wire):
    """The fallback step builds a new SDK client, which must carry the id too."""
    wire.down = {"vendor/first"}
    provider = _provider(fallback=[(GATEWAY_URL, "server-token", "vendor/second")])
    provider.chat(system="s", messages=MESSAGES, tools=[])

    assert json.loads(wire[-1].content)["model"] == "vendor/second"
    assert len(set(_ids(wire))) == 1 and _ids(wire)[0]


def test_a_fallback_from_another_endpoint_to_the_gateway_has_a_session_id(wire):
    wire.down = {"vendor/first"}
    provider = _provider(OTHER_URL, fallback=[(GATEWAY_URL, "server-token", "vendor/second")])
    provider.chat(system="s", messages=MESSAGES, tools=[])

    assert _ids(wire)[0] is None
    assert _ids(wire)[-1]


def test_another_endpoint_gets_no_session_header(wire):
    _provider(OTHER_URL).chat(system="s", messages=MESSAGES, tools=[])
    assert _ids(wire) == [None]
