"""A run goes on when a model refuses the output limit or the forced tool it was sent.

The loops raise the output limit to 32768 for every model. One that allows less (gpt-4o: 16384, an old or
a gateway model) answered with a 400, which ended the build or the edit run. A Claude model newer than the settings
table was sent a forced tool with thinking off, which the last releases refuse: the run then had no checklist.
"""

from types import SimpleNamespace

import httpx
import openai
import pytest

from besser.spec_driven_agent.agent.compaction import fitted_output
from besser.spec_driven_agent.errors import ContextWindowExceeded, RequestRejectedError
from besser.spec_driven_agent.providers import llm_client
from tests.spec_driven_agent.test_claude_5x_requests import TOOL, USER, _claude, _requests, _text, _tool_use

OPENAI_REFUSAL = ("max_tokens is too large: 32768. This model supports at most 16384 completion tokens, "
                  "whereas you provided 32768.")
CLAUDE_REFUSAL = ("max_tokens: 32768 > 32000, which is the maximum allowed number of output tokens for "
                  "claude-opus-4-1-20250805")


def _refusal(message, status=400):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return openai.BadRequestError(message, response=httpx.Response(status, request=request), body=None)


def _openai(monkeypatch, limit, refusal=OPENAI_REFUSAL, model="gpt-4o"):
    """A client of an endpoint that refuses more than ``limit`` output tokens, and the limits it was sent."""
    sent = []

    def create(**call):
        sent.append(call.get("max_tokens") or call["max_completion_tokens"])
        if sent[-1] > limit:
            raise _refusal(refusal)
        if call.get("stream"):
            return iter([SimpleNamespace(model=model, usage=None, choices=[SimpleNamespace(
                delta=SimpleNamespace(content="fine", tool_calls=None), finish_reason="stop")])])
        return SimpleNamespace(model=model, usage=None, choices=[SimpleNamespace(
            message=SimpleNamespace(content="fine", tool_calls=None), finish_reason="stop")])

    monkeypatch.setattr(llm_client, "openai_client", lambda **_: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    client = llm_client.OpenAIProvider(api_key="x", model=model)
    client.max_tokens = 32_768
    return client, sent


@pytest.mark.parametrize("stream", [False, True])
def test_a_refused_output_limit_is_lowered_once_and_kept(monkeypatch, stream):
    client, sent = _openai(monkeypatch, 16_384)

    def turn():
        if stream:
            return list(client.chat_stream("s", USER, []))[-1]
        return client.chat("s", USER, [])

    assert turn()["stop_reason"] == "end_turn"
    with fitted_output(client, "s", [], USER):  # sets the client's own limit and puts it back
        turn()
    turn()
    assert sent == [32_768, 16_384, 16_384, 16_384]
    assert client.output_limit == 16_384


@pytest.mark.parametrize("refusal, limit", [
    (CLAUDE_REFUSAL, 32_000),  # not the 1 or the date of the model's name
    ("Invalid max_tokens value, the valid range of max_tokens is [1, 8192]", 8_192),
    ("max_tokens must be at most 16,384", 16_384),
])
def test_the_limit_is_read_from_the_vendors_wording(monkeypatch, refusal, limit):
    client, sent = _openai(monkeypatch, limit, refusal)
    client.chat("s", USER, [])
    assert sent == [32_768, limit]


@pytest.mark.parametrize("refusal, error", [
    ("This model's maximum context length is 128000 tokens. However, you requested 140000 tokens (107232 in the "
     "messages, 32768 in the completion via max_tokens).", ContextWindowExceeded),
    ("Unsupported parameter: 'max_tokens' is not supported with this model.", RequestRejectedError),
    ("max_tokens is invalid (code 1042)", RequestRejectedError),
])
def test_another_refusal_teaches_no_limit(monkeypatch, refusal, error):
    client, sent = _openai(monkeypatch, 0, refusal)
    with pytest.raises(error):
        client.chat("s", USER, [])
    assert sent == [32_768] and client.output_limit is None


def test_a_claude_model_keeps_to_its_own_limit():
    client = _claude("claude-opus-4-1-20250805", _refusal(CLAUDE_REFUSAL), _text(), _text())
    client.max_tokens = 32_768
    client.chat(system="s", messages=USER, tools=[])
    client.chat(system="s", messages=USER, tools=[])
    assert [request["max_tokens"] for request in _requests(client)] == [32_768, 32_000, 32_000]


@pytest.mark.parametrize("refusal", [
    "tool_choice: forcing a tool is not supported for this model",
    "thinking.type.disabled is not supported for this model",
])
def test_a_claude_model_nobody_listed_yet_still_calls_the_tool(refusal):
    client = _claude("claude-opus-5-9", _refusal(refusal), _tool_use(), _tool_use())
    for _ in range(2):
        result = client.chat(system="s", messages=USER, tools=[TOOL], force_tool="submit")
        assert result["content"][-1].name == "submit"
    forced, *others = _requests(client)
    assert forced["tool_choice"]["type"] == "tool"
    assert [(r["tool_choice"], "thinking" in r) for r in others] == [({"type": "auto"}, False)] * 2


def test_a_claude_refusal_of_something_else_is_raised():
    client = _claude("claude-opus-5-9", _refusal("messages: at least one message is required"))
    with pytest.raises(RequestRejectedError):
        client.chat(system="s", messages=USER, tools=[TOOL], force_tool="submit")
    assert len(_requests(client)) == 1
