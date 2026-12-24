"""A model that refuses a named ``tool_choice`` still answers a forced call.

On the OpenAI-compatible path a 400 that refuses ``tool_choice`` became "this
model can't run the Spec-Driven Agent", which the gap analyser, the
requirements ledger and the generator choice swallow: the run went on with no
checklist, no ledger and no generator choice, and nothing on the run card said
so (open-models research R3, 9 December 2026). On the free-tier gateway the
forced-tool probe of 7 December 2026 failed on Muse Spark 1.3; called directly,
GLM ("only supports auto") and DeepSeek in thinking mode refuse it too. The
Claude client already answers such a model with ``tool_choice: auto`` and an
instruction naming the tool (``_chat_forced_via_auto``).
"""

import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from besser.spec_driven_agent.errors import RequestRejectedError
from besser.spec_driven_agent.planning.gap_analyzer import analyze_gaps_via_llm
from besser.spec_driven_agent.providers import llm_client

GATEWAY = "https://api.commandcode.ai/provider/v1"
MODEL = "meta/muse-spark-1.3"
REFUSALS = [
    "tool_choice of type 'function' is not supported for this model",
    "Invalid parameter: tool_choice only supports 'auto' for this model",
]
TASKS = {"tasks": [{"task": "Add a search box to the Book list.", "kind": "change"}]}
_REQUEST = httpx.Request("POST", GATEWAY + "/chat/completions")


def _refusal(message: str):
    return openai.BadRequestError(f"Error code: 400 - {{'error': {{'message': {message!r}}}}}",
                                  response=httpx.Response(400, request=_REQUEST), body=None)


def _tool_call_reply(name: str, arguments: dict, stream: bool):
    """A reply calling ``name``, streamed or plain as requested."""
    call = SimpleNamespace(index=0, id="call_1", type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))
    if not stream:
        return SimpleNamespace(model=MODEL, usage=None, choices=[SimpleNamespace(
            message=SimpleNamespace(content=None, tool_calls=[call]), finish_reason="tool_calls")])
    return iter([SimpleNamespace(model=MODEL, usage=None, choices=[SimpleNamespace(
        delta=SimpleNamespace(content=None, tool_calls=[call]), finish_reason="tool_calls")])])


def _gateway(monkeypatch, refusal: str, reject_tools_too: bool = False):
    """A gateway that refuses any named tool_choice; returns the requests it got."""
    requests: list[dict] = []

    def client(**kwargs):
        def create(**call):
            requests.append(call)
            if "tool_choice" in call:
                raise _refusal(refusal)
            if reject_tools_too:
                raise _refusal("Function tools are not supported for this model")
            return _tool_call_reply(call["tools"][0]["function"]["name"], TASKS, bool(call.get("stream")))
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "openai_client", client)
    return requests


def _client():
    return llm_client.OpenAIProvider(api_key="free", model=MODEL, base_url=GATEWAY, free_route=True,
                                     server_paid_routes=(GATEWAY,))


def _analyse(client):
    return analyze_gaps_via_llm(instructions="Add a search box to the Book list.",
                                generator_used="generate_fastapi_backend", domain_model=None,
                                inventory="backend/main_api.py 1200", llm_client=client)


@pytest.mark.parametrize("refusal", REFUSALS)
def test_a_refused_tool_choice_still_gives_the_checklist(monkeypatch, caplog, refusal):
    requests = _gateway(monkeypatch, refusal)

    tasks = _analyse(_client())

    assert tasks and "search box" in tasks[0]
    forced, auto = requests
    assert forced["tool_choice"] == {"type": "function", "function": {"name": "submit_tasks"}}
    assert "tool_choice" not in auto and auto["tools"] == forced["tools"]
    assert "Respond by calling the `submit_tasks` tool" in auto["messages"][-1]["content"]
    assert any("tool_choice" in r.getMessage() and MODEL in r.getMessage() for r in caplog.records)


def test_the_model_is_not_asked_with_a_named_tool_choice_again(monkeypatch):
    requests = _gateway(monkeypatch, REFUSALS[1])
    client = _client()
    _analyse(client)
    _analyse(client)

    assert ["tool_choice" in r for r in requests] == [True, False, False]


def test_a_model_that_refuses_tools_altogether_still_fails_loudly(monkeypatch):
    _gateway(monkeypatch, REFUSALS[0], reject_tools_too=True)

    with pytest.raises(RequestRejectedError, match="can't run the Spec-Driven Agent"):
        _client().chat("sys", [{"role": "user", "content": "plan"}],
                       [{"name": "submit_tasks", "input_schema": {"type": "object"}}], force_tool="submit_tasks")
