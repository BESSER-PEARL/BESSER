"""``BESSER_LLM_EFFORT``: one value for the requests of a run's own model, in each provider's own form.

Scripted: the real provider clients build every request, no model is asked.
"""
import subprocess
import sys
from types import SimpleNamespace

import pytest

from besser.spec_driven_agent.providers.llm_client import _StreamedReply, create_llm_client
from besser.spec_driven_agent.providers.model_settings import efforts
from besser.spec_driven_agent.settings import AgentSettings
from tests.spec_driven_agent.run_transport import Step
from tests.spec_driven_agent.test_two_models import (
    REQUEST,
    Script,
    orchestrator,
    scripted,
    write_health,
)

TOOL = {"name": "submit", "description": "Submit.", "input_schema": {"type": "object", "properties": {}}}
USER = [{"role": "user", "content": "Go."}]


def _client(provider, model, effort=None, base_url=None):
    client, fake = scripted(
        create_llm_client(provider, "key-0123456789", model, base_url=base_url, max_retries=0), Script())
    client.effort = effort
    return client, fake


def _sent(client, fake, **options):
    """What the effort added to the last request: by the stream of the main loop and by the chat of a repair."""
    found = []
    for send in (lambda: client.chat(system="s", messages=USER, tools=[TOOL], **options),
                 *([] if options else [lambda: list(client.chat_stream("s", USER, [TOOL]))])):
        send()
        kwargs = fake.requests[-1].kwargs
        found.append({key: kwargs[key] for key in ("output_config", "reasoning_effort") if key in kwargs})
    assert all(each == found[0] for each in found)
    return found[0]


@pytest.mark.parametrize("provider, model, effort, form", [
    ("anthropic", "claude-sonnet-5-5", "low", {"output_config": {"effort": "low"}}),
    ("anthropic", "claude-opus-5-6", "max", {"output_config": {"effort": "max"}}),
    ("openai", "gpt-5.2", "xhigh", {"reasoning_effort": "xhigh"}),
    ("mistral", "mistral-large-latest", "low", {"reasoning_effort": "low"}),
    ("mistral", "mistral-medium-latest", "high", {"reasoning_effort": "high"}),
])
def test_the_effort_goes_out_in_the_provider_s_form_and_only_when_set(provider, model, effort, form):
    assert _sent(*_client(provider, model)) == {}
    client, fake = _client(provider, model, effort)
    assert _sent(client, fake) == form
    assert client.effort_notice is None


@pytest.mark.parametrize("provider, model, base_url, still_sent, says", [
    ("anthropic", "claude-haiku-4-5", None, {}, "not known to take an effort"),
    ("anthropic", "claude-opus-4-5", None, {}, "takes only low, medium, high."),
    ("openai", "gpt-4o", None, {}, "not known to take an effort"),
    ("openai", "gpt-6.1-sol", None, {}, "not known to take an effort"),
    # It can use tools only with its reasoning off.
    ("openai", "gpt-6-sol", None, {"reasoning_effort": "none"}, "not known to take an effort"),
    # A gateway has an enum of its own.
    ("openai", "gpt-5.2", "https://gateway.example/v1", {}, "not known to take an effort"),
    ("mistral", "mistral-small-latest", None, {}, "takes only high."),
])
def test_a_model_that_cannot_take_it_gets_none_and_the_user_hears_it_once(
        provider, model, base_url, still_sent, says):
    client, fake = _client(provider, model, "max", base_url)
    told = []
    client.on_effort_notice = told.append
    assert _sent(client, fake) == _sent(client, fake) == still_sent
    assert told == [client.effort_notice]
    assert says in told[0] and "BESSER_LLM_EFFORT=max" in told[0]
    assert model not in told[0]  # the free tier keeps its model ids to itself


def test_the_catalog_s_fixed_reasoning_for_tools_wins(monkeypatch):
    from besser.llm.catalog import ModelCatalog
    from besser.spec_driven_agent.providers import model_settings

    monkeypatch.setattr(model_settings, "load_model_catalog", lambda: ModelCatalog(
        {}, {}, {}, {"gpt-5.2": {"reasoning_effort_for_tools": "none"}}))
    assert efforts("gpt-5.2") == ()
    assert _sent(*_client("openai", "gpt-5.2", "low")) == {"reasoning_effort": "none"}


def test_the_planning_model_and_a_call_with_thinking_off_keep_their_default():
    client, fake = _client("anthropic", "claude-opus-5", "max")
    assert _sent(client, fake, model_override="claude-haiku-5-5") == {}
    # Claude Opus 5 refuses thinking turned off at xhigh and max.
    assert _sent(client, fake, force_tool="submit") == {}
    assert fake.requests[-1].kwargs["thinking"] == {"type": "disabled"}
    assert client.effort_notice is None


def _run(tmp_path, model):
    """A build whose requirement is judged missing, so that the repair is asked as well: the requests of the run's
    own model in both loops, every other request, and what the user was told."""
    missing = {"id": 1, "status": "missing", "note": "no route", "evidence": []}
    client, fake = scripted(create_llm_client("anthropic", "key-0123456789", model, max_retries=0), Script(
        write_health(), wrong={"requirements_judge": Step(calls=[("submit_verdicts", {"verdicts": [missing]})])}))
    told = []
    orchestrator(tmp_path, client, auto_fix_issues=True, on_progress=lambda turn, tool, status, detail=None:
                 told.append(status) if tool == "__second_model__" else None).run(REQUEST)
    sent = [request.kwargs for request in fake.requests]
    loops = [kwargs for kwargs in sent if len(kwargs.get("tools") or []) > 1]
    # A repair sends the main loop's system prompt; its first message tells them apart.
    assert len({"this is a repair" in str(kwargs["messages"][0]) for kwargs in loops}) == 2, "the main loop and the repair"
    return loops, [kwargs for kwargs in sent if kwargs["model"] != model], told


def test_a_whole_run_sends_one_value_from_the_main_loop_to_the_repair(tmp_path, monkeypatch):
    monkeypatch.setenv("BESSER_LLM_EFFORT", "low")
    loops, planning, told = _run(tmp_path, "claude-sonnet-5")
    assert [kwargs["output_config"] for kwargs in loops] == [{"effort": "low"}] * len(loops)
    assert planning and not any("output_config" in kwargs for kwargs in planning)
    assert told == []


def test_a_whole_run_says_once_that_its_model_cannot_take_it(tmp_path, monkeypatch):
    monkeypatch.setenv("BESSER_LLM_EFFORT", "low")
    loops, _planning, told = _run(tmp_path, "claude-sonnet-4-5")
    assert not any("output_config" in kwargs for kwargs in loops)
    assert len(told) == 1 and "BESSER_LLM_EFFORT=low" in told[0]


@pytest.mark.parametrize("raw, value", [("", None), (" High ", "high"), ("xhigh", "xhigh")])
def test_the_value_is_read_without_its_case_and_blank_is_unset(monkeypatch, raw, value):
    monkeypatch.setenv("BESSER_LLM_EFFORT", raw)
    assert AgentSettings().llm_effort == value


def test_a_wrong_value_is_refused_at_the_start_with_the_allowed_ones(monkeypatch):
    monkeypatch.setenv("BESSER_LLM_EFFORT", "lowest")
    started = subprocess.run([sys.executable, "-c", "import besser.spec_driven_agent.providers.llm_client"],
                             capture_output=True, text=True)
    assert started.returncode != 0
    for word in ("BESSER_LLM_EFFORT", "'low', 'medium', 'high', 'xhigh' or 'max'"):
        assert word in started.stderr


THINKING = {"type": "thinking", "thinking": [{"type": "text", "text": "Hmm."}]}


def test_a_mistral_reply_with_its_reasoning_is_read(monkeypatch):
    """With an effort, a Mistral model sends a list of chunks where others send the text."""
    reply = _StreamedReply()
    for content in ([THINKING], [THINKING, {"type": "text", "text": "Do"}], "ne."):
        reply.add(SimpleNamespace(usage=None, choices=[SimpleNamespace(
            finish_reason=None, delta=SimpleNamespace(content=content, tool_calls=None))]))
    assert (reply.text, reply.reasoning_chars) == ("Done.", 8)

    client, fake = _client("mistral", "mistral-medium-latest", "high")
    answer = fake._create

    def with_reasoning(**kwargs):
        response = answer(**kwargs)
        response.choices[0].message.content = [THINKING, {"type": "text", "text": "Done."}]
        return response

    monkeypatch.setattr(client, "_client", SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=with_reasoning))))
    assert [block.text for block in client.chat(system="s", messages=USER, tools=[TOOL])["content"]] == ["Done."]
    assert client.usage.reasoning_chars == 4
