"""The fallback chain moves on at once from a 429 that no backoff inside a call can outlast.

Open-models research R6 (9 December 2026): ``backoff_seconds`` caps a
server's Retry-After at 30 s, so a 429 asking for an hour was retried four
times on every model of the chain; and a plan limit in a wording the client
does not know was asked of every billed model on the same gateway account in
turn (13 on experimental), though the account answered the same each time.
"""

from types import SimpleNamespace

import httpx
import openai
import pytest

from besser.spec_driven_agent.providers import llm_client

GATEWAY = "https://api.commandcode.ai/provider/v1"
LOCAL_URL = "http://ollama.example.invalid:11434/v1"
PRIMARY = "Qwen/Qwen4-Max"
ALTS = ["minimax/minimax-m4", "deepseek/deepseek-v4-pro", "z-ai/glm-5.3-flash", "tencent/hy4"]
LOCAL = "qwen4:35b-a3b"
# A plan limit in a wording besser.llm.retry does not list.
UNKNOWN_PLAN_LIMIT = "Your allowance for this billing period is used up. Try again later."
_REQUEST = httpx.Request("POST", GATEWAY + "/chat/completions")


def _429(message: str, headers: dict | None = None):
    return openai.RateLimitError(f"Error code: 429 - {{'error': {{'message': {message!r}}}}}",
                                 response=httpx.Response(429, request=_REQUEST, headers=headers or {}), body=None)


def _chain(monkeypatch, refuse):
    """A gateway whose every model answers ``refuse(model)``; the self-hosted box answers."""
    requested: list = []
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)

    def client(**kwargs):
        def create(**call):
            requested.append(call["model"])
            if kwargs["base_url"] != LOCAL_URL:
                raise refuse(call["model"])
            if not call.get("stream"):
                return SimpleNamespace(model=call["model"], usage=None, choices=[SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")])
            delta = SimpleNamespace(content="ok", tool_calls=None)
            return iter([SimpleNamespace(model=call["model"], usage=None, choices=[
                SimpleNamespace(delta=delta, finish_reason="stop")])])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "openai_client", client)
    provider = llm_client.OpenAIProvider(
        api_key="free", model=PRIMARY, base_url=GATEWAY, free_route=True, server_paid_routes=(GATEWAY,),
        default_headers={"Authorization": "Bearer gateway-token"},
        fallback=[*((GATEWAY, "gateway-token", m) for m in ALTS), (LOCAL_URL, "local-token", LOCAL)])
    return provider, requested


def test_a_429_asking_for_an_hour_moves_on_without_retrying(monkeypatch):
    provider, requested = _chain(monkeypatch, lambda model: _429(
        f"Rate limit for {model} reached", {"retry-after": "3600"}))

    provider.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    assert requested == [PRIMARY, *ALTS, LOCAL]  # one request each, no retries
    assert provider.fallback_reason == "quota_exhausted"


def test_a_short_retry_after_is_still_retried(monkeypatch):
    provider, requested = _chain(monkeypatch, lambda model: _429(
        f"Rate limit for {model} reached", {"retry-after": "2"}))

    provider.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    assert requested.count(PRIMARY) == llm_client._resolve_max_retries(None) + 1


def test_two_models_refused_in_the_same_words_spend_the_account(monkeypatch):
    provider, requested = _chain(monkeypatch, lambda model: _429(UNKNOWN_PLAN_LIMIT))

    provider.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    assert list(dict.fromkeys(requested)) == [PRIMARY, ALTS[0], LOCAL]
    assert [(h["model"], h["reason"]) for h in provider.usage.summary()["model_hops"]] == [
        (ALTS[0], "unavailable"),
        *((m, "skipped_same_gateway_quota") for m in ALTS[1:]),
        (LOCAL, "unavailable"),
    ]


@pytest.mark.parametrize("words", [
    lambda model: _429(f"Rate limit reached for {model}"),        # names the model: its own
    lambda model: _429("Daily quota exhausted for this model"),   # says it is per model
])
def test_a_per_model_refusal_still_walks_the_chain(monkeypatch, words):
    provider, requested = _chain(monkeypatch, words)

    provider.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    assert list(dict.fromkeys(requested)) == [PRIMARY, *ALTS, LOCAL]


def test_a_long_wait_is_remembered_by_the_next_run(monkeypatch):
    refuse = {PRIMARY: _429("Rate limit reached", {"retry-after": "3600"})}
    provider, requested = _chain(monkeypatch, lambda model: refuse.get(model) or _429(f"{model} is busy"))
    provider.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    following, requested = _chain(monkeypatch, lambda model: _429(f"{model} is busy"))
    following.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    assert requested[0] == ALTS[0]
    assert following.usage.summary()["model_hops"][0] == {
        "model": PRIMARY, "reason": "skipped_known_quota", "from_api_call": 1}


def test_a_throttle_repeated_without_a_long_wait_is_not_remembered(monkeypatch):
    """Two models throttled alike end this run's use of the account, but a throttle passes:
    the next run asks the primary again."""
    provider, _ = _chain(monkeypatch, lambda model: _429(UNKNOWN_PLAN_LIMIT))
    provider.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    following, requested = _chain(monkeypatch, lambda model: _429(UNKNOWN_PLAN_LIMIT))
    following.chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    assert requested[0] == PRIMARY
