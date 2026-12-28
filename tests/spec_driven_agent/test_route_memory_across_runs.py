"""A later run skips the fallback-chain steps an earlier run found spent or down.

The harness audit of 9 December 2026 (F1) timed three free-tier runs on
experimental: each spent 125-280 s between the primary's weekly-limit 429
("... Your limit resets at 2026-12-10T17:10:31Z") and the 524 of
``recursive/flint-v1.1:free``, then went on to the self-hosted qwen4. Every run
walked the same chain from the top, because what a client learns lives on the
client and each run builds its own. Consecutive runs were 862-896 s apart.
"""

import hashlib
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import openai
import pytest

from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.providers.llm_client import create_llm_client

GATEWAY = "https://api.commandcode.ai/provider/v1"
LOCAL_URL = "http://ollama.example.invalid:11434/v1"
PRIMARY = "Qwen/Qwen4-Max"
BILLED_ALT = "minimax/minimax-m4"
FLINT = "recursive/flint-v1.1:free"
LOCAL = "qwen4:35b-a3b"
_REQUEST = httpx.Request("POST", GATEWAY + "/chat/completions")


def _weekly_limit(hours: float = 25) -> str:
    reset = (datetime.now(timezone.utc) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return (f"You've reached your weekly usage limit for your plan. Your limit resets at {reset}. "
            "Please wait for the window to reset or upgrade your plan to continue.")


def _status_error(cls, status: int, message: str):
    return cls(f"Error code: {status} - {{'error': {{'message': {message!r}}}}}",
               response=httpx.Response(status, request=_REQUEST), body=None)


@pytest.fixture
def chain_env(monkeypatch):
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", GATEWAY)
    monkeypatch.setenv("BESSER_FREE_LLM_MODEL", PRIMARY)
    monkeypatch.setenv("BESSER_FREE_LLM_TOKEN", "gateway-token")
    monkeypatch.setenv("BESSER_FREE_LLM_ALT_MODELS", f"{BILLED_ALT},{FLINT}")
    for var in ("BESSER_FREE_LLM_SECONDARY_BASE_URL", "BESSER_FREE_LLM_SECONDARY_MODELS",
                "BESSER_FREE_LLM_SECONDARY_TOKEN", "BESSER_LLM_ROUTE_MEMORY_SECONDS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", LOCAL_URL)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_MODEL", LOCAL)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_TOKEN", "local-token")
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)


def _endpoints(monkeypatch, answers: dict):
    """Every client answers per ``answers[model]``: an exception to raise, else a reply.
    Returns the models requested, in order."""
    requested: list = []

    def client(**kwargs):
        def create(**call):
            model = call["model"]
            requested.append(model)
            answer = answers.get(model)
            if isinstance(answer, Exception):
                raise answer
            if call.get("stream"):
                delta = SimpleNamespace(content="ok", tool_calls=None)
                return iter([SimpleNamespace(model=model, usage=None, choices=[
                    SimpleNamespace(delta=delta, finish_reason="stop")])])
            return SimpleNamespace(model=model, usage=None, choices=[SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "openai_client", client)
    return requested


def _as_on_experimental(monkeypatch):
    return _endpoints(monkeypatch, {
        PRIMARY: _status_error(openai.RateLimitError, 429, _weekly_limit()),
        BILLED_ALT: _status_error(openai.RateLimitError, 429, _weekly_limit()),
        FLINT: _status_error(openai.APIStatusError, 524, "Upstream model provider is temporarily unavailable"),
    })


def _run(stream: bool = False):
    """One run's first call on a fresh free-tier client, as the runner builds one per run."""
    client = create_llm_client("free")
    messages = [{"role": "user", "content": "hi"}]
    if stream:
        assert list(client.chat_stream("sys", messages, tools=[]))[-1]["type"] == "message_done"
    else:
        assert client.chat("sys", messages, tools=[])["content"]
    return client


def _models(requested: list) -> list:
    return list(dict.fromkeys(requested))


@pytest.mark.parametrize("stream", [False, True])
def test_the_next_runs_skip_a_spent_primary_and_a_model_that_timed_out_twice(chain_env, monkeypatch, stream):
    requested = _as_on_experimental(monkeypatch)

    _run(stream)
    assert _models(requested) == [PRIMARY, FLINT, LOCAL]

    # Run 2: the weekly limit holds, so the primary and the other billed model on its
    # account are not asked; flint failed once, which is not yet a pattern.
    requested.clear()
    _run(stream)
    assert _models(requested) == [FLINT, LOCAL]

    # Run 3: flint has now failed twice, so the run goes to the self-hosted model at once.
    requested.clear()
    client = _run(stream)
    assert requested == [LOCAL]
    assert client.model == LOCAL and client.fallback_reason == "quota_exhausted"
    assert [(hop["model"], hop["reason"]) for hop in client.usage.summary()["model_hops"]] == [
        (PRIMARY, "skipped_known_quota"),
        (BILLED_ALT, "skipped_known_quota"),
        (FLINT, "skipped_known_unavailable"),
        (LOCAL, "quota_exhausted"),
    ]


def test_the_last_step_and_a_pinned_model_are_always_asked(chain_env, monkeypatch):
    """The self-hosted step is the last resort and a run pinned to it has no fallback: a mark never
    keeps either from being asked."""
    def time_out_twice():
        _endpoints(monkeypatch, {LOCAL: _status_error(openai.APIStatusError, 524, "error code: 524")})
        for _ in range(2):
            with pytest.raises(Exception, match="524"):
                create_llm_client("free", model=LOCAL).chat("sys", [{"role": "user", "content": "hi"}], tools=[])

    time_out_twice()
    requested = _endpoints(monkeypatch, {})
    assert create_llm_client("free", model=LOCAL).chat("sys", [{"role": "user", "content": "hi"}], tools=[])
    assert requested == [LOCAL]

    time_out_twice()
    requested = _as_on_experimental(monkeypatch)
    assert _run().model == LOCAL
    assert requested[-1] == LOCAL


def test_another_key_on_the_same_gateway_is_not_skipped(chain_env, monkeypatch):
    """A route is the model on one endpoint with one bearer: a spent server token says nothing of
    a user's own key on the same gateway."""
    _as_on_experimental(monkeypatch)
    _run()
    requested = _endpoints(monkeypatch, {})
    byok = llm_client.OpenAIProvider(api_key="user-key", model=PRIMARY, base_url=GATEWAY,
                                     fallback=[(LOCAL_URL, "local-token", LOCAL)])
    byok.chat("sys", [{"role": "user", "content": "hi"}], tools=[])
    assert requested == [PRIMARY]


def test_a_planning_override_never_skips_or_marks(chain_env, monkeypatch):
    _as_on_experimental(monkeypatch)
    _run()
    requested = _endpoints(monkeypatch, {})
    client = create_llm_client("free")
    client.chat("sys", [{"role": "user", "content": "plan"}], tools=[], model_override=PRIMARY)
    assert requested == [PRIMARY] and client.model == PRIMARY


def test_a_mark_expires_and_a_skip_does_not_renew_it(chain_env, monkeypatch):
    from besser.spec_driven_agent.providers import route_health

    clock = [1000.0]
    monkeypatch.setattr(route_health, "_now", lambda: clock[0])
    monkeypatch.setenv("BESSER_LLM_ROUTE_MEMORY_SECONDS", "1800")
    requested = _endpoints(monkeypatch, {
        PRIMARY: _status_error(openai.RateLimitError, 429, _weekly_limit(hours=1)),
        FLINT: _status_error(openai.APIStatusError, 524, "error code: 524"),
    })
    _run()                       # t=1000: primary spent until the reset it names (+1 h); flint strike 1
    clock[0] = 1600
    _run()                       # flint strike 2: marked until 1600 + 1800
    clock[0] = 2200
    requested.clear()
    _run()                       # every step but the last skipped, and no mark renewed
    assert requested == [LOCAL]
    clock[0] = 3401              # flint's mark is over; the primary's reset is not yet
    requested.clear()
    _run()
    assert _models(requested) == [FLINT, LOCAL]
    clock[0] = 4601              # past the primary's reset
    requested.clear()
    _run()
    assert _models(requested) == [PRIMARY, FLINT, LOCAL]


def test_the_memory_can_be_turned_off(chain_env, monkeypatch):
    monkeypatch.setenv("BESSER_LLM_ROUTE_MEMORY_SECONDS", "0")
    requested = _as_on_experimental(monkeypatch)
    _run()
    requested.clear()
    _run()
    assert _models(requested) == [PRIMARY, FLINT, LOCAL]


def test_a_busy_model_worded_not_available_is_no_unknown_model(chain_env, monkeypatch):
    """A 503 "is not available right now" is an outage that passes, not an unknown id: two such
    runs must not keep every server-key run off a healthy primary for half an hour (night
    review of 9 December 2026, S2)."""
    busy = _status_error(openai.InternalServerError, 503, "The model is not available right now")
    requested = _endpoints(monkeypatch, {PRIMARY: busy})
    _run()
    _run()
    requested = _endpoints(monkeypatch, {})
    client = _run()
    assert requested == [PRIMARY] and client.model == PRIMARY


@pytest.mark.parametrize("status, cls", [(404, openai.NotFoundError), (400, openai.BadRequestError)])
def test_a_model_unknown_twice_is_still_skipped(chain_env, monkeypatch, status, cls):
    _endpoints(monkeypatch, {PRIMARY: _status_error(cls, status, f"The model `{PRIMARY}` does not exist")})
    _run()
    _run()
    requested = _endpoints(monkeypatch, {})
    client = _run()
    assert requested == [BILLED_ALT]
    assert client.usage.summary()["model_hops"][0]["reason"] == "skipped_known_unavailable"


@pytest.mark.parametrize("message", [
    "Rate limit reached",                                               # a long wait alone
    "You've used all 100 free requests for today. Try again later.",    # quota words, no reset time
])
def test_a_huge_retry_after_alone_is_kept_only_for_the_memory_time(chain_env, monkeypatch, message):
    """A Retry-After header of 1e9 s marked the route for the 7-day ceiling, for every run on the
    server's key (night review of 9 December 2026, N1). A reset time the message names is
    trusted up to a week (``test_a_mark_expires_and_a_skip_does_not_renew_it``); a header alone
    is kept no longer than ``BESSER_LLM_ROUTE_MEMORY_SECONDS``."""
    from besser.spec_driven_agent.providers import route_health

    clock = [1000.0]
    monkeypatch.setattr(route_health, "_now", lambda: clock[0])
    monkeypatch.setenv("BESSER_LLM_ROUTE_MEMORY_SECONDS", "1800")
    refusal = openai.RateLimitError(
        f"Error code: 429 - {{'error': {{'message': {message!r}}}}}",
        response=httpx.Response(429, request=_REQUEST, headers={"retry-after": "1000000000"}), body=None)
    _endpoints(monkeypatch, {PRIMARY: refusal})
    _run()
    clock[0] = 1000 + 1799
    requested = _endpoints(monkeypatch, {})
    _run()
    assert requested == [BILLED_ALT]
    clock[0] = 1000 + 1801
    requested.clear()
    _run()
    assert requested == [PRIMARY]


def test_the_memory_holds_no_bearer_and_no_plain_hash_of_one():
    """The marks outlive the run, and a plain SHA-256 of a key can be looked up or guessed fast."""
    from besser.spec_driven_agent.providers import route_health

    bearer = "sk-user-a-0000000000"
    route_health.mark_spent("https://gateway", bearer, None, 60)
    route_health.strike_unavailable("https://gateway", bearer, "some-model", 60)
    kept = repr((route_health._marks, route_health._strikes))
    assert bearer not in kept and hashlib.sha256(bearer.encode()).hexdigest()[:16] not in kept
    assert route_health.known_down("https://gateway", bearer, "some-model") == route_health.QUOTA
    assert route_health.known_down("https://gateway", "sk-user-b-1111111111", "some-model") is None
    route_health.clear("https://gateway", bearer, "some-model")
    assert route_health.known_down("https://gateway", bearer, "some-model") is None
