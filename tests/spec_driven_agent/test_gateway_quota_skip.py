"""A spent plan on the free tier's gateway skips that gateway's other billed models.

Run 5104f3f6 on experimental (2026-12-08, besser_build 1333dcaa0) spent 190 s on
one small call: the primary and its 13 alt models all sit on one Command Code
gateway with one token, and the call walked all of them before the self-hosted
fallback. Every paid model answered the plan's 5-hour limit, which belongs to
the account, not the model. The two ``:free`` ids answered "unavailable"
instead, so the plan limit is not shown to cover them and they stay in the chain.
"""

from types import SimpleNamespace

import httpx
import openai
import pytest

from besser.llm import retry
from besser.spec_driven_agent.providers import llm_client
from besser.spec_driven_agent.providers.llm_client import create_llm_client

GATEWAY = "https://api.commandcode.ai/provider/v1"
LOCAL_URL = "http://ollama.example.invalid:11434/v1"
PRIMARY = "Qwen/Qwen4-Max"
# Experimental's chain on 2026-12-08, in order.
ALTS = [
    "minimax/minimax-m4", "MiniMaxAI/MiniMax-M3", "deepseek/deepseek-v4-pro", "tencent/hy4",
    "xiaomi/mimo-v2.6-pro", "z-ai/glm-5.3-flash", "deepseek/deepseek-v4.1-flash",
    "minimax/minimax-m3.1-flash", "gpt-6-luna", "tencent/hy4-flash", "stealth/tinsel-alpha:free",
    "recursive/flint-v1.1:free", "meta/muse-spark-1.3",
]
LOCAL = "qwen4:35b-a3b"
FREE_IDS = {"stealth/tinsel-alpha:free", "recursive/flint-v1.1:free"}

# usage.model_hops of run 5104f3f6 (each reason is why the model before it failed).
RECORDED_HOPS = [
    *({"model": m, "reason": "quota_exhausted", "from_api_call": 1} for m in ALTS[:11]),
    {"model": "recursive/flint-v1.1:free", "reason": "unavailable", "from_api_call": 1},
    {"model": "meta/muse-spark-1.3", "reason": "unavailable", "from_api_call": 1},
    {"model": LOCAL, "reason": "quota_exhausted", "from_api_call": 1},
]

PLAN_LIMIT = (
    "You've reached your 5-hour usage limit for your plan. Your limit resets at "
    "2026-12-08T20:40:13.191Z. Please wait for the window to reset or upgrade your plan to continue."
)
PER_MODEL_LIMIT = "Daily quota exhausted for this model; quota resets at 00:00Z"
_REQUEST = httpx.Request("POST", GATEWAY + "/chat/completions")


def _status_error(cls, status: int, message: str):
    return cls(f"Error code: {status} - {{'error': {{'message': {message!r}}}}}",
               response=httpx.Response(status, request=_REQUEST), body=None)


@pytest.fixture
def chain_env(monkeypatch):
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", GATEWAY)
    monkeypatch.setenv("BESSER_FREE_LLM_MODEL", PRIMARY)
    monkeypatch.setenv("BESSER_FREE_LLM_TOKEN", "gateway-token")
    monkeypatch.setenv("BESSER_FREE_LLM_ALT_MODELS", ",".join(ALTS))
    for var in ("BESSER_FREE_LLM_SECONDARY_BASE_URL", "BESSER_FREE_LLM_SECONDARY_MODELS",
                "BESSER_FREE_LLM_SECONDARY_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", LOCAL_URL)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_MODEL", LOCAL)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_TOKEN", "local-token")


def _replay(monkeypatch, quota_message=PLAN_LIMIT):
    """Every client answers as in run 5104f3f6: the quota for billed gateway ids, a 503 for
    the free ids, an answer from the self-hosted box. Returns the models requested."""
    requested: list = []

    def client(**kwargs):
        def create(**call):
            model = call["model"]
            requested.append(model)
            if kwargs["base_url"] == LOCAL_URL:
                delta = SimpleNamespace(content="ok", tool_calls=None)
                return iter([SimpleNamespace(model=model, usage=None, choices=[
                    SimpleNamespace(delta=delta, finish_reason="stop")])]) if call.get("stream") else \
                    SimpleNamespace(model=model, usage=None, choices=[SimpleNamespace(
                        message=SimpleNamespace(content="ok", tool_calls=None), finish_reason="stop")])
            if model in FREE_IDS:
                raise _status_error(openai.InternalServerError, 503, "temporarily unavailable")
            raise _status_error(openai.RateLimitError, 429, quota_message)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_client, "openai_client", client)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    return requested


def _hops(p) -> list:
    """The run's model hops without the seconds a switch took (timed in test_turn_and_hop_timing.py)."""
    return [{k: v for k, v in hop.items() if k != "seconds"} for hop in p.usage.summary()["model_hops"]]


def _call(p, stream):
    messages = [{"role": "user", "content": "hi"}]
    if stream:
        assert list(p.chat_stream("sys", messages, tools=[]))[-1]["type"] == "message_done"
    else:
        assert p.chat("sys", messages, tools=[])["content"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_spent_plan_skips_the_billed_models_on_the_same_gateway(chain_env, monkeypatch, stream):
    requested = _replay(monkeypatch)
    p = create_llm_client("free")
    _call(p, stream)

    attempts = llm_client._resolve_max_retries(None) + 1
    assert requested == [PRIMARY, *["stealth/tinsel-alpha:free"] * attempts,
                         *["recursive/flint-v1.1:free"] * attempts, LOCAL]
    assert _hops(p) == [
        *({"model": m, "reason": "skipped_same_gateway_quota", "from_api_call": 1} for m in ALTS[:10]),
        {"model": "stealth/tinsel-alpha:free", "reason": "quota_exhausted", "from_api_call": 1},
        {"model": "recursive/flint-v1.1:free", "reason": "unavailable", "from_api_call": 1},
        {"model": "meta/muse-spark-1.3", "reason": "skipped_same_gateway_quota", "from_api_call": 1},
        {"model": LOCAL, "reason": "unavailable", "from_api_call": 1},
    ]
    assert p.model == LOCAL


def test_a_per_model_quota_still_walks_the_whole_chain(chain_env, monkeypatch):
    """The recorded walk, reproduced: a quota that names the model is that model's alone."""
    requested = _replay(monkeypatch, PER_MODEL_LIMIT)
    p = create_llm_client("free")
    _call(p, stream=False)

    assert [m for m in dict.fromkeys(requested)] == [PRIMARY, *ALTS, LOCAL]
    assert _hops(p) == RECORDED_HOPS


def test_another_token_on_the_same_url_is_another_account(monkeypatch):
    requested = _replay(monkeypatch)
    p = llm_client.OpenAIProvider(
        api_key="free", model=PRIMARY, base_url=GATEWAY,
        default_headers={"Authorization": "Bearer gateway-token"},
        fallback=[(GATEWAY, "other-token", "minimax/minimax-m4"), (LOCAL_URL, "local-token", LOCAL)],
    )
    _call(p, stream=False)
    assert requested == [PRIMARY, "minimax/minimax-m4", LOCAL]


@pytest.mark.parametrize("message, account_wide", [
    (PLAN_LIMIT, True),
    ("You have insufficient credits to make this request. Please purchase more credits.", True),
    (PER_MODEL_LIMIT, False),
    ("You've used all 100 free LongCat 2.0 requests for today. Your quota resets at 00:00Z", False),
    ("insufficient_quota", False),
    ("You exceeded your current quota, please check your plan and billing details.", False),
    ("Rate limit reached, slow down", False),
])
def test_which_quota_belongs_to_the_account(message, account_wide):
    assert retry.is_account_quota_exhausted(_status_error(openai.RateLimitError, 429, message)) is account_wide
