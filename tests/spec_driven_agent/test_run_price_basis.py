"""A run's usage says which models served it, at which rates, and what its token counters count.

Four apps built with the agent could not say what each iteration cost on which model: every free run
recorded ``model: free`` (quizapplication@989fde5: 731138 input tokens for $0.2379, @b72825e: 334011
for $0.6833, so the model behind ``free`` changed), a fallback or a cheaper planning model left no
trace, and no rate was recorded to check a cost against.
"""
import json
from types import SimpleNamespace

import httpx
import openai
import pytest
from openai.types import CompletionUsage

from besser.llm.catalog import load_model_catalog
from besser.llm.pricing import PRICE_SOURCES, vendored_prices_sha256
from besser.spec_driven_agent.providers.llm_client import (
    OpenAIProvider,
    UsageTracker,
    _OpenAIUsageAdapter,
    create_llm_client,
)
from besser.spec_driven_agent.state.agent_trace import normalize_model_id
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import redact_recipe_models

FREE_URL = "https://api.commandcode.ai/provider/v1"
KIMI_K3 = "moonshotai/Kimi-K3"
LOCAL = "qwen3-coder:30b"

CALL = SimpleNamespace(input_tokens=10_000, output_tokens=2_000,
                       cache_creation_input_tokens=1_000, cache_read_input_tokens=50_000)


@pytest.fixture(autouse=True)
def _fresh_catalog():
    load_model_catalog.cache_clear()
    yield
    load_model_catalog.cache_clear()


@pytest.fixture
def free_lineup(monkeypatch):
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", FREE_URL)
    monkeypatch.setenv("BESSER_FREE_LLM_MODEL", KIMI_K3)
    monkeypatch.setenv("BESSER_FREE_LLM_TOKEN", "dummy-free-token")
    monkeypatch.delenv("BESSER_FREE_LLM_ALT_MODELS", raising=False)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", "https://ollama.example.invalid/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_MODEL", LOCAL)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_TOKEN", "dummy-local-token")
    monkeypatch.delenv("BESSER_LLM_PLANNING_MODEL", raising=False)


@pytest.fixture
def gateway_catalog(monkeypatch, tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"providers": {"pia": {
        "label": "PIA", "hint": "", "key_prefix": "sk-", "base_url": "https://gateway.example.invalid/v1",
        "models": [{"id": "pia-coder", "label": "PIA Coder", "default": True}]}}}), encoding="utf-8")
    monkeypatch.setenv("BESSER_MODEL_CATALOG", str(path))
    load_model_catalog.cache_clear()


# ---- G06: the model behind a non-public route -------------------------------------------------

def test_a_free_run_records_the_public_name_of_the_model_that_served_it(free_lineup):
    """quizapplication@989fde5 and @b72825e both say ``model: free`` and ``AI-Model: free``."""
    client = create_llm_client(provider="free")
    client.usage.record(CALL)
    client.usage.set_served_model("moonshotai/Kimi-K3:free")  # the aggregator's spelling of the listed id
    recipe = {"llm_model": client.model, "usage": client.usage.summary()}

    redact_recipe_models(recipe, "free")
    section = run_record.run_section(run_record.RunFacts(), None, provider="free",
                                     models=[*client.usage.models, client.usage.served_model], request_chars=3)

    assert recipe["llm_model"] == recipe["usage"]["model"] == f"free/{KIMI_K3}"
    assert section["models"] == [f"free/{KIMI_K3}"]


def _run_models(tracker, provider):
    return run_record.run_section(run_record.RunFacts(), None, provider=provider,
                                  models=tracker.served_models, request_chars=3)["models"]


def test_a_model_the_route_does_not_show_is_never_dropped_from_the_runs_models(free_lineup):
    """A shown model's label hid the bare route label: the model that really served vanished."""
    # Requested Kimi-K3, every call served by a model the route does not show.
    tracker = UsageTracker(KIMI_K3, billed=False, billed_to_user=False, route=FREE_URL)
    for _ in range(3):
        tracker.record(CALL)
        tracker.set_served_model("z-ai/glm-5")
    assert _run_models(tracker, "free") == ["free"]

    # The default (not shown) served 3 calls, then the free fallback 1.
    tracker = UsageTracker("anthropic/claude-sonnet-5.5", billed=False, billed_to_user=False,
                           route="https://sponsored.example/v1")
    for _ in range(3):
        tracker.record(CALL)
    tracker.reprice(LOCAL, billed=False, route="https://ollama.example.invalid/v1", reason="quota_exhausted")
    tracker.record(CALL)
    assert _run_models(tracker, "sponsored") == ["sponsored", f"sponsored/{LOCAL}"]


def test_every_model_the_provider_served_is_kept_not_only_the_latest(free_lineup):
    tracker = UsageTracker(KIMI_K3, billed=False, billed_to_user=False, route=FREE_URL)
    tracker.record(CALL)
    tracker.set_served_model(f"{KIMI_K3}:free")
    tracker.record(CALL)
    tracker.set_served_model(LOCAL)
    tracker.set_served_model(KIMI_K3)  # another spelling of the first, not a third model
    assert tracker.served_models == [f"{KIMI_K3}:free", LOCAL]
    assert _run_models(tracker, "free") == [f"free/{KIMI_K3}", f"free/{LOCAL}"]


def test_a_gateway_publishes_the_model_its_key_dialog_lists_and_nothing_else(gateway_catalog, free_lineup):
    assert normalize_model_id("pia", "pia-coder") == "pia/pia-coder"
    # A model the route does not show, or a value that is not a plain id, publishes the route only.
    assert normalize_model_id("pia", "pia-internal-2026-11") == "pia"
    assert normalize_model_id("free", "vendor-x/private-model") == "free"
    assert normalize_model_id("sponsored", "vendor-x/private-model") == "sponsored"
    assert normalize_model_id("free", f"{KIMI_K3} sk-or-v1-0123456789abcdef0123456789") == "free"


# ---- G07: fallback hops -----------------------------------------------------------------------

def _status_error(cls, status, message):
    request = httpx.Request("POST", f"{FREE_URL}/chat/completions")
    return cls(message, response=httpx.Response(status, request=request), body=None)


def test_a_fallback_records_its_hop_reason_and_the_tokens_each_model_served(monkeypatch):
    """After a fallback ``usage.model`` kept the primary's name and the hop was only an SSE event."""
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: object())
    provider = OpenAIProvider(api_key="sk-test", model=KIMI_K3, fallback=("http://127.0.0.1:9/v1", "tok", LOCAL))
    provider.usage.record(CALL)
    assert provider._activate_fallback(_status_error(
        openai.BadRequestError, 400, "You have insufficient credits to make this request."))
    provider.usage.record(CALL)
    provider.usage.record(CALL)

    summary = provider.usage.summary()
    (hop,) = summary["model_hops"]
    assert {k: v for k, v in hop.items() if k != "seconds"} == {
        "model": LOCAL, "reason": "quota_exhausted", "from_api_call": 2}
    assert list(summary["by_model"]) == [KIMI_K3, LOCAL]
    assert summary["by_model"][KIMI_K3]["api_calls"] == 1 and summary["by_model"][LOCAL]["api_calls"] == 2
    assert summary["by_model"][LOCAL]["input_tokens"] == 2 * CALL.input_tokens
    assert provider.usage.models == [KIMI_K3, LOCAL]


def test_the_hops_and_per_model_usage_publish_public_labels_only(free_lineup):
    """The hop list and the per-model split follow the rule ``llm_model`` follows: an id the route
    does not show is merged under the route name."""
    tracker = UsageTracker(KIMI_K3, billed=False, billed_to_user=False, route=FREE_URL)
    tracker.record(CALL)
    tracker.reprice("vendor-x/private-a", billed=False, reason="unavailable")
    tracker.record(CALL)
    tracker.reprice("vendor-x/private-b", billed=False, reason="quota_exhausted")
    tracker.record(CALL)
    recipe = {"usage": tracker.summary()}

    redact_recipe_models(recipe, "free")
    usage = recipe["usage"]
    assert "private" not in json.dumps(usage)
    assert [hop["model"] for hop in usage["model_hops"]] == ["free", "free"]
    assert list(usage["by_model"]) == [f"free/{KIMI_K3}", "free"]
    assert usage["by_model"]["free"]["api_calls"] == 2


# ---- G08: per-call override models ------------------------------------------------------------

def test_calls_made_with_a_cheaper_planning_model_are_kept_apart():
    """The planning model's calls went into the one token total, billed under the primary's name."""
    tracker = UsageTracker("claude-sonnet-5-5", billed=True)
    tracker.record(CALL)
    assert not {"by_model", "model_hops", "provider_reported_cost_usd"} & set(tracker.summary())  # one model
    tracker.record(CALL, model="claude-haiku-5-5")

    by_model = tracker.summary()["by_model"]
    assert set(by_model) == {"claude-sonnet-5-5", "claude-haiku-5-5"}
    for entry in by_model.values():
        assert (entry["api_calls"], entry["input_tokens"], entry["cache_read_tokens"]) == (1, 10_000, 50_000)
    assert by_model["claude-haiku-5-5"]["estimated_cost_usd"] < by_model["claude-sonnet-5-5"]["estimated_cost_usd"]


# ---- G09: the price basis ---------------------------------------------------------------------

def _cost(entry):
    rate = entry["pricing"]
    return (entry["input_tokens"] * rate["input"] + entry["output_tokens"] * rate["output"]
            + entry["cache_creation_tokens"] * rate["cache_write"]
            + entry["cache_read_tokens"] * rate["cache_read"]) / 1_000_000


def test_the_usage_names_the_rates_it_was_priced_at_and_where_they_came_from():
    summary = UsageTracker("claude-sonnet-5-5", billed=True).summary()
    pricing = summary["pricing"]
    assert pricing["currency"] == "USD" and pricing["per_tokens"] == 1_000_000
    assert pricing["source"] in PRICE_SOURCES
    assert {"input", "output", "cache_write", "cache_read"} <= set(pricing)

    assert UsageTracker("model-nobody-priced", billed=True).summary()["pricing"]["source"] == "default"
    published = UsageTracker("gpt-4o", billed=True).summary()["pricing"]
    assert published["source"] == "published" and published["table_sha256"] == vendored_prices_sha256()


def test_every_rate_names_the_version_of_the_table_it_came_from(monkeypatch, tmp_path):
    """Only a published rate carried its table's hash; a catalog rate (mutable deploy config) and a
    hand-typed one could not be told from the same rate a later version of their table gives."""
    path = tmp_path / "catalog.json"

    def gateway_rate(input_rate):
        path.write_text(json.dumps({"providers": {}, "route_prices": {"gateway.example.invalid": {
            "pia-coder": {"input": input_rate, "output": 2.0}}}}), encoding="utf-8")
        monkeypatch.setenv("BESSER_MODEL_CATALOG", str(path))
        load_model_catalog.cache_clear()
        return UsageTracker("pia-coder", billed=True, route="https://gateway.example.invalid/v1").summary()["pricing"]

    first, second = gateway_rate(1.0), gateway_rate(1.5)
    assert first["source"] == second["source"] == "route_prices"
    assert first["table_sha256"].startswith("sha256:") and first["table_sha256"] != second["table_sha256"]

    builtin = UsageTracker("claude-fable-5-2", billed=True).summary()["pricing"]
    assert builtin["source"] == "builtin_table" and builtin["table_sha256"].startswith("sha256:")


def test_the_recorded_rates_rebuild_the_estimated_cost_across_a_switch_an_override_and_a_seed():
    """The override deltas, the reprice carry-over and the resume seed sat in a hidden correction,
    so tokens times any one rate did not give ``estimated_cost_usd``."""
    tracker = UsageTracker("claude-sonnet-5-5", billed=True)
    tracker.seed_cost(0.5)
    tracker.record(CALL)
    tracker.record(CALL, model="claude-haiku-5-5")
    tracker.reprice("gpt-4o", billed=True, reason="unavailable")
    tracker.record(CALL)

    summary = tracker.summary()
    rebuilt = sum(_cost(entry) for entry in summary["by_model"].values()) + summary["seeded_cost_usd"]
    assert rebuilt == pytest.approx(tracker.estimated_cost, abs=1e-9)


# ---- G10: estimate vs a cost the provider reported --------------------------------------------

def test_a_cost_the_provider_reports_is_kept_beside_the_estimate():
    tracker = UsageTracker(KIMI_K3, billed=False, billed_to_user=False, route=FREE_URL)
    usage = CompletionUsage(prompt_tokens=1000, completion_tokens=200, total_tokens=1200, cost=0.0042)
    tracker.record(_OpenAIUsageAdapter(usage))
    tracker.record(_OpenAIUsageAdapter(usage))
    tracker.record(_OpenAIUsageAdapter(CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2)))

    summary = tracker.summary()
    assert summary["cost_kind"] == "estimate"
    assert summary["provider_reported_cost_usd"] == pytest.approx(0.0084)
    assert summary["provider_reported_api_calls"] == 2 and summary["api_calls"] == 3


def test_calls_whose_tokens_were_guessed_are_counted_apart(monkeypatch):
    """A call the endpoint sent no usage for is billed from a character count, and the usage read
    as if every token had been reported."""
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: object())
    provider = OpenAIProvider(api_key="sk-test", model=KIMI_K3)
    assert "estimated_token_api_calls" not in provider.usage.summary()
    provider._record_usage(CompletionUsage(prompt_tokens=100, completion_tokens=10, total_tokens=110), [], "", "")
    provider._record_usage(None, [{"role": "user", "content": "x" * 400}], "y" * 40, "")

    summary = provider.usage.summary()
    assert summary["api_calls"] == 2 and summary["estimated_token_api_calls"] == 1


# ---- G12: the token basis ---------------------------------------------------------------------

def test_the_usage_says_input_tokens_exclude_the_cache():
    """quizapplication@989fde5: input 731138, cache reads 2230400; total_tokens is the sum of the four."""
    tracker = UsageTracker("claude-sonnet-5-5", billed=True)
    tracker.record(CALL)
    summary = tracker.summary()
    assert "excludes cache reads and cache writes" in summary["token_basis"]
    assert summary["total_tokens"] == sum(summary[k] for k in (
        "input_tokens", "output_tokens", "cache_creation_tokens", "cache_read_tokens"))
