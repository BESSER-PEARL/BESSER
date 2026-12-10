"""A paid model priced at $0 silently disables the cost cap.

``is_free_local_model`` decides the pricing tier. Its own
docstring warns that "a false positive prices a paid model at $0 and
SILENTLY DISABLES the cost cap" - and it was doing exactly that for four
Mistral API models, including ``mistral-small-latest``, which is the
Mistral planning model and therefore ran uncapped on every Mistral run.

The cause is that Mistral's paid ids are tagless and un-namespaced, so
they fell past the Ollama rule and the gateway rule to the family marker
list, where "mistral-small", "codestral" and "devstral" matched them.

The discriminator is the separator, not the family: Ollama writes
``mistral-small:latest`` with a colon, Mistral's API writes
``mistral-small-latest`` with a hyphen.
"""

import json

import openai
import pytest

from besser.llm.catalog import load_model_catalog
from besser.llm.pricing import get_pricing, is_free_local_model
from besser.spec_driven_agent.providers.llm_client import OpenAIProvider, UsageTracker, create_llm_client


PAID_MISTRAL_IDS = [
    "mistral-small-latest",
    "codestral-latest",
    "devstral-small-latest",
    "devstral-medium-latest",
]


@pytest.mark.parametrize("model_id", PAID_MISTRAL_IDS)
def test_a_paid_mistral_api_id_is_not_free(model_id):
    assert is_free_local_model(model_id) is False


@pytest.mark.parametrize("model_id", PAID_MISTRAL_IDS)
def test_a_paid_mistral_api_id_is_not_priced_at_zero(model_id):
    """$0 is what disables the cap, so assert the price, not just the flag."""
    pricing = get_pricing(model_id)

    assert pricing["input"] > 0, f"{model_id} priced at $0 - the cost cap is off"
    assert pricing["output"] > 0


@pytest.mark.parametrize("model_id", [
    "mistral-small:latest",   # Ollama writes the tag with a colon
    "codestral:22b",
    "devstral:latest",
])
def test_a_self_hosted_tag_is_still_free(model_id):
    """Rule 2 catches these before the new rule can see them."""
    assert is_free_local_model(model_id) is True


@pytest.mark.parametrize("model_id", ["mistral-small", "codestral", "devstral"])
def test_a_tagless_family_name_is_still_free(model_id):
    """The family list exists for tagless self-hosted ids; keep it working."""
    assert is_free_local_model(model_id) is True


def test_a_free_tier_alias_ending_in_latest_is_still_free():
    """``-free`` is checked first, so the new rule cannot override it."""
    assert is_free_local_model("something-latest-free") is True


@pytest.mark.parametrize("model_id", [
    "qwen3-coder:30b",
    "llama3:8b",
    "meituan/longcat-2.0:free",
])
def test_the_other_free_paths_are_untouched(model_id):
    assert is_free_local_model(model_id) is True


# --- S09: the route decides who pays, not the id's family -------------------
# On a server-paid route (the keyless free and sponsored tiers, a catalog
# gateway such as PIA) the gateway bills somebody for every call, so a tagless
# family id such as ``devstral`` is not a local checkout: pricing it at $0
# through the family list above blinded the per-run cost cap. Only an explicit
# ``:free`` / ``-free`` marker is free there.

_GATEWAY_URL = "https://gateway.example.invalid/v1"
_SELF_HOSTED_URL = "https://ollama.example.invalid/v1"


@pytest.fixture
def server_paid_routes(monkeypatch, tmp_path):
    """The free, sponsored and a catalog gateway route, each on an unpriced host, tokens dummies."""
    monkeypatch.setenv("BESSER_FREE_LLM_BASE_URL", "https://free.example.invalid/v1")
    monkeypatch.setenv("BESSER_FREE_LLM_TOKEN", "dummy-free-token")
    monkeypatch.delenv("BESSER_FREE_LLM_ALT_MODELS", raising=False)
    monkeypatch.delenv("BESSER_FREE_LLM_SECONDARY_MODELS", raising=False)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_BASE_URL", _SELF_HOSTED_URL)
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_MODEL", "qwen3-coder:30b")
    monkeypatch.setenv("BESSER_FREE_LLM_FALLBACK_TOKEN", "dummy-local-token")
    monkeypatch.setenv("BESSER_SPONSORED_LLM_BASE_URL", "https://sponsored.example.invalid/v1")
    monkeypatch.setenv("BESSER_SPONSORED_LLM_TOKEN", "dummy-sponsored-token")
    monkeypatch.delenv("BESSER_LLM_PLANNING_MODEL", raising=False)
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps({"providers": {"pia": {
        "label": "PIA", "hint": "", "key_prefix": "sk-", "base_url": _GATEWAY_URL,
        "models": [{"id": "pia-coder", "label": "PIA Coder", "default": True}]}}}), encoding="utf-8")
    monkeypatch.setenv("BESSER_MODEL_CATALOG", str(path))
    load_model_catalog.cache_clear()
    yield monkeypatch
    load_model_catalog.cache_clear()


def _client_on(route, model, monkeypatch):
    if route == "free":
        monkeypatch.setenv("BESSER_FREE_LLM_MODEL", model)
        return create_llm_client(provider="free")
    if route == "sponsored":
        return create_llm_client(provider="sponsored", model=model)
    return create_llm_client(provider="pia", api_key="dummy-key", model=model)


@pytest.mark.parametrize("route", ["free", "sponsored", "pia"])
@pytest.mark.parametrize("model_id", ["devstral", "codestral", "mistral-small", "qwen3-coder:30b"])
def test_an_unpriced_id_on_a_server_paid_route_is_never_free(server_paid_routes, route, model_id):
    client = _client_on(route, model_id, server_paid_routes)
    assert client.model == model_id

    pricing = client.usage.summary()["pricing"]

    assert pricing["input"] > 0 and pricing["output"] > 0, f"{model_id} on {route} priced at $0"
    assert pricing["route_kind"] == "server_paid_gateway"


@pytest.mark.parametrize("route", ["free", "sponsored", "pia"])
def test_an_explicit_free_marker_on_a_server_paid_route_stays_free(server_paid_routes, route):
    client = _client_on(route, "meituan/longcat-2.0:free", server_paid_routes)

    pricing = client.usage.summary()["pricing"]

    assert (pricing["input"], pricing["output"]) == (0.0, 0.0)
    assert pricing["route_kind"] == "server_paid_gateway"


def test_the_self_hosted_fallback_of_the_free_tier_keeps_its_zero_price(server_paid_routes):
    server_paid_routes.setenv("BESSER_FREE_LLM_MODEL", "devstral")
    client = create_llm_client(provider="free")
    assert client._activate_fallback(RuntimeError("503"))

    assert client.model == "qwen3-coder:30b"
    assert client.usage.pricing["input"] == 0.0
    assert client.usage._price["route_kind"] == "self_hosted"


def test_a_tagless_family_id_on_a_custom_base_url_is_still_free(monkeypatch):
    """A user's own base URL (Local/Ollama) is self-hosted: today's heuristics hold."""
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: object())
    provider = OpenAIProvider(api_key="sk-test", model="devstral", base_url=_SELF_HOSTED_URL)

    pricing = provider.usage.summary()["pricing"]

    assert pricing["input"] == 0.0 and pricing["route_kind"] == "self_hosted"


def test_a_vendor_route_names_its_route_kind():
    assert UsageTracker("claude-sonnet-5-5", billed=True).summary()["pricing"]["route_kind"] == "vendor"
