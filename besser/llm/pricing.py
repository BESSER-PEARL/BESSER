"""Per-model token prices, for cost tracking and the per-run cost cap.

:func:`get_pricing` answers USD per 1M tokens (``input``, ``output``,
``cache_write``, ``cache_read``) from, in order: the rate a gateway bills
(model catalog ``route_prices``), $0 for self-hosted and free models, a rate
the deployment's catalog sets, the vendored public list prices
(``data/model_prices.json``) and the hand-typed :data:`MODEL_PRICING`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from besser.llm.catalog import load_model_catalog

logger = logging.getLogger(__name__)

# Pricing per million tokens (refreshed early 2026).
# Sources: OpenAI public pricing page + OpenRouter / pricepertoken.com
# corroboration for gpt-5.5. Anthropic rates are stable from 2025.
# ``cache_read`` is OpenAI's prompt-caching discount (~10% of input);
# ``cache_write`` is 0 for OpenAI since they don't charge a write
# premium like Anthropic does.
MODEL_PRICING: dict[str, dict[str, float]] = {
    # Anthropic Claude
    "haiku":  {"input": 1.0,  "output": 5.0,  "cache_write": 1.25,  "cache_read": 0.1},
    "sonnet": {"input": 3.0,  "output": 15.0, "cache_write": 3.75,  "cache_read": 0.3},
    "opus":   {"input": 15.0, "output": 75.0, "cache_write": 18.75, "cache_read": 1.5},
    # Exact Anthropic ids the vendored table does not carry yet; without a row
    # they land on the coarse tier above (Opus 5.5 at $15/$75, ~4x over).
    # Cache write is the standard 1.25x of input.
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_write": 5.0, "cache_read": 0.2},
    "claude-sonnet-5-5": {"input": 2.0, "output": 10.0, "cache_write": 2.5, "cache_read": 0.1},
    "claude-fable-5-2": {"input": 8.0, "output": 40.0, "cache_write": 10.0, "cache_read": 0.2},
    "claude-mythos-5-2": {"input": 8.0, "output": 40.0, "cache_write": 10.0, "cache_read": 0.2},
    # OpenAI — early-2026 public rates
    "gpt-4o-mini": {"input": 0.15, "output": 0.6,  "cache_write": 0, "cache_read": 0.075},
    "gpt-4o":      {"input": 2.5,  "output": 10.0, "cache_write": 0, "cache_read": 1.25},
    "gpt-5.6-sol":   {"input": 5.0, "output": 30.0, "cache_write": 0, "cache_read": 0.5},
    # Official model pages (standard requests <=272K input).
    "gpt-5.6-terra": {"input": 2.0, "output": 12.0, "cache_write": 0, "cache_read": 0.2},
    "gpt-5.6-luna":  {"input": 0.2, "output": 1.2,  "cache_write": 0, "cache_read": 0.02},
    # Official pricing page (2026-09-28). Not yet in the vendored table.
    "gpt-6-sol":   {"input": 2.0, "output": 10.0, "cache_write": 0, "cache_read": 0.2},
    "gpt-6-luna":  {"input": 0.1, "output": 0.5,  "cache_write": 0, "cache_read": 0.01},
    "gpt-5.5":     {"input": 5.0,  "output": 30.0, "cache_write": 0, "cache_read": 0.5},
    "gpt-5":       {"input": 1.25, "output": 10.0, "cache_write": 0, "cache_read": 0.125},
    "o3-mini":     {"input": 1.1,  "output": 4.4,  "cache_write": 0, "cache_read": 0},
    "o3":          {"input": 10.0, "output": 40.0, "cache_write": 0, "cache_read": 0},
    # Mistral — public rates as of mid-2026. ``mistral-large-latest``
    # currently bills at $2 / $6 per 1M (input / output). Mistral has no
    # separate cache-write premium; prompt-caching reads, when used, are
    # billed at the input rate (no published discount), so cache_read is
    # set equal to input rather than a fictional cheaper tier.
    # VERIFY: the ``-latest`` alias may route to Mistral Large 3
    # ($0.50 / $1.50). Re-check https://mistral.ai/pricing/ if exactness
    # matters; $2 / $6 is the conservative (higher) of the two.
    "mistral-large": {"input": 2.0, "output": 6.0, "cache_write": 0, "cache_read": 2.0},
    # Nebius Token Factory — open-weight models served on Nebius hardware.
    # Read off the endpoint properties in the Nebius console:
    # $0.10 / 1M in, $0.30 / 1M out (~70 tok/s). Nebius publishes these rates
    # only in the console, not in fetchable docs. Nebius publishes no
    # prompt-cache discount, so cache_read == input rather than a fictional
    # cheaper tier (same reasoning as Mistral above).
    "qwen3-30b-a3b": {"input": 0.1, "output": 0.3, "cache_write": 0, "cache_read": 0.1},
}

# Self-hosted / open-weight models served through an OpenAI-compatible
# endpoint (Ollama, vLLM, LM Studio, ...) cost the platform nothing, so they
# must be priced at $0 — otherwise the ``gpt-4o`` fallback below invents a
# ~$2.50/$10-per-1M phantom cost that trips ``max_cost_usd`` and aborts the
# run mid-generation with ``stop_reason="cost_cap"``. Matched case-insensitively
# as substrings. Kept conservative (clearly open families only) so a genuinely
# unknown *paid* cloud model still gets the protective fallback rate.
ZERO_PRICING: dict[str, float] = {
    "input": 0.0, "output": 0.0, "cache_write": 0.0, "cache_read": 0.0,
}
_FREE_LOCAL_MODEL_MARKERS = (
    "qwen", "llama", "codellama", "deepseek", "mixtral",
    "gemma", "starcoder", "granite", "phi-", "phi3", "phi4",
    "devstral", "mistral-small", "codestral",
    # Sponsored-tier zero-credit models (the ':free' suffix is the
    # aggregator's own marker); zero pricing + no ghost planning model.
    ":free", "longcat", "laguna",
)


def has_free_marker(model_lower: str) -> bool:
    """True for an id the aggregator itself marks free (``:free`` / ``-free``)."""
    return model_lower.endswith(":free") or model_lower.endswith("-free")


def is_hosted_model_id(model_lower: str) -> bool:
    """True for an id only a vendor or gateway API uses: ``vendor/model``, or a tagless ``-latest`` alias.

    Mistral's paid ids are un-namespaced (``mistral-small-latest``, ``codestral-latest``); self-hosted
    Ollama writes ``mistral-small:latest``, with a colon.
    """
    return "/" in model_lower or (":" not in model_lower and model_lower.endswith("-latest"))


def is_free_local_model(model_lower: str) -> bool:
    """True for models that cost the platform $0 — self-hosted, or free tiers.

    Getting this wrong is expensive in both directions: a false positive prices
    a paid model at $0 and SILENTLY DISABLES the cost cap, while a false
    negative bills a self-hosted run that is actually free.

    The decision therefore keys on how the model is IDENTIFIED, not on its
    family: the gateway resells open-weight families, so ``Qwen/Qwen3.8-Max``
    and ``deepseek/deepseek-v4-pro`` are billed cloud models that a family
    allow-list priced at $0.

    1. an explicit free marker (``:free`` / ``-free``) -- always free;
    2. an Ollama ``name:tag`` id with no vendor namespace -- self-hosted;
    3. a vendor or gateway id (:func:`is_hosted_model_id`) -- billed;
    4. otherwise fall back to the family list, which still covers tagless
       self-hosted ids.
    """
    if has_free_marker(model_lower):
        return True
    if ":" in model_lower and "/" not in model_lower:
        return True
    if is_hosted_model_id(model_lower):
        # Somebody is billed for it. Fall through to the paid pricing path: a vendor alias matching
        # the family list below at $0 would silently disable the cost cap.
        return False
    return any(marker in model_lower for marker in _FREE_LOCAL_MODEL_MARKERS)


_VENDORED_PRICES_PATH = Path(__file__).with_name("data") / "model_prices.json"

# Where a rate comes from, in :func:`price_basis` order. ``default`` is the gpt-4o rate of an unpriced model.
PRICE_SOURCES = ("route_prices", "free_local", "catalog", "published", "builtin_table", "default")

# Who pays for a call, by the route it takes. ``vendor``: a paid vendor API (no free heuristic).
# ``server_paid_gateway``: the keyless free / sponsored tiers and catalog gateways, which bill
# somebody for every call, so only an explicit free marker is $0. ``self_hosted``: a custom or
# local base URL, where an Ollama tag or an open family name means a local checkout ($0).
ROUTE_KINDS = ("vendor", "server_paid_gateway", "self_hosted")


def resolve_route_kind(billed: bool, route_kind: "str | None" = None) -> str:
    """``route_kind`` checked against :data:`ROUTE_KINDS`; without one, ``vendor`` when ``billed``."""
    if route_kind is None:
        return "vendor" if billed else "self_hosted"
    if route_kind not in ROUTE_KINDS:
        raise ValueError(f"Unknown route kind {route_kind!r}; expected one of {ROUTE_KINDS}")
    return route_kind


def _is_free_on(route_kind: str, model_lower: str) -> bool:
    """True when a call to ``model_lower`` on a route of ``route_kind`` costs nobody anything."""
    if route_kind == "self_hosted":
        return is_free_local_model(model_lower)
    if route_kind == "server_paid_gateway":
        return has_free_marker(model_lower)
    return False

# Order is the tie-break, not a preference: one bare id can appear under
# several vendors at wildly different rates (``mistral-large-latest`` is
# $0.50/$1.50 direct and $8/$24 on Azure). Only vendors we actually call are
# listed, so a resold id can never be priced at some third party's rate.
_PRICE_LOOKUP_PREFIXES = ("", "anthropic/", "openai/", "mistral/", "nebius/")

def _route_pricing(model_id: str, route: "str | None") -> "dict[str, float] | None":
    """The rate a gateway bills for ``model_id``, from the model catalog.

    Gateways bill their own rates, which the vendored table does not know:
    pricing Command Code's Kimi-K3 from the Nebius row billed cached input at
    the full input rate, so long runs hit the per-run cap about 3x too early.
    """
    return load_model_catalog().route_price(model_id, route)


@lru_cache(maxsize=1)
def _vendored_price_index() -> dict[str, dict[str, float]]:
    """``vendored_prices`` re-keyed lower-case for case-insensitive lookup.

    Model ids reach us in whatever case the caller typed, and the published
    keys are mixed case themselves (``nebius/Qwen/Qwen3-30B-A3B-Instruct-2507``).
    An exact-case ``dict.get`` would silently miss and fall through to the
    coarse tier table.
    """
    return {key.lower(): value for key, value in vendored_prices().items()}


@lru_cache(maxsize=1)
def vendored_prices_sha256() -> str | None:
    """``sha256:<hex>`` of the vendored price table, which names its version; None when it is missing."""
    try:
        return "sha256:" + hashlib.sha256(_VENDORED_PRICES_PATH.read_bytes()).hexdigest()
    except OSError:
        return None


def _json_sha256(value) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def price_table_sha256(source: str) -> str | None:
    """``sha256:<hex>`` of the table a rate from ``source`` (:data:`PRICE_SOURCES`) was read from, which
    names its version: the vendored table, the catalog's rates (deploy config) or :data:`MODEL_PRICING`."""
    if source == "published":
        return vendored_prices_sha256()
    if source in ("route_prices", "catalog"):
        catalog = load_model_catalog()
        return _json_sha256({"route_prices": catalog.route_prices, "listed_prices": catalog.listed_prices})
    if source in ("builtin_table", "default"):
        return _json_sha256(MODEL_PRICING)
    return None


@lru_cache(maxsize=1)
def vendored_prices() -> dict[str, dict[str, float]]:
    """Published per-model rates, keyed by exact model id.

    Vendored from litellm's ``model_prices_and_context_window.json`` (MIT),
    reduced to the providers we call and the four fields we read. The data
    file rather than the package: an ``import litellm`` would break the
    offline on-prem install. Refresh with::

        curl -s https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json

    then keep rows whose ``litellm_provider`` is anthropic/openai/mistral/
    nebius/bedrock and the ``*_cost_per_token`` fields.

    The modeling-agent prices its calls from a byte-identical copy
    (``src/llm/tracking/data/model_prices.json`` there): copy the refreshed
    file over it in the same change.

    Returns ``{}`` if the file is missing (a wheel built without it), which
    falls the caller through to ``MODEL_PRICING`` rather than to $0 — an
    absent price must never read as free, or the cost cap stops existing.
    """
    try:
        with open(_VENDORED_PRICES_PATH, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        logger.warning("Vendored model price table unreadable at %s; "
                       "falling back to the built-in tier table",
                       _VENDORED_PRICES_PATH)
        return {}


def _published_pricing(model_id: str) -> dict[str, float] | None:
    """Exact-id rate for ``model_id``, or ``None`` when it is not published."""
    table = _vendored_price_index()
    if not table:
        return None
    # Per-TOKEN costs scaled to per-million land on values like
    # 0.19999999999999998. Rounding keeps the published figure exact, so a
    # rate reads as 0.2 rather than as float noise in every cost report.
    def per_million(value: float) -> float:
        return round(value * 1_000_000.0, 6)

    for prefix in _PRICE_LOOKUP_PREFIXES:
        row = table.get(f"{prefix}{model_id}".lower())
        if row and row.get("input_cost_per_token") is not None:
            read = row.get("cache_read_input_token_cost")
            return {
                "input": per_million(row["input_cost_per_token"]),
                "output": per_million(row["output_cost_per_token"]),
                "cache_write": per_million(
                    row.get("cache_creation_input_token_cost", 0.0)),
                # No published cache discount means reads bill at the input
                # rate, not free — same reasoning as the Mistral/Nebius rows.
                "cache_read": per_million(
                    read if read is not None else row["input_cost_per_token"]),
            }
    return None


# A vendor's versioned id, with the gateway prefix and snapshot suffix it may carry
# (``us.anthropic.claude-opus-5-6-v1:0``, ``claude-opus-5-6-20261101``, ``openai/gpt-6.2-sol``). A version part
# has at most two digits: a longer one is a date. Any other suffix is a variant (``-pro``), which has its own price.
_CLAUDE_ID = re.compile(r"(?:^|[./])claude-(?P<family>[a-z]+)-(?P<major>\d{1,2})(?:[-.](?P<minor>\d{1,2}))?"
                        r"(?:[-@]\d{8})?(?:-v\d+(?::\d+)?)?$")
_GPT_ID = re.compile(r"(?:^|/)gpt-(?P<major>\d{1,2})(?:\.(?P<minor>\d{1,2}))?(?P<family>(?:-[a-z]+)*)"
                     r"(?:-\d{4}-\d{2}-\d{2})?$")


def _version(model_id: str) -> "tuple[str, tuple[int, int]] | None":
    """``(family, version)`` of a versioned Claude or GPT id, or None: ``claude-opus-5-6`` is
    ``("claude-opus", (5, 6))``."""
    for vendor, pattern in (("claude-", _CLAUDE_ID), ("gpt", _GPT_ID)):
        found = pattern.search(model_id.lower())
        if found:
            return vendor + found["family"], (int(found["major"]), int(found["minor"] or 0))
    return None


def _version_pricing(model_id: str) -> "tuple[dict[str, float], str] | None":
    """The rate of the version ``model_id`` names under a prefix or a date, else of the newest known version
    of its family before it: a vendor's next version has mostly kept or lowered the price, while a family's
    oldest row can be several times too high and the fallback rate too low for an expensive family."""
    asked = _version(model_id)
    if asked is None:
        return None
    family, version = asked
    known: dict[tuple[int, int], str] = {}
    for listed in (*MODEL_PRICING, *_vendored_price_index(), *load_model_catalog().listed_prices):
        row = _version(listed)
        # The shortest id of a version is its plain one, without a prefix or a date.
        if row and row[0] == family and row[1] <= version and len(listed) < len(known.get(row[1], listed + "x")):
            known[row[1]] = listed
    if not known:
        return None
    nearest = known[max(known)]
    if max(known) != version:
        _warn_borrowed(model_id, nearest)
    return _own_pricing(nearest)


def _own_pricing(model_id: str) -> "tuple[dict[str, float], str] | None":
    """The rate listed for exactly ``model_id``, and where: the deployment's catalog beats the list price."""
    listed = load_model_catalog().listed_price(model_id)
    if listed is not None:
        return listed, "catalog"
    published = _published_pricing(model_id)
    if published is not None:
        return published, "published"
    if model_id.lower() in MODEL_PRICING:
        return MODEL_PRICING[model_id.lower()], "builtin_table"
    return None


@lru_cache(maxsize=256)
def _warn_borrowed(model_id: str, priced_as: str) -> None:
    """Say once per model that its price is that of an earlier version."""
    logger.warning("No price for model %s: counting it at the rate of %s against the cost cap. "
                   "Add its rate to the model catalog.", model_id, priced_as)


@lru_cache(maxsize=256)
def _warn_unpriced(model_id: str) -> None:
    """Say once per model that nobody priced it: the fallback rate can stop a run at its cost cap."""
    logger.warning(
        "No price for model %s: using the gpt-4o fallback rate against the cost cap. "
        "Add its rate to the model catalog.", model_id,
    )


def get_pricing(model_id: str, billed: bool = False, route: "str | None" = None,
                route_kind: "str | None" = None) -> dict[str, float]:
    """Get the per-1M-token rates for a model ID (see :func:`price_basis`)."""
    return price_basis(model_id, billed, route, route_kind)[0]


def price_basis(model_id: str, billed: bool = False, route: "str | None" = None,
                route_kind: "str | None" = None) -> tuple[dict[str, float], str]:
    """The per-1M-token rates for a model ID and where they come from: one of :data:`PRICE_SOURCES`.

    Published per-model rates come first, from the vendored table. The
    hand-typed ``MODEL_PRICING`` below it is a fallback for ids nobody
    publishes, and its Anthropic rows are coarse *tiers*: they cannot tell
    ``claude-sonnet-4-6`` ($3/$15) from ``claude-sonnet-5`` ($2/$10), and the
    ``opus`` row still carries Claude-3-era $15/$75 — 3x over every current
    Opus, which trips ``max_cost_usd`` at a third of the intended spend.
    Prices are external facts that drift silently, so prefer the table that
    is refreshed over the one that is remembered. A Claude or GPT version nobody
    lists yet is counted at the rate of the version before it (:func:`_version_pricing`).

    Order matters in the OpenAI loop — longer / more-specific keys
    must come first so e.g. ``gpt-5.5`` doesn't get mis-matched to
    ``gpt-5`` (which is a substring) and silently billed at the
    cheaper tier. Falls back to ``gpt-4o`` so an unknown *paid* model
    gets a reasonable middle-tier rate; self-hosted/open models are
    detected first and priced at $0.

    ``billed`` is set when the route itself is a paid vendor API (Anthropic,
    official OpenAI, Mistral, Nebius): the id-shape free heuristic is skipped
    there, since ``codestral-2508`` on Mistral's API is not a local checkout.
    ``route_kind`` (one of :data:`ROUTE_KINDS`) says it in full and wins over
    ``billed``: on a ``server_paid_gateway`` only a ``:free`` / ``-free`` id is
    $0, since a tagless ``devstral`` there is a billed call, not a checkout.
    """
    kind = resolve_route_kind(billed, route_kind)
    routed = _route_pricing(model_id, route)
    if routed is not None:
        return routed, "route_prices"
    model_lower = model_id.lower()
    # Self-hosted / free models — never bill, never trip the cost cap.
    if _is_free_on(kind, model_lower):
        return ZERO_PRICING, "free_local"
    priced = _own_pricing(model_id) or _version_pricing(model_id)
    if priced is not None:
        return priced
    # Variants of a known Claude version first: each is also inside a coarse tier
    # below. A version must not run on into a digit ("claude-fable-5-20260101").
    for key in ("claude-fable-5-2", "claude-mythos-5-2", "claude-opus-5-5", "claude-sonnet-5-5"):
        if re.search(re.escape(key) + r"(?!\d)", model_lower):
            return MODEL_PRICING[key], "builtin_table"
    # Anthropic tiers — unambiguous identifiers so order doesn't matter.
    for tier in ("haiku", "sonnet", "opus"):
        if tier in model_lower:
            return MODEL_PRICING[tier], "builtin_table"
    # Mistral tiers — match before the OpenAI fallback so a Mistral
    # model never silently bills at the ``gpt-4o`` default rate.
    for key in ("mistral-large",):
        if key in model_lower:
            return MODEL_PRICING[key], "builtin_table"
    # Nebius Token Factory tiers. These ids are vendor-namespaced
    # (``Qwen/Qwen3-30B-A3B-Instruct-2507``), so ``is_free_local_model``
    # correctly classifies them as billed rather than $0 — but without a row
    # here they would then land on the ``gpt-4o`` fallback and be billed ~8x
    # over, tripping ``max_cost_usd`` long before the user's real budget.
    for key in ("qwen3-30b-a3b",):
        if key in model_lower:
            return MODEL_PRICING[key], "builtin_table"
    # OpenAI: variant-specific GPT-5.6 / GPT-5.5 keys must precede the
    # generic ``gpt-5`` substring or their spend would be under-counted.
    for key in (
        "gpt-4o-mini", "gpt-4o",
        "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna",
        "gpt-6-sol", "gpt-6-luna",
        "gpt-5.5", "gpt-5", "o3-mini", "o3",
    ):
        if key in model_lower:
            return MODEL_PRICING[key], "builtin_table"
    _warn_unpriced(model_id)
    return MODEL_PRICING["gpt-4o"], "default"
