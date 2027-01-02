"""
LLM client adapter for the spec-driven agent.

Features:
- **Provider abstraction** — ``LLMProvider`` interface with Anthropic, OpenAI,
  Mistral, and Nebius Token Factory backends
- Anthropic Claude API with tool-use support and prompt caching
- OpenAI-compatible API (GPT, Mistral, etc.) with automatic tool format translation
- **Cost tracking** — tracks input/output/cache tokens and estimates USD cost
- **Retry with backoff** — retries on 429/5xx/timeouts (up to 5 attempts, or
  the client's ``max_retries``; honors the server ``Retry-After`` header; a
  longer backoff ceiling for rate limits)
- Custom base URL support for enterprise gateways
- Streaming support for real-time text output
- **Factory function** — ``create_llm_client()`` to instantiate the right provider
"""

import contextlib
import json
import logging
import os
import re
import socket
import threading
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from besser.llm import anthropic_client, openai_client
from besser.llm.catalog import load_model_catalog
from besser.llm.pricing import (
    has_free_marker,
    is_free_local_model,
    price_basis,
    price_table_sha256,
    resolve_route_kind,
)
from besser.llm.retry import (
    asks_long_wait as _asks_long_wait,
    backoff_seconds as _backoff_seconds,
    is_account_quota_exhausted as _is_account_quota_exhausted,
    is_quota_exhausted as _is_quota_exhausted,
    named_reset_seconds as _named_reset_seconds,
    quota_reset_seconds as _quota_reset_seconds,
    is_rate_limit as _is_rate_limit,  # noqa: F401 - imported from here by tests
    is_retryable_status as _is_retryable_status,
    status_code as _status_code,
)
from besser.spec_driven_agent.errors import (
    ContextWindowExceeded,
    DeadlineReached,
    InvalidApiKeyError,
    RequestRejectedError,
    UpstreamLLMError,
)
from besser.spec_driven_agent.execution import deadline as _deadline
from besser.spec_driven_agent.execution.deadline import (
    CANCELLED,
    OUT_OF_TIME,
    current_deadline,
)
from besser.spec_driven_agent.providers import route_health
from besser.spec_driven_agent.providers.model_settings import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    efforts,
    forced_tool_choice_supported,
    max_output_tokens,
    reasoning_effort_for_tools,
    sampling_kwargs,
    thinking_can_be_disabled,
)
from besser.spec_driven_agent.agent.compaction import MIN_OUTPUT_TOKENS
from besser.spec_driven_agent.agent.history_eviction import _THINKING_BLOCK_TYPES
from besser.spec_driven_agent.agent.tools import INVALID_ARGUMENTS_KEY, dumps_for_model
from besser.spec_driven_agent.providers.tool_input import normalize_tool_blocks, tool_input_object
from besser.spec_driven_agent.settings import AgentSettings
from besser.utilities.secret_redaction import redact_text

logger = logging.getLogger(__name__)

# Total per-request timeout passed to the provider SDKs. Without it both
# SDKs fall back to their own defaults (up to 10 minutes), so a hung
# provider call can stall a turn for that long with no signal. 300s is
# generous enough for a full 16k-token streaming turn while still
# bounding the worst case.
_DEFAULT_SDK_TIMEOUT_SECONDS = AgentSettings().llm_call_timeout_seconds

# Output-token ceiling used for from-scratch generation (no deterministic
# Phase-1 scaffold to build on -- see LLMOrchestrator._apply_adaptive_budget).
# Phase 2 has to author entire files from nothing in that case, which is
# far more likely to hit the provider's normal ``DEFAULT_MAX_TOKENS`` (a
# large ``write_file`` call) than the common scaffolded-Python case where
# Phase 2 only patches an existing scaffold.
#
# Raising this -- rather than chunking/continuing a truncated write_file
# call across turns -- is the lower-risk fix: tool-use arguments are
# complete-JSON-or-nothing, so resuming a truncated tool call would mean
# parsing/repairing invalid partial JSON on every provider (Anthropic,
# OpenAI, Mistral each stream differently), a much larger surface for a
# subtle content-corruption bug than simply giving the model more room to
# finish the file in one shot. The orchestrator already discards (never
# executes) a truncated tool call and reports it honestly instead of
# silently writing partial content -- see the ``stop_reason in
# ("max_tokens", "length")`` handling in ``orchestrator.py``.  Env-tunable
# since the safe ceiling depends on the model/provider in use.
FROM_SCRATCH_MAX_TOKENS = AgentSettings().llm_from_scratch_max_tokens

# Output-token ceiling used for modify/fix runs (LLMOrchestrator.modify()).
# A modify/fix run routinely rewrites a whole existing file in a single
# ``write_file`` turn -- a "targeted" edit that still touches most of the
# file, or a smaller model electing a full rewrite over a surgical patch --
# which is the same large-single-response case that overruns the client's
# default per-call output cap and truncates mid-file. Give the modify path
# the same wider ceiling the from-scratch path already uses (see
# FROM_SCRATCH_MAX_TOKENS for why raising the limit -- rather than
# chunking/continuing a truncated tool call -- is the lower-risk fix). A
# higher cap only ALLOWS a longer response; it never forces one, so on the
# free tier it is $0 and on paid tiers it only costs when the extra output
# is actually generated. Defaults to the from-scratch value; env-tunable
# since the safe ceiling depends on the model/provider in use.
_MODIFY_MAX_TOKENS_SETTING = AgentSettings().llm_modify_max_tokens
MODIFY_MAX_TOKENS = (
    FROM_SCRATCH_MAX_TOKENS if _MODIFY_MAX_TOKENS_SETTING is None else _MODIFY_MAX_TOKENS_SETTING
)


# ======================================================================
# Cost tracking (inspired by claw-code/usage.rs)
# ======================================================================

# What the token counters of a usage summary count.
TOKEN_BASIS = "input_tokens excludes cache reads and cache writes; total_tokens is the sum of the four counters"
_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_creation_tokens", "cache_read_tokens")
# Ends the ``by_model`` name of a run's second model when both of its models have the same id.
SECOND_MODEL_SUFFIX = " (second model)"


def _price_record(rates: dict[str, float], source: str, route_kind: str) -> dict[str, Any]:
    """A rate as a usage summary records it: USD per 1M tokens, where it came from, the kind of route
    it was priced for and the hash of the table it was read from (none for a free or local model)."""
    record = {**{key: rates[key] for key in ("input", "output", "cache_write", "cache_read")},
              "currency": "USD", "per_tokens": 1_000_000, "source": source, "route_kind": route_kind}
    table = price_table_sha256(source)
    if table:
        record["table_sha256"] = table
    return record


class UsageTracker:
    """Tracks token usage and estimated cost across all API calls."""

    def __init__(self, model: str, billed: bool = False, billed_to_user: bool = True,
                 route: "str | None" = None, route_kind: "str | None" = None):
        self.model = model
        # Who pays for the route (``besser.llm.pricing.ROUTE_KINDS``); it decides what may price at $0.
        self.route_kind = resolve_route_kind(billed, route_kind)
        self.billed = self.route_kind == "vendor"
        # False on the server-owned keyless route: the estimate still drives
        # the cost cap (it spends org credits) but is not the user's cost.
        self.billed_to_user = billed_to_user
        self.route = route
        rates, source = price_basis(model, self.billed, route, self.route_kind)
        self.pricing = rates
        self._price = _price_record(rates, source, self.route_kind)
        self._primary_price = self._price
        # The model the next call without an override is billed as (the fallback after a switch).
        self._billing_model = model
        # Per billed model: counters, cost and rate; summed, plus the seed, they give estimated_cost.
        self._by_model: dict[str, dict[str, Any]] = {}
        # Fallback switches, in order: {"model", "reason", "from_api_call"}, and "seconds" on a switch:
        # how long the call spent on the model it left. Skipped steps add {"model", "reason", "from_api_call"}.
        self.model_hops: list[dict[str, Any]] = []
        # A cost the provider's response itself reported (an aggregator's ``usage.cost``).
        self.provider_reported_cost_usd = 0.0
        self.provider_reported_calls = 0
        # Calls the endpoint sent no usage for: their tokens are guessed from a character count.
        self.estimated_token_calls = 0
        # Characters of reasoning text the replies carried, and the calls whose reply carried any:
        # whether a route returns its reasoning at all. Its tokens are already in output_tokens.
        self.reasoning_chars = 0
        self.reasoning_api_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_creation_tokens = 0
        self.cache_read_tokens = 0
        self.api_calls = 0
        # Cost corrections that the token counters can't express: the
        # (negative) delta for calls billed at a cheaper override model,
        # and cost seeded from a checkpoint on resume. ``estimated_cost``
        # adds this on top of the token-derived amount.
        self._extra_cost_usd = 0.0
        # The part of it seeded from a checkpoint: spend the token counters do not cover.
        self.seeded_cost_usd = 0.0
        # The actual model name OpenAI / Anthropic returned in the
        # response. May differ from ``self.model`` (the requested name)
        # if the provider aliases server-side. Captured once and held;
        # logged a warning if it changes mid-run.
        self.served_model: Optional[str] = None
        # Per billed model, each distinct name the provider served its calls under.
        self._served: dict[str, list[str]] = {}
        # A second model's tracker: the run's tracker, which counts its calls too, and its provider's name.
        self._run: Optional[UsageTracker] = None
        self._provider = ""
        # On the run's tracker: the second model's calls, and the cost of those another party pays for.
        self.second_model_calls = 0
        self.other_payer_cost_usd = 0.0

    def count_into(self, run: "UsageTracker", provider: str) -> None:
        """Count every later call of this tracker, the one of a run's second model, in ``run`` too, at this
        tracker's rate: ``run`` then holds what the whole run spent, which the cost cap reads."""
        self._run, self._provider = run, provider

    @property
    def user_cost(self) -> float:
        """The part of ``estimated_cost`` the user pays: none of a server-paid model's."""
        if self.billed_to_user:
            return self.estimated_cost - self.other_payer_cost_usd
        return self.other_payer_cost_usd

    def set_served_model(self, name: str | None) -> None:
        """Record the model name the provider actually served.

        ``served_model`` holds the latest name, ``served_models`` every one. Logs a
        warning if the served model changes mid-run (rare, but would
        indicate a routing change we want to know about).
        """
        if not name:
            return
        served = self._served.setdefault(self._billing_model, [])
        if all(_normalize_model_id(seen) != _normalize_model_id(name) for seen in served):
            served.append(name)
        if self.served_model is None:
            self.served_model = name
            logger.info("UsageTracker: served model = %s (requested %s)", name, self.model)
        elif _normalize_model_id(self.served_model) != _normalize_model_id(name):
            # Only a REAL switch (e.g. LongCat -> qwen fallback) is a warning.
            # Aggregators alias one model under several spellings
            # ("meituan/LongCat-2.0:free" vs "LongCat-2.0") and flip between
            # them call-to-call, and a warning per flip would read as a model
            # switch.
            logger.warning(
                "UsageTracker: served model changed mid-run: %s → %s",
                self.served_model, name,
            )
            self.served_model = name

    def record(self, usage, model: str | None = None) -> None:
        """Record usage from an API response.

        Args:
            usage: The provider usage object.
            model: When the call was made with a per-call model override
                (e.g. a cheap planning model), pass that model so the
                call is billed at its own pricing instead of the
                tracker's primary tier. The token counters still
                accumulate normally; only the cost is corrected.
        """
        if usage is None:
            return
        billed_as, price = self._billing_model, self._price
        if model and model != self.model:
            override, source = price_basis(model, self.billed, self.route, self.route_kind)
            billed_as, price = model, _price_record(override, source, self.route_kind)
        self._add(usage, billed_as, price)
        if self._run is not None:
            self._run._add_second_model(usage, billed_as, price, self)

    def _add_second_model(self, usage, billed_as: str, price: dict[str, Any], second: "UsageTracker") -> None:
        """Count a call of the run's ``second`` model, billed at its own rate."""
        name = f"{billed_as}{SECOND_MODEL_SUFFIX}" if billed_as == self.model else billed_as
        cost = self._add(usage, name, price, provider=second._provider)
        self.second_model_calls += 1
        if second.billed_to_user != self.billed_to_user:
            self.other_payer_cost_usd += cost

    def _add(self, usage, billed_as: str, price: dict[str, Any], provider: str | None = None) -> float:
        """Count one call, billed as ``billed_as`` at ``price``, and return its cost. ``provider`` is the
        second model's."""
        self.api_calls += 1
        inp = getattr(usage, "input_tokens", 0) or 0
        out = getattr(usage, "output_tokens", 0) or 0
        cw = getattr(usage, "cache_creation_input_tokens", 0) or 0
        cr = getattr(usage, "cache_read_input_tokens", 0) or 0
        self.input_tokens += inp
        self.output_tokens += out
        self.cache_creation_tokens += cw
        self.cache_read_tokens += cr
        reported = getattr(usage, "cost", None)
        if isinstance(reported, (int, float)) and not isinstance(reported, bool) and reported >= 0:
            self.provider_reported_cost_usd += float(reported)
            self.provider_reported_calls += 1
        if isinstance(usage, _EstimatedUsage):
            self.estimated_token_calls += 1
        if price is not self._price:
            # The counters are priced at the primary rate; the correction makes up for a call at another one.
            primary = self.pricing
            self._extra_cost_usd += (
                inp * (price["input"] - primary["input"])
                + out * (price["output"] - primary["output"])
                + cw * (price["cache_write"] - primary["cache_write"])
                + cr * (price["cache_read"] - primary["cache_read"])
            ) / 1_000_000
        entry = self._by_model.setdefault(billed_as, {**({"provider": provider} if provider else {}),
                                                      "api_calls": 0, **dict.fromkeys(_TOKEN_FIELDS, 0),
                                                      "cost": 0.0, "pricing": price})
        entry["api_calls"] += 1
        for key, n in zip(_TOKEN_FIELDS, (inp, out, cw, cr)):
            entry[key] += n
        cost = (inp * price["input"] + out * price["output"]
                + cw * price["cache_write"] + cr * price["cache_read"]) / 1_000_000
        entry["cost"] += cost
        logger.debug("API call #%d: in=%d out=%d cache_w=%d cache_r=%d",
                     self.api_calls, inp, out, cw, cr)
        return cost

    def record_reasoning(self, chars: int) -> None:
        """Count a reply's reasoning text (``chars`` characters; none when 0)."""
        if chars > 0:
            self.reasoning_chars += chars
            self.reasoning_api_calls += 1
        if self._run is not None:
            self._run.record_reasoning(chars)

    def seed_cost(self, usd: float, other_payer_usd: float = 0.0) -> None:
        """Add already-spent cost (e.g. from a checkpoint on resume), ``other_payer_usd`` of it by a
        second model somebody else pays for.

        Without this, a crash-resume cycle restarts the tracker at $0
        and the cost cap only covers post-resume spend — a resumed run
        could legally spend up to twice the user's ``max_cost_usd``.
        """
        if usd and usd > 0:
            self._extra_cost_usd += float(usd)
            self.seeded_cost_usd += float(usd)
            self.other_payer_cost_usd += float(other_payer_usd)

    def reprice(self, model: str, billed: bool, route: "str | None" = None, reason: "str | None" = None,
                route_kind: "str | None" = None, seconds: "float | None" = None) -> None:
        """Bill tokens recorded from now on at ``model``'s rate; ``reason`` is why the run switched to it,
        ``seconds`` how long the call spent on the model it left.

        Spend so far is kept: the counters are cumulative, so the difference
        between the old and new rate over them moves into the correction.
        """
        before = self.estimated_cost
        self.route_kind = resolve_route_kind(billed, route_kind)
        self.billed = self.route_kind == "vendor"
        self.route = route
        rates, source = price_basis(model, self.billed, route, self.route_kind)
        self.pricing = rates
        self._price = _price_record(rates, source, self.route_kind)
        self._billing_model = model
        hop: dict[str, Any] = {"model": model, "reason": reason, "from_api_call": self.api_calls + 1}
        if seconds is not None:
            hop["seconds"] = seconds
        self.model_hops.append(hop)
        self._extra_cost_usd += before - self.estimated_cost

    @property
    def models(self) -> list[str]:
        """The models that were billed for a call, in the order they first served."""
        return list(self._by_model)

    @property
    def served_models(self) -> list[str]:
        """The models that served the calls, in order: each name the provider reported, else the billed one.
        A run's second model has a tracker of its own, which names it."""
        return list(dict.fromkeys(name for model, entry in self._by_model.items() if "provider" not in entry
                                  for name in self._served.get(model) or [model]))

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_creation_tokens + self.cache_read_tokens

    @property
    def estimated_cost(self) -> float:
        """Estimated cost in USD (token-derived + corrections/seed)."""
        p = self.pricing
        return (
            (self.input_tokens * p["input"] / 1_000_000)
            + (self.output_tokens * p["output"] / 1_000_000)
            + (self.cache_creation_tokens * p["cache_write"] / 1_000_000)
            + (self.cache_read_tokens * p["cache_read"] / 1_000_000)
            + self._extra_cost_usd
        )

    def summary(self) -> dict[str, Any]:
        """Return a summary dict for the recipe.

        ``pricing`` is ``model``'s rate. Only when they apply: ``seeded_cost_usd`` (a resumed run),
        ``by_model`` (a model besides ``model`` was billed; the entry of a run's second model names its
        ``provider``), ``model_hops`` (a fallback switch),
        ``provider_reported_cost_usd`` (responses that carried a cost), ``estimated_token_api_calls``
        (calls whose tokens were guessed: the endpoint reported none) and ``reasoning_chars`` with
        ``reasoning_api_calls`` (replies that carried reasoning text).
        """
        summary = {
            "api_calls": self.api_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost, 4),
            "billed_to_user": self.billed_to_user,
            "model": self.model,
            "pricing": self._primary_price,
            "cost_kind": "estimate",
            "token_basis": TOKEN_BASIS,
        }
        if self.seeded_cost_usd:
            summary["seeded_cost_usd"] = round(self.seeded_cost_usd, 4)
        if set(self._by_model) - {self.model}:
            summary["by_model"] = {
                model: {**{k: v for k, v in entry.items() if k != "cost"},
                        "estimated_cost_usd": round(entry["cost"], 4)}
                for model, entry in self._by_model.items()
            }
        if self.model_hops:
            summary["model_hops"] = [dict(hop) for hop in self.model_hops]
        if self.provider_reported_calls:
            summary["provider_reported_cost_usd"] = round(self.provider_reported_cost_usd, 6)
            summary["provider_reported_api_calls"] = self.provider_reported_calls
        if self.estimated_token_calls:
            summary["estimated_token_api_calls"] = self.estimated_token_calls
        if self.reasoning_api_calls:
            summary["reasoning_chars"] = self.reasoning_chars
            summary["reasoning_api_calls"] = self.reasoning_api_calls
        return summary

    def __str__(self) -> str:
        return (
            f"Tokens: {self.total_tokens:,} "
            f"(in={self.input_tokens:,}, out={self.output_tokens:,}, "
            f"cache_read={self.cache_read_tokens:,}, cache_write={self.cache_creation_tokens:,}) "
            f"| Cost: ${self.estimated_cost:.4f}"
        )


# ======================================================================
# API key / base URL resolution
# ======================================================================

def _resolve_api_key(
    api_key: str | None = None,
    config: dict | None = None,
) -> str:
    if api_key:
        return api_key
    if config:
        for key in ("api_key", "anthropic_api_key", "auth_token",
                     "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            if config.get(key):
                return config[key]
    for env_var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        value = os.environ.get(env_var)
        if value:
            return value
    raise InvalidApiKeyError(
        "No Anthropic API key found. Set ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN."
    )


def _resolve_base_url(
    base_url: str | None = None,
    config: dict | None = None,
) -> str | None:
    if base_url:
        return base_url
    if config and config.get("base_url"):
        return config["base_url"]
    return os.environ.get("ANTHROPIC_BASE_URL")


# ======================================================================
# Provider interface
# ======================================================================

class LLMProvider(ABC):
    """
    Base interface for LLM providers.

    All providers must support synchronous chat with tool-use and
    streaming chat.  They must also expose a ``model`` property and a
    ``usage`` tracker so that the orchestrator can monitor cost.
    """

    # The credentials this provider sends; its constructor sets them.
    _secrets: tuple[str, ...] = ()
    # The endpoint, when it is not the vendor's own.
    _base_url: str | None = None
    # (model, endpoint) -> the output limit named by a refusal.
    _output_limits: dict[tuple[str, str | None], int] = {}
    # Models that refused a tool_choice naming a tool: their forced calls ask with ``auto`` instead.
    _auto_tool_choice_models: frozenset[str] = frozenset()

    # ``BESSER_LLM_EFFORT``, set by the run: it goes with every request to the run's own model that takes it.
    effort: str | None = None
    # What the user was told when the model could not take the effort, and who tells them.
    effort_notice: str | None = None
    on_effort_notice: Callable[[str], None] | None = None

    def _accepted_efforts(self) -> tuple[str, ...]:
        """The efforts the current model takes, with tools, on the current endpoint."""
        return efforts(self.model)

    def _effort_to_send(self, model_override: str | None) -> str | None:
        """The effort of one call, None to leave it out. Said once per run when the model cannot take it.
        A call on another model (the cheap planning one) keeps that model's default."""
        if not self.effort or model_override:
            return None
        accepted = self._accepted_efforts()
        if self.effort in accepted:
            return self.effort
        if self.effort_notice is None:
            # No model id: the free tier does not show its own.
            self.effort_notice = f"BESSER_LLM_EFFORT={self.effort} is not used: the run's model " + (
                f"takes only {', '.join(accepted)}." if accepted
                else "is not known to take an effort together with tools on this endpoint.")
            logger.warning("%s (%s)", self.effort_notice, self.model)
            if self.on_effort_notice:
                self.on_effort_notice(self.effort_notice)
        return None

    def _redacted(self, error: BaseException) -> str:
        """``error``'s text for a log line or an error message, without this
        provider's keys or any credential-shaped value: a gateway may echo the
        request, headers included, in the error body the SDK quotes."""
        return redact_text(str(error), env_style=False, secrets=self._secrets)[0]

    @property
    @abstractmethod
    def model(self) -> str:
        """Return the model identifier."""

    @property
    @abstractmethod
    def usage(self) -> UsageTracker:
        """Return the usage tracker instance."""

    @property
    def planning_model(self) -> str | None:
        """Cheap sibling model for one-shot planning calls, or ``None``.

        ``None`` means "use the primary model". Overridable per deploy
        via the ``BESSER_LLM_PLANNING_MODEL`` env var (set it to
        ``primary`` to disable cheap routing — important for gateways
        where the cheap sibling may not be available).
        """
        return None

    @property
    def max_tokens(self) -> int:
        """Maximum output tokens requested per response.

        Mutable post-construction (not just an ``__init__`` argument) so
        the orchestrator can raise it mid-run -- e.g. once Phase 1 shows
        there's no deterministic scaffold and Phase 2 is about to author
        large files from scratch -- without rebuilding the client and
        losing prompt-cache / usage-tracking state. Every concrete
        provider sets ``self._max_tokens`` in ``__init__``, so the base
        property works for all of them uniformly.
        """
        return self._max_tokens

    @max_tokens.setter
    def max_tokens(self, value: int) -> None:
        if value <= 0:
            raise ValueError("max_tokens must be positive")
        self._max_tokens = value

    def _request_max_tokens(self, model_override: str | None) -> int:
        """Output ceiling for one call. A planning call on a cheaper sibling
        keeps to that model's own ceiling: the agent loop's raised ceiling
        (32768) is a 400 on a model that allows less (gpt-4o-mini: 16384)."""
        limit = self._output_limits.get(self._limit_key(model_override), self._max_tokens)
        if model_override:
            limit = min(limit, max_output_tokens(model_override))
        return min(self._max_tokens, limit)

    def _limit_key(self, model_override: str | None) -> tuple[str, str | None]:
        return model_override or self.model, self._base_url

    @property
    def output_limit(self) -> int | None:
        """The output limit the endpoint named when it refused ``max_tokens`` for the current model."""
        return self._output_limits.get(self._limit_key(None))

    def _learn_output_limit(self, error: Exception, model_override: str | None) -> bool:
        """Whether ``error`` names a lower output limit than was asked for. It then holds for the
        rest of the run, apart from ``max_tokens``, which the loops set and put back around a call."""
        sent = self._request_max_tokens(model_override)
        limit = _refused_output_limit(error, sent)
        if limit is None:
            return False
        model, _ = key = self._limit_key(model_override)
        self._output_limits = {**self._output_limits, key: limit}
        logger.warning("Model %s allows %d output tokens, not %d: asking for that many from now on.",
                       model, limit, sent)
        return True

    @abstractmethod
    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        *,
        force_tool: str | None = None,
        model_override: str | None = None,
        cache_messages: bool = False,
    ) -> dict:
        """
        Send a message with tools.

        Args:
            force_tool: Name of a tool the model MUST call (translated
                to the provider's ``tool_choice`` mechanism). Makes
                planning calls structured-by-construction instead of
                free-text-parsed.
            model_override: Use this model for this single call instead
                of the configured one (billed at its own pricing).

        Returns a dict with keys:
        - ``stop_reason``: ``"end_turn"`` or ``"tool_use"``
        - ``content``: list of content blocks (text or tool_use)
        """

    @abstractmethod
    def chat_stream(self, system: str, messages: list[dict], tools: list[dict]):
        """
        Stream a message with tools, yielding event dicts.

        Each event has a ``type`` key:
        - ``"text_delta"`` with ``"text"`` — incremental text
        - ``"message_done"`` with ``"stop_reason"`` and ``"content"``
        """


# ======================================================================
# Retry logic (inspired by claw-code/claw_provider.rs)
# ======================================================================

# The shared policy (statuses, backoff, Retry-After cap, quota fail-fast) is
# besser.llm.retry; the retry budget and the transport cap are this client's.
_MAX_RETRIES = 4  # total 5 attempts, so a brief provider rate-limit
                  # doesn't kill a multi-turn customization run


def _resolve_max_retries(max_retries: int | None) -> int:
    """A client's retry budget: ``_MAX_RETRIES`` unless the caller sets one.

    ``0`` makes every call a single attempt, for a caller that runs under a
    deadline of its own and must not have a retry (with its backoff) outlive it.
    """
    if max_retries is None:
        return _MAX_RETRIES
    if max_retries < 0:
        raise ValueError("max_retries must not be negative")
    return max_retries


# ----------------------------------------------------------------------
# The run's deadline (execution.deadline): outside a run these change nothing.
# ----------------------------------------------------------------------

def _request_options(default_timeout: float) -> dict[str, Any]:
    """Per-request SDK options: the timeout, cut to the run's time left.
    Raises :class:`DeadlineReached` when no call may start."""
    deadline = current_deadline()
    return {} if deadline is None else {"timeout": deadline.call_timeout(default_timeout)}


def _raise_if_deadline(error: Exception) -> None:
    """Report a failure as the run's stop when the run was cancelled, or when a
    timeout or broken connection came with its time up: it is then neither
    retried nor sent to a fallback model. Any other error (a quota, an unknown
    model, a reply that does not parse) stays the provider's."""
    if isinstance(error, DeadlineReached):
        raise error
    deadline = current_deadline()
    if deadline is None or _is_auth_error(error):
        return
    if deadline.cancelled:
        raise deadline.reached(CANCELLED) from None
    if deadline.out_of_time() and _is_transport_error(error):
        raise deadline.reached(OUT_OF_TIME) from None


def _sleep_before_retry(seconds: float) -> None:
    deadline = current_deadline()
    if deadline is None:
        time.sleep(seconds)
        return
    left = deadline.work_remaining()
    if left is not None and left - seconds < _deadline.MIN_CALL_SECONDS:
        raise deadline.reached(f"{OUT_OF_TIME}: the provider asked for a {seconds:.0f}s wait before a retry")
    if deadline.wait(seconds):
        raise deadline.reached(CANCELLED)


def _stream_socket(stream):
    """The socket under a streaming SDK response, when the HTTP stack exposes it."""
    try:
        return stream.response.extensions["network_stream"].get_extra_info("socket")
    except Exception:
        return None


class _StreamGuard:
    """Stops an LLM request when the run is cancelled or its work time runs
    out: a request waiting for its response headers, reading a non-streaming
    body (:func:`_guarded_request`), or a stream being read (:func:`_guarded`).
    A float timeout bounds each read, not the call, so a reply that keeps
    arriving would otherwise run past the cap.

    The socket is shut down, not closed: a shut-down socket wakes a read
    blocked on it and fails every later one at once. Closing it from the
    cancelling thread does neither on every platform (Linux), and frees its
    descriptor while the reading thread may be about to wait on that number:
    once another socket or file reused it, the read waited out the whole
    per-read timeout (300 s, seen under a loaded test run). The reading thread
    closes the response when the stop error reaches it. Only a stream that
    exposes no socket is closed from here.

    A streaming response exposes its socket; before a response exists, the
    socket is handed over by the requesting thread itself before each read or
    write on it (:meth:`attach`, see :class:`_GuardedNetworkStream`)."""

    def __init__(self, stream, deadline):
        self._stream = stream
        self._deadline = deadline
        self._socket = _stream_socket(stream) if stream is not None else None
        self._lock = threading.Lock()
        self._finished = False
        self.reason = ""

    def attach(self, sock) -> None:
        """Called by the requesting thread before it reads or writes on ``sock``:
        a stop shuts that socket down; a stop that came first fails the read at once."""
        with self._lock:
            if self._finished:
                return
            self._socket = sock
            stopped = bool(self.reason)
        if stopped:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # not connected: the read fails anyway

    def finish(self) -> None:
        """The guarded block is over: a late stop must not reach a pooled socket."""
        with self._lock:
            self._finished = True

    def stop(self, reason: str) -> None:
        with self._lock:
            if self.reason or self._finished:
                return
            self.reason = reason
            sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
                return
            except OSError:
                pass  # not connected any more: closing is then the only way
        close = getattr(self._stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                logger.debug("closing a stopped stream failed", exc_info=True)

    def check(self) -> None:
        """Raise when the stream was or must be stopped; its partial reply is dropped."""
        deadline = self._deadline
        left = deadline.work_remaining()
        if not self.reason and deadline.cancelled:
            self.stop(CANCELLED)
        elif not self.reason and left is not None and left <= 0:
            self.stop(OUT_OF_TIME)
        if self.reason:
            raise deadline.reached(self.reason)


@contextlib.contextmanager
def _stopping(guard: _StreamGuard):
    """Run the block with ``guard`` stopped by a cancel or by the end of the work time."""
    deadline = guard._deadline
    left = deadline.work_remaining()
    timer = threading.Timer(max(0.0, left), guard.stop, args=(OUT_OF_TIME,)) if left is not None else None
    if timer is not None:
        timer.daemon = True
        timer.start()
    try:
        with deadline.on_cancel(lambda: guard.stop(CANCELLED)):
            yield
    finally:
        guard.finish()
        if timer is not None:
            timer.cancel()


def _guarded(items, stream):
    """Iterate ``items`` (read from ``stream``) under the run's deadline: a
    cancel or the end of the work time stops the stream and raises
    :class:`DeadlineReached`, even if it then ends without an error."""
    deadline = current_deadline()
    if deadline is None:
        yield from items
        return
    guard = _StreamGuard(stream, deadline)
    try:
        with _stopping(guard):
            for item in items:
                guard.check()
                yield item
            guard.check()
    except DeadlineReached:
        raise
    except Exception:
        if guard.reason:
            raise deadline.reached(guard.reason) from None
        raise


# The idle watchdog waits in real time (``Event.wait``), so it reads the real clock as well.
_monotonic = time.monotonic


class _StreamIdle(TimeoutError):
    """A stream that sent no data for the call's timeout. Retried, or moves the
    fallback chain on, like any timeout."""


def _idle_limited(items, stream, seconds: float):
    """Iterate ``items`` (the data events read from ``stream``), stopping the stream
    when none arrives for ``seconds``.

    The SDK's read timeout restarts on every byte and its SSE reader drops comment
    lines, so a server or proxy that sends only keep-alive lines would hold the call
    until the run's deadline. The stop shuts the socket down as :class:`_StreamGuard`
    does and is raised as :class:`_StreamIdle`."""
    guard = _StreamGuard(stream, None)
    last = _monotonic()
    done = threading.Event()

    def watch():
        while not done.wait(max(0.0, last + seconds - _monotonic())):
            if _monotonic() - last >= seconds:
                guard.stop("idle")
                return

    threading.Thread(target=watch, name="llm-stream-idle", daemon=True).start()
    idle = f"the stream sent no data for {seconds:.0f}s"
    try:
        for item in items:
            last = _monotonic()
            yield item
    except DeadlineReached:
        raise
    except Exception:
        if guard.reason:
            raise _StreamIdle(idle) from None
        raise
    finally:
        done.set()
        guard.finish()
    if guard.reason:  # the stop ended the body cleanly
        raise _StreamIdle(idle)


# The guard of the request this thread is making inside ``_guarded_request``.
_requests = threading.local()


@contextlib.contextmanager
def _guarded_request():
    """Make the SDK request inside the block (no ``yield`` of the caller may sit
    in it) stoppable by a cancel or the end of the work time, while it waits
    for the response headers or reads a non-streaming body. The error a stop
    causes is the caller's to classify (``_raise_if_deadline``): a rejected key
    stays a rejected key."""
    deadline = current_deadline()
    if deadline is None:
        yield
        return
    guard = _StreamGuard(None, deadline)
    outer = getattr(_requests, "guard", None)
    _requests.guard = guard
    try:
        with _stopping(guard):
            yield
    finally:
        _requests.guard = outer


class _GuardedNetworkStream:
    """A connection of the SDK's HTTP stack that hands its socket to the guard
    of the requesting thread (:func:`_guarded_request`) before each read or
    write, and before a TLS handshake. Everything else is the stack's own."""

    def __init__(self, stream):
        self._stream = stream

    def _attach(self) -> None:
        guard = getattr(_requests, "guard", None)
        if guard is not None:
            guard.attach(self._stream.get_extra_info("socket"))

    def read(self, max_bytes, timeout=None):
        self._attach()
        return self._stream.read(max_bytes, timeout)

    def write(self, buffer, timeout=None):
        self._attach()
        return self._stream.write(buffer, timeout)

    def start_tls(self, *args, **kwargs):
        self._attach()
        return _GuardedNetworkStream(self._stream.start_tls(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._stream, name)


class _GuardedNetworkBackend:
    """The SDK's network backend, opening :class:`_GuardedNetworkStream` connections."""

    def __init__(self, backend):
        self._backend = backend

    def connect_tcp(self, *args, **kwargs):
        return _GuardedNetworkStream(self._backend.connect_tcp(*args, **kwargs))

    def connect_unix_socket(self, *args, **kwargs):
        return _GuardedNetworkStream(self._backend.connect_unix_socket(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self._backend, name)


def _guard_requests(sdk_client) -> None:
    """Route the connections of an ``openai`` / ``anthropic`` client through
    :class:`_GuardedNetworkBackend`, so that :func:`_guarded_request` can reach a
    request before its response exists. The SDKs offer no hook for this: their
    HTTP client's connection pools (httpx/httpcore, or httpx2/httpcore2) are
    reached through private attributes. When that layout is not found, a
    warning says so, and only a stream being read stays stoppable."""
    http = getattr(sdk_client, "_client", None)
    transports = [getattr(http, "_transport", None), *(getattr(http, "_mounts", None) or {}).values()]
    pools = [pool for pool in (getattr(t, "_pool", None) for t in transports)
             if hasattr(pool, "_network_backend")]
    if not pools:
        logger.warning("Cannot reach the connection pool of %s: a cancel or the run's time limit will not "
                       "stop a request still waiting for its reply", type(sdk_client).__name__)
        return
    for pool in pools:
        if not isinstance(pool._network_backend, _GuardedNetworkBackend):
            pool._network_backend = _GuardedNetworkBackend(pool._network_backend)


class _IncompleteReply(ConnectionError):
    """An HTTP 200 that carries no complete answer: no ``choices``, or a stream
    that ended before its ``finish_reason``. Retried like a dropped connection
    (and falls back like one); never taken as the model's turn."""


class _StreamedText:
    """The text a ``chat_stream`` call has shown, across its retries.

    The editor appends every text delta and has no event that takes text
    back, so a retry must not send again what an earlier attempt showed.
    A retry's text is held back while it repeats that prefix and passed on
    past it. If it says something else, nothing more is shown for the call
    (a warning is logged): the shown text then stops short, but it never
    repeats, and the reply the loop gets is the retry's own in full.
    """

    def __init__(self):
        self.shown = ""
        self._attempt = ""
        self._diverged = False

    def start_attempt(self) -> None:
        self._attempt = ""
        self._diverged = False

    def delta(self, text: str) -> str:
        """The part of ``text`` (the attempt's next delta) to show now, maybe ``""``."""
        self._attempt += text
        if self._diverged:
            return ""
        if self._attempt.startswith(self.shown):
            fresh = self._attempt[len(self.shown):]
            self.shown = self._attempt
            return fresh
        if self.shown.startswith(self._attempt):
            return ""  # still repeating what an earlier attempt showed
        self._diverged = True
        logger.warning("A retried stream answered differently from the text already shown; "
                       "the rest of this reply is not streamed")
        return ""


@lru_cache(maxsize=1)
def _transport_error_types() -> tuple[type, ...]:
    """Timeout / connection failures that carry no HTTP status."""
    types: list[type] = [TimeoutError, ConnectionError]
    for module in ("openai", "anthropic"):
        try:
            # APITimeoutError subclasses APIConnectionError in both SDKs.
            types.append(__import__(module).APIConnectionError)
        except (ImportError, AttributeError):
            pass
    try:
        import httpx
        types.append(httpx.TransportError)
    except ImportError:
        pass
    return tuple(types)


# A timeout already cost a full SDK timeout (300s), so cap its retries hard.
_MAX_TRANSPORT_RETRIES = 2
# A transport failure faster than this (refused, reset, DNS) cost almost
# nothing, so it gets the normal retries.
_FAST_TRANSPORT_FAILURE_SECONDS = 10.0
# A gateway that gave up waiting for the model (Cloudflare's 524 comes after ~125 s):
# a slow one cost what a timeout costs.
_TIMEOUT_STATUSES = {408, 504, 522, 524}
# The longest a spent quota is remembered across runs, whatever reset time the provider names.
_MAX_QUOTA_MEMORY_SECONDS = 7 * 24 * 3600


def _is_transport_error(error: Exception) -> bool:
    """Timeout / connection failure (no HTTP response)."""
    if isinstance(error, _transport_error_types()):
        return True
    return _status_code(error) is None and any(
        marker in str(error).lower() for marker in ("timed out", "timeout"))


def _stop_retrying_transport(error: Exception, attempt: int, has_fallback: bool,
                             elapsed: float) -> bool:
    """True when a transport failure or a gateway timeout status that took
    ``elapsed`` seconds should not be retried again on this endpoint.

    A fast one is retried like any transient error. A slow one (a timeout can
    take the full SDK timeout) goes to the fallback at once; without one it
    gets ``_MAX_TRANSPORT_RETRIES`` retries, not the full budget (~25 min worst case).
    """
    timed_out = _is_transport_error(error) or _status_code(error) in _TIMEOUT_STATUSES
    if not timed_out or elapsed < _FAST_TRANSPORT_FAILURE_SECONDS:
        return False
    return has_fallback or attempt >= _MAX_TRANSPORT_RETRIES


def _is_retryable(error: Exception) -> bool:
    """Check if an API error is worth retrying."""
    if isinstance(error, _transport_error_types()):
        return True
    status = _status_code(error)
    if status is not None:
        return _is_retryable_status(status)
    error_str = str(error).lower()
    return any(marker in error_str for marker in (
        "rate limit", "rate_limit", "rate-limited", "ratelimited",
        "timeout", "timed out", "connection",
    ))


# Lower-case words of a refusal of an over-long request, matched anywhere in the error
# and its body: a text body or a gateway's wrapped upstream error counts too. The
# provider-neutral list of OpenHands (sdk/llm/exceptions/classifier.py) plus our two codes.
_CONTEXT_OVERFLOW_PHRASES = (
    "context_length_exceeded", "context_window_exceeded", "contextwindowexceedederror",
    "prompt is too long", "maximum context length",
    "input length and `max_tokens` exceed context limit", "please reduce the length of",
    "exceeds the available context size", "context length exceeded",
    "input exceeds the context window", "context window exceeds limit",
)


def _context_overflow(error: Exception) -> bool:
    # No status: an error sent inside a stream that names neither a status nor a word we know.
    if _status_code(error) not in (None, 400, 413, 422):
        return False
    body = getattr(error, "body", None)
    text = f"{error} {'' if body is None else body}".lower()
    return any(phrase in text for phrase in _CONTEXT_OVERFLOW_PHRASES)


def _refused_output_limit(error: Exception, sent: int) -> int | None:
    """The output limit named by a refusal of ``sent`` output tokens, or None.

    The largest number below ``sent``: "supports at most 16384 completion tokens", "[1, 8192]", "32768 > 32000 ...
    for claude-opus-4-1-20250805". One under ``MIN_OUTPUT_TOKENS`` is no limit an app can be built with, so rather
    a number of something else."""
    if _status_code(error) not in (400, 422) or _context_overflow(error):
        return None
    text = f"{error} {getattr(error, 'body', None) or ''}"
    if not re.search(r"max_(?:completion_|output_)?tokens", text):
        return None
    numbers = (int(number.replace(",", "")) for number in re.findall(r"\d+(?:,\d{3})*", text))
    return max((n for n in numbers if MIN_OUTPUT_TOKENS <= n < sent), default=None)


def _call_failed(message: str, error: Exception) -> UpstreamLLMError:
    """The error for a call that ended on ``error``: a
    :class:`RequestRejectedError` when the endpoint refused this request."""
    if _context_overflow(error):
        return ContextWindowExceeded(message)
    if _is_retryable(error) or _is_quota_exhausted(error):
        return UpstreamLLMError(message)
    return RequestRejectedError(message)


def _is_model_unavailable(error: Exception) -> bool:
    """True when the requested model id no longer resolves upstream.

    An aggregator retires a zero-credit model by REMOVING its id (e.g.
    the ``:free`` alias disappearing the day the model goes paid), which
    surfaces as a 404/400 "model not found" — not a retryable outage,
    but exactly the situation the configured fallback endpoint exists
    for. Auth errors are excluded by the caller before this check.
    """
    s = str(error).lower()
    return _is_model_access_denied(error) or any(marker in s for marker in (
        "model_not_found", "model not found", "no such model",
        "unknown model", "invalid model", "does not exist",
        "is not available", "not_found",
    ))


# 403s that refuse one model, not the key: the model is outside the plan, or its
# free period ended (Command Code: "The free <model> window has ended" /
# "tier has ended" / "tier ended on"), it was withdrawn, or it is region-locked.
_MODEL_ACCESS_DENIED_MARKERS = (
    "model_not_in_plan", "window has ended", "tier has ended", "tier ended on",
    "is no longer available", "isn't available in your region",
)


def _is_model_access_denied(error: Exception) -> bool:
    """True when the provider refuses this model to a key it otherwise accepts."""
    s = str(error).lower()
    return any(marker in s for marker in _MODEL_ACCESS_DENIED_MARKERS)


def _normalize_model_id(name: str | None) -> str:
    """Canonical form of a served-model id for equality checks.

    Aggregators alias the same model under several spellings and flip between
    them call-to-call (e.g. ``meituan/LongCat-2.0:free`` vs ``LongCat-2.0``).
    Strip the vendor prefix and tier suffix and casefold so only a REAL switch
    (e.g. LongCat → qwen) compares unequal.
    """
    s = (name or "").strip().lower()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    for suffix in (":free", ":latest", ":paid"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
    return s


def _is_auth_error(error: Exception) -> bool:
    """Did the provider reject our credentials? Decided by status when known."""
    if _is_model_access_denied(error):
        return False
    status = _status_code(error)
    if status is not None:
        return status in (401, 403)
    error_str = str(error).lower()
    return any(
        marker in error_str
        for marker in ("authentication", "invalid x-api-key",
                       "invalid api key", "incorrect api key")
    )


def _is_tools_unsupported_error(error: Exception) -> bool:
    """Heuristic: did the provider reject *function tools* for this model?

    OpenAI's gpt-5.x *reasoning* models return a 400 like "Function tools
    with reasoning_effort are not supported for gpt-5.6-terra in
    /v1/chat/completions" whenever a chat/completions request carries tools.
    The Spec-Driven customization loop is tool-driven, so such a model simply
    cannot run it. This is a model-*choice* error, not a transient upstream
    failure — surface an actionable message (pick a tool-capable model)
    instead of the raw provider 400.
    """
    s = str(error).lower()
    return "not supported" in s and (
        "function tool" in s or "tools with" in s or "tool_choice" in s
    )


def _rejects_forced_tool_choice(error: Exception) -> bool:
    """A refusal of a ``tool_choice`` naming a tool, from an endpoint that allows only
    ``auto`` (GLM, DeepSeek in thinking mode, Muse Spark on the free tier's gateway)."""
    return "tool_choice" in str(error).lower() and (
        _status_code(error) in (400, 422) or _is_tools_unsupported_error(error))


_FORCED_TOOL_REFUSED = ("Model %s refused a request forcing %s; asking with tool_choice auto and an instruction "
                        "for the rest of the run: %s")


def _tools_unsupported_message(model: str) -> str:
    """Actionable guidance when a model can't use the code-generation tools.

    (gpt-5.6 and gpt-6 sol/luna are auto-handled via reasoning_effort='none';
    this fires only for OTHER models that still reject function tools — e.g.
    gpt-6-astra, or an unrecognised reasoning model typed into the Custom
    field.)
    """
    return (
        f"The selected model '{model}' can't run the Spec-Driven Agent: it "
        f"rejected the code-generation tools on the chat/completions endpoint. "
        f"Pick a tool-capable model instead — e.g. gpt-5.5 or gpt-4o for "
        f"OpenAI, or an Anthropic Claude model (claude-sonnet-5) for the "
        f"strongest code fidelity."
    )


# ======================================================================
# Client
# ======================================================================

class ClaudeLLMClient(LLMProvider):
    """
    Anthropic Claude client with retry, cost tracking, and prompt caching.
    """

    DEFAULT_MODEL = "claude-sonnet-5"
    DEFAULT_MAX_TOKENS = DEFAULT_MAX_OUTPUT_TOKENS
    # Planning model when the catalog marks none.
    PLANNING_MODEL = "claude-haiku-4-5"

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        max_tokens: int | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ):
        self._timeout = timeout if timeout is not None else _DEFAULT_SDK_TIMEOUT_SECONDS
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self._timeout,
            # Our retry loop owns retries; the SDK default (2) would multiply it.
            "max_retries": 0,
        }
        resolved_base = base_url or os.environ.get("ANTHROPIC_BASE_URL")
        if resolved_base:
            client_kwargs["base_url"] = resolved_base

        self._client = anthropic_client(**client_kwargs)
        _guard_requests(self._client)
        self._secrets = (api_key,)
        self._max_retries = _resolve_max_retries(max_retries)
        self._model = model or self.DEFAULT_MODEL
        self._max_tokens = max_tokens or max_output_tokens(self._model)
        self._usage = UsageTracker(self._model, billed=True)
        self._warned_no_usage = False

    def _record_usage(self, usage, system: str, messages: list[dict], content: list,
                      model: str | None = None) -> None:
        """Record a reply's usage, or estimate it when the endpoint sent none
        (an Anthropic-compatible gateway may omit it), as ``OpenAIProvider`` does:
        an unrecorded call would leave the run's cost cap blind."""
        if usage is None:
            if not self._warned_no_usage:
                self._warned_no_usage = True
                logger.warning("Model %s reported no usage: estimating its tokens against the cost cap.",
                               model or self._model)
            usage = _EstimatedUsage(
                input_tokens=(len(system) + len(str(messages))) // _CHARS_PER_TOKEN,
                output_tokens=len(str(content)) // _CHARS_PER_TOKEN,
            )
        self.usage.record(usage, model=model)
        self.usage.record_reasoning(sum(len(getattr(block, "thinking", None) or "") for block in content or ()
                                        if getattr(block, "type", None) == "thinking"))

    @property
    def model(self) -> str:
        return self._model

    @property
    def usage(self) -> UsageTracker:
        return self._usage

    @usage.setter
    def usage(self, value: UsageTracker) -> None:
        self._usage = value

    @property
    def planning_model(self) -> str | None:
        env = AgentSettings().llm_planning_model
        if env:
            return None if env.lower() == "primary" else env
        if "haiku" in self._model.lower():
            return None  # already on the cheap tier
        return load_model_catalog().planning_model("anthropic") or self.PLANNING_MODEL

    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        *,
        force_tool: str | None = None,
        model_override: str | None = None,
        cache_messages: bool = False,
        cache_system: bool = False,
    ) -> dict[str, Any]:
        """Send a message with tools. Retries on transient errors."""
        effective_model = model_override or self._model
        # A forced call on a single message is a one-shot planning call
        # (routing, gap analysis): its prompt is unique, so a cache write
        # is a 25% surcharge nothing reads back unless the caller opts in.
        # ``cache_system``: only the tools and system prompt, which later calls repeat (the judge's).
        cache_prefix = cache_system or cache_messages or not (force_tool and len(messages) == 1)
        def via_auto() -> dict[str, Any]:
            return self._chat_forced_via_auto(
                system, messages, tools, force_tool, model_override, cache_prefix,
                cache_history=cache_messages or len(messages) != 1)

        if force_tool and (effective_model in self._auto_tool_choice_models
                           or not forced_tool_choice_supported(effective_model)):
            return via_auto()
        extra: dict[str, Any] = {}
        if force_tool:
            extra["tool_choice"] = {"type": "tool", "name": force_tool}
            # Bedrock (PIA) accepts a forced tool only with thinking off --
            # where the model allows turning it off at all.
            if thinking_can_be_disabled(effective_model):
                extra["thinking"] = {"type": "disabled"}
        try:
            # A forced tool_choice does not read the conversation cache unless the
            # caller opted in (``cache_messages=True``).
            return self._create(system, messages, tools, tools, model_override, extra,
                                cache_prefix=cache_prefix,
                                cache_messages=cache_messages or not force_tool)
        except RequestRejectedError as exc:
            # A model newer than the settings table, where the last releases refuse both.
            if not force_tool or not re.search(r"tool_choice|thinking", str(exc)):
                raise
            logger.warning(_FORCED_TOOL_REFUSED, effective_model, force_tool, str(exc)[:200])
            self._auto_tool_choice_models |= {effective_model}
            return via_auto()

    def _chat_forced_via_auto(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        force_tool: str,
        model_override: str | None,
        cache_prefix: bool = True,
        cache_history: bool = True,
    ) -> dict[str, Any]:
        """A forced call on a model that 400s on tool_choice tool/any.

        Sends ``tool_choice: auto`` with an instruction naming the tool and,
        when it is the only tool offered, ``strict: true`` on it; re-asks once
        if the reply skipped the tool. Strict is withheld from a full toolset
        because the tools block heads the prompt-cache prefix: changing one
        definition would re-bill the whole conversation.
        """
        request_tools = tools
        if len(tools) == 1 and tools[0].get("name") == force_tool:
            strict = _strict_tool(tools[0])
            if strict is not None:
                request_tools = [strict]
        instruction = (f"Respond by calling the `{force_tool}` tool. "
                       "Do not answer in plain text.")
        extra = {"tool_choice": {"type": "auto"}}
        result: dict[str, Any] = {}
        # The instruction is for this request only, so the next one never
        # sends it. Mark the last block of the real history as well: a
        # breakpoint only on the instruction caches a prefix nothing reads
        # back, and the whole conversation is then written twice.
        history = _with_message_cache(messages) if cache_prefix and cache_history else messages
        for text in (instruction,
                     instruction + " Your previous reply did not call it."):
            request_messages = _with_trailing_instruction(history, text)
            try:
                result = self._create(system, request_messages, request_tools,
                                      tools, model_override, extra,
                                      cache_prefix=cache_prefix, cache_messages=False)
            except UpstreamLLMError as exc:
                # strict:true is unverified live for these models; a schema
                # it rejects must not cost the call.
                reason = str(exc).lower()
                if request_tools is tools or not (
                        "strict" in reason or "schema" in reason):
                    raise
                logger.warning("strict tool %s rejected; retrying without "
                               "strict: %s", force_tool, exc)
                request_tools = tools
                result = self._create(system, request_messages, tools, tools,
                                      model_override, extra,
                                      cache_prefix=cache_prefix, cache_messages=False)
            if result["stop_reason"] == "refusal" or any(
                getattr(b, "type", None) == "tool_use"
                and getattr(b, "name", None) == force_tool
                for b in result["content"]
            ):
                break
            logger.info("Model answered without calling %s under "
                        "tool_choice=auto", force_tool)
        return _without_reasoning(result)

    def _effort_kwargs(self, model_override: str | None) -> dict[str, Any]:
        effort = self._effort_to_send(model_override)
        return {"output_config": {"effort": effort}} if effort else {}

    def _create(
        self,
        system: str,
        messages: list[dict],
        request_tools: list[dict],
        tools: list[dict],
        model_override: str | None,
        extra: dict[str, Any],
        *,
        cache_prefix: bool = True,
        cache_messages: bool = True,
    ) -> dict[str, Any]:
        """One ``messages.create`` with retries. ``tools`` (the caller's
        definitions) drive input coercion; ``request_tools`` is what is sent.

        ``cache_prefix`` marks the tools and the system prompt for the prompt
        cache; ``cache_messages`` marks the end of the conversation as well.
        """
        last_error = None
        effective_model = model_override or self._model

        for attempt in range(self._max_retries + 1):
            options = _request_options(self._timeout)
            started = time.monotonic()
            try:
                request_kwargs: dict[str, Any] = {
                    "model": effective_model,
                    "max_tokens": self._request_max_tokens(model_override),
                    "system": _with_cache_control(system) if cache_prefix else system,
                    "messages": (_with_message_cache(messages)
                                 if cache_prefix and cache_messages else messages),
                    **extra,
                    # Some models refuse xhigh and max with thinking turned off (a forced planning call).
                    **({} if "thinking" in extra else self._effort_kwargs(model_override)),
                    **options,
                }
                # A text-only call (no tools) must not send an empty list.
                if request_tools:
                    request_kwargs["tools"] = (
                        _with_tool_cache(request_tools) if cache_prefix else request_tools)
                with _guarded_request():
                    response = self._client.messages.create(**request_kwargs)
                # Track usage (billed at the effective model's pricing)
                self._record_usage(getattr(response, "usage", None), system, messages, response.content,
                                   model=model_override)
                _raise_if_context_window_stop(response.stop_reason, "Claude API call")
                return _with_refusal_detail({
                    "stop_reason": response.stop_reason,
                    "content": _replayable_blocks(response.content, tools),
                }, response)
            except ContextWindowExceeded:
                raise
            except Exception as e:
                _raise_if_deadline(e)
                last_error = self._redacted(e)
                if (attempt < self._max_retries and _is_retryable(e)
                        and not _stop_retrying_transport(
                            e, attempt, False, time.monotonic() - started)):
                    backoff = _backoff_seconds(e, attempt)
                    logger.warning(
                        "API call failed (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1, self._max_retries + 1, backoff, last_error,
                    )
                    _sleep_before_retry(backoff)
                    continue
                if _is_auth_error(e):
                    raise InvalidApiKeyError(f"Claude API rejected the key: {last_error}") from None
                if self._learn_output_limit(e, model_override):
                    return self._create(system, messages, request_tools, tools, model_override, extra,
                                        cache_prefix=cache_prefix, cache_messages=cache_messages)
                raise _call_failed(f"Claude API call failed: {last_error}", e) from None

        raise UpstreamLLMError(f"Claude API call failed after {self._max_retries + 1} attempts: {last_error}") from None

    def chat_stream(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
    ):
        """Stream a message with tools, yielding events."""
        last_error = None
        shown = _StreamedText()

        for attempt in range(self._max_retries + 1):
            options = _request_options(self._timeout)
            started = time.monotonic()
            shown.start_attempt()
            try:
                with contextlib.ExitStack() as exits:
                    with _guarded_request():  # the request is sent, and its headers read, on enter
                        stream = exits.enter_context(self._client.messages.stream(
                            model=self._model,
                            max_tokens=self._request_max_tokens(None),
                            system=_with_cache_control(system),
                            messages=_with_message_cache(messages),
                            tools=_with_tool_cache(tools),
                            **self._effort_kwargs(None),
                            **options,
                        ))
                    usage_watch = _tolerate_missing_usage(stream)
                    for text in _guarded(stream.text_stream, stream):
                        visible = shown.delta(text)
                        if visible:
                            yield {"type": "text_delta", "text": visible}

                    response = stream.get_final_message()
                    usage = None if usage_watch.missing else response.usage
                    if usage is not None and usage_watch.output_missing:
                        usage = _EstimatedUsage(
                            input_tokens=usage.input_tokens or 0,
                            output_tokens=len(str(response.content)) // _CHARS_PER_TOKEN,
                            cache_creation_input_tokens=usage.cache_creation_input_tokens or 0,
                            cache_read_input_tokens=usage.cache_read_input_tokens or 0)
                    self._record_usage(usage, system, messages, response.content)
                    _raise_if_context_window_stop(response.stop_reason, "Claude API streaming")
                    yield _with_refusal_detail({
                        "type": "message_done",
                        "stop_reason": response.stop_reason,
                        "content": _replayable_blocks(_clean_content_blocks(response.content), tools),
                    }, response)
                return  # Success — exit retry loop

            except ContextWindowExceeded:
                raise
            except Exception as e:
                _raise_if_deadline(e)
                last_error = self._redacted(e)
                if (attempt < self._max_retries and _is_retryable(e)
                        and not _stop_retrying_transport(
                            e, attempt, False, time.monotonic() - started)):
                    backoff = _backoff_seconds(e, attempt)
                    logger.warning("Stream failed (attempt %d), retrying: %s", attempt + 1, last_error)
                    _sleep_before_retry(backoff)
                    continue
                if _is_auth_error(e):
                    raise InvalidApiKeyError(f"Claude API rejected the key: {last_error}") from None
                if self._learn_output_limit(e, None):
                    yield from self.chat_stream(system, messages, tools)
                    return
                if _context_overflow(e):
                    raise ContextWindowExceeded(f"Claude API streaming failed: {last_error}") from None
                raise UpstreamLLMError(f"Claude API streaming failed: {last_error}") from None

        raise UpstreamLLMError(f"Streaming failed after {self._max_retries + 1} attempts: {last_error}") from None


# ======================================================================
# Helpers
# ======================================================================

def _clean_content_blocks(content: list) -> list:
    """Strip gateway-added metadata from content blocks."""
    import anthropic.types as at
    cleaned = []
    for block in content:
        if hasattr(block, "type"):
            if block.type == "text":
                cleaned.append(at.TextBlock(type="text", text=block.text))
            elif block.type == "tool_use":
                cleaned.append(at.ToolUseBlock(
                    type="tool_use", id=block.id or _new_call_id(),
                    name=block.name, input=tool_input_object(block.input),
                ))
            else:
                cleaned.append(block)
        else:
            cleaned.append(block)
    return cleaned


# Claude 4.5+ stops with this when the prompt plus the output reach the context window.
_CONTEXT_WINDOW_STOP = "model_context_window_exceeded"


def _raise_if_context_window_stop(stop_reason: str | None, call: str) -> None:
    """Report a reply the context window cut as :class:`ContextWindowExceeded`,
    which the loops recover from (compact once, retry); as a stop reason it
    would end the phase as an unexpected one."""
    if stop_reason == _CONTEXT_WINDOW_STOP:
        raise ContextWindowExceeded(f"{call} stopped: the conversation reached the model's context window")


class _UsageWatch:
    """Whether a streamed reply came without the usage the SDK's accumulator reads:
    ``missing`` on ``message_start`` (nothing real), ``output_missing`` on ``message_delta``
    only (the input count from ``message_start`` is real)."""

    missing = False
    output_missing = False


def _tolerate_missing_usage(stream) -> _UsageWatch:
    """Give the events of an Anthropic stream whose ``message_start`` or
    ``message_delta`` carries no usage a zero one, so the SDK's accumulator
    does not fail on the reply; the returned watch tells the caller to
    estimate the call instead. A stream without the SDK's raw iterator is left as is."""
    import anthropic.types as at
    watch = _UsageWatch()
    raw = getattr(stream, "_raw_stream", None)
    events = getattr(raw, "_iterator", None)
    if events is None:
        return watch

    def with_usage():
        for event in events:
            kind = getattr(event, "type", None)
            holder = event.message if kind == "message_start" else event if kind == "message_delta" else None
            if holder is not None and getattr(holder, "usage", None) is None:
                if kind == "message_start":
                    watch.missing = True
                    holder.usage = at.Usage(input_tokens=0, output_tokens=0)
                else:  # no input_tokens: message_start's count survives the accumulator
                    watch.output_missing = True
                    holder.usage = at.MessageDeltaUsage(output_tokens=0)
            yield event

    raw._iterator = with_usage()
    return watch


def _with_refusal_detail(result: dict, response) -> dict:
    """Attach the safety classifier's category to a ``refusal`` stop.

    ``stop_details`` is populated only on a refusal; older SDKs lack it.
    """
    if result.get("stop_reason") == "refusal":
        details = getattr(response, "stop_details", None)
        result["refusal_category"] = getattr(details, "category", None)
    return result


def _without_reasoning(result: dict) -> dict:
    """``result`` minus the thinking blocks of a reply to a one-off instruction.

    A thinking block is bound to every message before it, and the trailing
    instruction is never sent again: replayed next turn behind the history
    without it, the block is a 400 on the models that take the forced-via-auto
    path ("The block is bound to a different conversation"). Removing the
    newest blocks keeps every earlier one valid; text and tool calls stay.
    """
    content = result.get("content") or []
    kept = [b for b in content if getattr(b, "type", None) not in _THINKING_BLOCK_TYPES]
    if len(kept) != len(content):
        logger.info("Dropped %d thinking block(s) bound to a one-off tool instruction",
                    len(content) - len(kept))
        result = {**result, "content": kept}
    return result


def _with_trailing_instruction(messages: list[dict], text: str) -> list[dict]:
    """``messages`` with ``text`` appended to the last user turn (a copy).

    Appended rather than put in ``system``: the system prompt sits ahead of
    the cached conversation, so editing it would re-bill the whole history.
    """
    last = messages[-1] if messages else None
    if not isinstance(last, dict) or last.get("role") != "user":
        return [*messages, {"role": "user", "content": text}]
    content = last.get("content")
    if isinstance(content, str):
        blocks: list = [{"type": "text", "text": content}]
    else:
        blocks = list(content or [])
    blocks.append({"type": "text", "text": text})
    return [*messages[:-1], {**last, "content": blocks}]


# JSON Schema keywords strict tool use does not accept.
_STRICT_UNSUPPORTED_KEYWORDS = frozenset({
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "maxItems",
})


def _strict_tool(tool: dict) -> dict | None:
    """A ``strict: true`` copy of ``tool``, or None if its schema cannot be.

    Strict tool use needs ``additionalProperties: false`` on every object and
    rejects numeric / string-length / complex array constraints; those are
    dropped (input coercion still uses the caller's original schema). A
    schema that allows extra keys is left non-strict rather than narrowed.
    """
    def convert(node):
        if not isinstance(node, dict):
            return node
        out = {k: v for k, v in node.items() if k not in _STRICT_UNSUPPORTED_KEYWORDS}
        if out.get("minItems", 0) > 1:
            del out["minItems"]
        if out.get("type") == "object" or "properties" in out:
            if out.get("additionalProperties", False) is not False:
                raise ValueError("open object")
            out["additionalProperties"] = False
            out["properties"] = {
                name: convert(sub) for name, sub in out.get("properties", {}).items()}
        if "items" in out:
            out["items"] = convert(out["items"])
        for key in ("anyOf", "allOf", "oneOf"):
            if key in out:
                out[key] = [convert(sub) for sub in out[key]]
        for key in ("$defs", "definitions"):
            if key in out:
                out[key] = {name: convert(sub) for name, sub in out[key].items()}
        return out

    try:
        schema = convert(tool.get("input_schema") or {"type": "object"})
    except ValueError:
        return None
    return {**tool, "input_schema": schema, "strict": True}


# Everything before this heading in a Phase 2 system prompt is the same for every
# web-app run of one configuration (prompt_builder.build_system_prompt), so it is
# cached as its own block and read across runs. A non-web target, or a modify run
# that changes the target, names that target in the rules: stable per request only.
SYSTEM_CACHE_SPLIT = "\n## Variable context"


def _with_cache_control(system: str) -> list[dict]:
    """The system prompt as cached text blocks: the shared part, then the per-run part.

    Two breakpoints: with the tools and the rolling message markers that is the
    API's limit of 4. The second keeps the whole prompt readable when the
    message cache misses (a compaction rewrites the history).
    """
    stable, marker, tail = system.partition(SYSTEM_CACHE_SPLIT)
    parts = [stable, marker + tail] if marker and stable.strip() else [system]
    return [{"type": "text", "text": part, "cache_control": {"type": "ephemeral"}} for part in parts]


def _with_tool_cache(tools: list[dict]) -> list[dict]:
    """Add cache_control to last tool definition."""
    if not tools:
        return tools
    cached = [dict(t) for t in tools]
    cached[-1] = {**cached[-1], "cache_control": {"type": "ephemeral"}}
    return cached


# Rolling prompt-cache breakpoint on the GROWING conversation. Without it only
# the system prompt and the last tool definition carry a cache breakpoint, so
# the whole message history — the part that actually grows each turn — is
# re-billed as fresh input on every call (O(N^2) over a run). Like other agent
# loops (Cline, Roo, OpenHands, SWE-agent), cache_control goes on the LAST
# message each turn, so the entire prior prefix is served from cache at ~0.1x:
# per-turn input stays flat instead of growing with the transcript.
# Anthropic path only (the OpenAI/free path caches automatically by prefix).
# Set BESSER_LLM_ROLLING_CACHE=0 to opt out.
_ROLLING_MESSAGE_CACHE = AgentSettings().llm_rolling_cache


def _with_message_cache(messages: list[dict]) -> list[dict]:
    """Return *messages* with a rolling cache breakpoint on the last content
    block (so the prior prefix is a cache read, not fresh input).

    Pure — copies only the last message. No-op when disabled, when there is no
    message, or when the last block is an SDK object we can't safely annotate
    (assistant tool_use turns); in the loop the last message before a call is
    the user tool_result (plain dicts), which is exactly what we want to cache.
    """
    if not _ROLLING_MESSAGE_CACHE or not messages:
        return messages
    last = messages[-1]
    if not isinstance(last, dict):
        return messages
    content = last.get("content")
    if isinstance(content, str) and content:
        new_last = {
            **last,
            "content": [
                {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
            ],
        }
    elif isinstance(content, list) and content and isinstance(content[-1], dict):
        new_block = {**content[-1], "cache_control": {"type": "ephemeral"}}
        new_last = {**last, "content": [*content[:-1], new_block]}
    else:
        return messages
    return [*messages[:-1], new_last]


# ======================================================================
# OpenAI tool format translation
# ======================================================================

def _openai_max_tokens_key(model: str) -> str:
    """Return the correct parameter name for max tokens.

    GPT-5+, o3, o1 models require ``max_completion_tokens``.
    Older models use ``max_tokens``. GPT-6 400s on ``max_tokens`` ("Use
    'max_completion_tokens' instead", probed 2026-09-28), so the version
    test is numeric rather than a list of prefixes.
    """
    m = model.lower()
    version = re.search(r"gpt-(\d+)", m)
    if version and int(version.group(1)) >= 5:
        return "max_completion_tokens"
    if any(k in m for k in ("o3", "o1", "o4")):
        return "max_completion_tokens"
    return "max_tokens"


def _needs_reasoning_none_for_tools(model: str, base_url: str | None = None) -> bool:
    """Whether this model REQUIRES ``reasoning_effort='none'`` to use tools.

    OpenAI's gpt-5.6 reasoning models (sol/terra/luna) reject function tools on
    /chat/completions unless reasoning is explicitly disabled — the API returns
    "Function tools with reasoning_effort are not supported for <model>... set
    reasoning_effort to 'none'." Verified empirically (probe_tools):
      - gpt-5.6-*        : REQUIRE reasoning_effort='none' to use tools
      - gpt-6-sol / luna : same (2026-09-28); gpt-6-astra rejects 'none' and
                           so cannot use tools on chat/completions at all
      - gpt-5.5 / 5.4    : accept-but-don't-need it (tools work either way)
      - gpt-5 / gpt-4o…  : REJECT the param entirely (400 if sent)

    That table holds for the *official* OpenAI endpoint only. A gateway that
    re-serves these models validates ``reasoning_effort`` against its own enum,
    and ``none`` is not in it: the keyless free tier (api.commandcode.ai)
    answers 400 ``Invalid option: expected one of
    "low"|"medium"|"high"|"xhigh"|"max"``, which would kill the tool-driven
    customization loop mid-run.

    Tools need no such flag there: with the parameter omitted / ``low`` /
    ``medium``, gpt-5.6 returns proper tool calls. So send the parameter only
    when talking to OpenAI itself, and omit it on any custom endpoint.

    The test is the HOST, not merely "a base_url was passed": the sponsored
    tier always sets one (endpoint lives in server env), so pointing it at
    api.openai.com would otherwise suppress the flag and break every tool call.

    The model half of this decision lives in ``model_settings``; the endpoint
    gate stays here because it is not a property of the model.
    """
    if base_url and not _is_official_openai_base_url(base_url):
        return False
    return reasoning_effort_for_tools(model) is not None


def _is_official_openai_base_url(base_url: str) -> bool:
    """True when ``base_url`` addresses OpenAI's own API, not a gateway."""
    try:
        host = (urlparse(base_url).hostname or "").lower()
    except ValueError:
        return False
    return host == "api.openai.com"


# The vendors whose own Chat Completions API documents ``reasoning_effort``.
_EFFORT_HOSTS = ("api.openai.com", "api.mistral.ai")


def _session_headers(base_url: str | None, session_id: str) -> dict[str, str]:
    """The header the Command Code gateway needs on every completion (400 without it
    from 2026-12-23), one id per conversation; nothing for any other endpoint."""
    try:
        host = urlparse(base_url or "").hostname or ""
    except ValueError:
        return {}
    return {"CommandCode-Session-Id": session_id} if host == "api.commandcode.ai" else {}


def _anthropic_tools_to_openai(tools: list[dict]) -> list[dict]:
    """
    Convert Anthropic tool definitions to OpenAI function-calling format.

    Anthropic format::

        {"name": "...", "description": "...", "input_schema": {...}}

    OpenAI format::

        {"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}
    """
    converted = []
    for tool in tools:
        func: dict[str, Any] = {
            "name": tool["name"],
            "description": tool.get("description", ""),
        }
        schema = tool.get("input_schema", {})
        if schema:
            func["parameters"] = schema
        converted.append({"type": "function", "function": func})
    return converted


def _openai_messages_to_api(system: str, messages: list[dict]) -> list[dict]:
    """
    Build the OpenAI messages list.

    The system prompt goes in ``messages[0]`` with ``role: "system"``.
    Anthropic-style tool_result blocks are converted to OpenAI ``role: "tool"``
    messages.
    """
    api_messages: list[dict] = [{"role": "system", "content": system}]

    for msg in messages:
        role = msg["role"]
        content = msg["content"]

        if role == "user" and isinstance(content, list):
            # Anthropic sends tool results as a list of dicts in a user message
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    api_messages.append({
                        "role": "tool",
                        "tool_call_id": block["tool_use_id"],
                        "content": block.get("content", ""),
                    })
                elif isinstance(block, dict) and block.get("type") == "text":
                    api_messages.append({"role": "user", "content": block.get("text", "")})
                else:
                    api_messages.append({"role": "user", "content": str(block)})
        elif role == "assistant" and isinstance(content, list):
            # Convert Anthropic content blocks to OpenAI assistant message
            text_parts = []
            tool_calls = []
            for block in content:
                if hasattr(block, "type"):
                    if block.type == "text":
                        text_parts.append(block.text)
                    elif block.type == "tool_use":
                        tool_calls.append({
                            "id": block.id,
                            "type": "function",
                            "function": {
                                "name": block.name,
                                "arguments": dumps_for_model(block.input),
                            },
                        })
                elif isinstance(block, dict):
                    if block.get("type") == "text":
                        text_parts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        tool_calls.append({
                            "id": block.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": dumps_for_model(block.get("input", {})),
                            },
                        })
            if not text_parts and not tool_calls:
                # Chat Completions accepts null assistant content only next to
                # tool calls; an empty turn would fail the whole request (400).
                logger.warning("Dropping an empty assistant message (no text, no tool calls) from the request")
                continue
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            if text_parts:
                assistant_msg["content"] = "\n".join(text_parts)
            else:
                assistant_msg["content"] = None
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            api_messages.append(assistant_msg)
        else:
            api_messages.append({"role": role, "content": content})

    return api_messages


# ======================================================================
# Common content block types (provider-agnostic)
# ======================================================================

class _TextBlock:
    """Lightweight text content block for provider-agnostic responses."""

    __slots__ = ("type", "text")

    def __init__(self, text: str):
        self.type = "text"
        self.text = text


class _ToolUseBlock:
    """Lightweight tool-use content block for provider-agnostic responses."""

    __slots__ = ("type", "id", "name", "input")

    def __init__(self, tool_id: str, name: str, arguments: dict):
        self.type = "tool_use"
        self.id = tool_id
        self.name = name
        self.input = arguments


def _openai_stop_reason(finish_reason: str | None, has_tool_calls: bool) -> str:
    """Native calls beat a normal stop label, never a safety/length stop.

    Observed with Nebius Qwen forced tool_choice: a valid read_file call plus
    finish_reason='stop'. Treating that as end_turn silently discarded the call.
    An unusable call is ``tool_use`` too: the executor answers it with an error,
    and an unanswered call in the history fails the next request.
    Do not infer calls from prose or execute a truncated/refused response.
    """
    if finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason in (None, "stop"):
        return "tool_use" if has_tool_calls else "end_turn"
    if finish_reason == "content_filter":
        return "refusal"  # OpenAI's safety stop; the loop handles "refusal"
    if finish_reason == "model_length":
        return "length"  # Mistral: the context window, not max_tokens, cut the output
    return finish_reason


def _tool_name_index(tools: list[dict] | None) -> dict[str, str]:
    """Fold map (case-folded name -> the exact name we offered)."""
    return {t["name"].casefold(): t["name"] for t in tools or [] if t.get("name")}


def _canonical_tool_name(name: str | None, index: dict[str, str]) -> str:
    """Resolve a provider-returned tool name against the names we sent.

    OpenAI-compatible servers sometimes echo a tool name with different
    casing, and the executor's handler table is exact-match — so the call
    comes back "Unknown tool" and the turn is spent. Only case is folded: an
    unrecognized name passes through and is still reported as unknown. This
    renames a NATIVE tool call; it never promotes prose to one.
    """
    return index.get((name or "").casefold(), name or "")


# Name given to a returned call with none, so its replay is a valid request; the
# executor answers it "Unknown tool" like any other name it does not know.
_MISSING_TOOL_NAME = "missing_tool_name"


def _openai_tool_use_block(call_id: str | None, name: str | None, raw_arguments: str | None,
                           index: dict[str, str]) -> _ToolUseBlock:
    """One returned call as a block every later request can replay.

    Chat Completions needs a non-empty id and name on each replayed call; a
    missing id is generated, a missing name gets ``_MISSING_TOOL_NAME``, and
    arguments that do not parse to an object become the ``INVALID_ARGUMENTS_KEY`` error input.
    """
    try:
        arguments = tool_input_object(_tool_arguments(raw_arguments))
    except (ValueError, TypeError) as exc:
        arguments = {INVALID_ARGUMENTS_KEY: f"{type(exc).__name__}: {exc}"}
    return _ToolUseBlock(
        tool_id=call_id or _new_call_id(),
        name=_canonical_tool_name(name, index) or _MISSING_TOOL_NAME,
        arguments=arguments,
    )


def _tool_arguments(raw_arguments: str | None) -> Any:
    """A call's decoded arguments. Blank is ``{}``: some servers send a call to a
    tool without parameters with ``arguments: ""``."""
    if isinstance(raw_arguments, str) and not raw_arguments.strip():
        return {}
    return json.loads(raw_arguments)


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex}"


def _streamed_calls_are_whole(calls: list[dict]) -> bool:
    """True when a stream gathered at least one call and each has a name and
    arguments that parse to a JSON object: complete, even with no finish_reason."""
    def whole(call: dict) -> bool:
        try:
            return bool(call["name"]) and isinstance(_tool_arguments(call["arguments"]), dict)
        except ValueError:
            return False
    return bool(calls) and all(whole(call) for call in calls)


def _replayable_blocks(content: list, tools: list[dict] | None) -> list:
    """A reply's blocks as the history keeps them: every tool input an object
    coerced to its schema, and every call id unique in the reply, since each
    result is paired with its call (and the editor's tool events) by that id."""
    seen: set[str] = set()
    for block in content or []:
        if getattr(block, "type", None) != "tool_use":
            continue
        if not getattr(block, "id", None) or block.id in seen:
            fresh = _new_call_id()
            logger.warning("Tool call id %r is missing or repeated in one reply: using %s", block.id, fresh)
            block.id = fresh
        seen.add(block.id)
    return normalize_tool_blocks(content, tools)


def _openai_response_to_common(response, tools: list[dict] | None = None) -> dict[str, Any]:
    """
    Convert an OpenAI chat completion response to the common format
    used by the orchestrator.

    ``tools`` is the tool list sent with the request, used only to resolve a
    returned tool name whose casing differs from ours.

    Returns a dict with ``stop_reason`` and ``content`` list.
    """
    choice = response.choices[0]
    message = choice.message
    tool_index = _tool_name_index(tools)

    content: list[Any] = []

    # Text content
    text = _reply_text(message.content)
    if text:
        content.append(_TextBlock(text=text))

    for tc in message.tool_calls or []:
        content.append(_openai_tool_use_block(tc.id, tc.function.name, tc.function.arguments, tool_index))

    # Map OpenAI finish_reason to our stop_reason
    finish_reason = choice.finish_reason
    stop_reason = _openai_stop_reason(finish_reason, bool(message.tool_calls))

    return {"stop_reason": stop_reason, "content": _replayable_blocks(content, tools),
            "provider_finish_reason": finish_reason}


# Fields an OpenAI-compatible message or stream delta carries reasoning text in (``reasoning_content``:
# DeepSeek, vLLM; ``reasoning``: Ollama, OpenRouter). Gateways may mirror one in another: the first counts.
_REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")


def _reasoning_chars(message) -> int:
    """The length of the reasoning text an OpenAI-compatible message or delta carries (0 for none)."""
    for field in _REASONING_FIELDS:
        value = getattr(message, field, None)
        if isinstance(value, str) and value:
            return len(value)
    content = getattr(message, "content", None)
    return sum(len(_reply_text(chunk.get("thinking")) or "") for chunk in content
               if chunk.get("type") == "thinking") if isinstance(content, list) else 0


def _reply_text(content: Any) -> Any:
    """The text of a message or delta. A Mistral model that reasons sends a list of chunks, the
    reasoning (``thinking``) beside the ``text``; everyone else sends the text itself."""
    if not isinstance(content, list):
        return content
    return "".join(chunk.get("text") or "" for chunk in content if chunk.get("type") == "text")


class _StreamedReply:
    """A streamed chat completion, gathered chunk by chunk: its text, tool calls, finish reason and usage."""

    def __init__(self):
        self.text = ""
        # One slot per call, in arrival order; a delta goes to the slot of its index
        # unless it starts another call: a new id AND a name (a gateway that omits
        # the index or sends index 0 for every call). A new id alone is the same
        # call (a gateway that re-mints the id on every argument chunk).
        self.calls: list[dict] = []
        self._slot_by_index: dict[Any, dict] = {}
        self.finish_reason: str | None = None
        self.usage = None
        self.reasoning_chars = 0

    @property
    def arguments(self) -> str:
        return "".join(call["arguments"] for call in self.calls)

    def add(self, chunk) -> str:
        """Take one chunk; returns its text delta (``""`` when it has none)."""
        # Gateways differ: a final usage-only chunk, usage on the last content chunk,
        # or a running total on every chunk. The last one seen is the call's total in all three.
        if getattr(chunk, "usage", None):
            self.usage = chunk.usage
        if not chunk.choices:
            return ""
        delta = chunk.choices[0].delta
        if chunk.choices[0].finish_reason:
            self.finish_reason = chunk.choices[0].finish_reason
        for tc_delta in (delta.tool_calls if delta else None) or []:
            idx = getattr(tc_delta, "index", None)
            slot = self._slot_by_index.get(idx)
            starts_call = bool(tc_delta.function and tc_delta.function.name)
            if slot is None or (starts_call and tc_delta.id and slot["id"] and tc_delta.id != slot["id"]):
                slot = {"id": "", "name": "", "arguments": ""}
                self.calls.append(slot)
                self._slot_by_index[idx] = slot
            if tc_delta.id:
                slot["id"] = tc_delta.id
            if tc_delta.function:
                if tc_delta.function.name:
                    slot["name"] = tc_delta.function.name
                if tc_delta.function.arguments:
                    slot["arguments"] += tc_delta.function.arguments
        if delta:
            self.reasoning_chars += _reasoning_chars(delta)
        text = (_reply_text(delta.content) if delta else None) or ""
        self.text += text
        return text

    def result(self, tools: list[dict] | None) -> dict[str, Any]:
        """The reply in the common format, as ``_openai_response_to_common`` gives a plain one."""
        content: list[Any] = [_TextBlock(text=self.text)] if self.text else []
        tool_index = _tool_name_index(tools)
        content.extend(_openai_tool_use_block(call["id"], call["name"], call["arguments"], tool_index)
                       for call in self.calls)
        return {"stop_reason": _openai_stop_reason(self.finish_reason, bool(self.calls)),
                "content": _replayable_blocks(content, tools),
                "provider_finish_reason": self.finish_reason}


# ======================================================================
# OpenAI provider
# ======================================================================

# Rough token size of English text and code, for an endpoint that reports no usage.
_CHARS_PER_TOKEN = 4


@dataclass
class _EstimatedUsage:
    """Token counts worked out locally, in the shape ``UsageTracker.record`` reads."""

    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class _OpenAIUsageAdapter:
    """Adapter so ``UsageTracker.record()`` works with OpenAI usage objects.

    Surfaces OpenAI's prompt-caching fields (``cached_tokens`` under
    ``prompt_tokens_details``) into the same shape Anthropic exposes,
    so the same ``UsageTracker`` cost formula works for both. The
    ``input_tokens`` value is reported NET of cached tokens — the
    cached portion is billed separately at the ``cache_read`` rate.
    Without this split, cached tokens get billed at the full input
    rate, inflating cost by ~10×.
    """

    def __init__(self, usage):
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        cached = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached = getattr(details, "cached_tokens", 0) or 0
        # Net "fresh" input tokens (those NOT served from cache). We
        # don't let cached exceed prompt; defensive against an API
        # quirk where the two could disagree.
        self.input_tokens = max(0, prompt - cached)
        self.output_tokens = getattr(usage, "completion_tokens", 0) or 0
        # OpenAI has no separate cache-write step (writes happen
        # implicitly as a side-effect of a regular call); the discount
        # only applies on subsequent reads. So cache_creation = 0,
        # cache_read = cached_tokens.
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = cached
        # An aggregator's own charge for the call, when its response carries one.
        self.cost = getattr(usage, "cost", None)


class OpenAIProvider(LLMProvider):
    """
    OpenAI-compatible provider (GPT, o3, etc.).

    Wraps the ``openai`` package (lazy-imported). Automatically translates
    tool definitions from Anthropic format to OpenAI function-calling format
    and converts responses back to the common format used by the orchestrator.

    Args:
        api_key: OpenAI API key (or set ``OPENAI_API_KEY`` env var).
        model: Model identifier (default: ``gpt-4o``).
        max_tokens: Maximum output tokens per response.
        base_url: Custom API base URL for proxies/gateways.
        default_headers: Extra headers sent on every request. Needed for
            gateways that authenticate out-of-band of the API key (e.g. an
            Access-protected endpoint expecting ``CF-Access-Client-*``).
        server_paid_routes: Base URLs (this one or a fallback's) that the
            server pays a gateway for: the keyless tiers and catalog gateways.
            A model there is priced as billed unless its id says ``:free`` /
            ``-free``. Any other non-vendor URL is self-hosted.
    """

    DEFAULT_MODEL = "gpt-4o"
    DEFAULT_MAX_TOKENS = DEFAULT_MAX_OUTPUT_TOKENS
    # Planning model when the catalog marks none. Measured against gpt-4o-mini on model-sync,
    # gap analysis and the ledger judge (2026-10-22): as good or better, and cheaper.
    PLANNING_MODEL = "gpt-6-luna"

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        max_tokens: int | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        default_headers: dict[str, str] | None = None,
        fallback: tuple[str, str, str] | None = None,
        free_route: bool = False,
        max_retries: int | None = None,
        server_paid_routes: tuple[str, ...] = (),
    ):
        self._timeout = timeout if timeout is not None else _DEFAULT_SDK_TIMEOUT_SECONDS
        self._server_paid_routes = frozenset(url for url in server_paid_routes if url)
        client_kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self._timeout,
            # Our retry loop owns retries; the SDK default (2) would multiply it.
            "max_retries": 0,
        }
        resolved_base = base_url or os.environ.get("OPENAI_BASE_URL")
        if resolved_base:
            client_kwargs["base_url"] = resolved_base
        # One client per run: OpenAI keeps requests with one key on one prompt cache,
        # and the gateway's session header carries the same id.
        self._prompt_cache_key = uuid.uuid4().hex
        headers = {**(default_headers or {}), **_session_headers(resolved_base, self._prompt_cache_key)}
        if headers:
            client_kwargs["default_headers"] = headers

        self._client = openai_client(**client_kwargs)
        _guard_requests(self._client)
        self._max_retries = _resolve_max_retries(max_retries)
        # Kept because reasoning_effort support is endpoint-specific, not just
        # model-specific — see _needs_reasoning_none_for_tools.
        self._base_url = resolved_base
        self._model = model or self.DEFAULT_MODEL
        self._max_tokens = max_tokens or max_output_tokens(self._model)
        # The keyless tier (server env endpoint + token). Its paid ids (e.g.
        # ``moonshotai/Kimi-K3``) draw org credits, so they stay priced and
        # capped; only the user is not billed.
        self._free_route = free_route
        route_kind = self._route_kind(resolved_base)
        self._usage = UsageTracker(
            self._model, billed=route_kind == "vendor",
            billed_to_user=not free_route, route=resolved_base, route_kind=route_kind,
        )
        # Ordered fallback chain, used when the primary endpoint stays
        # unavailable past the retry budget. The switch is sticky for the run so
        # later calls don't re-pay the retry tax. Accepts a single
        # (base_url, token, model) tuple for back-compat, or a list; each step
        # carries its OWN endpoint and token, which is what makes mixing a cloud
        # alt model with a self-hosted one in the same chain safe.
        if fallback is None:
            self._fallback_chain: list = []
        elif isinstance(fallback, tuple):
            self._fallback_chain = [fallback]
        else:
            self._fallback_chain = list(fallback)
        # Each fallback step sends its own token.
        self._secrets = (api_key, *(step[1] for step in self._fallback_chain if step[1]))
        self._fallback_step = 0
        # The bearer the current endpoint gets, and the (base URL, bearer) pairs whose plan is spent.
        auth = (default_headers or {}).get("Authorization", "")
        self._bearer = auth.removeprefix("Bearer ") if auth else api_key
        self._spent_accounts: set[tuple[str | None, str]] = set()
        # Per (base URL, bearer): the model last refused with a 429 there, and its wording.
        self._quota_answers: dict[tuple[str | None, str], tuple[str, str]] = {}
        # Whether the first call looked up what earlier runs learned of the primary (route_health).
        self._route_memory_read = False
        # When the current call started on the current model: a switch records the time it cost.
        self._call_started = time.monotonic()
        self._on_fallback = False
        self.fallback_reason: str | None = None
        self._warned_no_usage = False

    # True on a vendor that only serves paid API models (Mistral, Nebius).
    _PAID_VENDOR = False

    def _record_usage(
        self, usage: Any, api_messages: list, text: str, arguments: str,
        model: str | None = None,
    ) -> None:
        """Record a finished call's usage, or estimate it when the endpoint sent none.

        Unrecorded calls would leave the run's cost cap blind. The estimate has
        no cache information, so it bills the whole history as fresh input and
        errs high. ``model`` is the per-call override, billed at its own rate.
        """
        if usage:
            self._usage.record(_OpenAIUsageAdapter(usage), model=model)
            return
        if not self._warned_no_usage:
            self._warned_no_usage = True
            logger.warning(
                "Model %s reported no usage: estimating its tokens against the cost cap.",
                model or self._model,
            )
        self._usage.record(_EstimatedUsage(
            input_tokens=len(str(api_messages)) // _CHARS_PER_TOKEN,
            output_tokens=(len(text) + len(arguments)) // _CHARS_PER_TOKEN,
        ), model=model)

    def _accepted_efforts(self) -> tuple[str, ...]:
        host = urlparse(self._base_url or "https://api.openai.com").hostname
        return super()._accepted_efforts() if host in _EFFORT_HOSTS else ()

    def _effort_kwargs(self, model_override: str | None) -> dict[str, Any]:
        effort = self._effort_to_send(model_override)
        return {"reasoning_effort": effort} if effort else {}

    def _add_cache_key(self, kwargs: dict[str, Any]) -> None:
        """The run's prompt cache key, for OpenAI's own API only: a strict
        OpenAI-compatible gateway may refuse an unknown field."""
        if self._PAID_VENDOR or (self._base_url and not _is_official_openai_base_url(self._base_url)):
            return
        kwargs["extra_body"] = {**kwargs.get("extra_body", {}), "prompt_cache_key": self._prompt_cache_key}

    def _route_kind(self, base_url: str | None) -> str:
        """Who pays for calls to ``base_url``: ``besser.llm.pricing.ROUTE_KINDS``."""
        if self._PAID_VENDOR or not base_url or _is_official_openai_base_url(base_url):
            return "vendor"
        if base_url in self._server_paid_routes:
            return "server_paid_gateway"
        return "self_hosted"

    def _has_fallback(self) -> bool:
        return self._fallback_step < len(self._fallback_chain)

    def _is_spent(self, error: Exception) -> bool:
        """A quota no retry on this model fixes: a known spent-quota answer or, when the chain
        has a next step, a 429 asking for more than a minute."""
        return _is_quota_exhausted(error) or (self._has_fallback() and _asks_long_wait(error))

    def _repeats_quota_answer(self, error: Exception) -> bool:
        """True when the current model was refused with the same 429 as another model on the
        same endpoint and bearer before it: the account's limit, though in words
        ``besser.llm.retry`` does not know. A message that names or speaks of a model is
        that model's own (the model ids differ, or it says "model")."""
        body = getattr(error, "body", None)
        detail = body.get("error", body) if isinstance(body, dict) else None
        message = str(detail.get("message", "")) if isinstance(detail, dict) else str(error)
        if _status_code(error) != 429 or "model" in message.lower():
            return False
        wording = re.sub(r"\d+", "#", message.lower())
        account = (self._base_url, self._bearer)
        previous = self._quota_answers.get(account)
        self._quota_answers[account] = (self._model, wording)
        return previous is not None and previous[0] != self._model and previous[1] == wording

    def _remember_failure(self, error: Exception, account_spent: bool = False) -> None:
        """Tell later runs (``route_health``) that the current model failed a call with ``error``;
        ``account_spent``: the failure spent its whole account."""
        seconds = AgentSettings().llm_route_memory_seconds
        if seconds <= 0:
            return
        if _is_quota_exhausted(error) or _asks_long_wait(error):
            named = _named_reset_seconds(error)
            # A Retry-After header alone is kept no longer than the memory's own time.
            until = (min(named, _MAX_QUOTA_MEMORY_SECONDS) if named is not None
                     else min(_quota_reset_seconds(error) or seconds, seconds))
            route_health.mark_spent(self._base_url, self._bearer, self._model, until)
            if account_spent:
                # An account only inferred from a repeated answer gets the default time, not a reset.
                route_health.mark_spent(self._base_url, self._bearer, None,
                                        until if _is_account_quota_exhausted(error) else min(until, seconds))
        elif _status_code(error) in _TIMEOUT_STATUSES or (
                # "is not available" also words a passing 503.
                _status_code(error) in (400, 403, 404) and _is_model_unavailable(error)):
            route_health.strike_unavailable(self._base_url, self._bearer, self._model, seconds)

    def _remember_success(self) -> None:
        """The current model answered: a mark an earlier run left on it no longer holds."""
        route_health.clear(self._base_url, self._bearer, self._model,
                           account=not has_free_marker(self._model.lower()))

    def _skip_known_down_primary(self) -> None:
        """Before a client's first call: start past a primary that an earlier run found spent or
        down, when the chain has a step after it. A client without a chain (a run pinned to its
        model) always asks its model."""
        if self._route_memory_read:
            return
        self._route_memory_read = True
        if self._on_fallback or not self._has_fallback():
            return
        known = route_health.known_down(self._base_url, self._bearer, self._model,
                                        account=not has_free_marker(self._model.lower()))
        if known:
            self._usage.model_hops.append({"model": self._model, "reason": f"skipped_known_{known}",
                                           "from_api_call": self._usage.api_calls + 1})
            logger.warning("Model %s is skipped: an earlier run found it %s", self._model,
                           "spent" if known == route_health.QUOTA else "unavailable")
            self._activate_fallback(UpstreamLLMError(f"skipped: known {known}"), known=known)

    def _stream_chunks(self, kwargs: dict[str, Any]):
        """Send ``kwargs`` as a streamed request and yield its chunks, under the run's deadline."""
        kwargs = {**kwargs, "stream": True,
                  # Without it, OpenAI sends no usage on a stream and the call escapes the cost cap.
                  "stream_options": {"include_usage": True}}
        with _guarded_request():  # returns once the response headers are in
            stream = self._client.chat.completions.create(**kwargs)
        try:
            # No data for as long as the SDK would wait on a silent socket: keep-alive lines do not count.
            yield from _idle_limited(_guarded(stream, stream), stream, kwargs.get("timeout") or self._timeout)
        finally:
            # Release the HTTP connection even when reading raised.
            close = getattr(stream, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    def _check_whole(self, reply: _StreamedReply, attempt: int, started: float) -> None:
        """Raise :class:`_IncompleteReply` when a stream that ended without a finish_reason may be cut.

        A proxy may cut a stream mid-answer, but some gateways and local servers never
        send a finish_reason, so a reply whose every call is whole (named, arguments a JSON
        object) is still a turn; text alone cannot be told from a cut and is retried, then
        taken on this endpoint's last attempt. A partial call is never taken."""
        if reply.finish_reason is not None:
            return
        if _streamed_calls_are_whole(reply.calls):
            logger.info("Stream ended without a finish_reason; its %d whole tool call(s) are the turn",
                        len(reply.calls))
        elif reply.calls or not reply.text or not (
                attempt >= self._max_retries or _stop_retrying_transport(
                    _IncompleteReply(), attempt, self._has_fallback(), time.monotonic() - started)):
            raise _IncompleteReply("the stream ended before its finish_reason")
        else:
            logger.warning("Stream ended without a finish_reason on the last of %d attempts; "
                           "its text is taken as the reply (it may be cut short)", attempt + 1)

    def _streams_internally(self) -> bool:
        """Whether ``chat()`` reads its reply as a stream: on every route but a vendor's own API.

        A gateway or a self-hosted server may sit behind a proxy that answers 524 when no
        byte arrives for about 125 s (Cloudflare), and a reply that takes longer than the
        SDK read timeout to write fails too; a stream sends bytes from the first token."""
        return self._route_kind(self._base_url) != "vendor"

    def _activate_fallback(self, error: Exception, past_endpoint: str | None = None,
                           known: str | None = None) -> bool:
        """Switch to the configured fallback endpoint, if any.

        ``past_endpoint``: skip the chain entries on this base URL. A rejected
        key is rejected for every model behind it, so only another endpoint
        (with its own credentials) can serve the call.

        ``known``: the current model was not asked, because an earlier run
        found it in this state (``route_health``); nothing new is learned.

        Returns True when the switch happened (caller should retry the
        call), False when no fallback is configured or it is already
        active (caller should raise).
        """
        deadline = current_deadline()
        reason = deadline.stop_reason() if deadline is not None else ""
        if reason:
            # The run ends, so no call would reach the fallback. A rejected
            # server key that would have moved on is the run's stop, not the
            # user's key; any other error stays the provider's.
            if _is_auth_error(error) and self._has_fallback():
                raise deadline.reached(reason)
            return False
        account_spent = known is None and (_is_account_quota_exhausted(error)
                                           or self._repeats_quota_answer(error))
        if known is None:
            self._remember_failure(error, account_spent)
        if past_endpoint is not None:
            while (self._fallback_step < len(self._fallback_chain)
                   and self._fallback_chain[self._fallback_step][0] == past_endpoint):
                self._fallback_step += 1
        # A spent plan refuses every billed model on its account; a ``:free`` id may still serve.
        if account_spent:
            self._spent_accounts.add((self._base_url, self._bearer))
        while self._fallback_step < len(self._fallback_chain):
            url, token, skipped = self._fallback_chain[self._fallback_step]
            free = has_free_marker(skipped.lower())
            if (url, token or "fallback") in self._spent_accounts and not free:
                reason = "skipped_same_gateway_quota"
            elif self._fallback_step == len(self._fallback_chain) - 1:
                break  # the last resort is always asked
            else:
                state = route_health.known_down(url, token or "fallback", skipped, account=not free)
                if state is None:
                    break
                reason = f"skipped_known_{state}"
            self._usage.model_hops.append({"model": skipped, "reason": reason,
                                           "from_api_call": self._usage.api_calls + 1})
            self._fallback_step += 1
        if self._fallback_step >= len(self._fallback_chain):
            return False
        base_url, token, fb_model = self._fallback_chain[self._fallback_step]
        self._fallback_step += 1
        client_kwargs: dict[str, Any] = {
            "api_key": "fallback",
            "base_url": base_url,
            "timeout": _DEFAULT_SDK_TIMEOUT_SECONDS,
            "max_retries": 0,
        }
        headers = _session_headers(base_url, self._prompt_cache_key)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        if headers:
            client_kwargs["default_headers"] = headers
        logger.warning(
            "Model %s failed (%s) — switching to fallback %d/%d: %s",
            self._model, self._redacted(error), self._fallback_step,
            len(self._fallback_chain), fb_model,
        )
        self._client = openai_client(**client_kwargs)
        _guard_requests(self._client)
        self._timeout = _DEFAULT_SDK_TIMEOUT_SECONDS
        self._base_url = base_url
        self._bearer = token or "fallback"
        self._model = fb_model
        # Why we fell back — lets the runner/UI say "free daily quota exhausted"
        # instead of a generic "primary unavailable" (the daily quota is the
        # common cause on the free tier).
        self.fallback_reason = (
            "quota_exhausted" if (known == route_health.QUOTA or _is_quota_exhausted(error)
                                  or _asks_long_wait(error))
            else "key_rejected" if past_endpoint is not None
            else "unavailable"
        )
        route_kind = self._route_kind(base_url)
        self._usage.reprice(fb_model, route_kind == "vendor", base_url, self.fallback_reason, route_kind=route_kind,
                            seconds=round(time.monotonic() - self._call_started, 1))
        self._on_fallback = True
        return True

    @property
    def model(self) -> str:
        return self._model

    @property
    def usage(self) -> UsageTracker:
        return self._usage

    @usage.setter
    def usage(self, value: UsageTracker) -> None:
        self._usage = value

    @property
    def planning_model(self) -> str | None:
        env = AgentSettings().llm_planning_model
        if env:
            return None if env.lower() == "primary" else env
        if any(tier in self._model.lower() for tier in ("mini", "nano", "luna")):
            return None  # already on a cheap tier
        # Self-hosted / free-local models (ollama gateways) and the keyless
        # route (not in its catalog): the OpenAI cheap sibling doesn't exist
        # there — a cheap-sibling override just burns two failing round-trips
        # per gap analysis before the primary-model retry kicks in.
        if self._free_route or is_free_local_model(self._model.lower()):
            return None
        return load_model_catalog().planning_model("openai") or self.PLANNING_MODEL

    def chat(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        *,
        force_tool: str | None = None,
        model_override: str | None = None,
        cache_messages: bool = False,
    ) -> dict[str, Any]:
        """Send a message with tools. Retries on transient errors."""
        last_error = None
        self._call_started = time.monotonic()
        if not model_override:
            self._skip_known_down_primary()
        effective_model = model_override or self._model
        if force_tool and effective_model in self._auto_tool_choice_models:
            return self._chat_forced_via_auto(system, messages, tools, force_tool, model_override)
        api_messages = _openai_messages_to_api(system, messages)
        openai_tools = _anthropic_tools_to_openai(tools) if tools else None

        for attempt in range(self._max_retries + 1):
            options = _request_options(self._timeout)
            started = time.monotonic()
            try:
                # Newer models (GPT-5+, o3+) use max_completion_tokens
                # instead of max_tokens
                tok_key = _openai_max_tokens_key(effective_model)
                kwargs: dict[str, Any] = {
                    "model": effective_model,
                    tok_key: self._request_max_tokens(model_override),
                    "messages": api_messages,
                    **options,
                }
                # Per-model sampling. Empty for every model not in the
                # registry, so the request is unchanged for those. Keyed on
                # the model actually being called, which on a planning turn
                # is the cheap override, not self._model.
                kwargs.update(sampling_kwargs(effective_model))
                kwargs.update(self._effort_kwargs(model_override))
                self._add_cache_key(kwargs)
                if openai_tools:
                    kwargs["tools"] = openai_tools
                    if force_tool:
                        kwargs["tool_choice"] = {
                            "type": "function",
                            "function": {"name": force_tool},
                        }
                    # gpt-5.6 reasoning models can't combine tools + reasoning
                    # on chat/completions — disable reasoning so tools work.
                    if _needs_reasoning_none_for_tools(
                            effective_model, self._base_url):
                        kwargs["reasoning_effort"] = reasoning_effort_for_tools(
                            effective_model
                        )

                if self._streams_internally():
                    reply = _StreamedReply()
                    for chunk in self._stream_chunks(kwargs):
                        if not model_override:
                            self._usage.set_served_model(getattr(chunk, "model", None))
                        reply.add(chunk)
                    self._record_usage(reply.usage, api_messages, reply.text, reply.arguments,
                                       model=model_override)
                    self._usage.record_reasoning(reply.reasoning_chars)
                    self._check_whole(reply, attempt, started)
                    if not model_override:
                        self._remember_success()
                    return reply.result(tools)

                with _guarded_request():
                    response = self._client.chat.completions.create(**kwargs)

                # Track usage + the actual served model (audit signal:
                # the requested model name may be aliased server-side).
                # Planning calls on the cheap override model are excluded
                # from served-model tracking — otherwise every run logs a
                # spurious "served model changed mid-run" warning when the
                # primary call follows a planning call.
                # Before anything reads ``choices``: a reply without one still
                # spent the tokens its usage reports.
                reply = response.choices[0].message if response.choices else None
                self._record_usage(
                    response.usage, api_messages, _reply_text(getattr(reply, "content", None)) or "",
                    "".join(call.function.arguments or ""
                            for call in getattr(reply, "tool_calls", None) or []),
                    model=model_override,
                )
                self._usage.record_reasoning(_reasoning_chars(reply))
                if not model_override:
                    self._usage.set_served_model(getattr(response, "model", None))
                if not response.choices:
                    # A gateway's answer to an upstream failure: HTTP 200, an error object, no choices.
                    error = (response.model_extra or {}).get("error")
                    raise _IncompleteReply("the endpoint answered with no choices" + (
                        f": {redact_text(str(error), env_style=False, secrets=self._secrets)[0][:500]}"
                        if error else ""))

                if not model_override:
                    self._remember_success()
                return _openai_response_to_common(response, tools)

            except Exception as e:
                _raise_if_deadline(e)
                last_error = self._redacted(e)
                # A daily-quota exhaustion (Command Code: "used all 100 free
                # requests for today") cannot recover inside the retry window;
                # 5 retries just burn ~15-40s of backoff per call. Skip straight
                # to the fallback check below instead.
                if self._is_spent(e):
                    logger.warning(
                        "OpenAI API call hit a daily quota limit — not retrying: %s",
                        last_error[:200],
                    )
                elif (attempt < self._max_retries and _is_retryable(e)
                      and not _stop_retrying_transport(
                          e, attempt, self._has_fallback(), time.monotonic() - started)):
                    backoff = _backoff_seconds(e, attempt)
                    logger.warning(
                        "OpenAI API call failed (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1, self._max_retries + 1, backoff, last_error,
                    )
                    _sleep_before_retry(backoff)
                    continue
                # A failed model_override call leaves the primary as it is: its
                # caller retries on the primary, which falls back if it must.
                if _is_auth_error(e):
                    # Only the server-paid tiers have a fallback: there a rejected
                    # key is the server's (e.g. an expired free-tier token), and
                    # another endpoint can still serve the run. A user's own key
                    # has no fallback and fails here, loudly.
                    if not model_override and self._activate_fallback(
                            e, past_endpoint=self._base_url):
                        return self.chat(
                            system, messages, tools,
                            force_tool=force_tool, model_override=model_override,
                        )
                    raise InvalidApiKeyError(f"OpenAI API rejected the key: {last_error}") from None
                if force_tool and _rejects_forced_tool_choice(e):
                    # Without this the planning callers took the refusal as "no checklist",
                    # "no ledger", "no generator choice", and the run card said nothing.
                    logger.warning(_FORCED_TOOL_REFUSED, effective_model, force_tool, last_error[:200])
                    self._auto_tool_choice_models |= {effective_model}
                    return self._chat_forced_via_auto(system, messages, tools, force_tool, model_override)
                if _is_tools_unsupported_error(e):
                    raise RequestRejectedError(_tools_unsupported_message(effective_model)) from None
                if (not model_override
                        and (_is_retryable(e) or _is_model_unavailable(e) or _is_quota_exhausted(e))
                        and self._activate_fallback(e)):
                    return self.chat(
                        system, messages, tools,
                        force_tool=force_tool, model_override=model_override,
                    )
                if self._learn_output_limit(e, model_override):
                    return self.chat(system, messages, tools, force_tool=force_tool, model_override=model_override)
                raise _call_failed(f"OpenAI API call failed: {last_error}", e) from None

        raise UpstreamLLMError(f"OpenAI API call failed after {self._max_retries + 1} attempts: {last_error}") from None

    def _chat_forced_via_auto(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        force_tool: str,
        model_override: str | None,
    ) -> dict[str, Any]:
        """A forced call on a model that refuses a ``tool_choice`` naming a tool.

        As :meth:`ClaudeLLMClient._chat_forced_via_auto`: no ``tool_choice`` (``auto``) and
        an instruction naming the tool at the end of the last user turn, asked once more if
        the reply skipped it. A reply in prose still reaches the callers' text fallbacks."""
        instruction = f"Respond by calling the `{force_tool}` tool. Do not answer in plain text."
        result: dict[str, Any] = {}
        for text in (instruction, instruction + " Your previous reply did not call it."):
            result = self.chat(system, _with_trailing_instruction(messages, text), tools,
                               model_override=model_override)
            if result["stop_reason"] == "refusal" or any(
                    getattr(b, "type", None) == "tool_use" and getattr(b, "name", None) == force_tool
                    for b in result["content"]):
                break
            logger.info("Model answered without calling %s under tool_choice=auto", force_tool)
        return result

    def chat_stream(
        self,
        system: str,
        messages: list[dict],
        tools: list[dict],
        *,
        shown_text: "_StreamedText | None" = None,
    ):
        """Stream a message with tools, yielding events.

        ``shown_text`` is the text this call already streamed before a switch
        to the fallback endpoint, which must not be streamed again."""
        last_error = None
        self._call_started = time.monotonic()
        self._skip_known_down_primary()
        api_messages = _openai_messages_to_api(system, messages)
        openai_tools = _anthropic_tools_to_openai(tools) if tools else None
        shown = shown_text or _StreamedText()

        for attempt in range(self._max_retries + 1):
            options = _request_options(self._timeout)
            started = time.monotonic()
            shown.start_attempt()
            try:
                tok_key = _openai_max_tokens_key(self._model)
                kwargs: dict[str, Any] = {
                    "model": self._model,
                    tok_key: self._request_max_tokens(None),
                    "messages": api_messages,
                    **options,
                }
                # Per-model sampling; empty for models not in the registry.
                kwargs.update(sampling_kwargs(self._model))
                kwargs.update(self._effort_kwargs(None))
                self._add_cache_key(kwargs)
                if openai_tools:
                    kwargs["tools"] = openai_tools
                    # gpt-5.6 reasoning models can't combine tools + reasoning
                    # on chat/completions — disable reasoning so tools work.
                    if _needs_reasoning_none_for_tools(
                            self._model, self._base_url):
                        kwargs["reasoning_effort"] = reasoning_effort_for_tools(
                            self._model
                        )

                reply = _StreamedReply()
                # Closed at once when the caller stops reading this generator, not when it is collected.
                with contextlib.closing(self._stream_chunks(kwargs)) as chunks:
                    for chunk in chunks:
                        # The served model name appears on every chunk in a stream.
                        self._usage.set_served_model(getattr(chunk, "model", None))
                        text = reply.add(chunk)
                        visible = shown.delta(text) if text else ""
                        if visible:
                            yield {"type": "text_delta", "text": visible}

                self._record_usage(reply.usage, api_messages, reply.text, reply.arguments)
                self._usage.record_reasoning(reply.reasoning_chars)
                self._check_whole(reply, attempt, started)
                self._remember_success()
                yield {"type": "message_done", **reply.result(tools)}
                return  # Success — exit retry loop

            except Exception as e:
                _raise_if_deadline(e)
                last_error = self._redacted(e)
                # Daily-quota exhaustion won't recover within the retry window —
                # skip the backoff and go straight to the fallback check below.
                if self._is_spent(e):
                    logger.warning(
                        "OpenAI stream hit a daily quota limit — not retrying: %s",
                        last_error[:200],
                    )
                elif (attempt < self._max_retries and _is_retryable(e)
                      and not _stop_retrying_transport(
                          e, attempt, self._has_fallback(), time.monotonic() - started)):
                    backoff = _backoff_seconds(e, attempt)
                    logger.warning("OpenAI stream failed (attempt %d), retrying: %s", attempt + 1, last_error)
                    _sleep_before_retry(backoff)
                    continue
                if _is_auth_error(e):
                    # As in chat(): a server-paid key falls back, a user's key fails.
                    if self._activate_fallback(e, past_endpoint=self._base_url):
                        yield from self.chat_stream(system, messages, tools, shown_text=shown)
                        return
                    raise InvalidApiKeyError(f"OpenAI API rejected the key: {last_error}") from None
                if _is_tools_unsupported_error(e):
                    raise RequestRejectedError(_tools_unsupported_message(self._model)) from None
                if ((_is_retryable(e) or _is_model_unavailable(e) or _is_quota_exhausted(e))
                        and self._activate_fallback(e)):
                    # Re-stream from the top on the fallback endpoint, without
                    # streaming again what was already shown (as a retry above).
                    yield from self.chat_stream(system, messages, tools, shown_text=shown)
                    return
                if self._learn_output_limit(e, None):
                    yield from self.chat_stream(system, messages, tools, shown_text=shown)
                    return
                if _context_overflow(e):
                    raise ContextWindowExceeded(f"OpenAI API streaming failed: {last_error}") from None
                raise UpstreamLLMError(f"OpenAI API streaming failed: {last_error}") from None

        raise UpstreamLLMError(f"OpenAI streaming failed after {self._max_retries + 1} attempts: {last_error}") from None


# ======================================================================
# Mistral provider
# ======================================================================

class MistralProvider(OpenAIProvider):
    """
    Mistral provider via Mistral's OpenAI-compatible API.

    Mistral exposes an OpenAI-compatible Chat Completions endpoint at
    ``https://api.mistral.ai/v1`` that speaks the same ``tools`` /
    ``tool_calls`` / ``tool_choice`` function-calling protocol the
    orchestrator's ReAct loop relies on. We therefore reuse the entire
    ``OpenAIProvider`` request/response machinery (tool translation,
    streaming accumulation, usage tracking) and only override the
    defaults and the base-URL resolution — no separate ``mistralai``
    dependency is required.

    Mistral uses standard ``temperature`` + ``max_tokens`` parameters,
    so it goes through the normal (non-gpt-5) parameter branch:
    ``_openai_max_tokens_key`` returns ``max_tokens`` for Mistral model
    names because none of them contain ``gpt-5`` / ``o1`` / ``o3`` /
    ``o4``.

    Args:
        api_key: Mistral API key (or set ``MISTRAL_API_KEY`` env var).
        model: Model identifier (default: ``mistral-large-latest``).
        max_tokens: Maximum output tokens per response.
        base_url: Custom API base URL (defaults to the Mistral endpoint;
            falls back to ``MISTRAL_BASE_URL`` if set).
    """

    DEFAULT_MODEL = "mistral-large-latest"
    DEFAULT_MAX_TOKENS = DEFAULT_MAX_OUTPUT_TOKENS
    # Planning model when the catalog marks none.
    PLANNING_MODEL = "mistral-small-latest"
    _PAID_VENDOR = True
    DEFAULT_BASE_URL = "https://api.mistral.ai/v1"

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        max_tokens: int | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ):
        # Resolve the base URL here so the inherited OpenAI client is
        # pointed at Mistral. Precedence: explicit arg → MISTRAL_BASE_URL
        # env → the Mistral default endpoint. We never fall back to
        # OPENAI_BASE_URL for a Mistral client.
        resolved_base = (
            base_url
            or os.environ.get("MISTRAL_BASE_URL")
            or self.DEFAULT_BASE_URL
        )
        super().__init__(
            api_key=api_key,
            model=model,
            max_tokens=max_tokens,
            base_url=resolved_base,
            timeout=timeout,
            max_retries=max_retries,
        )

    @property
    def planning_model(self) -> str | None:
        env = AgentSettings().llm_planning_model
        if env:
            return None if env.lower() == "primary" else env
        if "small" in self._model.lower():
            return None  # already on a cheap tier
        return load_model_catalog().planning_model("mistral") or self.PLANNING_MODEL


# ======================================================================
# Nebius Token Factory provider
# ======================================================================

class NebiusProvider(OpenAIProvider):
    """
    Nebius Token Factory provider via its OpenAI-compatible API.

    Nebius Token Factory (formerly Nebius AI Studio — ``docs.nebius.com/studio``
    now redirects to ``docs.tokenfactory.nebius.com``) serves open-weight models
    behind an OpenAI-compatible Chat Completions endpoint at
    ``https://api.tokenfactory.nebius.com/v1/``, and documents the same
    ``tools`` / ``tool_calls`` / ``tool_choice`` function-calling protocol the
    orchestrator's ReAct loop depends on. We therefore reuse the whole
    ``OpenAIProvider`` request/response machinery (tool translation, streaming
    accumulation, usage tracking) and only override the defaults and the
    base-URL resolution — no extra SDK dependency.

    The base URL is FIXED here rather than accepted from the request: a
    client-supplied endpoint is an SSRF surface and is gated behind
    ``BESSER_LLM_ALLOW_CUSTOM_BASE_URL`` (off by default). A server operator
    may still repoint the provider with ``NEBIUS_BASE_URL`` — server env, never
    request data — exactly as ``MISTRAL_BASE_URL`` works for Mistral.

    Nebius model ids are vendor-namespaced (``Qwen/Qwen3-30B-A3B-Instruct-2507``)
    and contain none of ``gpt-5`` / ``o1`` / ``o3`` / ``o4``, so
    ``_openai_max_tokens_key`` returns plain ``max_tokens`` and
    ``_needs_reasoning_none_for_tools`` never fires (the host is not
    ``api.openai.com``) — both correct for this endpoint.

    Args:
        api_key: Nebius Token Factory API key (or set ``NEBIUS_API_KEY``).
        model: Model identifier (default: ``Qwen/Qwen3-30B-A3B-Instruct-2507``).
        max_tokens: Maximum output tokens per response.
        base_url: Override endpoint (falls back to ``NEBIUS_BASE_URL``, then
            the Nebius default).
    """

    DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
    DEFAULT_MAX_TOKENS = DEFAULT_MAX_OUTPUT_TOKENS
    # No cheap sibling: the default is already a small-activation MoE
    # (3B active of 30B), so routing planning calls elsewhere buys nothing
    # and a wrong id costs two failing round-trips per gap analysis.
    PLANNING_MODEL = None
    _PAID_VENDOR = True
    DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        max_tokens: int | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
    ):
        # Precedence: explicit arg → NEBIUS_BASE_URL env → the Nebius
        # default. We never fall back to OPENAI_BASE_URL for a Nebius
        # client (the inherited constructor would otherwise do so).
        resolved_base = (
            base_url
            or os.environ.get("NEBIUS_BASE_URL")
            or self.DEFAULT_BASE_URL
        )
        super().__init__(
            api_key=api_key,
            model=model,
            max_tokens=max_tokens,
            base_url=resolved_base,
            timeout=timeout,
            max_retries=max_retries,
        )

    @property
    def planning_model(self) -> str | None:
        env = AgentSettings().llm_planning_model
        if env:
            return None if env.lower() == "primary" else env
        # None => use the primary model. Inheriting OpenAIProvider's
        # ``gpt-6-luna`` would send an id Nebius does not serve.
        return self.PLANNING_MODEL


# ======================================================================
# Provider defaults (single source — the web runner and the config
# endpoint import this instead of keeping their own copies in sync)
# ======================================================================

DEFAULT_MODELS: dict[str, str] = {
    "anthropic": ClaudeLLMClient.DEFAULT_MODEL,
    "openai": OpenAIProvider.DEFAULT_MODEL,
    "mistral": MistralProvider.DEFAULT_MODEL,
    "nebius": NebiusProvider.DEFAULT_MODEL,
}


def default_model(provider: str) -> str | None:
    """The model a run uses when the request names none.

    The model catalog's ``"default": true`` entry for the provider wins, so a
    deployment changes a default by config; DEFAULT_MODELS is the fallback.
    """
    return load_model_catalog().flagged_default(provider) or DEFAULT_MODELS.get(provider)


# ======================================================================
# OpenAI API key resolution
# ======================================================================

def _resolve_openai_api_key(
    api_key: str | None = None,
    config: dict | None = None,
) -> str:
    if api_key:
        return api_key
    if config:
        for key in ("api_key", "openai_api_key", "OPENAI_API_KEY"):
            if config.get(key):
                return config[key]
    for env_var in ("OPENAI_API_KEY",):
        value = os.environ.get(env_var)
        if value:
            return value
    raise InvalidApiKeyError(
        "No OpenAI API key found. Set OPENAI_API_KEY or pass api_key explicitly."
    )


def _resolve_mistral_api_key(
    api_key: str | None = None,
    config: dict | None = None,
) -> str:
    if api_key:
        return api_key
    if config:
        for key in ("api_key", "mistral_api_key", "MISTRAL_API_KEY"):
            if config.get(key):
                return config[key]
    for env_var in ("MISTRAL_API_KEY",):
        value = os.environ.get(env_var)
        if value:
            return value
    raise InvalidApiKeyError(
        "No Mistral API key found. Set MISTRAL_API_KEY or pass api_key explicitly."
    )


def _resolve_nebius_api_key(
    api_key: str | None = None,
    config: dict | None = None,
) -> str:
    if api_key:
        return api_key
    if config:
        for key in ("api_key", "nebius_api_key", "NEBIUS_API_KEY"):
            if config.get(key):
                return config[key]
    for env_var in ("NEBIUS_API_KEY",):
        value = os.environ.get(env_var)
        if value:
            return value
    raise InvalidApiKeyError(
        "No Nebius API key found. Set NEBIUS_API_KEY or pass api_key explicitly."
    )


# ======================================================================
# Free tier (hosted open-weight model, no user key)
# ======================================================================
#
# The platform can offer a keyless "free" tier backed by a self-hosted
# open-weight model behind an OpenAI-compatible endpoint (e.g. Ollama). The
# endpoint URL, bearer token, and model are read from SERVER env only — they
# are never accepted from the request, so the token stays server-side and a
# client cannot point the free tier at an arbitrary host or model.

FREE_TIER_PROVIDER = "free"

# Server-sponsored premium tier (e.g. the Command Code Provider endpoint):
# like the free tier, endpoint + token live in SERVER env and never come
# from the request — but the model MAY be chosen per request from the
# aggregator's catalog (curated by us, paid from the org's credits).
SPONSORED_PROVIDER = "sponsored"


def sponsored_tier_model(settings: AgentSettings | None = None) -> str:
    """Default model for the sponsored tier (from server env), or ``""``."""
    return (settings or AgentSettings()).sponsored_llm_model.strip()


def sponsored_tier_available() -> bool:
    """True when the server is configured with the sponsored (demo) tier."""
    settings = AgentSettings()
    return bool(
        settings.sponsored_llm_base_url.strip()
        and settings.sponsored_llm_token.get_secret_value().strip()
        and sponsored_tier_model(settings)
    )


def _resolve_sponsored_tier_config() -> tuple[str, str, str]:
    """Return ``(base_url, token, default_model)`` for the sponsored tier."""
    settings = AgentSettings()
    base_url = settings.sponsored_llm_base_url.strip()
    token = settings.sponsored_llm_token.get_secret_value().strip()
    if not base_url or not token:
        raise ValueError(
            "The sponsored tier is not available on this server "
            "(BESSER_SPONSORED_LLM_BASE_URL / BESSER_SPONSORED_LLM_TOKEN "
            "are unset)."
        )
    return base_url, token, sponsored_tier_model(settings)


def free_tier_model(settings: AgentSettings | None = None) -> str:
    """The model served by the free tier (from server env), or ``""``."""
    return (settings or AgentSettings()).free_llm_model.strip()


def free_tier_available() -> bool:
    """True when the server is configured to offer the keyless free tier."""
    settings = AgentSettings()
    return bool(
        settings.free_llm_base_url.strip()
        and free_tier_model(settings)
    )


def _resolve_free_tier_config(settings: AgentSettings | None = None) -> tuple[str, str, str]:
    """Return ``(base_url, token, model)`` for the free tier from server env.

    Raises ``ValueError`` if the free tier is not configured, so a run started
    against an unconfigured server fails fast with a clear message rather than
    silently falling back to a paid provider.
    """
    settings = settings or AgentSettings()
    base_url = settings.free_llm_base_url.strip()
    model = free_tier_model(settings)
    if not base_url or not model:
        raise ValueError(
            "The free tier is not available on this server "
            "(BESSER_FREE_LLM_BASE_URL / BESSER_FREE_LLM_MODEL are unset)."
        )
    token = settings.free_llm_token.get_secret_value().strip()
    return base_url, token, model


def _resolve_free_fallback_config(settings: AgentSettings | None = None) -> tuple[str, str, str] | None:
    """Return ``(base_url, token, model)`` for the keyless-tier fallback
    endpoint, or ``None`` when no fallback is configured.

    The fallback absorbs upstream outages of the primary keyless model
    (e.g. an aggregator's free pool shedding requests with 429/5xx for
    longer than the retry budget): after the primary's retries exhaust,
    the provider switches to this endpoint for the rest of the run.
    Typically points at a self-hosted qwen endpoint.
    """
    settings = settings or AgentSettings()
    base_url = settings.free_llm_fallback_base_url.strip()
    model = settings.free_llm_fallback_model.strip()
    if not base_url or not model:
        return None
    token = settings.free_llm_fallback_token.get_secret_value().strip()
    return base_url, token, model


def free_fallback_model(settings: AgentSettings | None = None) -> str:
    """The model served by the keyless-tier fallback endpoint, or ``""``."""
    config = _resolve_free_fallback_config(settings)
    return config[2] if config else ""


def _resolve_free_fallback_chain(chosen: str) -> list[tuple[str, str, str]]:
    """Ordered keyless-tier fallback chain for a run pinned to ``chosen``.

    Order is deliberate: CLOUD alternatives first, the self-hosted endpoint
    LAST.

        1. every ``BESSER_FREE_LLM_ALT_MODELS`` entry, on the PRIMARY endpoint
           and token — the primary's usual failure is its daily request
           quota, and another model on that endpoint has its own
        2. every ``BESSER_FREE_LLM_SECONDARY_MODELS`` entry, on the second
           cloud endpoint and its own token
        3. ``BESSER_FREE_LLM_FALLBACK_*`` — typically a self-hosted Ollama
           server with limited capacity (one request at a time, slow cold
           loads). A true last resort, not a peer.

    ``chosen`` is skipped wherever it appears: a run already pinned to a model
    must never "fall back" to the model it is already using.
    """
    settings = AgentSettings()
    chain: list[tuple[str, str, str]] = []
    try:
        primary_base_url, primary_token, _ = _resolve_free_tier_config(settings)
    except ValueError:
        primary_base_url, primary_token = "", ""
    if primary_base_url:
        for alt in free_alt_models(settings):
            if alt and alt != chosen:
                chain.append((primary_base_url, primary_token, alt))
    secondary = _resolve_free_secondary_config(settings)
    if secondary:
        base_url, token, models = secondary
        chain.extend((base_url, token, m) for m in models if m != chosen)
    self_hosted = _resolve_free_fallback_config(settings)
    if self_hosted and self_hosted[2] != chosen:
        chain.append(self_hosted)
    return chain


def _free_cloud_routes() -> tuple[str, ...]:
    """The keyless tier's cloud endpoints (primary and secondary), which the server pays a gateway for.

    The self-hosted ``BESSER_FREE_LLM_FALLBACK_*`` endpoint is left out: it is
    the server's own hardware, so its models keep the self-hosted pricing.
    """
    settings = AgentSettings()
    secondary = _resolve_free_secondary_config(settings)
    return (settings.free_llm_base_url.strip(), secondary[0] if secondary else "")


def free_pilot_model() -> str:
    """The keyless model a research-study session should default to, or ``""``.

    Read from ``BESSER_PILOT_LLM_MODEL``. Sessions opened with a study link
    (``?study=<label>``, or the older ``?pilot=<label>``) can start on a
    different model without changing what everyone else gets. Server-side so
    that changing it is an env edit, not a frontend release.

    Returns ``""`` when unset (study sessions then get the ordinary default), or when
    the configured id is not one the server actually offers -- advertising a
    default we would refuse to honour is worse than having none.
    """
    settings = AgentSettings()
    model = settings.pilot_llm_model.strip()
    if not model:
        return ""
    offered = {free_tier_model(settings), free_fallback_model(settings),
               *free_alt_models(settings), *free_secondary_models(settings)}
    return model if model in offered else ""


def free_alt_models(settings: AgentSettings | None = None) -> list[str]:
    """Extra keyless models served by the PRIMARY free endpoint, in order.

    Read from ``BESSER_FREE_LLM_ALT_MODELS`` (comma-separated model ids). These
    share the primary endpoint's base URL **and** its token — that pairing is
    why they are a separate list from the fallback, which lives on a DIFFERENT
    host with its own credentials (crossing the two 401s). An id colliding with
    the primary or the fallback model is dropped here and served by its own
    properly-paired branch instead.

    Why this exists: the upstream aggregator meters each free model SEPARATELY,
    per model rather than per account, so an alt model adds capacity when the
    primary's daily quota runs out. Empty by default.
    """
    settings = settings or AgentSettings()
    raw = settings.free_llm_alt_models
    if not raw.strip():
        return []
    # Ids already owned by another endpoint/token pair must not be re-served
    # from the primary's credentials.
    taken = {m for m in (free_tier_model(settings), free_fallback_model(settings)) if m}
    models: list[str] = []
    for part in raw.split(","):
        model = part.strip()
        if model and model not in taken:
            taken.add(model)
            models.append(model)
    return models


def free_alt_choice(requested: str | None) -> str:
    """The alt model ``requested`` names, or ``""`` when it names none.

    Counterpart of ``is_free_fallback_choice`` for the models that share the
    PRIMARY endpoint. Returns the id itself (not a bool) because the caller
    needs the resolved model name — the factory to build the client, the
    runner to label the run card with the model actually serving it.
    """
    req = (requested or "").strip()
    if not req:
        return ""
    return req if req in free_alt_models() else ""


def _resolve_free_secondary_config(
    settings: AgentSettings | None = None,
) -> tuple[str, str, list[str]] | None:
    """Return ``(base_url, token, models)`` for the second keyless endpoint,
    or ``None`` when it is not configured.

    A cloud endpoint with its own credentials (e.g. a Mistral deployment),
    tried after the primary's alt models and before the self-hosted
    fallback. An id already served by the primary, an alt or the fallback is
    dropped, so each id has exactly one endpoint+token pair.
    """
    settings = settings or AgentSettings()
    base_url = settings.free_llm_secondary_base_url.strip()
    if not base_url:
        return None
    taken = {m for m in (free_tier_model(settings), free_fallback_model(settings)) if m}
    taken.update(free_alt_models(settings))
    models: list[str] = []
    for part in settings.free_llm_secondary_models.split(","):
        model = part.strip()
        if model and model not in taken:
            taken.add(model)
            models.append(model)
    if not models:
        return None
    token = settings.free_llm_secondary_token.get_secret_value().strip()
    return base_url, token, models


def free_secondary_models(settings: AgentSettings | None = None) -> list[str]:
    """Models served by the second keyless endpoint, in order (may be empty)."""
    config = _resolve_free_secondary_config(settings)
    return config[2] if config else []


def free_secondary_choice(requested: str | None) -> str:
    """The second-endpoint model ``requested`` names, or ``""`` (see ``free_alt_choice``)."""
    req = (requested or "").strip()
    if not req:
        return ""
    return req if req in free_secondary_models() else ""


def free_tier_model_ids(settings: AgentSettings | None = None) -> list[str]:
    """The free-tier models ``/spec-driven/config`` offers, in preference order: the primary,
    the alt models, the secondary endpoint's and the fallback's. Empty when the tier is off."""
    settings = settings or AgentSettings()
    if not (settings.free_llm_base_url.strip() and free_tier_model(settings)):
        return []
    ids = [free_tier_model(settings), *free_alt_models(settings), *free_secondary_models(settings),
           free_fallback_model(settings)]
    return list(dict.fromkeys(m for m in ids if m))


def public_model_id(provider: str, model: str | None) -> str | None:
    """The spelling under which the server already shows ``model`` for ``provider``, or None.

    Shown means listed for the provider in the model catalog's key dialog, or, on the keyless
    tiers, a free-tier choice of ``/spec-driven/config``. A served spelling of a listed model
    (``vendor/m:free`` for ``m``) maps to the listed one.
    """
    if not model:
        return None
    entry = load_model_catalog().providers.get(provider) or {}
    ids = [m["id"] for m in entry.get("models", ())]
    if provider in (FREE_TIER_PROVIDER, SPONSORED_PROVIDER):
        ids += free_tier_model_ids()
    if model in ids:
        return model
    wanted = _normalize_model_id(model)
    return next((m for m in ids if _normalize_model_id(m) == wanted), None)


def is_free_fallback_choice(requested: str | None) -> bool:
    """True when ``requested`` explicitly names the free tier's fallback model.

    This is the single rule deciding whether a free-tier request is served
    by the fallback endpoint instead of the primary (see the free branch in
    ``create_llm_client``). The allowlist is exactly the server-configured
    models: the primary, any ``free_alt_models()`` on the primary endpoint,
    and, when configured, the fallback. Any other value — including empty —
    is not a fallback choice, and requesting the primary explicitly behaves
    identically to the default. The runner reuses this predicate so the
    start-event model name matches what the factory builds.
    """
    req = (requested or "").strip()
    settings = AgentSettings()
    if not req or req == free_tier_model(settings):
        return False
    return req == free_fallback_model(settings)


# ======================================================================
# Factory
# ======================================================================

def create_llm_client(
    provider: str = "anthropic",
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    env_key_fallback: bool = True,
    **kwargs,
) -> LLMProvider:
    """
    Create an LLM client for the specified provider.

    Args:
        provider: ``"anthropic"`` (default), ``"openai"``, ``"mistral"``,
            ``"nebius"``, ``"free"`` (server-hosted open-weight model;
            needs no user key), or a gateway provider listed in the model
            catalog (e.g. ``"pia"``).
        api_key: API key. If not provided, resolved from environment variables.
            Ignored for the ``"free"`` provider.
        model: Model identifier. Defaults to provider-specific default. For the
            ``"free"`` provider only the server's own allowlist may be chosen
            explicitly: the fallback model (served from the fallback endpoint,
            with no outage fallback of its own) or one of
            ``free_alt_models()`` (served from the primary endpoint with the
            primary's token); any other value is ignored and the client is
            pinned to the server's primary model.
        base_url: Custom API base URL. Ignored for the ``"free"`` provider,
            which reads its endpoint from server env, and for a gateway
            provider of the model catalog, whose endpoint is its ``base_url``.
        env_key_fallback: When ``api_key`` is empty, read the provider's key
            from the environment (``ANTHROPIC_API_KEY`` and the like). The web
            backend passes ``False``: a run that brought no key must never
            spend on the server's own key.
        **kwargs: Additional keyword arguments passed to the provider constructor
            (e.g. ``max_tokens``).

    Returns:
        An ``LLMProvider`` instance.

    Raises:
        ValueError: If the provider is unknown, the API key cannot be resolved,
            or the ``"free"`` provider is selected but not configured.
        ImportError: If the required SDK package is not installed.
    """
    if provider == SPONSORED_PROVIDER:
        # Endpoint + token come from SERVER env (org-paid credits); the
        # model may be chosen per request from the aggregator's catalog,
        # falling back to the server's default.
        sp_base_url, sp_token, sp_default = _resolve_sponsored_tier_config()
        chosen = (model or "").strip() or sp_default
        if not chosen:
            raise ValueError(
                "The sponsored tier has no model configured: set "
                "BESSER_SPONSORED_LLM_MODEL or pass llm_model."
            )
        return OpenAIProvider(
            api_key="sponsored",
            model=chosen,
            base_url=sp_base_url,
            default_headers={"Authorization": f"Bearer {sp_token}"},
            fallback=_resolve_free_fallback_config(),
            server_paid_routes=(sp_base_url,),
            **kwargs,
        )

    if provider == FREE_TIER_PROVIDER:
        # Endpoint, token, and model all come from SERVER env — never from the
        # request. The bearer header is the real gate; the api_key is a
        # placeholder the endpoint ignores. The only client-steerable choice is
        # between the server-configured models, each built against ITS OWN
        # endpoint+token pair:
        #   * the FALLBACK model  -> fallback base URL + fallback token
        #   * a free_alt_models() -> primary base URL + primary token
        #   * a free_secondary_models() -> secondary base URL + secondary token
        # Anything else pins to the primary, so the server's credentials can
        # never be pointed at an arbitrary model or host.
        if is_free_fallback_choice(model):
            fb_base_url, fb_token, fb_model = _resolve_free_fallback_config()
            fb_headers = (
                {"Authorization": f"Bearer {fb_token}"} if fb_token else None
            )
            # fallback=None on purpose: the user explicitly chose the
            # self-hosted model, so an outage surfaces as an honest error —
            # never a silent switch back to the cloud model.
            return OpenAIProvider(
                api_key="free",
                model=fb_model,
                base_url=fb_base_url,
                default_headers=fb_headers,
                fallback=None,
                free_route=True,
                **kwargs,
            )
        free_base_url, token, free_model = _resolve_free_tier_config()
        secondary = free_secondary_choice(model)
        if secondary:
            sec_base_url, sec_token, _ = _resolve_free_secondary_config()
            return OpenAIProvider(
                api_key="free",
                model=secondary,
                base_url=sec_base_url,
                default_headers={"Authorization": f"Bearer {sec_token}"} if sec_token else None,
                # A cloud endpoint like the primary, so it keeps the full chain.
                fallback=_resolve_free_fallback_chain(secondary),
                free_route=True,
                server_paid_routes=_free_cloud_routes(),
                **kwargs,
            )
        # An alt model rides the primary endpoint's credentials unchanged (same
        # base URL, same bearer), which is what makes serving it from the
        # server's token safe. Resolve the primary config FIRST so an
        # unconfigured free tier still fails fast.
        chosen = free_alt_choice(model) or free_model
        headers = {"Authorization": f"Bearer {token}"} if token else None
        return OpenAIProvider(
            api_key="free",
            model=chosen,
            base_url=free_base_url,
            default_headers=headers,
            # Full chain: any OTHER alt model on this endpoint first, then the
            # self-hosted fallback last. An alt sits on the same shared cloud endpoint
            # and sheds requests the same way, so it needs the chain too.
            fallback=_resolve_free_fallback_chain(chosen),
            free_route=True,
            server_paid_routes=_free_cloud_routes(),
            **kwargs,
        )
    if provider in DEFAULT_MODELS:
        if not api_key and not env_key_fallback:
            raise InvalidApiKeyError(f"No API key given for provider {provider!r}.")
        model = model or default_model(provider)
    if provider == "anthropic":
        resolved_key = _resolve_api_key(api_key=api_key)
        resolved_base = _resolve_base_url(base_url=base_url)
        return ClaudeLLMClient(
            api_key=resolved_key, model=model,
            base_url=resolved_base, **kwargs,
        )
    elif provider == "openai":
        resolved_key = _resolve_openai_api_key(api_key=api_key)
        return OpenAIProvider(
            api_key=resolved_key, model=model,
            base_url=base_url, **kwargs,
        )
    elif provider == "mistral":
        resolved_key = _resolve_mistral_api_key(api_key=api_key)
        return MistralProvider(
            api_key=resolved_key, model=model,
            base_url=base_url, **kwargs,
        )
    elif provider == "nebius":
        resolved_key = _resolve_nebius_api_key(api_key=api_key)
        # ``base_url`` is deliberately NOT forwarded: the endpoint is fixed to
        # Nebius (server env may repoint it, a request may not). A request that
        # carries one is already rejected upstream by the runner's SSRF gate
        # unless BESSER_LLM_ALLOW_CUSTOM_BASE_URL is on.
        return NebiusProvider(api_key=resolved_key, model=model, **kwargs)
    gateway_url = load_model_catalog().base_url(provider)
    if gateway_url:
        # A gateway from the deployment's model catalog (e.g. ``pia``): the
        # endpoint is server config, so a request-supplied base_url is ignored.
        if not api_key:
            raise InvalidApiKeyError(f"No API key given for provider {provider!r}.")
        return OpenAIProvider(
            api_key=api_key,
            model=model or load_model_catalog().default_model(provider),
            base_url=gateway_url, server_paid_routes=(gateway_url,), **kwargs,
        )
    raise ValueError(
        f"Unknown provider: {provider!r}. Supported providers: "
        f"'anthropic', 'openai', 'mistral', 'nebius', or a gateway listed "
        f"in the model catalog."
    )
