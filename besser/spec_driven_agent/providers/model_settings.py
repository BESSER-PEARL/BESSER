"""Per-model inference settings for the spec-driven agent.

One table, one lookup. Everything here shapes the *request* we send:
sampling parameters, the output-token ceiling, and model-specific request
quirks. Anything not in the table gets the defaults -- an unknown model must
never be changed by adding a row for a different one.

What deliberately does NOT live here:

* **Context windows / compaction thresholds** -- ``compaction.py``. That is
  not a flat per-model value but a four-source precedence chain (measured
  self-hosted deployment > provider catalog > advertised family window >
  default), and the precedence is the part that makes it correct. Flattening
  it into this table would lose the provenance ordering. Edit the tables in
  ``compaction.py``; this module intentionally keeps no copy.
* **Pricing** -- ``besser.llm.pricing``. Billing, not request shaping.

Why rows are conservative: a wrong row is worse than a missing one. Every
value below cites the vendor's own ``generation_config.json`` or model card,
or a probe recorded in the comment. Sampling defaults we cannot observe are
left alone rather than guessed at.
"""

import re
from dataclasses import dataclass, field, replace

from besser.llm.catalog import load_model_catalog

# Output-token ceiling when neither the caller nor a row below says otherwise.
# Shared by the Claude / OpenAI / Mistral / Nebius providers.
DEFAULT_MAX_OUTPUT_TOKENS = 16384


@dataclass(frozen=True)
class ModelSettings:
    """Per-model request settings. Every field is optional; empty means the
    provider default.

    ``sampling`` holds OpenAI-protocol parameters (``temperature``, ``top_p``)
    that every OpenAI-compatible endpoint accepts by definition.

    ``extra_body`` holds parameters that are NOT in the OpenAI protocol
    (``top_k``, ``min_p``, ``repetition_penalty``). The ``openai`` SDK raises
    ``TypeError`` on these as plain kwargs, so they must ride in ``extra_body``
    -- and only for an endpoint verified to accept them, since an endpoint that
    rejects an unknown body key fails the whole run.
    """

    sampling: dict[str, float] = field(default_factory=dict)
    extra_body: dict[str, float] = field(default_factory=dict)
    max_output_tokens: int | None = None
    # ``reasoning_effort`` value required to make function tools work, or None.
    # Endpoint-gated by the caller -- see ``_needs_reasoning_none_for_tools``.
    reasoning_effort_for_tools: str | None = None
    # The values of ``BESSER_LLM_EFFORT`` the model accepts on a request with tools; none when empty.
    # Documented for the vendor's own API, so the caller applies the endpoint gate.
    efforts: tuple[str, ...] = ()
    # Anthropic only. False where ``tool_choice`` {"type": "tool"/"any"} is a
    # 400, so a forced call must fall back to "auto" plus an instruction.
    forced_tool_choice: bool = True
    # Anthropic only. False where thinking is always on and an explicit
    # ``thinking: {"type": "disabled"}`` is a 400.
    thinking_can_be_disabled: bool = True


# Qwen3 "-2507" releases publish their tuned sampling values in the model repo's
# generation_config.json, which is what the model was evaluated with.
#
# Both rows below are the NON-THINKING variants: each card states the model
# "supports only non-thinking mode and does not generate <think></think> blocks",
# and Instruct-2507 adds that "specifying enable_thinking=False is no longer
# required" (confirmed against Nebius: no <think> tag, no reasoning_content).
# So there is no thinking knob to expose for these models, and none is added.
_QWEN3_30B_A3B_INSTRUCT_2507 = ModelSettings(
    # generation_config.json: temperature 0.7, top_p 0.8, top_k 20.
    # Model card "Best Practices": Temperature=0.7, TopP=0.8, TopK=20, MinP=0.
    # Aider ships the same values for Qwen3.
    #
    # Sent explicitly: a server that reads generation_config (vLLM, Ollama
    # Modelfile) applies them anyway, but an aggregator may substitute OpenAI
    # protocol defaults, and Nebius's effective default cannot be observed
    # from outside (pre-temperature logprobs, nondeterministic FP8 serving).
    sampling={"temperature": 0.7, "top_p": 0.8},
    # Nebius accepts both in extra_body (HTTP 200).
    extra_body={"top_k": 20, "min_p": 0.0},
)

_QWEN3_CODER_30B_A3B = ModelSettings(
    # generation_config.json: temperature 0.7, top_p 0.8, top_k 20,
    # repetition_penalty 1.05. Note this differs from Instruct-2507 above,
    # which recommends min_p=0 and no repetition_penalty -- the reason this
    # is a table and not one global setting.
    #
    # Only the two OpenAI-protocol values are sent. top_k and
    # repetition_penalty are deliberately withheld: this row serves the
    # keyless tier and self-hosted Ollama, and neither endpoint has
    # been verified to tolerate a non-protocol extra_body key. An endpoint
    # that 400s on one would fail every call.
    sampling={"temperature": 0.7, "top_p": 0.8},
)

_GPT_5_6 = ModelSettings(
    # No sampling parameters: OpenAI's reasoning models reject temperature /
    # top_p on chat/completions. The row records that "send nothing" is a
    # decision, so a future global sampling default cannot silently reach
    # gpt-5.6.
    #
    # gpt-5.6 rejects function tools unless reasoning is explicitly disabled;
    # the API answers "Function tools with reasoning_effort are not supported
    # for <model>" and directs you to set reasoning_effort to 'none'. Only
    # true on api.openai.com -- gateways validate the value against their own
    # enum and 400 on "none" -- so the caller applies the host gate.
    reasoning_effort_for_tools="none",
)

_GPT_6_TOOLS_NEED_REASONING_OFF = ModelSettings(
    # Probed on api.openai.com /v1/chat/completions (2026-09-28), sol and luna
    # alike: function tools 400 with the default reasoning and with "low"
    # ("Function tools with reasoning_effort are not supported ... set
    # reasoning_effort to 'none'"), and work with "none". temperature != 1 is
    # a 400 while reasoning is on, so no sampling is sent here either.
    #
    # gpt-6-astra has no row on purpose: it rejects "none" (only low / medium
    # / high / xhigh) AND rejects tools with any reasoning, so it cannot run a
    # tool loop on chat/completions at all. Without a row its tools-400 maps
    # to the actionable "pick a tool-capable model" message.
    reasoning_effort_for_tools="none",
)

# Accepted efforts (checked 2027-01-02). OpenAI, ``reasoning_effort``: the model pages. From gpt-5.4 on,
# /v1/chat/completions refuses function tools with any effort but "none", so those models have none here.
# Mistral, ``reasoning_effort``: docs.mistral.ai/inference/conversations/reasoning. Its small and medium
# models know only "high" and "none"; a "-latest" id counts as the release it served on that day.
_GPT_5_1 = ModelSettings(efforts=("low", "medium", "high"))
_GPT_5_2 = ModelSettings(efforts=("low", "medium", "high", "xhigh"))
_MISTRAL_LARGE_4 = ModelSettings(efforts=("low", "medium", "high"))
_MISTRAL_HIGH_ONLY = ModelSettings(efforts=("high",))

# Anthropic, ``output_config.effort``: platform.claude.com/docs/en/build-with-claude/effort.
# Claude Sonnet 4.5, Haiku 4.5 and older models refuse the parameter.
_ALL_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_CLAUDE = ModelSettings(efforts=_ALL_EFFORTS)
_CLAUDE_4_6 = ModelSettings(efforts=("low", "medium", "high", "max"))
_CLAUDE_OPUS_4_5 = ModelSettings(efforts=("low", "medium", "high"))

# Neither family takes sampling parameters (the Claude client
# sends none to any model), so these record the two request quirks and the efforts.
_CLAUDE_ALWAYS_THINKING = ModelSettings(
    # Fable 5: thinking cannot be disabled; forced tool_choice still accepted.
    thinking_can_be_disabled=False,
    efforts=_ALL_EFFORTS,
)
_CLAUDE_ALWAYS_THINKING_NO_FORCED_TOOL = ModelSettings(
    # Fable 5.1 / 5.2, Mythos 5.1 / 5.2, Opus 5.5 and Sonnet 5.5: thinking
    # cannot be disabled, and tool_choice {"type": "tool"/"any"} is a 400
    # ("not supported for this model").
    thinking_can_be_disabled=False,
    forced_tool_choice=False,
    efforts=_ALL_EFFORTS,
)


# Ordered longest-marker-first at import so a specific id always beats a
# shorter family prefix. Matched as a lowercased substring that must not run
# on into a digit: "claude-fable-5-2" is a prefix of the dated Fable 5 id
# "claude-fable-5-20260101", which must keep the "claude-fable-5" row.
#
# Markers are chosen not to overlap: "qwen3-30b-a3b-instruct-2507" and
# "qwen3-coder" cannot both match one id. The Claude markers do overlap
# ("claude-fable-5" is inside "claude-fable-5-1"), which the longest-first
# order resolves: the point release gets its own row.
_REGISTRY: tuple[tuple[str, ModelSettings], ...] = tuple(
    sorted(
        (
            # Nebius Token Factory: "Qwen/Qwen3-30B-A3B-Instruct-2507".
            ("qwen3-30b-a3b-instruct-2507", _QWEN3_30B_A3B_INSTRUCT_2507),
            # Keyless tier + self-hosted Ollama: "qwen3-coder:30b",
            # "Qwen/Qwen3-Coder-30B-A3B-Instruct".
            ("qwen3-coder", _QWEN3_CODER_30B_A3B),
            ("gpt-5.1", _GPT_5_1),
            ("gpt-5.2", _GPT_5_2),
            # sol / terra / luna.
            ("gpt-5.6", _GPT_5_6),
            ("gpt-6-sol", _GPT_6_TOOLS_NEED_REASONING_OFF),
            ("gpt-6-luna", _GPT_6_TOOLS_NEED_REASONING_OFF),
            ("mistral-large-4", _MISTRAL_LARGE_4),
            ("mistral-large-latest", _MISTRAL_LARGE_4),
            ("mistral-medium-3-5", _MISTRAL_HIGH_ONLY),
            ("mistral-medium-latest", _MISTRAL_HIGH_ONLY),
            ("mistral-small-2603", _MISTRAL_HIGH_ONLY),
            ("mistral-small-latest", _MISTRAL_HIGH_ONLY),
            # Substring match, so Bedrock-style ids ("us.anthropic.claude-...")
            # resolve to the same row.
            ("claude-fable-5", _CLAUDE_ALWAYS_THINKING),
            ("claude-fable-5-1", _CLAUDE_ALWAYS_THINKING_NO_FORCED_TOOL),
            # Without its own row a point release falls back to the shorter
            # "claude-fable-5" marker, which still forces tool_choice.
            ("claude-fable-5-2", _CLAUDE_ALWAYS_THINKING_NO_FORCED_TOOL),
            ("claude-mythos-5", _CLAUDE_ALWAYS_THINKING),
            ("claude-mythos-5-1", _CLAUDE_ALWAYS_THINKING_NO_FORCED_TOOL),
            ("claude-mythos-5-2", _CLAUDE_ALWAYS_THINKING_NO_FORCED_TOOL),
            ("claude-opus-5-5", _CLAUDE_ALWAYS_THINKING_NO_FORCED_TOOL),
            ("claude-sonnet-5-5", _CLAUDE_ALWAYS_THINKING_NO_FORCED_TOOL),
            # A newer point release without a row of its own falls back to these.
            ("claude-opus-5", _CLAUDE),
            ("claude-sonnet-5", _CLAUDE),
            ("claude-haiku-5-5", _CLAUDE),
            ("claude-opus-4-8", _CLAUDE),
            ("claude-opus-4-7", _CLAUDE),
            ("claude-opus-4-6", _CLAUDE_4_6),
            ("claude-sonnet-4-6", _CLAUDE_4_6),
            ("claude-opus-4-5", _CLAUDE_OPUS_4_5),
        ),
        key=lambda row: len(row[0]),
        reverse=True,
    )
)

_DEFAULTS = ModelSettings()


def settings_for(model: str | None) -> ModelSettings:
    """Settings for ``model``, or empty defaults when it is not in the table.

    The model catalog's ``request`` block for this exact id, if any, overrides
    the request quirks of the built-in row.
    """
    if not model:
        return _DEFAULTS
    low = model.lower()
    settings = next((row for marker, row in _REGISTRY if re.search(re.escape(marker) + r"(?!\d)", low)),
                    _DEFAULTS)
    override = load_model_catalog().request_override(model)
    return replace(settings, **override) if override else settings


def sampling_kwargs(model: str | None) -> dict:
    """Request kwargs carrying this model's sampling parameters.

    Empty for an unknown model, so the caller's request is left unchanged.
    """
    settings = settings_for(model)
    kwargs: dict = dict(settings.sampling)
    if settings.extra_body:
        kwargs["extra_body"] = dict(settings.extra_body)
    return kwargs


def max_output_tokens(model: str | None) -> int:
    """Output-token ceiling for ``model``.

    No row currently overrides the default. Instruct-2507's card recommends an
    output length of 16,384 while the from-scratch and modify paths raise the
    live ceiling to 32,768; that is left alone on purpose, because lowering it
    trades a documented soft recommendation for a hard truncation risk on a
    large write_file, and we have no measurement saying the trade pays.
    """
    return settings_for(model).max_output_tokens or DEFAULT_MAX_OUTPUT_TOKENS


def reasoning_effort_for_tools(model: str | None) -> str | None:
    """``reasoning_effort`` value this model needs to use tools, or None.

    Model half only. The caller must still apply the endpoint gate: the value
    is valid on the vendor's own API and rejected by gateways that re-serve
    the model.
    """
    return settings_for(model).reasoning_effort_for_tools


def efforts(model: str | None) -> tuple[str, ...]:
    """The efforts ``model`` accepts together with tools, lowest first. None for a model that needs a fixed
    ``reasoning_effort`` to use tools, whoever says so (the table or the model catalog)."""
    settings = settings_for(model)
    return () if settings.reasoning_effort_for_tools else settings.efforts


def forced_tool_choice_supported(model: str | None) -> bool:
    """Whether an Anthropic model accepts ``tool_choice`` of type tool / any."""
    return settings_for(model).forced_tool_choice


def thinking_can_be_disabled(model: str | None) -> bool:
    """Whether an Anthropic model accepts ``thinking: {"type": "disabled"}``."""
    return settings_for(model).thinking_can_be_disabled
