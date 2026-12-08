"""Environment configuration of the Spec-Driven Agent.

Every ``BESSER_*`` variable the agent reads is declared once on
:class:`AgentSettings` with its type, default and meaning. ``AgentSettings()``
reads the environment when it is built: module-level values build it at
import, the others at each use, so a change to the environment reaches the
next call (and a reloaded module).

A malformed number read into a module constant (provider calls, context)
makes ``AgentSettings()`` raise a ``ValueError`` naming the variable, so the
agent fails at import. A malformed shell-session number logs a warning and
gives the default.

The editor backend's own variables (including ``BESSER_TELEMETRY_DIR`` and
``BESSER_INCIDENT_LOG_DIR``) are on ``BackendSettings`` in the backend.
"""

from __future__ import annotations

import logging
from typing import Annotated

from pydantic import BeforeValidator, Field, SecretStr, ValidationInfo, field_validator
from pydantic_core import PydanticUseDefault
from pydantic_settings import SettingsConfigDict

from besser.llm.settings import LLMSettings

logger = logging.getLogger(__name__)


def _exactly_one(value) -> bool:
    return value == "1"


def _one_or_true(value) -> bool:
    return str(value).lower() in ("1", "true")


def _not_off(value) -> bool:
    return str(value).strip().lower() not in ("0", "false", "no")


def _empty_is_default(parse):
    """An empty value gives the default; anything else must parse."""
    def validate(value):
        if value == "":
            raise PydanticUseDefault()
        return parse(value)
    return validate


def _at_least_8000(value) -> int:
    return max(8_000, int(value))


_ExactlyOne = Annotated[bool, BeforeValidator(_exactly_one)]
# Parsed by float()/int() themselves, so a malformed value raises.
_Float = Annotated[float, BeforeValidator(float)]
_Int = Annotated[int, BeforeValidator(int)]
_OptionalInt = Annotated[int | None, BeforeValidator(int)]
_IntOrEmpty = Annotated[int, BeforeValidator(_empty_is_default(int))]
_CompactThreshold = Annotated[int | None, BeforeValidator(_empty_is_default(_at_least_8000))]


class AgentSettings(LLMSettings):
    """The Spec-Driven Agent's environment variables (all optional).

    Inherits the LLM layer's (``BESSER_MODEL_CATALOG``) from :class:`LLMSettings`.
    """

    # Defaults are final values, not raw text, so they are not parsed again.
    # No protected namespace: pydantic before 2.10 warns about ``model_catalog``.
    model_config = SettingsConfigDict(
        case_sensitive=True, extra="ignore", validate_default=False,
        protected_namespaces=())

    # -- Models -----------------------------------------------------------------
    llm_planning_model: str | None = Field(
        None, validation_alias="BESSER_LLM_PLANNING_MODEL",
        description="Model for planning calls; 'primary' uses the run's own model. Read per call.")

    # -- Keyless and sponsored tiers ----------------------------------------------
    free_llm_base_url: str = Field(
        "", validation_alias="BESSER_FREE_LLM_BASE_URL",
        description="Free tier endpoint (OpenAI-compatible); the tier needs it and a model. Read per call.")
    free_llm_model: str = Field(
        "", validation_alias="BESSER_FREE_LLM_MODEL",
        description="Model the free tier serves. Read per call.")
    free_llm_token: SecretStr = Field(
        SecretStr(""), validation_alias="BESSER_FREE_LLM_TOKEN",
        description="Bearer token of the free tier endpoint. Read per call.")
    free_llm_alt_models: str = Field(
        "", validation_alias="BESSER_FREE_LLM_ALT_MODELS",
        description="Comma-separated extra models on the free tier endpoint. Read per call.")
    free_llm_secondary_base_url: str = Field(
        "", validation_alias="BESSER_FREE_LLM_SECONDARY_BASE_URL",
        description="Second free tier endpoint, tried after the alt models and before the "
                    "last-resort one; needs models too. Read per call.")
    free_llm_secondary_models: str = Field(
        "", validation_alias="BESSER_FREE_LLM_SECONDARY_MODELS",
        description="Comma-separated models of the second free tier endpoint. Read per call.")
    free_llm_secondary_token: SecretStr = Field(
        SecretStr(""), validation_alias="BESSER_FREE_LLM_SECONDARY_TOKEN",
        description="Bearer token of the second free tier endpoint. Read per call.")
    free_llm_fallback_base_url: str = Field(
        "", validation_alias="BESSER_FREE_LLM_FALLBACK_BASE_URL",
        description="Last-resort free tier endpoint; needs a model too. Read per call.")
    free_llm_fallback_model: str = Field(
        "", validation_alias="BESSER_FREE_LLM_FALLBACK_MODEL",
        description="Model of the last-resort free tier endpoint. Read per call.")
    free_llm_fallback_token: SecretStr = Field(
        SecretStr(""), validation_alias="BESSER_FREE_LLM_FALLBACK_TOKEN",
        description="Bearer token of the last-resort free tier endpoint. Read per call.")
    pilot_llm_model: str = Field(
        "", validation_alias="BESSER_PILOT_LLM_MODEL",
        description="Free tier model a study session starts on, if the server offers it. Read per call.")
    sponsored_llm_base_url: str = Field(
        "", validation_alias="BESSER_SPONSORED_LLM_BASE_URL",
        description="Sponsored (demo) tier endpoint. Read per call.")
    sponsored_llm_model: str = Field(
        "", validation_alias="BESSER_SPONSORED_LLM_MODEL",
        description="Default model of the sponsored tier. Read per call.")
    sponsored_llm_token: SecretStr = Field(
        SecretStr(""), validation_alias="BESSER_SPONSORED_LLM_TOKEN",
        description="Bearer token of the sponsored tier endpoint. Read per call.")

    # -- The user's installed Claude Code CLI (desktop only; providers/cli_client.py) --
    llm_provider: str = Field(
        "", validation_alias="BESSER_LLM_PROVIDER",
        description="'claude-code' offers the user's installed Claude Code CLI as the local engine "
                    "(with BESSER_ENABLE_CLAUDE_CODE_PROVIDER=1). Read per call.")
    enable_claude_code_provider: _ExactlyOne = Field(
        False, validation_alias="BESSER_ENABLE_CLAUDE_CODE_PROVIDER",
        description="Allow the claude-code provider; on only for exactly '1'. A desktop app's own "
                    "backend only, never a shared server. Read per call.")
    llm_cli_path: str = Field(
        "", validation_alias="BESSER_LLM_CLI_PATH",
        description="Path or name of the claude executable (unset: claude on PATH). Read per call.")
    llm_model: str = Field(
        "", validation_alias="BESSER_LLM_MODEL",
        description="Model the CLI uses when the request names none (unset: the CLI's default). Read per call.")
    llm_cli_session: Annotated[bool, BeforeValidator(_not_off)] = Field(
        True, validation_alias="BESSER_LLM_CLI_SESSION",
        description="Run the agent loop in one live CLI session with native tools; off for 0, false or no "
                    "(one process per call). Read per call.")
    llm_cli_timeout: str = Field(
        "", validation_alias="BESSER_LLM_CLI_TIMEOUT",
        description="Seconds per CLI call (unset, malformed or not positive: 300). Read per call.")

    # -- Provider calls (read at import; a malformed number fails the import) ------
    llm_call_timeout_seconds: _Float = Field(
        300.0, validation_alias="BESSER_LLM_CALL_TIMEOUT_SECONDS",
        description="Per-request timeout of the provider SDKs, in seconds.")
    llm_from_scratch_max_tokens: _Int = Field(
        32768, validation_alias="BESSER_LLM_FROM_SCRATCH_MAX_TOKENS",
        description="Output-token ceiling of a from-scratch run.")
    llm_modify_max_tokens: _OptionalInt = Field(
        None, validation_alias="BESSER_LLM_MODIFY_MAX_TOKENS",
        description="Output-token ceiling of a modify run (unset: the from-scratch ceiling).")
    llm_rolling_cache: _ExactlyOne = Field(
        True, validation_alias="BESSER_LLM_ROLLING_CACHE",
        description="Rolling prompt-cache breakpoint on Anthropic calls; on only for exactly '1'.")

    # -- Context (read at import; a malformed number fails the import) -------------
    llm_compact_threshold: _CompactThreshold = Field(
        None, validation_alias="BESSER_LLM_COMPACT_THRESHOLD",
        description="Tokens before compaction (unset: 80000, at least 8000); set, it also caps "
                    "the adaptive threshold.")
    llm_max_compact_threshold: _IntOrEmpty = Field(
        200_000, validation_alias="BESSER_LLM_MAX_COMPACT_THRESHOLD",
        description="Ceiling of the adaptive compaction threshold; blank is 200000.")
    llm_history_eviction: Annotated[bool, BeforeValidator(_not_off)] = Field(
        False, validation_alias="BESSER_LLM_HISTORY_EVICTION",
        description="Stub stale file bodies in batches and at the compaction threshold. Off unless "
                    "set; any value but 0, false or no turns it on.")
    llm_inline_scaffold: Annotated[bool, BeforeValidator(_one_or_true)] = Field(
        False, validation_alias="BESSER_LLM_INLINE_SCAFFOLD",
        description="Inline the Phase 1 scaffold into the Phase 2 prompt (1 or true). Read per run.")

    # -- Shell tools ------------------------------------------------------------------
    llm_shell_sandbox: str | None = Field(
        None, validation_alias="BESSER_LLM_SHELL_SANDBOX",
        description="'auto' (bubblewrap where available) or 'off'; anything else is 'auto'. Read per call.")
    llm_shell_network: str | None = Field(
        None, validation_alias="BESSER_LLM_SHELL_NETWORK",
        description="Shell session network: 'auto', 'private' or 'shared'. Read per call.")
    llm_shell_runbook: Annotated[bool, BeforeValidator(_not_off)] = Field(
        True, validation_alias="BESSER_LLM_SHELL_RUNBOOK",
        description="Add the boot-and-verify procedure to the prompt; off for 0, false or no. Read per call.")
    llm_shell_session_idle_seconds: int = Field(
        900, validation_alias="BESSER_LLM_SHELL_SESSION_IDLE_SECONDS",
        description="Idle seconds before a shell session closes (unset: 900; 0 never). Read per call.")
    llm_shell_session_max: int = Field(
        10, validation_alias="BESSER_LLM_SHELL_SESSION_MAX",
        description="Live shell sessions per process (unset: 10; 0: each command its own sandbox). "
                    "Read per call.")

    # -- Validation -------------------------------------------------------------------
    llm_screen_check: Annotated[bool, BeforeValidator(_not_off)] = Field(
        True, validation_alias="BESSER_LLM_SCREEN_CHECK",
        description="Phase 3 opens every screen of a built frontend in a headless browser; off for 0, "
                    "false or no. Read per call.")

    @field_validator("llm_shell_session_idle_seconds", "llm_shell_session_max", mode="before")
    @classmethod
    def _non_negative_or_warn(cls, value, info: ValidationInfo) -> int:
        """At least 0; a value that is not an integer logs a warning and gives the default."""
        try:
            return max(0, int(value))
        except ValueError:
            field = cls.model_fields[info.field_name]
            logger.warning("%s=%r is not an integer; using %d", field.validation_alias, value, field.default)
            raise PydanticUseDefault() from None
