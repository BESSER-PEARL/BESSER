"""Typed exceptions for the Spec-Driven Agent pipeline.

The web runner maps worker exceptions to SSE error codes by these types, so
unrelated failures sharing a built-in type (e.g. a resume fingerprint
mismatch vs. an invalid API key) are not mislabeled. Each class subclasses
the built-in it specialises, so ``except ValueError`` / ``except
RuntimeError`` call sites keep working.
"""


class InvalidApiKeyError(ValueError):
    """The provider rejected the API key (or none could be resolved)."""


class UpstreamLLMError(RuntimeError):
    """The provider API failed after retries (5xx, rate limit, timeout)."""


class RequestRejectedError(UpstreamLLMError):
    """The provider answered and refused this request (a 4xx other than the
    key, a rate limit or a quota): the same request cannot succeed, a changed
    one may."""


class ContextWindowExceeded(RequestRejectedError):
    """The provider rejected the input and output reservation as too large."""


class ContextBudgetExceeded(ContextWindowExceeded):
    """Not sent: the model's known served window cannot hold this request's fixed
    prefix (system prompt and tool schemas), its history and a minimal reply.

    ``history_can_help`` is False when the prefix alone leaves no room for a
    reply, so no shorter history can make the request fit.
    """

    def __init__(self, message: str, *, model: str, window: int, prefix_tokens: int,
                 history_tokens: int, history_can_help: bool):
        super().__init__(message)
        self.model = model
        self.window = window
        self.prefix_tokens = prefix_tokens
        self.history_tokens = history_tokens
        self.history_can_help = history_can_help


class DeadlineReached(Exception):
    """An LLM call was not started, or was cut, because the run was cancelled
    or its time is up. Not a provider failure: it is never retried and never
    moves the run to a fallback model."""

    def __init__(self, reason: str, *, cancelled: bool = False):
        super().__init__(reason)
        self.cancelled = cancelled


class CheckpointMismatchError(ValueError):
    """A resume was attempted against a checkpoint for a different project."""


class UnreadableDiagramError(ValueError):
    """The project holds a diagram the requested software needs and it could not be converted."""


class EmptyInstructionsError(ValueError):
    """``run()`` was called with blank instructions."""
