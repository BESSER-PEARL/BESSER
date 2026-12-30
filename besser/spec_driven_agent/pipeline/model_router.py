"""Which of a run's two models does which step.

A run always has a first model. When the user also names a second, cheaper one (``simple_llm``), this module
sends it the simple steps. A step is simple only when a check follows it that catches a wrong answer:

==================== ============ ==========================================================
Step                 Model        Why
==================== ============ ==========================================================
gap_analysis         second       see ``SIMPLE_STEPS``
requirements_judge   second       see ``SIMPLE_STEPS``
every other step     first        nothing after it notices a wrong answer, or it writes code
generators, checks   none         deterministic tools
==================== ============ ==========================================================

A run does not always cost less with it: the provider's own cheap planning model, which did more than the simple
steps, is then not used (``docs/source/spec_driven_agent/models.rst`` says when it saves money).

A simple step the second model does not do (an error, a refusal, an unusable answer, a request too long for it)
goes to the first model, once. With no second model nothing here runs: the steps get the first client itself.
The user's version of the table is in ``docs/source/spec_driven_agent/models.rst``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from besser.spec_driven_agent.errors import DeadlineReached, InvalidApiKeyError
from besser.spec_driven_agent.planning.gap_analyzer import _chat_supports_kwargs, _extract_tasks
from besser.spec_driven_agent.planning.requirements_ledger import _tool_input
from besser.spec_driven_agent.providers.llm_client import LLMProvider, create_llm_client

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SimpleStep:
    """A step the second model does."""

    label: str
    #: What catches a wrong answer.
    check: str
    #: The entries of a reply, as the step reads them; none makes the answer unusable.
    entries: Callable[[dict], list]


def _tasks(reply: dict) -> list:
    tasks = (item.get("task") if isinstance(item, dict) else item for item in _extract_tasks(reply) or [])
    return [task for task in tasks if isinstance(task, str) and task.strip()]


def _verdicts(reply: dict) -> list:
    verdicts = (_tool_input(reply, "submit_verdicts") or {}).get("verdicts")
    return [item for item in verdicts if isinstance(item, dict) and item.get("id") and item.get("status")] \
        if isinstance(verdicts, list) else []


SIMPLE_STEPS = {
    # An empty list would end the run without any customization, so only the first model may answer it.
    "gap_analysis": SimpleStep(
        "listing the work",
        "the first model writes the code from the request itself, and the judge checks the code for each requirement",
        _tasks),
    "requirements_judge": SimpleStep(
        "checking the requirements",
        "every line it cites is looked up in the code, and the first model judges again what it could not show "
        "and every gap that would block",
        _verdicts),
}

_STOPS = {"refusal": "it refused to answer", "max_tokens": "its answer was cut off", "length": "its answer was cut off"}


def cost_note(first: LLMProvider) -> str | None:
    """What a run with a second model says before it starts when that seldom saves money: ``first`` has a planning
    model, which the run then does not use."""
    if not getattr(first, "planning_model", None):
        return None
    return ("With a second model this run usually costs more, not less: without one, a cheap model of the first model's "
            "provider does the simple steps and several others.")


class UnusableAnswer(RuntimeError):
    """The second model answered, and the step cannot use the answer."""


class SecondModel:
    """The run's second model: its client, and what became of the steps it was given.

    ``name`` is what the user is told it is called.
    """

    def __init__(self, client: LLMProvider, provider: str, name: str | None = None):
        self.client = client
        self.provider = provider
        self.name = name or f"{provider}/{client.model}"
        self.on_notice: Callable[[str], None] = lambda message: None
        #: What the user was told.
        self.notices: list[str] = []
        self.key_refused = False
        self.failures: list[dict[str, str]] = []

    @classmethod
    def create(cls, provider: str = "anthropic", llm_model: str | None = None, api_key: str | None = None,
               base_url: str | None = None) -> SecondModel:
        """From the fields of ``simple_llm``. No retries: the first model is the retry."""
        return cls(create_llm_client(provider=provider, api_key=api_key, model=llm_model, base_url=base_url,
                                     max_retries=0), provider)

    def failed(self, step: SimpleStep, reason: str, error: Exception | None = None) -> None:
        """Record that the first model does ``step`` instead. The user is told at the first failure, and when
        the key is refused, after which the second model is not asked again."""
        refused = isinstance(error, InvalidApiKeyError)
        logger.warning("Second model %s: %s failed (%s); the first model does it%s", self.name, step.label, reason,
                       f": {error}" if error is not None else "")
        if refused:
            self._tell(f"The second model's API key was refused ({self.name}): the first model does the simple steps "
                       "of this run instead. Check that key before the next run.")
        elif not self.failures:
            self._tell(f"The second model ({self.name}) did not do a simple step, {step.label}: {reason}. "
                       "The first model does it instead.")
        self.key_refused = self.key_refused or refused
        self.failures.append({"step": step.label, "reason": reason})

    def _tell(self, message: str) -> None:
        self.notices.append(message)
        self.on_notice(message)

    def record(self) -> dict[str, Any]:
        """The recipe's ``simple_llm``: never the key or the endpoint."""
        return {"provider": self.provider, "model": self.client.model, "key_refused": self.key_refused,
                "steps_done_by_first_model": [dict(failure) for failure in self.failures]}


class StepClient:
    """The client of one step in a run with two models: the first model's, except that ``planning_model``, which
    a step's caller asks first, is the second model in a simple step and nothing in any other.

    The second model is asked once. A failure of it is raised, and the caller then asks again; so does a caller that
    cannot use its answer. Every such later call goes to the first model.
    """

    def __init__(self, first: LLMProvider, second: SecondModel, purpose: str):
        self._first = first
        self._second = second
        self._step = SIMPLE_STEPS.get(purpose)
        self._asked: list[str] = []
        self._failure = ""

    def __getattr__(self, name: str) -> Any:
        return getattr(self._first, name)

    @property
    def planning_model(self) -> str | None:
        usable = self._step is not None and not self._failure and not self._second.key_refused
        return self._second.client.model if usable else None

    @property
    def max_tokens(self) -> int:
        return self._first.max_tokens

    @max_tokens.setter
    def max_tokens(self, value: int) -> None:
        self._first.max_tokens = value

    @property
    def second_answered(self) -> bool:
        """The second model's answer is the last one the step got."""
        return self.planning_model is not None and bool(self._asked)

    def who(self) -> dict[str, Any]:
        """What the run log says of the step: the model that answered, all that were asked, and the failure."""
        asked = {"asked": list(self._asked)} if len(self._asked) > 1 else {}
        failure = {"second_model_failed": self._failure} if self._failure else {}
        return {"model": self._asked[-1] if self._asked else self._first.model, **asked, **failure}

    def chat(self, *args, model_override: str | None = None, cache_system: bool = False, **call) -> dict:
        second = self._second.client
        if self.planning_model is None or model_override is None or self._asked:
            if self._step is not None and not self._failure:  # why the first model gets a simple step
                self._fail("its API key was refused" if self._second.key_refused
                           else "its answer was not usable" if self._asked
                           else "the request is too long for it")  # the caller's check of its window refused it
            return self._send(self._first, args, call, cache_system)
        own_limit = second.max_tokens
        second.max_tokens = min(own_limit, self._first.max_tokens)  # what the caller fitted to its window
        try:
            reply = self._send(second, args, call, cache_system)
        except DeadlineReached:
            raise
        except Exception as exc:
            self._fail("its API key was refused" if isinstance(exc, InvalidApiKeyError) else "the call failed", exc)
            raise
        finally:
            second.max_tokens = own_limit
        reason = _STOPS.get(reply.get("stop_reason"), "")
        if not reason and not self._step.entries(reply):
            reason = "its answer was not usable"
        if reason:
            self._fail(reason)
            raise UnusableAnswer(f"the second model did not do the step: {reason}")
        return reply

    def _send(self, client: LLMProvider, args: tuple, call: dict, cache_system: bool) -> dict:
        self._asked.append(client.model)
        if cache_system and _chat_supports_kwargs(client, "cache_system"):
            call = {**call, "cache_system": True}
        return client.chat(*args, **call)

    def _fail(self, reason: str, error: Exception | None = None) -> None:
        self._failure = reason
        self._second.failed(self._step, reason, error)
