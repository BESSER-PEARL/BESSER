"""What a run did, for the ``run`` section of its recipe and its two log lines.

A shared output folder (a download, a pushed repository) used to say nothing
about the run behind it: whether it edited a previous result or started over
because that result had expired, which key tier and model ran it, which limit
stopped it, what the user was warned about. The runner fills a ``RunFacts`` as
the run goes; ``run_section`` turns it and the run's own orchestrator and client
into a small dict. The recipe goes into GitHub pushes, so the section holds
fixed categories and fixed sentences only, never an error's text, and the
public model label only.
"""

from __future__ import annotations

import contextvars
import functools
import hashlib
import hmac
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from besser.generators.registry import GENERATORS
from besser.spec_driven_agent.planning.requirements_ledger import INSTRUCTION_KIND
from besser.spec_driven_agent.state import agent_trace
from besser.spec_driven_agent.validation.issues import (
    RUNTIME_DEPENDENCIES_NOT_INSTALLED,
    RUNTIME_NOT_CHECKABLE,
    RUNTIME_NOT_RUNNABLE,
)
from besser.utilities.app_name import resolve_app_name
from besser.utilities.provenance import get_besser_version, get_build_sha
from besser.utilities.secret_redaction import redact_text
from besser.utilities.web_modeling_editor.backend.settings import get_settings

# The two lines per run. A logger of its own: the backend installs no handler for
# the package's loggers, so an INFO record on them is written nowhere.
run_log = logging.getLogger("besser.spec_driven.runs")


# The run whose worker thread is logging; None outside a run.
_current_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("besser_run_id", default=None)


# The key of ``public_run_id`` while ``BESSER_PUBLIC_RUN_ID_SECRET`` is unset: the run id is 128 random
# bits, so even a known key never turns the public id back into it.
_DEFAULT_PUBLIC_ID_KEY = b"besser-public-run-id"


def public_run_id(run_id: Optional[str]) -> Optional[str]:
    """The id a run's published files name it by: 32 hex digits of ``HMAC-SHA256(secret, run_id)``.

    The run id opens the run's routes (download, events, cancel, push), so the
    download, the GitHub push and the run trace carry this instead.
    """
    if not run_id:
        return None
    key = get_settings().public_run_id_secret.get_secret_value().encode("utf-8") or _DEFAULT_PUBLIC_ID_KEY
    return hmac.new(key, run_id.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def with_run_id(run_id: str, func):
    """``func``, made to log as part of run ``run_id`` on whatever thread calls it."""
    @functools.wraps(func)
    def call(*args, **kwargs):
        token = _current_run_id.set(run_id)
        try:
            return func(*args, **kwargs)
        finally:
            _current_run_id.reset(token)
    return call


def _stamp_run_id(record: logging.LogRecord) -> bool:
    run_id = _current_run_id.get()
    record.run_prefix = f"run_id={run_id} " if run_id else ""
    return True


def enable_run_log() -> None:
    """Write the run log to stderr, in the server's line format. Called at backend startup.

    The package's warnings, which otherwise reach stderr bare through
    ``logging.lastResort``, get a handler too, and name the run they belong to.
    """
    if not any(getattr(handler, "is_run_log", False) for handler in run_log.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
        handler.is_run_log = True
        run_log.addHandler(handler)
    run_log.setLevel(logging.INFO)
    package_log = logging.getLogger("besser")
    if not any(getattr(handler, "is_run_id_log", False) for handler in package_log.handlers):
        handler = logging.StreamHandler()
        handler.setLevel(logging.WARNING)
        handler.addFilter(_stamp_run_id)
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(run_prefix)s%(message)s"))
        handler.is_run_id_log = True
        package_log.addHandler(handler)

# ``mode_reason`` values.
FRESH = "fresh project"
EDIT = "edit of a previous result"
BASE_EXPIRED = "previous result expired, rebuilt from scratch"
BASE_NOT_COPIED = "previous result could not be copied, rebuilt from scratch"
RESUMED = "resumed"

# ``stopped_by`` values.
FINISHED, TIME_LIMIT, COST_LIMIT, TURN_LIMIT = "finished", "time limit", "cost limit", "turn limit"
PROVIDER_ERROR, INTERNAL_ERROR, CANCELLED = "provider error", "internal error", "cancelled"
STUCK, HANDED_OFF = "repeated edits did not land", "handed off to validation"
OUTPUT_LIMIT = "output limit"
CONTEXT_WINDOW = "context window"
HARNESS_UNAVAILABLE = "harness unavailable"
FINISHED_EARLY = "finished early at the user's request"
_STOP_REASONS = {"max_turns": TURN_LIMIT, "api_error": PROVIDER_ERROR, "cancelled": CANCELLED,
                 "cost_cap": COST_LIMIT, "timeout": TIME_LIMIT, "stuck_edit_loop": STUCK,
                 "validation_required": HANDED_OFF, "output_limit": OUTPUT_LIMIT,
                 "context_window": CONTEXT_WINDOW, "harness_unavailable": HARNESS_UNAVAILABLE,
                 "finished_early": FINISHED_EARLY}

# ``stop_message``: the run card's sentence for each way a run ends, without its variable parts.
_STOP_MESSAGES = {
    TIME_LIMIT: "The run reached its time limit and was stopped before it finished.",
    COST_LIMIT: "The run reached its cost limit and was stopped before it finished.",
    TURN_LIMIT: "The customization loop reached its step limit before finishing every requested change.",
    PROVIDER_ERROR: "The model provider failed, so the output may be incomplete.",
    INTERNAL_ERROR: "The run hit an internal error after generating files, so the output may be incomplete.",
    CANCELLED: "The run was cancelled before it finished.",
    STUCK: "The customization loop stopped because repeated edits to the same file were not landing.",
    HANDED_OFF: "The customization loop handed off to validation before finishing every requested change.",
    FINISHED_EARLY: ("The run finished early at the user's request: it stopped working and ran its final "
                     "checks on what it had."),
    OUTPUT_LIMIT: ("The model's replies were cut off at its output limit too often, so the customization "
                   "loop stopped before finishing every requested change."),
    CONTEXT_WINDOW: ("The next request did not fit the model's context window, so the "
                     "customization loop stopped before finishing every requested change. Use a model with "
                     "a larger context window, or a smaller diagram or request."),
    HARNESS_UNAVAILABLE: ("The server could not run the agent's commands (its shell sandbox or a required "
                          "toolchain is unavailable), so the customization loop stopped before finishing every "
                          "requested change. This is a server fault, not the model's; try again later."),
}
_UNRESOLVED = ("The app was generated, but unresolved implementation or verification issues remain; "
               "it is not verified complete.")
# A class of checks that left no evidence at all (``LLMOrchestrator.verification_gaps``),
# as a clause of the ``stop_message``; the reason is one of the gaps' fixed phrases.
_GAP_CLAUSES = {
    "requirements": "it was not checked against your request ({})",
    "runtime": "it was never started, so nothing shows it runs ({})",
    "records": "no record could be created through its API, so nothing shows it saves data ({})",
    "build": "its frontend was never built or type-checked ({})",
    "checks": "its checks could not be read ({})",
}
# The runtime class when the check could not be set up: nothing was learned about the app.
_RUNTIME_NOT_SET_UP = "its runtime was not checked ({})"


# The outcomes of a run that finished without being cut short, other than ``completed``: the run
# store's status and the telemetry outcome carry them as they are.
FINISHED_UNCLEAN = ("completed_with_blockers", "completed_unverified")
# The record's outcome of a run that finished with every file as it was seeded.
NO_CHANGE = "no_change"
NO_CHANGE_MESSAGE = "The run changed no file: the app is as it was when the run started."
# What the run card says, and the run records, when the GUI was left out of the run.
GUI_LEFT_OUT_MESSAGE = ("The GUI diagram was left out of this run: its screens are bound to another class diagram "
                        "than the one the run builds from. Set the GUI diagram's class diagram to include it.")
GUI_LEFT_OUT_WARNING = "The GUI was left out: its screens are bound to another class diagram than the run's."
# The project's diagrams of a type no run reads, on the run card, in the record and in the preview.
_NOT_READ = "Diagrams this run does not read: "


def not_read_message(types: list) -> str:
    """What the user is told of the diagram ``types`` (names) no run reads."""
    return (f"{_NOT_READ}{', '.join(types)}. The app is built from the project's other diagrams and your "
            "request, so describe in the request what it should take from them.")


def is_not_read_warning(warning: str) -> bool:
    return warning.startswith(_NOT_READ)


def as_gap(gap) -> tuple[str, str, bool]:
    """``(class, reason, configured_off)`` of a gap given with or without its third member."""
    kind, reason, *rest = gap
    return str(kind), str(reason), bool(rest and rest[0])


def run_gaps(gaps) -> list[tuple[str, str, bool]]:
    """The gaps of this run: not the classes the server has switched off."""
    return [gap for gap in map(as_gap, gaps or ()) if not gap[2]]


def is_kind_limit(kind, reason) -> bool:
    """A class no check can give evidence for on this kind of program: not a server setting."""
    return kind == "runtime" and reason in (RUNTIME_NOT_CHECKABLE, RUNTIME_NOT_RUNNABLE)


def not_checkable(gaps) -> Optional[str]:
    """Why no check can start what the run built (``RUNTIME_NOT_CHECKABLE``, ``RUNTIME_NOT_RUNNABLE``), or None."""
    return next((reason for kind, reason, _ in map(as_gap, gaps or ()) if is_kind_limit(kind, reason)), None)


def not_verified_message(gaps, *, updated: bool = False) -> Optional[str]:
    """The sentence of a run whose classes of checks in ``gaps`` left no evidence, or None.
    A class the server has switched off is no event of the run and is not in it. ``updated``:
    a modify run, which updated an app rather than generating one."""
    clauses = [(_RUNTIME_NOT_SET_UP if kind == "runtime" and reason.startswith(RUNTIME_DEPENDENCIES_NOT_INSTALLED)
                else _GAP_CLAUSES.get(kind, "{}")).format(reason) for kind, reason, _ in run_gaps(gaps)]
    return (f"The app was {'updated' if updated else 'generated'}, but {'; and '.join(clauses)}."
            if clauses else None)


# ``warnings``: a warning the user was shown, by how its fixed text starts. A
# warning not listed here is left out: its text may quote an error.
_WARNINGS = (
    ("The previous generation has expired", "The previous result had expired, so the app was rebuilt from scratch."),
    ("Could not copy the previous generation",
     "The previous result could not be copied, so the app was rebuilt from scratch."),
    ("Cost cap reached", _STOP_MESSAGES[COST_LIMIT]),
    ("Free tier per-run usage limit reached", "The run reached the free tier's per-run usage limit."),
    ("Runtime cap reached", _STOP_MESSAGES[TIME_LIMIT]),
    ("The app was generated, but", _UNRESOLVED),
    ("I changed the app, but could not confirm the reported failure",
     "The reported failure could not be confirmed as fixed."),
    ("The model provider failed after generating files", _STOP_MESSAGES[PROVIDER_ERROR]),
    ("The model provider rejected the API key after generating files",
     "The model provider rejected the API key during the run, so the output may be incomplete."),
    ("The run hit an internal error after generating files", _STOP_MESSAGES[INTERNAL_ERROR]),
    ("The customization loop was cut short by a provider error", _STOP_MESSAGES[PROVIDER_ERROR]),
    ("The customization loop reached its step limit", _STOP_MESSAGES[TURN_LIMIT]),
    ("The customization loop stopped because repeated edits", _STOP_MESSAGES[STUCK]),
    ("The customization loop handed off to validation", _STOP_MESSAGES[HANDED_OFF]),
    ("The run was cancelled before", _STOP_MESSAGES[CANCELLED]),
    ("The GUI diagram was left out of this run", GUI_LEFT_OUT_WARNING),
    ("The second model's API key was refused",
     "The second model's API key was refused: the first model did the simple steps too."),
    ("The second model", "The second model did not do every simple step: the first model did the others."),
    ("The plan's generator", "The generator the request named is not a BESSER generator: the run selected its own."),
    ("The plan's primary model", "The primary model the request named was not used: the run picked its own."),
)
_ASSEMBLY_WARNING = "project diagram(s) could not be converted"

# The section stays far under 4 KB.
_MAX_WARNINGS = 8
_PHASES = (("select", "select"), ("generate", "generate"), ("gap", "plan"), ("customize", "customise"),
           ("validate", "validate"))
# A generator tool's registry id: the one name a generator has across files.
_GENERATOR_IDS = {spec.agent_tool.name: spec.id for spec in GENERATORS if spec.agent_tool is not None}
_MAX_INPUT_DIAGRAMS = 16
_MAX_TITLE_CHARS = 120
# The checklist items a run finished early lists as not done.
_MAX_NOT_DONE = 20
_WRITE_TOOLS = frozenset({"write_file"})
_EDIT_TOOLS = frozenset({"modify_file", "replace_file_lines"})


def utc_now() -> str:
    """The wall-clock time in UTC, ISO 8601 to the second."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def key_tier(provider: str) -> str:
    """Who pays for the model: the server's keyless tiers, or the user's own key."""
    return provider if provider in ("free", "sponsored") else "own key"


def payer(provider: str, cost_usd: float) -> str:
    """Who the run's estimated cost falls on: ``user`` (their key), ``org`` (the server's keyless tiers) or ``none``."""
    if not cost_usd or cost_usd <= 0:
        return "none"
    return "org" if key_tier(provider) != "own key" else "user"


def _fixed_warning(message: str) -> Optional[str]:
    if _ASSEMBLY_WARNING in message:
        return "A diagram of the project could not be converted, so the result is not verified complete."
    if is_not_read_warning(message):
        return message  # names diagram types only
    return next((sentence for start, sentence in _WARNINGS if message.startswith(start)), None)


def _usage_counters(usage: Any) -> dict:
    """The run tracker's calls, tokens and cost so far; zeros before the run has a client.
    The cost leaves out what a resumed run was seeded with, which no phase of this one spent."""
    counters = {name: getattr(usage, name, 0) or 0 for name in ("api_calls", *_TOKEN_FIELDS)}
    try:
        counters["estimated_cost_usd"] = (float(getattr(usage, "estimated_cost", 0) or 0)
                                          - float(getattr(usage, "seeded_cost_usd", 0) or 0))
    except (TypeError, ValueError):
        counters["estimated_cost_usd"] = 0.0
    return counters


@dataclass
class RunFacts:
    """What only the runner knows about a run, filled in as it goes."""

    mode: str = "generate"
    mode_reason: str = FRESH
    base_run_id: Optional[str] = None
    run_id: Optional[str] = None
    #: What the run was seeded from: ``{"kind": "workspace"|"download"|"github", "run_id", "commit_sha"}``.
    seed_source: Optional[dict] = None
    started: float = field(default_factory=time.monotonic)
    started_at: str = field(default_factory=utc_now)
    phase_started: dict = field(default_factory=dict)
    #: The usage counters at each phase's start (``_usage_counters``).
    phase_usage_at: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    #: ``PROVIDER_ERROR`` or ``INTERNAL_ERROR`` when the worker failed after writing files.
    late_error: Optional[str] = None
    stopped_by: Optional[str] = None
    stop_message: Optional[str] = None
    outcome: Optional[str] = None
    blocker_count: int = 0
    #: Findings that are not confirmed (a check that reached no conclusion); never blockers.
    not_confirmed: int = 0
    #: ``(class, reason, configured_off)`` of each class of checks that left no evidence at all.
    not_verified: list = field(default_factory=list)
    estimated_cost_usd: float = 0.0
    archive_written: bool = False
    #: Lines of the delivered files per author, from the Agent Trace record; None without one.
    lines: Optional[dict] = None
    #: How line attribution went: ``{"status": "ok"|"reset_unknown"|"untrusted_state"|"failed", "reason",
    #: "previous_state_run_id"}``.
    attribution: dict = field(default_factory=lambda: {"status": "ok", "reason": None,
                                                       "previous_state_run_id": None})
    #: Files whose content differs from the seed (added, deleted or modified, from the Agent Trace
    #: record's churn); None without a record.
    changed_files: Optional[int] = None

    def recorded_outcome(self) -> Optional[str]:
        """``outcome``, or ``no_change`` for a run that finished cleanly and changed no file."""
        if self.changed_files == 0 and self.outcome in ("completed", "completed_unverified"):
            return NO_CHANGE
        return self.outcome

    def recorded_stop_message(self) -> Optional[str]:
        if self.recorded_outcome() != NO_CHANGE:
            return self.stop_message
        return " ".join(filter(None, (NO_CHANGE_MESSAGE, self.stop_message)))

    def saw_phase(self, phase: str, usage: Any = None) -> None:
        """Note a phase's start: the time and the usage counters (``usage``, the run's tracker) then."""
        self.phase_started.setdefault(phase, time.monotonic())
        self.phase_usage_at.setdefault(phase, _usage_counters(usage))

    def saw_warning(self, message: str) -> None:
        sentence = _fixed_warning(message)
        if sentence and sentence not in self.warnings and len(self.warnings) < _MAX_WARNINGS:
            self.warnings.append(sentence)

    def phase_seconds(self, now: float) -> dict:
        """Each phase's seconds, from its start to the next phase's."""
        starts = sorted((at, name) for name, at in self.phase_started.items())
        ends = [at for at, _ in starts[1:]] + [now]
        seconds = {name: round(end - at, 1) for (at, name), end in zip(starts, ends)}
        return {label: seconds[name] for name, label in _PHASES if name in seconds}

    def phase_usage(self, usage: Any) -> dict:
        """Each phase's calls, tokens and cost: the counters at its start to the next phase's (``usage`` now)."""
        starts = [name for _, name in sorted((at, name) for name, at in self.phase_started.items())
                  if name in self.phase_usage_at]
        ends = [self.phase_usage_at[name] for name in starts[1:]] + [_usage_counters(usage)]
        spent = {name: {key: end[key] - self.phase_usage_at[name][key] for key in end}
                 for name, end in zip(starts, ends)}
        for counters in spent.values():
            counters["estimated_cost_usd"] = round(counters["estimated_cost_usd"], 6)
        return {label: spent[name] for name, label in _PHASES if name in spent}

    def stop(self, *, stop_reason: str, cancelled: bool, cap_breach: bool, timed_out: bool,
             incomplete: bool, blocker_count: int, cost: float, not_confirmed: int = 0,
             gaps=(), work_left: bool = False) -> None:
        """Record why a run that produced output ended, in the run card's fixed words.
        ``work_left``: a run finished early still had checklist items open when its checks ended."""
        if self.late_error:
            self.stopped_by = self.late_error
        elif cancelled or stop_reason == "cancelled":
            self.stopped_by = CANCELLED
        elif cap_breach:
            self.stopped_by = TIME_LIMIT if timed_out else COST_LIMIT
        else:
            self.stopped_by = _STOP_REASONS.get(stop_reason, FINISHED)
        self.stop_message = (_STOP_MESSAGES.get(self.stopped_by) or (_UNRESOLVED if incomplete else None)
                             or not_verified_message(gaps, updated=self.mode == "modify") or (
            f"The app was {'updated' if self.mode == 'modify' else 'generated'}, but its runtime could not be "
            f"checked: {not_checkable(gaps)}." if not_checkable(gaps) else None) or (
            f"The app was generated; {not_confirmed} finding(s) could not be confirmed and are listed "
            "for review." if not_confirmed else None))
        self.blocker_count = blocker_count
        self.not_confirmed = not_confirmed
        self.not_verified = [list(as_gap(gap)) for gap in gaps or ()]
        self.estimated_cost_usd = round(cost, 4)
        if self.stopped_by == CANCELLED:
            self.outcome = "cancelled"
        elif self.stopped_by in (TIME_LIMIT, COST_LIMIT, TURN_LIMIT):
            self.outcome = "budget_stop"
        elif self.stopped_by in (PROVIDER_ERROR, INTERNAL_ERROR, HARNESS_UNAVAILABLE):
            self.outcome = "failed"
        else:
            self.outcome = ("completed_with_blockers" if incomplete or blocker_count
                            # Work handed off unfinished is never plain "completed".
                            else "completed_unverified" if run_gaps(gaps) or self.stopped_by == HANDED_OFF
                            or (self.stopped_by == FINISHED_EARLY and work_left)
                            else "completed")


def _files(tool_calls: list) -> tuple[int, int]:
    written, edited = set(), set()
    for call in tool_calls:
        path = (call.get("input") or {}).get("path") if isinstance(call, dict) else None
        if isinstance(path, str):
            if call.get("tool") in _WRITE_TOOLS:
                written.add(path)
            elif call.get("tool") in _EDIT_TOOLS:
                edited.add(path)
    return len(written), len(edited - written)


def workflows_run(scenarios) -> int:
    """The API workflows that ran against the app (passed or failed); the others could not be run.
    No requirement is confirmed by running the app without one; the outcome does not count it."""
    return sum(1 for scenario in scenarios or ()
               if isinstance(scenario, dict) and (scenario.get("report") or {}).get("status") in ("passed", "failed"))


def _generator_calls(tool_calls: list) -> list[dict]:
    """Each generator call that succeeded, with the options it was called with (the tool log's redacted input)."""
    return [{"tool": call["tool"], "generator_id": _GENERATOR_IDS[call["tool"]],
             "options": call.get("input") if isinstance(call.get("input"), dict) else {}, "turn": call.get("turn")}
            for call in tool_calls
            if isinstance(call, dict) and call.get("tool") in _GENERATOR_IDS and call.get("success")]


def _input_diagrams(diagrams) -> list[dict]:
    """The diagrams the run read: editor type, id, title and content hash."""
    return [{"diagram_type": getattr(read, "diagram_type", None), "diagram_id": getattr(read, "diagram_id", None),
             "title": redact_text(str(getattr(read, "title", "") or ""))[0][:_MAX_TITLE_CHARS],
             "sha256": getattr(read, "sha256", None)}
            for read in list(diagrams or ())[:_MAX_INPUT_DIAGRAMS]]


def _app_name(orchestrator: Any) -> dict:
    """The name the generators gave the app, and its source: ``project``, ``model`` or ``default``."""
    name, source = resolve_app_name(getattr(getattr(orchestrator, "executor", None), "app_name", None),
                                    getattr(getattr(orchestrator, "domain_model", None), "name", None))
    return {"name": redact_text(name)[0][:_MAX_TITLE_CHARS], "source": source}


def _not_done(orchestrator: Any) -> list[dict]:
    """The checklist items neither done nor dropped: ``{id, text}`` each, capped."""
    executor = getattr(orchestrator, "executor", None)
    tasks = executor.task_snapshot() if callable(getattr(executor, "task_snapshot", None)) else []
    return [{"id": task.get("id"), "text": str(task.get("text") or "")} for task in tasks
            if not task.get("done") and not task.get("dropped")][:_MAX_NOT_DONE]


def _guard(orchestrator: Any, method: str, fallback: str | None) -> int | None:
    """A limit the orchestrator enforces (``method()``), else its ``fallback`` attribute."""
    read = getattr(orchestrator, method, None)
    if callable(read):
        return read()
    return getattr(orchestrator, fallback, None) if fallback else None


def run_section(facts: RunFacts, orchestrator: Any, *, provider: str, models: list, request_chars: int,
                request: Optional[str] = None, diagrams=(), usage: Any = None, second: Any = None) -> dict:
    """The recipe's ``run`` section, from this run's own orchestrator: never from a recipe on disk,
    which is the base run's when this one failed before writing its own.

    ``models`` are the ids that ran; only their public labels are kept. ``request`` is kept as its hash.
    ``diagrams`` are the run's ``AssembledDiagram`` reads. ``usage`` is the run's usage tracker.
    ``second`` is the run's ``SecondModel``, if it has one.
    """
    ran = [(provider, m) for m in models]
    payers = [payer(provider, facts.estimated_cost_usd)]
    if second is not None:
        ran += [(second.provider, m) for m in second.client.usage.served_models]
        other = usage.other_payer_cost_usd  # what the second model cost, when someone else pays for it
        payers = [payer(provider, facts.estimated_cost_usd - other), payer(second.provider, other)]
    labels = list(dict.fromkeys(label for label in (agent_trace.normalize_model_id(*model) for model in ran) if label))
    target = getattr(orchestrator, "target", None)
    if getattr(orchestrator, "target_generator_bound", False):
        decided_by = "approved plan"
    elif getattr(orchestrator, "_routed", False):
        decided_by = "selector"
    else:
        decided_by = "not decided"
    asks_for_frontend = getattr(orchestrator, "_asks_for_frontend", None)
    tool_calls = getattr(orchestrator, "tool_calls_log", None) or []
    written, edited = _files(tool_calls)
    validate_started = getattr(orchestrator, "phase3_started_at", None)
    if validate_started is not None:
        # The validate phase event arrives once Phase 3 has run its checks; it started earlier.
        facts.phase_started["validate"] = min(validate_started, facts.phase_started.get("validate", validate_started))
    return {
        "mode": facts.mode,
        "mode_reason": facts.mode_reason,
        "base_run_id": public_run_id(facts.base_run_id),
        "target": getattr(target, "kind", None),
        "target_decided_by": decided_by,
        "frontend_requested": bool(asks_for_frontend()) if callable(asks_for_frontend) else None,
        "generator": getattr(orchestrator, "_generator_used", None),
        "generator_id": _GENERATOR_IDS.get(getattr(orchestrator, "_generator_used", None)),
        "generators": _generator_calls(tool_calls),
        "input_diagrams": _input_diagrams(diagrams),
        "app_name": _app_name(orchestrator),
        "key_tier": key_tier(provider),
        "payer": " and ".join(sorted({who for who in payers if who != "none"}, reverse=True)) or "none",
        "models": labels,
        "limits": {
            "time_seconds": getattr(orchestrator, "max_runtime_seconds", None),
            "cost_usd": getattr(orchestrator, "max_cost_usd", None),
            # The loop's own guards (4 x max_turns each), not the max_turns the request sent.
            "turns": _guard(orchestrator, "_turn_guard", "max_turns"),
            "tool_calls": _guard(orchestrator, "_call_budget", None),
        },
        "stopped_by": facts.stopped_by,
        "stop_message": facts.recorded_stop_message(),
        # A run finished early at the user's request: the checklist items it left not done.
        "not_done": _not_done(orchestrator) if facts.stopped_by == FINISHED_EARLY else None,
        "outcome": facts.recorded_outcome(),
        "outcome_before_no_change": facts.outcome if facts.recorded_outcome() == NO_CHANGE else None,
        "warnings": list(facts.warnings),
        "duration_seconds": round(time.monotonic() - facts.started, 1),
        "phase_seconds": facts.phase_seconds(time.monotonic()),
        "phase_usage": facts.phase_usage(usage),
        "estimated_cost_usd": facts.estimated_cost_usd,
        "counts": {
            "turns": getattr(orchestrator, "total_turns", None),
            "tool_calls": len(tool_calls),
            "files_written": written,
            "files_edited": edited,
            "blockers": facts.blocker_count,
            "not_confirmed": facts.not_confirmed,
            **_instruction_count(orchestrator),
        },
        "changed_files": facts.changed_files,
        "not_verified": [{"check": kind, "reason": reason, "configured_off": off and not is_kind_limit(kind, reason),
                          **({"kind_limit": True} if is_kind_limit(kind, reason) else {})}
                         for kind, reason, off in facts.not_verified],
        "workflows_run": workflows_run([*(getattr(orchestrator, "_api_scenarios", None) or {}).values(),
                                        *(getattr(orchestrator, "_replayed_seed_workflows", None) or ())]),
        "lines": facts.lines,
        "attribution": dict(facts.attribution),
        "besser_version": get_besser_version(),
        "besser_build": get_build_sha(),
        "request_chars": request_chars,
        "request_sha256": "sha256:" + hashlib.sha256(request.encode("utf-8")).hexdigest() if request else None,
        "run_id": public_run_id(facts.run_id),
        "started_at": facts.started_at,
        "ended_at": utc_now(),
        "seed_source": facts.seed_source,
    }


def _instruction_count(orchestrator: Any) -> dict:
    """``{"instructions": n}``: the ledger items set aside as instructions to the builder (by the
    extraction or the judge), never judged and never a finding; absent while there are none."""
    count = sum(1 for verdict in getattr(orchestrator, "_requirement_verdicts", None) or ()
                if isinstance(verdict, dict) and verdict.get("kind") == INSTRUCTION_KIND)
    return {"instructions": count} if count else {}


def start_line(run_id: str, facts: RunFacts, *, provider: str, model: Optional[str], generator: Optional[str]) -> str:
    """The log line of a run's start: ``key=value``, no request text, no key."""
    return (f"spec-driven run start run_id={run_id} public_run_id={public_run_id(run_id)} mode={facts.mode} "
            f"base_run_id={facts.base_run_id or '-'} "
            f"key_tier={key_tier(provider).replace(' ', '_')} "
            f"model={agent_trace.normalize_model_id(provider, model) or provider} generator={generator or 'auto'}")


# The recipe's ``usage`` names.
_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_creation_tokens", "cache_read_tokens")
_LINE_FIELDS = ("total", "generator", "ai", "human", "unknown", "package_manager", "ai_external", "ai_this_run")


def end_line(run_id: str, facts: RunFacts, usage: Any = None) -> str:
    """The log line of a run's end, in the recipe's names; ``-`` for a value the run does not have."""
    def count(value: Any) -> Any:
        return value if isinstance(value, int) else "-"

    tokens = " ".join(f"{name}={count(getattr(usage, name, None))}" for name in _TOKEN_FIELDS)
    lines = " ".join(f"lines_{name}={(facts.lines or {}).get(name, '-')}" for name in _LINE_FIELDS)
    return (f"spec-driven run end run_id={run_id} outcome={facts.recorded_outcome() or 'failed'} "
            f"duration_seconds={time.monotonic() - facts.started:.1f} blockers={facts.blocker_count} "
            f"not_confirmed={facts.not_confirmed} "
            f"not_verified={','.join(kind for kind, _, off in facts.not_verified if not off) or '-'} "
            f"checks_off={','.join(kind for kind, why, off in facts.not_verified if off and not is_kind_limit(kind, why)) or '-'} "
            f"not_checkable={','.join(kind for kind, why, _ in facts.not_verified if is_kind_limit(kind, why)) or '-'} "
            f"estimated_cost_usd={facts.estimated_cost_usd:.4f} {tokens} {lines} "
            f"archive_written={str(facts.archive_written).lower()}")


# The commit message of a run's push, and of the one its download suggests.
RUN_COMMIT_MESSAGE = "Spec-driven app + model — BESSER"
_AI_TOKEN_COUNTS = (("input", "input_tokens"), ("cached", "cache_read_tokens"), ("output", "output_tokens"),
                    ("cache_write", "cache_creation_tokens"), ("api_calls", "api_calls"))


def ai_tokens(usage) -> Optional[str]:
    """The ``AI-Tokens`` value (``input=…, cached=…, output=…, cache_write=…, api_calls=…``) of a run's usage,
    or None when it recorded none."""
    if not isinstance(usage, dict):
        return None
    counts = [(name, usage.get(key)) for name, key in _AI_TOKEN_COUNTS]
    counts = [(name, n) for name, n in counts if isinstance(n, int) and not isinstance(n, bool) and n > 0]
    return ", ".join(f"{name}={n}" for name, n in counts) or None


def commit_trailers(recipe: dict, run_id: Optional[str]) -> list[tuple[str, Optional[str]]]:
    """The trailers of a commit carrying the run ``recipe`` describes (``run_id``, its public id, when it
    names none)."""
    history = recipe.get("history")
    modified = bool(history) and isinstance(history[-1], dict) and history[-1].get("mode") == "modify"
    run = recipe.get("run") if isinstance(recipe.get("run"), dict) else {}
    return [
        ("AI-Tool", f"besser-spec-driven-agent/{get_besser_version()}"),
        ("AI-Model", recipe.get("llm_model")),
        ("AI-Role", "code-transformation" if modified else "code-generation"),
        ("AI-Tokens", ai_tokens(recipe.get("usage"))),
        ("BESSER-Run", run.get("run_id") or run_id),
        ("BESSER-Base-Run", run.get("base_run_id")),
    ]
