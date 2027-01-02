"""Phase 3: validate the delivered tree, repair it, and keep only repairs that help.

Each fix attempt targets the editable blockers (``severity == "blocker"``), and
the authorization warnings that show their effect (``_repair_targets``), and
may edit only the files they name, their neighbours and new files
(``repair_scope``). No tool is forced. An attempt that edits nothing ends the
loop; one that edits is kept only if it retires a blocker it faced without
adding an observed failure or blockers (``_attempt_not_kept``), else the tree
from before it is restored. An attempt that had retired or changed a blocker
gets one more attempt from that tree, told what broke; otherwise, or after a
second revert in a row, the loop ends.

Snapshot/rollback lives here too because it is the same decision: the snapshot
is re-taken after every kept attempt, so it always holds the tree the next
attempt starts from.

Mixed into ``LLMOrchestrator``; all run state is reached through ``self``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import time
from collections import Counter
from collections.abc import Callable

from besser.spec_driven_agent.agent.compaction import _count_tokens, estimate_prefix_tokens, served_window
from besser.spec_driven_agent.agent.model_inspection import model_recap
from besser.spec_driven_agent.agent.edit_apply import gutter_line
from besser.spec_driven_agent.agent.history_eviction import (
    without_rejected_edit_drafts,
)
from besser.spec_driven_agent.errors import (
    ContextBudgetExceeded,
    ContextWindowExceeded,
    DeadlineReached,
    InvalidApiKeyError,
)
from besser.spec_driven_agent.planning import requirements_ledger as _requirements_ledger
from besser.spec_driven_agent.planning.action_inventory import (
    collect_action_endpoints,
    format_action_inventory,
)
from besser.spec_driven_agent.agent.prompt_builder import _INVENTORY_FILE_LINE, DROPPED_RULES_NOTE, build_inventory
from besser.spec_driven_agent.agent.design_system import find_design_css
from besser.spec_driven_agent.agent.tools import (
    DESIGNED_PAGE_EXCEPTION, EDIT_RECOVERY_LADDER,
)
from besser.spec_driven_agent.planning.model_rules import DROPPED
from besser.spec_driven_agent.planning.mutation_inventory import build_mutation_manifest, route_serves
from besser.spec_driven_agent.model_serializer import serialize_domain_model, to_prompt_json
from besser.spec_driven_agent.providers.llm_client import ClaudeLLMClient, SYSTEM_CACHE_SPLIT
from besser.spec_driven_agent.pipeline.constants import (
    FINISH_NOW_DETAIL,
    PROVIDER_WINDOW_REFUSAL,
    _MAX_TOOLCHAIN_FIX_ITERATIONS,
    _PHASE3_CREATE_EVIDENCE_REMINDER,
    _PHASE3_FIX_CALLS,
    _PHASE3_STAGNANT_CALLS,
    _ROLLBACK_DISCARD_DIR,
    _ROLLBACK_PRESERVED,
    _RUNTIME_FAILED,
    _RUNTIME_OK,
    _RUNTIME_FATAL_SOURCE_PREFIXES,
    _RUNTIME_OBSERVED_FAILURE_PREFIXES,
    _SNAPSHOT_IGNORED_DIRS,
    _SNAPSHOT_STAGING_DIR,
    _WRITE_TOOLS_ON_RECORD,
    _tool_use_blocks,
)
from besser.spec_driven_agent.pipeline.repair_scope import edit_scope, named_locations
from besser.spec_driven_agent.state.checkpoint import _SNAPSHOT_DIR
from besser.spec_driven_agent.state.record_seal import (
    drop_snapshot_seal,
    keep_snapshot_seal,
    restore_snapshot_seal,
)
from besser.spec_driven_agent.state.tracing import (
    EVENT_EDIT_SCOPE,
    EVENT_PHASE_ENTER,
    EVENT_PHASE_EXIT,
    EVENT_ROLLBACK,
    EVENT_SNAPSHOT,
    EVENT_TURN_END,
    EVENT_TURN_START,
    EVENT_VALIDATION_ISSUE,
)
from besser.spec_driven_agent.validation.api_probe import confirmed_create_paths
from besser.spec_driven_agent.validation.authorization_probe import sent_to_repair
from besser.spec_driven_agent.validation.constructibility import CONSTRUCTED, tested_route
from besser.spec_driven_agent.validation.issues import (
    COMPILER_PREFIXES,
    OPEN_SINCE_PREVIOUS,
    PHASE3_SKIPPED,
    RUNTIME_CHECK_UNVERIFIED,
    ValidationIssue,
    _classify_issue,
    _hard_blockers,
    could_not_run,
    hidden_families,
    partly_reported,
    is_completion_issue,
    judge_ran,
    required_check_unverified,
    requirement_status,
    unresolved_defects,
)
from besser.spec_driven_agent.validation.toolchain import (
    _toolchain_commands_for,
)
from besser.utilities.workspace_fs import copy_plain_file, copytree_plain, is_plain_entry, open_plain, walk_plain

logger = logging.getLogger(__name__)


# Blockers one fix prompt lists. One missing import was reported as 105; a
# round repairs a few causes and the next validation lists what is left.
_FIX_PROMPT_MAX_BLOCKERS = 30
# A longer blocker is cut in the fix prompt. Tracebacks ran to 3,300 chars; a
# create contract with its fix site and remedy runs to about 1,000, kept whole.
# The tail survives the cut: a traceback ends with the error itself.
_FIX_PROMPT_BLOCKER_CHARS = 1_200
_FIX_PROMPT_BLOCKER_TAIL_CHARS = 300
# Same shape ``_apply_scenario_evidence`` matches: (backend, path).
_CREATE_UNVERIFIED = re.compile(r"create unverified: (.+?): POST (\S+) -")
# Paths the fix prompt lists: the files the run has edited, and an attempt's edit scope.
_FIX_PROMPT_MAX_EDITED = 40
_FIX_PROMPT_MAX_SCOPE_FILES = 40
# Masked when attempts compare findings: an edit moves the lines and columns of the
# errors it leaves. Other numbers (``/e2/`` and ``/e3/``) tell findings apart.
_LINE_NUMBERS_RE = re.compile(r"line \d+|:\d+(?::\d+)?|\(\d+,\d+\)")
# The route a runtime finding names: ``create contract: backend: POST /order/ - ...``
# (``GET`` for a ``read contract:``). An update or delete keeps its method, which the route alone does not tell.
_ROUTE_TESTED = r"(?:(?:POST|GET) (?=/)|(?=(?:PUT|DELETE) ))((?:[A-Z]+ )?\S+) - "
_POST_ROUTE_RE = re.compile(": " + _ROUTE_TESTED)
# What a runtime finding tests: its kind, backend and route. Its text is the error seen there.
_RUNTIME_TARGET_RE = re.compile(
    r"(?:runtime unverified: )?(create contract|action call|create unverified|action unverified|read contract): "
    r"(\S+): " + _ROUTE_TESTED)
# A probe verdict that says nothing about the create itself: the app refused the probe's account,
# or the create needs a record of an entity the probe could not create.
_NOT_REACHED = ("unauthorized", "unresolved")
# The probe's generated input, quoted in a runtime finding: not part of the error.
_PROBE_INPUT_RE = re.compile(r"attempted input: .*?(?=\. Th(?:is|ese) )", re.S)
# An object's memory address in an exception text (``<Order at 0x7f...>``): new in every process.
_ADDRESS_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
# Characters of the current text of the files the blockers name, pasted into a fix prompt.
_FIX_PROMPT_FILE_CHARS = 24_000
# Share of a known served window the whole serialized model may take in the repair
# prompt. Past it the prompt carries a recap and read_model answers the rest. On a
# 32k window the schemas (~3k tokens), the fix request, the history and a 4k reply
# need the other 90%; a 1M window keeps the whole section for any real model, and
# gpt-4o (128k) keeps it to ~100 classes, so today's default models are unchanged.
_REPAIR_MODEL_WINDOW_SHARE = 0.10
_MODEL_RECAP_NOTE = (
    "The model is too large for this model's context window, so it is recapped below: every class, "
    "enumeration, association with its multiplicities and generalization. read_model with a class "
    "name returns its attributes and types, methods, association ends and constraints; the fix "
    "request details the classes its findings name.")


def _repair_targets(issues: list[ValidationIssue]) -> list[ValidationIssue]:
    """What a fix attempt repairs: the blockers, and the warnings the authorization check
    sends to repair (``sent_to_repair``). Those stay warnings: whether the run ends with
    blockers, and whether it is complete, is decided by the blockers alone."""
    return [issue for issue in issues if issue.severity == "blocker"
            or (issue.severity == "warning" and sent_to_repair(issue.message))]


# What a fix attempt facing authorization findings is told: the check is not one validate_app runs.
_AUTHORIZATION_REPAIR_NOTE = (
    "Findings that start with `authorization:` come from a check of the running app that validate_app does not "
    "run, so validate_app reporting no blocker does not settle them; the harness runs it again when this attempt "
    "ends. The app already has its own accounts and login, so this is not inventing authentication: make each "
    "route named require that login and act only on the caller's own records (or, for an account record, only "
    "on the caller's own account); keep the route and what it does for its owner. A password changes only "
    "through a route that checks the current one, and no response returns a password or its hash.")


# Opens an attempt's first message when its system prompt is the customization loop's, which
# asks for the whole request.
_REPAIR_START = (
    "The customization work is over: this is a repair. Act only on the blockers and findings listed in this "
    "message; do no other work of the request, its requirements or the checklist.")


def clip_finding(text: str) -> str:
    """*text* cut to ``_FIX_PROMPT_BLOCKER_CHARS``, keeping its head and its tail."""
    if len(text) <= _FIX_PROMPT_BLOCKER_CHARS:
        return text
    head = _FIX_PROMPT_BLOCKER_CHARS - _FIX_PROMPT_BLOCKER_TAIL_CHARS
    cut = len(text) - _FIX_PROMPT_BLOCKER_CHARS
    return f"{text[:head]} [... {cut} chars cut ...] {text[-_FIX_PROMPT_BLOCKER_TAIL_CHARS:]}"


# How a failing ``test_api`` workflow is reported: the prefix, its name, `` failed:``.
_API_SCENARIO_PREFIX = "api scenario: "


def _failed_workflow(message: str) -> str | None:
    """The name of the ``test_api`` workflow a finding reports as failing, else None."""
    if not message.startswith(_API_SCENARIO_PREFIX):
        return None
    return message[len(_API_SCENARIO_PREFIX):].partition(" failed:")[0]


def _finding_key(message: str):
    """What a finding tests, as attempts compare findings: a runtime finding by its kind,
    backend and route, any other by its message with line numbers masked (an edit moves
    the lines of the errors it leaves)."""
    target = _RUNTIME_TARGET_RE.match(message)
    return target.groups() if target else _LINE_NUMBERS_RE.sub("#", message)


def _finding_text(message: str) -> str:
    """The error a finding reports, with line numbers, memory addresses and the probe's input masked."""
    text = _PROBE_INPUT_RE.sub("attempted input: #", message)
    return _LINE_NUMBERS_RE.sub("#", _ADDRESS_RE.sub("0x#", text))


def _blocker_kind(message: str) -> str:
    """The blocker's prefix, e.g. ``tsc [frontend]`` or ``Syntax error in``."""
    head = message.split(":", 1)[0]
    words = head.split()
    return " ".join(words[:3]) if len(words) > 3 else head


# Blockers about source that does not parse, compile or import. Any other
# blocker - an observed failure, a contract, a requirement, or a kind added
# later - keeps the behaviour sections in the fix prompt.
_SOURCE_DEFECT_PREFIXES = _RUNTIME_FATAL_SOURCE_PREFIXES + (
    "ruff:", *COMPILER_PREFIXES, "frontend build [", "dependency conflict in",
)

# A requirement text at least this long is cited by id wherever a blocker
# quotes it; a shorter one could match unrelated text and saves little.
_CITED_REQUIREMENT_MIN_CHARS = 60
# What a no-edit fix attempt's observations name for a re-judge: enough to show what it looked at,
# bounded with the judge's feedback (``requirements_ledger._MAX_ATTEMPT_OBSERVED_CHARS``).
_OBSERVED_PATHS = 10
_OBSERVED_RESPONSES = 12


def _cite_ledger_requirements(message: str, requirements: list[dict]) -> str:
    """Name a requirement the ledger already quotes by its id, not its text again.

    A conversion-recovery requirement runs to ~900 chars and was pasted three
    times per prompt: the ledger, its ``requirement:`` blocker and its
    ``task incomplete:`` blocker. The ledger keeps the one full copy.
    """
    for requirement in requirements:
        rid, text = f"R{requirement['id']}", requirement["text"]
        message = message.replace(f"{rid} — {text}", rid)
        if len(text) >= _CITED_REQUIREMENT_MIN_CHARS:
            message = message.replace(text, f"{rid} (text in the requirements ledger)")
    return message


def _located(message: str, found: list[tuple[str, int | None]]) -> str:
    """`` [in: a.py line 3, b.tsx]``: the workspace files a blocker names that it
    does not already spell as workspace paths (a project-relative or partial path)."""
    places = [f"{rel} line {line}" if line else rel for rel, line in found]
    places = [place for place in places if place not in message]
    return " [in: " + ", ".join(places) + "]" if places else ""


def _fix_prompt_blocker_lines(ranked: list[ValidationIssue], requirements: list[dict],
                              named: dict[str, list] | None = None) -> list[str]:
    """The fix prompt's blocker bullets, in priority order, capped in count and length,
    each with the workspace files it names (``named``, by message).

    Only the prompt is capped; Phase 3 records and reports every blocker.
    """
    named = named or {}
    lines = []
    for issue in ranked[:_FIX_PROMPT_MAX_BLOCKERS]:
        lines.append(f"- {clip_finding(_cite_ledger_requirements(issue.message, requirements))}"
                     f"{_located(issue.message, named.get(issue.message, []))}")
    rest = ranked[_FIX_PROMPT_MAX_BLOCKERS:]
    if rest:
        kinds = Counter(_blocker_kind(issue.message) for issue in rest)
        summary = ", ".join(f"{kind} x{count}" for kind, count in kinds.most_common())
        lines.append(f"- (+{len(rest)} more blockers of these kinds: {summary}; "
                     "the next validation lists them again)")
    return lines


def _no_edit_exit_reason(attempt: int, calls: list[dict]) -> str:
    """Name the edit-less round that ended the loop by what it actually did.

    Only a round with no tool call at all is a replay. A round of other tool
    calls stops the loop too, but earlier rounds may well have edited, so the
    label must not read as though the repair never touched the editor; a round
    whose edits were all refused says so.
    """
    if not calls:
        return f"replay (attempt {attempt} called no tool)"
    counts: dict[str, int] = {}
    for entry in calls:
        counts[entry["tool"]] = counts.get(entry["tool"], 0) + 1
    failed = sum(1 for entry in calls if not entry.get("success"))
    plural = "s" if len(calls) != 1 else ""
    tools = ", ".join(f"{tool} x{n}" for tool, n in counts.items())
    if any(entry["tool"] in _WRITE_TOOLS_ON_RECORD for entry in calls):
        return (f"no successful edit (attempt {attempt} made {len(calls)} tool call{plural}, "
                f"{failed} failed: {tools})")
    failed_note = f", {failed} failed" if failed else ""
    return (f"no edit attempted (attempt {attempt} made {len(calls)} tool call{plural}, "
            f"none an edit{failed_note}: {tools})")


def counted(count: int, noun: str) -> str:
    """``1 blocker`` / ``3 blockers``: a count as the run card's progress line says it."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def _fixing_blockers(blockers: list[ValidationIssue], round_issues: list[ValidationIssue]) -> str:
    """A fix attempt's step: what it faces, by count, never by internal ids.

    The round's blocker count (``FindingsEvent``) also counts checks that could
    not run; no edit settles those, so the attempt says it leaves them.
    """
    not_run = sum(1 for issue in round_issues if issue.severity != "blocker" and is_completion_issue(issue))
    # The authorization warnings ``_repair_targets`` adds are no blockers, and are not called ones.
    authorization = sum(1 for issue in blockers if issue.severity != "blocker")
    blockers = [issue for issue in blockers if issue.severity == "blocker"]
    about_requirements = sum(1 for issue in blockers if issue.message.startswith("requirement "))
    notes = ([f"{about_requirements} about requirements"] if about_requirements else []) + (
        [f"{not_run} {'is a check' if not_run == 1 else 'are checks'} that could not run"] if not_run else [])
    head = (f"fixing {len(blockers)} of {counted(len(blockers) + not_run, 'blocker')}" if not_run
            else f"fixing {counted(len(blockers), 'blocker')}")
    if authorization:
        head = (f"{head} and " if blockers or not_run else "fixing ") + counted(authorization, "authorization finding")
    return head + (f" ({'; '.join(notes)})" if notes else "")


def _edited_paths(calls: list[dict]) -> list[str]:
    """Workspace paths the successful, not rolled-back write calls in ``calls`` touched, last write last."""
    paths: dict[str, None] = {}
    for call in calls:
        path = (call.get("input") or {}).get("path") if isinstance(call.get("input"), dict) else None
        if (call.get("tool") in _WRITE_TOOLS_ON_RECORD and call.get("success")
                and not call.get("rolled_back") and isinstance(path, str)):
            paths.pop(path, None)
            paths[path] = None
    return list(paths)


def _reduced_fix_prompt(parts: list[str], context: tuple[int, int], files: tuple[int, int],
                        seeded: list[str], excerpts: list[str]) -> str:
    """A fix prompt for a window that cannot hold the whole one.

    The instructions, every finding in full, the edit scope and the toolchain
    commands stay. The workspace context (``parts[context]``) and the file bodies
    and excerpts (``parts[files]``) become references the model can re-read.
    """
    (context_at, context_end), (files_at, files_end) = context, files
    references = [f"- {rel} (whole file)" for rel in seeded] + [
        "- " + block.strip().splitlines()[0].rstrip(":") for block in excerpts]
    context_note = ["## Current files and handlers",
                    "Left out to fit the model's context window: list_files, search_in_files and "
                    "read_file show the files, routes and handlers; read_model shows the domain "
                    "model's classes.", ""] if context_end > context_at else []
    files_note = ["", "The files these blockers name, left out to fit the model's context window. "
                      "Read each with read_file before editing it (offset/limit for the lines named):",
                  *references] if references else []
    return "\n".join(parts[:context_at] + context_note + parts[context_end:files_at] + files_note
                     + parts[files_end:])


class Phase3RepairMixin:
    """_run_phase3_validation and friends; see the module docstring."""

    #: When the run's first Phase 3 validation started (``time.monotonic``): the run record's phase timing.
    phase3_started_at: float | None = None
    #: Seconds from ``phase3_started_at`` to the end of the latest validation (a resume runs Phase 3 again).
    phase3_seconds: float | None = None
    #: What the last kept fix attempt did, for the next attempt's prompt.
    _repair_last_outcome: str | None = None
    #: The customization loop's ``(model, system prompt, tools)``: what the provider has cached of this run.
    _main_loop_prefix: tuple[str | None, str, list[dict]] | None = None

    def _complete_repair_if_verified(self) -> None:
        # A handoff with checklist items still open or blocked stays one: nothing did that work.
        # So does a cut at a budget share with no checklist to show the work was finished.
        if self._phase2_stop_reason == "validation_required" and not (
                self.executor.open_tasks() or self.executor.blocked_tasks()
                or (self._phase2_cut_at_share and not self.executor.task_snapshot())):
            self._phase2_exited_cleanly = True
            self._phase2_stop_reason = "completed"

    def _phase3_stop_requested(self, *, check_turn_budget: bool = True) -> str | None:
        """One stop gate for repair turns and the validation calls between them.

        ``check_turn_budget=False`` asks for validation only, which needs time
        before the cap for its checks and is free; a repair turn is an LLM call,
        so it also needs spend, quota, turns and time for that call.
        """
        reason = None
        if self.deadline.checks_out_of_time():
            reason = "runtime budget exhausted"
        elif self.deadline.cancelled:
            reason = "cancellation requested"
        elif self._phase3_interrupted:
            reason = "repair interrupted before verification completed"
            if self._phase3_interrupt_detail:
                reason = f"{reason} ({self._phase3_interrupt_detail})"
        if reason:
            self._phase3_interrupted = True
            return reason
        if not check_turn_budget:
            return None
        # No further repair turn, but the attempt so far is still checked.
        if self.max_cost_usd is not None and self.client.usage.estimated_cost >= self.max_cost_usd:
            return "cost budget exhausted"
        if self._phase2_quota_exhausted:
            return "provider quota exhausted in Phase 2"
        if self._tool_calls_executed() >= self._call_budget():
            return "tool-call budget exhausted"
        if self.total_turns >= self._turn_guard():
            return "turn budget exhausted"
        if self.deadline.out_of_time():
            return "runtime budget exhausted"
        return None

    def _repair_obligations_revision(self) -> str:
        """Test corrections and checklist changes are progress without source edits,
        and so are requirement citations ``validate_app`` accepted: a fix attempt
        that moves one is checked again.

        The scenario KEY deliberately does NOT move it: the model may pass its
        own ``scenario_id``, so re-registering identical requests under a new
        name would mint a new entry. Only distinct scenario CONTENT counts, so
        a rename is not a new obligation.
        """
        tasks = self.executor.task_snapshot()
        scenarios = sorted(
            json.dumps(record["scenario"], sort_keys=True)
            for record in self._api_scenarios.values()
        )
        # ``validate_app`` citations change a verdict's status in place.
        verdicts = sorted(json.dumps([verdict.get("id"), verdict.get("status")], default=str)
                          for verdict in self._requirement_verdicts)
        payload = {"tasks": tasks, "scenarios": sorted(set(scenarios)), "verdicts": verdicts}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _run_phase3_validation(self) -> None:
        """Validate, repair, then apply the runtime exit gate.

        The gate runs on EVERY exit from the repair cycle - clean, stalled,
        budget-exhausted or crashed - so a dead app cannot leave through any
        of them quietly. See ``_apply_runtime_gate``.
        """
        if self.phase3_started_at is None:
            self.phase3_started_at = time.monotonic()
        self._offer_test_api()
        # Announced before the first check, which can take minutes (npm, tsc), so
        # that time is counted as validation, not as the phase before it.
        self._emit_progress(self.total_turns, "__validating__", "")
        try:
            self._run_phase3_repair_cycle()
        finally:
            self._apply_runtime_gate()
            self.phase3_seconds = time.monotonic() - self.phase3_started_at
        self._report_validation_step("Packaging the result")

    def _report_validation_step(self, message: str) -> None:
        """Name what Phase 3 is doing now on the run card: one check or LLM call can take minutes."""
        self._emit_progress(self.total_turns, "__validation_step__", message)

    def _report_round_step(self, step: str) -> None:
        """A step of the current validation round, e.g. "First check: building the frontend"."""
        self._report_validation_step(f"{self._validation_round}: {step}")

    def _begin_validation_round(self, label: str) -> None:
        self._validation_round = label
        self._report_round_step("checking the code for errors")

    def _report_findings(self, attempt: int, issues: list[ValidationIssue], restored: bool = False) -> None:
        """Hand one validation round to ``on_findings`` (the run card's findings-and-repairs view).

        Best-effort: a failing listener never stops the repair loop.
        """
        # A round settles checklist items from the current tree.
        self._report_checklist()
        if not self.on_findings:
            return
        try:
            self.on_findings(attempt, list(issues), restored=restored)
        except Exception:
            logger.warning("Phase 3: reporting findings of attempt %d failed", attempt, exc_info=True)

    def _run_phase3_repair_cycle(self) -> None:
        """
        Lightweight validation of generated output. If issues found,
        give the LLM a few turns to fix them.

        Checks (no network, no Docker, instant unless the toolchain
        runs — tsc / cargo / kotlinc each have their own timeout):
        - Python syntax on all .py files
        - Dockerfiles reference files that exist
        - package.json exists if Dockerfile uses npm
        - npm ci -> npm install (common LLM mistake)
        - ``ruff`` lint (if installed)
        - the app booted in a subprocess: mappers configure, and every
          entity can be created through its own create endpoint
        - ``tsc --noEmit`` on every tsconfig (if tsc installed)
        - ``cargo check`` on every Cargo.toml (if cargo installed)
        - ``kotlinc`` on every Kotlin source root (if kotlinc installed)
        - ``javac`` on every Java module (if javac installed)

        Per-project failures feed a repair/recheck loop bounded by the
        remaining turn, cost and runtime budgets. An attempt that writes
        nothing, one unchanged/repeated source state, or two rounds that edit
        the tree without improving its score stop retries; unresolved blockers
        remain explicitly incomplete, never accepted as verified output.
        """
        # The final allowed editing turn still deserves validation. The turn
        # cap prevents another repair interaction, not local checks/final review.
        stop_reason = self._phase3_stop_requested(check_turn_budget=False)
        if stop_reason:
            logger.warning("Skipping Phase 3 -- %s", stop_reason)
            self._phase3_exit_reason = f"skipped: {stop_reason}"
            # Not confirmed: nothing was checked, so nothing was seen to fail.
            self._validation_issues.append(_classify_issue(
                f"{PHASE3_SKIPPED}: {stop_reason}. "
                "The current application has not completed final verification."
            ))
            if self._checkpoint_phase == "phase3":
                self._save_phase3_checkpoint()
            return

        # A resumed repair has run attempts already: its first sweep is not the run's first check.
        self._begin_validation_round(
            "Check after resuming" if self._repair_progress.get("attempts_run") else "First check")
        issues = self._collect_validation_issues()

        if not issues:
            logger.info("Phase 3: Validation passed -- no issues found")
            self._phase3_exit_reason = "validation clean"
            self._validation_issues = self._with_model_contract([])
            self._complete_repair_if_verified()
            if self._checkpoint_phase == "phase3":
                self._save_phase3_checkpoint()
            return

        # Always record everything in the recipe — severity decides what
        # gets fixed automatically.
        blockers_before = [i for i in issues if i.severity == "blocker"]
        targets_before = _repair_targets(issues)
        warnings_before = [i for i in issues if i.severity == "warning"]
        styles_before = [i for i in issues if i.severity == "style"]
        logger.warning(
            "Phase 3: Found %d issues (%d blocker / %d warning / %d style)",
            len(issues), len(blockers_before), len(warnings_before), len(styles_before),
        )
        for issue in issues:
            logger.warning("  [%s] %s", issue.severity, issue.message)
        self._validation_issues = self._with_model_contract(issues)
        if not blockers_before:
            self._complete_repair_if_verified()
        if self._checkpoint_phase == "phase3":
            self._save_phase3_checkpoint()

        self._emit_progress(
            self.total_turns,
            "validation",
            f"{len(blockers_before)} blockers / {len(issues)} total",
        )
        self._report_findings(0, issues)

        # Auto-fix is opt-in (default off). Industry pattern: report by
        # default, fix on request. Avoid the LLM running ``npm install`` —
        # post-install hooks execute arbitrary code from chosen packages.
        if not self.auto_fix_issues:
            logger.info(
                "Phase 3: auto_fix_issues=False — issues recorded, no LLM fix loop."
            )
            self._phase3_exit_reason = "auto-fix disabled"
            return
        # The user asked the run to stop working: its findings are reported, not repaired.
        if self._phase2_stop_detail == FINISH_NOW_DETAIL:
            logger.info("Phase 3: %s - issues recorded, no LLM fix loop.", FINISH_NOW_DETAIL)
            self._phase3_exit_reason = FINISH_NOW_DETAIL
            return

        # Auto-fix only consumes BLOCKER issues and the authorization warnings
        # ``_repair_targets`` adds. Style notes (truncation counts) and soft
        # warnings (tsc type hints) are left as-is; they don't justify burning LLM turns.
        if not targets_before:
            self._phase3_exit_reason = "no blocker-class issues"
            logger.info(
                "Phase 3: auto_fix_issues=True but no blocker-class issues — "
                "skipping LLM fix loop. %d non-blocker issue(s) recorded.",
                len(warnings_before) + len(styles_before),
            )
            return

        # Validation itself rewrites files (npm ci -> npm install, dependency
        # pins, the vite config). Re-snapshot so the rollback target is the
        # tree ``issues`` describe, not the one before those rewrites.
        if self._create_snapshot():  # a failed one keeps the previous target, and is no trace event
            self._trace.write(EVENT_SNAPSHOT, before_phase="phase3_fix_loop")

        # An attempt that edits the tree is kept only if it moves it forward
        # (``_attempt_not_kept``); otherwise the tree before it is restored and
        # the loop ends, after one more attempt from that tree when the reverted
        # one had made progress. A kept tree is the next attempt's rollback target. An
        # attempt that edits nothing continues the loop only if its evidence
        # retired a blocker, or once after every write it tried was refused.
        current_issues = list(issues)
        current_blockers = targets_before
        current_score = self._phase3_tree_score(targets_before, issues)
        # A resumed repair keeps the blocker sets it reached before it was cut.
        seen = {self._blocker_state_key(targets_before), *self._repair_progress.get("seen_states", [])}
        # Set when the tree an attempt left was replaced: an interrupted
        # attempt's unvalidated edits, or an attempt that was not kept.
        restored = False
        # The notes of reverted attempts a retry followed: later findings replace them otherwise.
        rollback_notes: list[ValidationIssue] = []
        last_issues = list(issues)
        attempts_run = self._repair_progress.get("attempts_run", 0)
        self._repair_last_outcome = None
        retried_refusals = retried_revert = False

        def checkpoint_progress() -> None:
            self._repair_progress = {"attempts_run": attempts_run, "seen_states": sorted(seen)}
            if self._may_save_phase3_checkpoint():
                self._save_phase3_checkpoint()

        max_attempts = max(_MAX_TOOLCHAIN_FIX_ITERATIONS, self._turn_guard() - self.total_turns)
        # Which rule ends this loop, for the trace: report-only.
        exit_reason = "attempt cap"
        for _ in range(max_attempts):
            stop_reason = self._phase3_stop_requested()
            if stop_reason:
                logger.warning("Phase 3: %s; preserving unresolved findings", stop_reason)
                exit_reason = stop_reason
                break
            if self._only_unlocated_citations_remain(current_blockers):
                logger.warning("Phase 3: every blocker is a requirement citation the judge could not "
                               "locate after its citation-repair round; no fix attempt can change it")
                exit_reason = "only unlocated requirement citations remain"
                break
            is_first_attempt = attempts_run == 0
            attempts_run += 1
            self._validation_round = f"Fix attempt {attempts_run}"
            self._report_round_step(_fixing_blockers(current_blockers, last_issues))
            self._trace.write(
                EVENT_PHASE_ENTER,
                phase="phase3_fix_attempt",
                attempt=attempts_run,
                blockers=len(current_blockers),
            )
            revision_before = self._workspace_revision()
            obligations_before = self._repair_obligations_revision()
            installs_before = self._install_state()
            probe_before = (getattr(self, "_runtime_probe_cache", None), getattr(self, "_runtime_probe_facts", None))
            booted_before = self._booted(current_blockers, revision_before)
            reports_before = {key: record.get("report") for key, record in self._api_scenarios.items()}
            # A rollback undoes this attempt only: an earlier one may have corrected a workflow and no file.
            self._keep_workflows()
            checkpoint_progress()
            log_before = len(self.tool_calls_log)
            try:
                edits = self._invoke_phase3_fix_loop(current_blockers, is_first_attempt)
            except Exception as exc:
                # e.g. an auth failure, which must propagate - but not leave
                # the attempt's unverified edits behind as the deliverable.
                if revision_before != self._workspace_revision():
                    self._discard_unverified_attempt(
                        f"{type(exc).__name__}", current_issues, attempts_run)
                raise
            round_calls = self.tool_calls_log[log_before:]
            source_changed = revision_before != self._workspace_revision()
            # Installed dependencies are outside the revision, yet decide what tsc and a build resolve.
            obligations_changed = (obligations_before != self._repair_obligations_revision()
                                   or installs_before != self._install_state()
                                   or any(call["tool"] in ("install_dependencies", "run_command")
                                          and call.get("success") for call in round_calls))
            checkpoint_progress()
            if not edits:
                logger.warning(
                    "Phase 3: attempt %d ended with no successful edit (verification changed=%s)",
                    attempts_run, obligations_changed,
                )

            # A stop during a repair is not permission to issue another paid
            # coverage judgment. Preserve last-known findings and the checkpoint.
            mid_attempt_stop = self._phase3_stop_requested(check_turn_budget=False)
            if mid_attempt_stop:
                exit_reason = mid_attempt_stop
                # This attempt's edits were never validated. Ship the tree
                # that was, not an unverified one.
                if source_changed and self._discard_unverified_attempt(mid_attempt_stop, current_issues, attempts_run):
                    restored = True
                break
            # An attempt that edited nothing on requirement verdicts alone is evidence about them: they
            # are judged again with what it observed, and the re-check below reads the new verdicts.
            rejudged = not source_changed and self._rejudge_on_attempt_evidence(
                attempts_run, current_blockers, round_calls, reports_before)
            obligations_changed = obligations_changed or rejudged
            if not source_changed and not obligations_changed:
                # Nothing moved on disk or in the evidence: a re-check would find the same.
                self._trace.write(
                    EVENT_PHASE_EXIT, phase="phase3_fix_attempt", attempt=attempts_run,
                    blockers_remaining=len(current_blockers), source_changed=False,
                    successful_writes=edits or 0,
                )
                refused = self._refused_writes(round_calls)
                if refused and not retried_refusals:
                    # Every write was refused: the next attempt is told why (measured: after
                    # such a round the next one wrote 57% of the time and cut blockers 20%).
                    retried_refusals = True
                    self._repair_last_outcome = (
                        f"Fix attempt {attempts_run} changed nothing: every write it tried was refused. "
                        + " ".join(refused))
                    logger.warning("Phase 3: attempt %d had every write refused; one more attempt", attempts_run)
                    continue
                logger.warning("Phase 3: attempt %d changed nothing; ending the fix loop", attempts_run)
                exit_reason = _no_edit_exit_reason(attempts_run, round_calls)
                break
            retried_refusals = False
            # Re-validate: re-running the checks is the only evidence that
            # the repair actually compiles.
            self._begin_validation_round(f"Re-check after fix attempt {attempts_run}")
            issues_after = self._collect_validation_issues()
            blockers_after = _repair_targets(issues_after)
            if (self._phase3_tree_score(blockers_after, issues_after)[1] > current_score[1]
                    and not self._phase3_stop_requested(check_turn_budget=False)):
                # One probe that did not run can be a slow machine, not a hung
                # startup: measure the same tree once more before ranking it.
                logger.warning("Phase 3: attempt %d: the runtime probe did not measure a backend it "
                               "measured before; measuring the same tree again.", attempts_run)
                self._runtime_probe_cache = None
                issues_after = self._collect_validation_issues()
                blockers_after = _repair_targets(issues_after)
            score_after = self._phase3_tree_score(blockers_after, issues_after)
            self._trace.write(
                EVENT_PHASE_EXIT,
                phase="phase3_fix_attempt",
                attempt=attempts_run,
                blockers_remaining=len(blockers_after),
                source_changed=source_changed,
                successful_writes=edits or 0,
            )

            hidden = self._hidden_before(current_issues, probe_before[1], revision_before)
            facts_after = getattr(self, "_runtime_probe_facts", None)
            facts_after = (facts_after[1] if facts_after and facts_after[0] == self._workspace_revision() else None)
            facts_before = probe_before[1][1] if probe_before[1] and probe_before[1][0] == revision_before else None
            out_of_reach = self._behind_a_refusal(current_blockers, facts_before, facts_after)
            not_kept = self._attempt_not_kept(
                current_blockers, blockers_after, hidden, judge_ran(issues_after),
                booted_before, self._booted(blockers_after, self._workspace_revision()),
                current_score, score_after,
                before_facts=facts_before, after_facts=facts_after, after_issues=issues_after)
            if not_kept and source_changed:
                progressed = (self._retired(current_blockers, blockers_after, judge_ran(issues_after),
                                            after_issues=issues_after, out_of_reach=out_of_reach)
                              or self._still_failing(current_blockers, blockers_after) or out_of_reach)
                restored = self._revert_attempt(attempts_run, not_kept, issues_after, probe_before)
                if restored and progressed and not retried_revert:
                    # It moved some blockers but broke something: one more attempt from the
                    # restored tree, told what broke. A second revert in a row ends the loop.
                    retried_revert = True
                    rollback_notes.append(self._validation_issues[-1])  # the note _revert_attempt adds
                    self._repair_last_outcome = (
                        f"Fix attempt {attempts_run} was rolled back: {not_kept}. The tree from before it is "
                        "restored, so the blockers below are the ones it faced. Repair them without causing that.")
                    logger.warning("Phase 3: attempt %d was reverted after progress; one more attempt", attempts_run)
                    continue
                exit_reason = (f"attempt {attempts_run} reverted: {not_kept}" if restored
                               else f"attempt {attempts_run} not kept, and its tree could not be restored: {not_kept}")
                if not restored:
                    last_issues = issues_after
                    self._report_findings(attempts_run, issues_after)
                break
            # These findings describe the tree that ships; an edit here is a tree newer than any restored one.
            restored = retried_revert = False
            if source_changed:
                self._phase3_rolled_back = False
            last_issues = issues_after
            self._validation_issues = self._with_model_contract(issues_after) + rollback_notes
            self._report_findings(attempts_run, issues_after)
            if not any(issue.severity == "blocker" for issue in blockers_after):
                self._complete_repair_if_verified()
            if not blockers_after:
                logger.info(
                    "Phase 3: All blockers fixed after %d attempt(s) "
                    "(%d non-blocker remain).",
                    attempts_run, len(issues_after),
                )
                checkpoint_progress()
                self._phase3_exit_reason = "all blockers fixed"
                return
            if not_kept:
                # Evidence alone moved (nothing to revert), and it did not move the tree forward.
                exit_reason = f"{_no_edit_exit_reason(attempts_run, round_calls)}: {not_kept}" + (
                    f"; its requirements were judged again with what attempt {attempts_run} observed"
                    if rejudged else "")
                break
            retired = self._retired(current_blockers, blockers_after, judge_ran(issues_after),
                                    after_issues=issues_after, out_of_reach=out_of_reach)
            # Kept (or evidence that retired a blocker): the next attempt starts
            # from, and can only be rolled back to, this tree.
            if source_changed and not self._create_snapshot():
                exit_reason = f"attempt {attempts_run} kept, but its tree could not be snapshotted"
                break
            if source_changed:
                self._trace.write(EVENT_SNAPSHOT, before_phase="phase3_kept", attempt=attempts_run,
                                  score=list(score_after))
            state = self._blocker_state_key(blockers_after)
            if state in seen:
                exit_reason = "repeated blocker set"
                break
            seen.add(state)
            self._repair_last_outcome = self._attempt_outcome(
                attempts_run, retired, self._still_failing(current_blockers, blockers_after),
                len(blockers_after), round_calls, source_changed)
            current_issues, current_blockers, current_score = list(issues_after), blockers_after, score_after
            checkpoint_progress()

        self._phase3_exit_reason = exit_reason
        if restored:
            self._validation_issues += [note for note in rollback_notes if note not in self._validation_issues]
            last_issues = list(self._validation_issues)
            self._report_findings(attempts_run, last_issues, restored=True)
        else:
            self._validation_issues = self._with_model_contract(last_issues) + rollback_notes
        checkpoint_progress()
        remaining_blockers = [
            i for i in last_issues if i.severity == "blocker"
        ]
        if remaining_blockers:
            logger.warning(
                "Phase 3: %d blocker(s) remain after %d attempt(s); "
                "preserving partial output, not verified completion.",
                len(remaining_blockers), attempts_run,
            )
            for issue in last_issues:
                logger.warning("  [%s] %s", issue.severity, issue.message)

    @staticmethod
    def _blocker_key(issue: ValidationIssue):
        """What blocks, as attempts compare: a requirement by id (its status is compared
        apart, see ``_retired``), anything else by what it tests (``_finding_key``)."""
        requirement = requirement_status(issue.message)
        return ("requirement", requirement[0]) if requirement else _finding_key(issue.message)

    def _blocker_state_key(self, blockers: list[ValidationIssue]) -> str:
        """A blocker set as the repeated-state check compares it, statuses and runtime errors included:
        a digest, so the checkpoint can keep the sets a repair reached."""
        state = Counter((self._blocker_key(issue), requirement_status(issue.message),
                         _finding_text(issue.message) if _RUNTIME_TARGET_RE.match(issue.message) else None)
                        for issue in blockers)
        return hashlib.sha256("\n".join(sorted(map(repr, state.items()))).encode("utf-8")).hexdigest()

    @staticmethod
    def _still_failing(before: list[ValidationIssue], after: list[ValidationIssue]) -> list[str]:
        """The runtime blockers of ``after`` that test what a blocker of ``before`` tested, now
        with another error: neither retired nor added."""
        errors: dict = {}
        for issue in before:
            if _RUNTIME_TARGET_RE.match(issue.message):
                errors.setdefault(_finding_key(issue.message), set()).add(_finding_text(issue.message))
        return [issue.message for issue in after
                if _finding_key(issue.message) in errors
                and _finding_text(issue.message) not in errors[_finding_key(issue.message)]]

    @staticmethod
    def _removed_entities(before_facts: list | None, after_facts: list | None) -> list[str]:
        """The entities the probe measured on a backend that booted before an attempt and
        does not find on that backend, booted, after it: compared by entity name."""
        if not before_facts or not after_facts:
            return []
        after = {backend.get("backend"): set(backend.get("entities") or {})
                 for backend in after_facts if backend.get("boot") == "ok"}
        return [f"{name} (POST {entry.get('path')})"
                for backend in before_facts
                if backend.get("boot") == "ok" and backend.get("backend") in after
                for name, entry in (backend.get("entities") or {}).items()
                if name not in after[backend.get("backend")]]

    @staticmethod
    def _unrun_on_after(issues: list[ValidationIssue]) -> tuple[set, set[str], bool]:
        """Return ``(hidden_families, unrun_api_scenarios, ruff_unrun)`` from ``issues``."""
        hidden = hidden_families(issues)
        unrun_scenarios: set[str] = set()
        ruff_unrun = False
        scenario_prefix = f"{RUNTIME_CHECK_UNVERIFIED} (api scenario "
        for issue in issues:
            msg = str(getattr(issue, "message", issue)).removeprefix(OPEN_SINCE_PREVIOUS)
            if msg.startswith(scenario_prefix):
                scenario_id = msg[len(scenario_prefix):].partition(") did not run (")[0]
                if scenario_id:
                    unrun_scenarios.add(scenario_id)
            elif msg.startswith(RUNTIME_CHECK_UNVERIFIED):
                hidden.add(("runtime", ""))
            elif msg.startswith("validation: ruff did not run ("):
                ruff_unrun = True
        return hidden, unrun_scenarios, ruff_unrun

    @staticmethod
    def _blocker_check_did_not_run(
        message: str,
        hidden: set,
        unrun_scenarios: set[str],
        ruff_unrun: bool,
    ) -> bool:
        """True when the check behind ``message`` did not run on the after tree."""
        if could_not_run(message, hidden):
            return True
        if ruff_unrun and message.startswith("ruff:"):
            return True
        if unrun_scenarios:
            if message.startswith(_API_SCENARIO_PREFIX):
                scenario_id = message[len(_API_SCENARIO_PREFIX):].partition(" failed:")[0]
                if scenario_id in unrun_scenarios:
                    return True
            elif message.startswith("regression: api scenario "):
                rest = message[len("regression: api scenario "):]
                scenario_id = rest.partition(" passed on the previous version")[0]
                if scenario_id in unrun_scenarios:
                    return True
        return False

    def _retired(self, before: list[ValidationIssue], after: list[ValidationIssue],
                 judged_after: bool = True,
                 after_issues: list[ValidationIssue] | None = None,
                 out_of_reach: frozenset[str] = frozenset()) -> list[str]:
        """The blockers of ``before`` an attempt retired: gone from ``after``, or a requirement
        whose status rose (missing -> partial is progress, though it still blocks). A
        blocker whose check did not run on ``after`` (or whose family is in
        ``hidden_families(after)``, or in ``out_of_reach``, see ``_behind_a_refusal``) is
        never counted as retired."""
        all_after = after if after_issues is None else after_issues
        hidden, unrun_scenarios, ruff_unrun = self._unrun_on_after(all_after)
        remaining = Counter(self._blocker_key(issue) for issue in after)
        statuses = {r[0]: r[1] for r in map(requirement_status, (i.message for i in after)) if r}
        retired = []
        for issue in before:
            key, requirement = self._blocker_key(issue), requirement_status(issue.message)
            if remaining[key] > 0 and not (requirement and statuses.get(requirement[0], -1) > requirement[1]):
                remaining[key] -= 1
                continue
            if requirement and not judged_after and requirement[0] not in statuses:
                continue  # left only because no judge looked
            if (issue.message in out_of_reach
                    or self._blocker_check_did_not_run(issue.message, hidden, unrun_scenarios, ruff_unrun)):
                continue  # check did not run on the after tree (S22b)
            retired.append(issue.message)
        return retired

    def _booted(self, blockers: list[ValidationIssue], revision: str) -> bool:
        """Whether the tree starts: the probe's facts for ``revision`` when it measured
        one, else no startup-class blocker."""
        facts = getattr(self, "_runtime_probe_facts", None)
        if facts and facts[0] == revision and facts[1]:
            return all(backend.get("boot") == "ok" for backend in facts[1])
        return not self._startup_blockers(blockers)

    def _hidden_before(self, issues: list[ValidationIssue], facts, revision: str) -> set:
        """The check families that could not run on the tree before an attempt: from its
        findings (``hidden_families``, and ``partly_reported`` for a compiler that showed
        only part of a project's errors) and the probe's facts for it. Where the probe
        measured that tree, its boot verdict alone says whether runtime checks ran.
        Creates and actions that needed a record are excused per entity instead
        (``_newly_reachable``)."""
        hidden = hidden_families(issues) | partly_reported(issues)
        if facts and facts[0] == revision and facts[1]:
            hidden.discard(("runtime", ""))
            if any(backend.get("boot") != "ok" for backend in facts[1]):
                hidden.add(("runtime", ""))
        return hidden

    @staticmethod
    def _newly_reachable(before_facts: list | None, after_facts: list | None):
        """``(finding, entity)`` predicates: whether a ``create contract:`` / ``action call:`` /
        ``read contract:`` / ``rule:`` finding, or a probed entity, belongs to an entity the probe could not
        create on the tree before the attempt. The route's entity comes from the probe's records of the
        tree after it; without records of both trees nothing is excused."""
        if not before_facts or not after_facts:
            return (lambda message: False), (lambda entity: False)
        created = {name for backend in before_facts for name, entry in (backend.get("entities") or {}).items()
                   if entry.get("verdict") in CONSTRUCTED}
        entity_of = {}
        for backend in after_facts:
            for name, entry in (backend.get("entities") or {}).items():
                entity_of[("create contract:", entry.get("path"))] = name
                entity_of[("rule:", entry.get("path"))] = name
                for read in entry.get("reads") or []:
                    entity_of[("read contract:", tested_route(read))] = name
            for call in [*(backend.get("action_calls") or []), *(backend.get("actions") or [])]:
                entity_of[("action call:", call.get("route"))] = call.get("entity")

        def finding(message: str) -> bool:
            prefix = next((p for p in ("create contract:", "action call:", "read contract:", "rule:")
                           if message.startswith(p)), None)
            match = _POST_ROUTE_RE.search(message)
            entity = entity_of.get((prefix, match.group(1))) if prefix and match else None
            return entity is not None and entity not in created

        return finding, (lambda entity: entity is not None and entity not in created)

    def _confirmed_creates(self) -> Callable[[str | None, str | None], bool]:
        """``(backend, create route)`` predicate: a ``test_api`` workflow on the current source
        created a record through that route and read it back."""
        revision = self._workspace_revision()
        confirmed = {(record["report"].get("backend"), path)
                     for record in self._api_scenarios.values()
                     if record["revision"] == revision
                     for path in confirmed_create_paths(record["report"])}
        return lambda backend, route: bool(route) and any(
            backend == where and route_serves(route, path) for where, path in confirmed)

    def _behind_a_refusal(self, before: list[ValidationIssue], before_facts: list | None,
                          after_facts: list | None) -> frozenset[str]:
        """The runtime findings of ``before`` whose request no longer reaches its handler: the app now
        refuses the probe's account there, and no workflow shows the route working. A crash put
        behind a login is hidden, not fixed."""
        if not before_facts or not after_facts:
            return frozenset()
        action_entity = {(backend.get("backend"), call.get("route")): call.get("entity")
                         for backend in before_facts
                         for call in [*(backend.get("action_calls") or []), *(backend.get("actions") or [])]}
        entities = {backend.get("backend"): backend.get("entities") or {} for backend in after_facts}
        confirmed = self._confirmed_creates()

        def exercised(method: str, where: str, route: str) -> bool:
            return any(called == method and backend == where and route_serves(route, path)
                       for backend, called, path in self._exercised_calls())

        hidden = set()
        for issue in before:
            target = _RUNTIME_TARGET_RE.match(issue.message)
            if not target:
                continue
            kind, where, route = target.groups()
            found = entities.get(where) or {}
            if kind == "action call":
                entry = found.get(action_entity.get((where, route)))
                tested = exercised("POST", where, route)
            else:  # a read route is the create route or lies under it
                method, _, path = route.rpartition(" ")
                under = [item for item in found.values() if item.get("path") and path.startswith(item["path"])]
                entry = max(under, key=lambda item: len(item["path"]), default=None)
                tested = (exercised(method or "GET", where, path) if kind == "read contract"
                          else confirmed(where, route))
            if entry is None or tested:
                continue
            refused_read = kind == "read contract" and any(
                tested_route(read) == route and read.get("status") in (401, 403) for read in entry.get("reads") or [])
            if refused_read or entry.get("verdict") in _NOT_REACHED or (
                    kind != "read contract" and entry.get("verdict") == "registered"):
                hidden.add(issue.message)
        return frozenset(hidden)

    def _attempt_not_kept(self, before: list[ValidationIssue], after: list[ValidationIssue],
                          hidden: set, judged_after: bool, booted_before: bool, booted_after: bool,
                          score_before: tuple, score_after: tuple, *, before_facts: list | None = None,
                          after_facts: list | None = None,
                          after_issues: list[ValidationIssue] | None = None) -> str | None:
        """Why an attempt is not kept (or, with no edit, does not continue the loop), or None.

        Never kept when the probe no longer finds an entity it measured before
        (``_removed_entities``): a removed create is failing, not fixed. Else kept
        only if (1) it retired a blocker it faced (``_retired``; a crash the app now refuses
        the probe at is not retired, ``_behind_a_refusal``), or a runtime
        blocker now fails with another error (``_still_failing``); (2) every
        observed failure it added (``unresolved_defects``, compared by what it
        tests) belongs to a check
        family that could not run before (``hidden``) or is a failing ``test_api`` workflow the
        attempt itself wrote while it faced a blocker: fixing the front failure
        of a layer shows what it hid, and a new workflow tested nothing before; (3) the blocker
        count, leaving out the added findings of those families and workflows, is no higher, a requirement whose
        status fell counting as one more; at an equal blocker count, the same
        holds for the authorization warnings sent to repair counted with them; (4) a tree that started still starts;
        (5) where runtime checks ran before, no more entities fail to be created,
        and no more actions fail, leaving out those of entities the probe could
        not create before (``_newly_reachable``).
        """
        reachable_finding, reachable_entity = self._newly_reachable(before_facts, after_facts)
        # The workflows that existed before the attempt, under the names their findings use: those
        # kept for a rollback, and any that already failed.
        known_workflows = {record.get("scenario_id") or f"workflow {index}"
                           for index, record in enumerate(self._snapshot_workflows[0].values(), 1)}
        known_workflows |= {_failed_workflow(issue.message) for issue in before}
        # Only where the attempt faced a blocker: a repair of warnings alone must not end with one.
        faced_a_blocker = any(issue.severity == "blocker" for issue in before)

        def excused(message: str) -> bool:
            # A workflow the attempt wrote tested nothing on the tree before it.
            workflow = _failed_workflow(message)
            if faced_a_blocker and workflow is not None and workflow not in known_workflows:
                return True
            return could_not_run(message, hidden) or reachable_finding(message)

        removed = self._removed_entities(before_facts, after_facts)
        if removed:
            return f"the probe no longer finds what it tested before: {', '.join(removed)[:300]}"
        out_of_reach = self._behind_a_refusal(before, before_facts, after_facts)
        if (not self._retired(before, after, judged_after, after_issues=after_issues, out_of_reach=out_of_reach)
                and not self._still_failing(before, after)):
            if out_of_reach:
                routes = sorted({_POST_ROUTE_RE.search(message).group(1) for message in out_of_reach})
                return (f"the app now refuses {', '.join(routes)} with 401/403, so whether what crashed there is "
                        "fixed or only hidden was not shown. Make the same repair and prove it with a test_api "
                        "scenario that signs in as an account the route accepts, creates the record and reads it back")
            return f"it retired none of the {counted(len(before), 'blocker')} it faced"
        # A requirement verdict is a judgment, never an observed failure. An authorization warning
        # names every route it saw, so closing one route rewrites it: the count below weighs those.
        observed_before = Counter(_finding_key(i.message) for i in unresolved_defects(before)
                                  if not requirement_status(i.message))
        added = [i.message for i in unresolved_defects(after)
                 if not requirement_status(i.message) and not excused(i.message) and i.severity == "blocker"
                 and _finding_key(i.message) not in observed_before]
        if added:
            return f"it added an observed failure: {added[0][:300]}"
        def count_after(before_items: list[ValidationIssue], after_items: list[ValidationIssue]) -> int:
            new_keys = (Counter(self._blocker_key(i) for i in after_items)
                        - Counter(self._blocker_key(i) for i in before_items))
            newly_visible = 0
            for issue in after_items:
                key = self._blocker_key(issue)
                if new_keys[key] > 0 and excused(issue.message):
                    new_keys[key] -= 1
                    newly_visible += 1
            statuses = {r[0]: r[1] for r in map(requirement_status, (i.message for i in before_items)) if r}
            fell = sum(1 for r in map(requirement_status, (i.message for i in after_items))
                       if r and r[0] in statuses and r[1] < statuses[r[0]])
            return len(after_items) - newly_visible + fell

        # Blockers are compared with blockers. The authorization warnings ``_repair_targets`` adds only
        # break a tie: closing one never pays for a blocker added, and a blocker fixed is kept even when
        # the record it now creates lets the authorization check report more (b06-a4: 1 + 5 -> 0 + 9).
        real_before = [i for i in before if i.severity == "blocker"]
        real_after = [i for i in after if i.severity == "blocker"]
        real_count = count_after(real_before, real_after)
        if real_count > len(real_before):
            return f"it left more blockers ({len(real_before)} -> {real_count})"
        if real_count == len(real_before):
            count = count_after(before, after)
            if count > len(before):
                return (f"it left more blockers ({len(before)} -> {count})" if len(real_after) == len(after)
                        else f"it left more findings to repair ({len(before)} -> {count})")
        if booted_before and not booted_after:
            return "the application no longer starts"
        failing_actions = score_after[3] if not after_facts else sum(
            1 for backend in after_facts for call in backend.get("action_calls") or []
            if call.get("verdict") != "effective" and not reachable_entity(call.get("entity")))
        if ("runtime", "") not in hidden and (score_after[2] > score_before[2]
                                              or failing_actions > score_before[3]):
            return (f"more entities or actions fail at runtime (entities {score_before[2]} -> {score_after[2]}, "
                    f"actions {score_before[3]} -> {failing_actions})")
        return None

    def _rejudge_on_attempt_evidence(self, attempt: int, blockers: list[ValidationIssue], calls: list[dict],
                                     reports_before: dict) -> bool:
        """Judge the requirement blockers again with what a fix attempt that edited nothing
        observed (``_attempt_observations``); True when the re-judge was asked.

        Only when every blocker is a requirement verdict on the current source, the attempt
        made a tool call and tried no edit, and this source was not re-judged so already: b5 run
        4's attempt read the router, ran a passing scenario of the route the counterexample
        named, and the loop ended on the cached verdict it could not change. An attempt whose
        edits were refused or failed meant to change the code: it is retried, not evidence.
        """
        if (not calls or not blockers or not all(requirement_status(issue.message) for issue in blockers)
                or any(call["tool"] in _WRITE_TOOLS_ON_RECORD for call in calls)):
            return False
        requirements = self._requirements_to_judge()
        key = self._requirement_cache_key(requirements)
        judged = self._requirement_judgments.get(key)
        if (not judged or key != self._requirement_verdicts_key or key in self._requirement_attempt_rejudges
                or len(self._requirement_judge_failures) >= _requirements_ledger.JUDGE_FAILED_ROUNDS_PER_RUN
                or not self._verification_call_allowed()):
            return False
        self._requirement_attempt_rejudges.add(key)
        ids = {requirement_status(issue.message)[0] for issue in blockers}
        ids &= {verdict["id"] for verdict in self._requirement_verdicts}
        if not ids:
            return False
        logger.warning("Phase 3: attempt %d edited nothing; %s judged again with what it observed",
                       attempt, ", ".join(f"R{rid}" for rid in sorted(ids)))
        replacements = self._rejudge_unknown(requirements, ids, {}, self._import_index(key),
                                             observed=self._attempt_observations(attempt, calls, reports_before))
        if replacements:
            self._requirement_judgments[key] = [replacements.get(item["id"], item) for item in judged]
        return True

    def _attempt_observations(self, attempt: int, calls: list[dict], reports_before: dict) -> str:
        """What a fix attempt that edited nothing did and saw: its tool calls, the files it
        read, and each API scenario it ran with the status the app answered per request."""
        read = sorted({str((call.get("input") or {}).get("path")) for call in calls
                       if call["tool"] not in _WRITE_TOOLS_ON_RECORD and (call.get("input") or {}).get("path")})
        parts = [f"{_no_edit_exit_reason(attempt, calls)}; it changed no file."]
        if read:
            parts.append(f"It read {', '.join(read[:_OBSERVED_PATHS])}.")
        for key, record in self._api_scenarios.items():
            report = record.get("report")
            if not report or report is reports_before.get(key):
                continue  # not run by this attempt
            requests = record["scenario"].get("requests") or []
            answers = []
            for response in (report.get("responses") or [])[:_OBSERVED_RESPONSES]:
                index = response.get("index")
                expected = (requests[index].get("expected_status")
                            if isinstance(index, int) and 0 <= index < len(requests) else None)
                failures = response.get("failures") or []
                answers.append(f"{response.get('method')} {response.get('path')} answered {response.get('status')}"
                               + (f" (expected {expected})" if expected is not None else "")
                               + (f", failed: {str(failures[0])[:200]}" if failures else ""))
            parts.append(f"Scenario {record.get('scenario_id') or 'unnamed'} {report.get('status')} "
                         f"(boot {report.get('boot')}): " + "; ".join(answers) + ".")
        return " ".join(parts)

    def _install_state(self) -> tuple:
        """The dependency-install markers of every frontend project (``node_modules`` is outside
        the workspace revision)."""
        from besser.spec_driven_agent.validation.frontend_build import install_markers

        projects = sorted(rel.rpartition("/")[0] for rel in self._workspace_file_list()
                          if rel.rpartition("/")[2] == "package.json")
        return tuple(install_markers(os.path.join(self.output_dir, project)) for project in projects)

    def _refused_writes(self, calls: list[dict]) -> list[str]:
        """What refused each write of an attempt whose every write was refused; empty
        when it wrote nothing or one write landed."""
        writes = [call for call in calls if call["tool"] in _WRITE_TOOLS_ON_RECORD]
        if not writes or any(call.get("success") for call in writes):
            return []
        # The newest write refusals on record (the record keeps the last few).
        failures = [item for item in self._recent_tool_failures
                    if item.get("tool") in _WRITE_TOOLS_ON_RECORD][-len(writes):] or [
                       {"tool": call["tool"], "path": (call.get("input") or {}).get("path"), "error": "refused"}
                       for call in writes]
        return [f"{item.get('tool')} on {item.get('path')}: {str(item.get('error', ''))[:200]}"
                for item in failures[-5:]]

    def _attempt_outcome(self, attempt: int, retired: list[str], still_failing: list[str], remaining: int,
                         calls: list[dict], source_changed: bool) -> str:
        """What a kept attempt did, for the next attempt's prompt."""
        edited = _edited_paths(calls)
        what = f"edited {', '.join(edited)}" if source_changed and edited else "settled evidence without an edit"
        return (f"Fix attempt {attempt} was kept. It {what} and retired "
                f"{counted(len(retired), 'blocker')}"
                + (": " + "; ".join(message[:160] for message in retired[:5]) if retired else "")
                + (f" (+{len(retired) - 5} more)" if len(retired) > 5 else "")
                + "".join(f". Still failing, now: {message[:300]}" for message in still_failing[:5])
                + f". {counted(remaining, 'blocker')} remain, listed below.")

    def _only_unlocated_citations_remain(self, blockers: list[ValidationIssue]) -> bool:
        """Every blocker is a requirement whose cited code exists but whose citation the
        verifier could not locate (malformed), and the judge already had its
        citation-repair round on this source.

        A fix attempt cannot clear such a blocker: on unchanged source the next validation
        re-verifies the same cached verdict (run r9-p81 spent 3 turns that way), and the fix
        agent may cite a line only in place of a fragment that names one
        (``CITED_FRAGMENT_LINES``). A citation of code that exists nowhere keeps its
        attempt: implementing the behaviour may be the fix.
        """
        unlocated = {issue for verdict in self._requirement_verdicts
                     if verdict.get(_requirements_ledger.EVIDENCE_UNLOCATED) == _requirements_ledger.CITATION_MALFORMED
                     and not verdict.get(_requirements_ledger.CITED_FRAGMENT_LINES)
                     for issue in _requirements_ledger.ledger_issues([verdict])}
        if not blockers or any(issue.message not in unlocated for issue in blockers):
            return False
        return self._requirement_cache_key(self._requirements_to_judge()) in self._requirement_evidence_retries

    @classmethod
    def _startup_blockers(cls, issues: list[ValidationIssue]) -> set[str]:
        """The startup-class blocker messages present in ``issues``."""
        return {i.message for i in issues
                if i.message.lower().startswith(cls._STARTUP_BLOCKER_PREFIXES)}

    def _phase3_tree_score(self, issues: list[ValidationIssue],
                           all_issues: list[ValidationIssue] | None = None) -> tuple[int, int, int, int, int]:
        """Rank one tree. LOWER is better; compare lexicographically.

        ``(boot broken, backends not measured, entities not confirmed created,
        actions not confirmed effective, hard blockers)`` - the runtime
        evidence, with the blocker count last because it is the weakest
        signal: it correlates only at noise level with whether the delivered
        app works. Boot dominates on purpose, so a tree that starts can never
        be discarded for one that does not.

        A backend the probe ran on THIS tree but could not measure (it timed
        out, could not launch, lacked a dependency) is counted next: a hung
        startup yields one ``did not run`` finding and nothing else, and
        without this component that tree would outrank every measured one.

        The next two come from the probe's own per-entity and per-action
        records where it measured THIS tree. A create the app refused to the probe's
        account, or that needs such a record, counts as confirmed when a workflow
        created and read one back, or, for the entity the register route creates,
        signed up and logged in: the refusal alone does not excuse it. Counting issue strings instead
        would re-derive facts already held and count what was rendered: an
        action the probe silently confirmed effective and one it never reached
        would score the same. Strings remain the fallback for a tree
        no probe measured (no backend, or the probe did not run), counted over
        ``all_issues`` when given: an unconfirmed create may be only a warning.
        """
        boot_broken = int(bool(self._startup_blockers(issues)))
        facts = getattr(self, "_runtime_probe_facts", None)
        measured = None
        unmeasured = 0
        if facts and facts[0] == self._workspace_revision():
            entities = actions = 0
            confirmed = self._confirmed_creates()
            calls = self._exercised_calls()

            def signed_up(where: str | None, entry: dict) -> bool:
                """A workflow opened an account and logged in: how this entity's records are made."""
                return bool(entry.get("registered_by") and entry.get("login")) and all(
                    any(method == "POST" and backend == where and route_serves(route, path)
                        for backend, method, path in calls)
                    for route in (entry["registered_by"], entry["login"]))

            for backend in facts[1]:
                if backend.get("boot") != "ok":
                    unmeasured += 1
                    continue
                measured = True
                for entry in (backend.get("entities") or {}).values():
                    entities += int(entry.get("verdict") not in CONSTRUCTED and not (
                        entry.get("verdict") in _NOT_REACHED
                        and (confirmed(backend.get("backend"), entry.get("path"))
                             or signed_up(backend.get("backend"), entry))))
                for call in backend.get("action_calls") or []:
                    actions += int(call.get("verdict") != "effective")
        if measured is None:
            entities = actions = 0
            for issue in issues if all_issues is None else all_issues:
                message = issue.message.lower()
                if "create contract:" in message or "create unverified:" in message:
                    entities += 1
                elif "action call:" in message or "action unverified:" in message:
                    actions += 1
        return boot_broken, unmeasured, entities, actions, len(_hard_blockers(issues))

    def _runtime_gate_finding(self) -> str | None:
        """The gate's refusal text, or None when the app is clear to ship.

        Detection alone is not enough: a fatal ``mapper config:`` blocker can
        sit in top-priority position across attempts and still ship. So this
        is a gate, not a finding - when it returns
        text the run cannot report itself complete, and the text names the
        runtime failure rather than burying it among forty lint lines.

        Silent when there is nothing to boot (a Qiskit or BAF run has no
        backend to probe), and silent when the probe booted the app and every
        entity create and modelled action came back settled.

        Also silent on an UNSETTLED result: a guessed fixture that a business
        rule legitimately refuses (e.g. a correct 409) is the normal answer
        from a correct app, so an app can pass acceptance while its create
        routes come back ``create unverified:``. Those
        routes stay reported through their own ``runtime unverified:`` finding;
        they are not grounds for the gate to refuse a working application.

        An app nothing started on this tree (no probe boot, no workflow that
        booted it or passed; the probe timed out, a dependency was missing, or
        no check ran) has no runtime evidence at all. That is not a failure:
        the finding is ``validation unverified:`` and the run reports it as not
        verified (``verification_gaps``), never as incomplete.
        """
        if not self._probeable_backends():
            return None
        verdict = self._runtime_probe_verdict
        if (verdict is not None and self._runtime_verdict_revision is not None
                and self._runtime_verdict_revision != self._workspace_revision()):
            # Measured on a tree that is no longer the one being shipped.
            verdict = None
        if verdict == _RUNTIME_OK:
            return None
        observed = [i.message for i in self._validation_issues
                    if i.message.lower().startswith(_RUNTIME_OBSERVED_FAILURE_PREFIXES)]
        fatal_source = [i.message for i in self._validation_issues
                        if i.message.lower().startswith(_RUNTIME_FATAL_SOURCE_PREFIXES)]
        if (verdict in (_RUNTIME_FAILED, None)) and (observed or fatal_source):
            what = ("the probe ran it and watched it fail" if observed
                    else "its own source cannot survive a request")
            return (
                f"{self._RUNTIME_GATE_PREFIX} the delivered application is not "
                f"proven to accept a record - {what}, so this run is NOT complete: "
                + "; ".join(sorted(observed or fatal_source)[:3])[:1200]
            )
        # Said once: a runtime check that did not run already says why nothing started it.
        if self._never_started() and not any(
                i.message.startswith(RUNTIME_CHECK_UNVERIFIED) and "(api scenario " not in i.message
                for i in self._validation_issues):
            return (
                f"validation unverified: {self._RUNTIME_GATE_PREFIX} the delivered application has no "
                "runtime evidence at all - nothing started it on this source revision (no "
                "boot-and-create probe verdict, no test_api workflow that booted it), so it is "
                "not verified. An unrun check is not a passing check."
            )
        return None

    def _apply_runtime_gate(self) -> None:
        """Record the gate's verdict as a blocker so completion is refused.

        Called on every Phase 3 exit, including the budget-exhausted one: the
        honest outcome when the money runs out with the gate still red is an
        incomplete run naming the runtime failure, never a silent pass.
        """
        try:
            finding = self._runtime_gate_finding()
        except Exception as exc:
            # Fail closed: a gate that could not decide is not a pass.
            logger.warning("Runtime gate evaluation failed; completion refused", exc_info=True)
            unverified = _classify_issue(required_check_unverified(
                "the runtime gate", f"it crashed: {type(exc).__name__}: {exc}"))
            if all(i.message != unverified.message for i in self._validation_issues):
                self._validation_issues.append(unverified)
                self._trace.write(
                    EVENT_VALIDATION_ISSUE, phase="phase3_runtime_gate",
                    message=unverified.message[:1000],
                )
            return
        if not finding:
            return
        if any(i.message == finding or i.message.startswith(self._RUNTIME_GATE_PREFIX)
               for i in self._validation_issues):
            return
        logger.warning("Phase 3 runtime gate: %s", finding[:300])
        self._validation_issues.append(_classify_issue(finding))
        self._trace.write(
            EVENT_VALIDATION_ISSUE, phase="phase3_runtime_gate", message=finding[:1000],
        )

    def _discard_unverified_attempt(
        self, reason: str, kept_issues: list[ValidationIssue], attempt: int,
    ) -> bool:
        """Restore the last kept tree over an attempt that was never validated.

        An interrupted repair (provider error, cost or runtime cap) leaves its
        last edits on disk with no validation behind them. The snapshot holds
        the last tree the loop kept, and ``kept_issues`` are that tree's
        findings, so nothing needs re-validating - which a stop must not pay
        for anyway.
        """
        logger.warning(
            "Phase 3: attempt %d was interrupted (%s) before its edits were "
            "validated; restoring the last kept tree.", attempt, reason,
        )
        if not self._restore_snapshot():
            logger.error("Phase 3: the last kept tree could not be restored; the "
                         "interrupted attempt's unvalidated edits remain.")
            return False
        self._phase3_rolled_back = True
        reopened = self.executor.reopen_unverifiable_tasks()
        self._validation_issues = self._with_model_contract(kept_issues) + [_classify_issue(
            f"validation: Phase 3 repair attempt {attempt} was interrupted ({reason}) "
            "before its edits were validated; they were discarded and the last "
            "validated tree ships."
            + (f" {len(reopened)} checklist item(s) verified during that attempt are "
               "open again." if reopened else "")
            + self._undone_workflows_note()
        )]
        self._trace.write(EVENT_ROLLBACK, phase="phase3_interrupted",
                          attempt=attempt, reason=reason)
        return True

    def _revert_attempt(self, attempt: int, reason: str, attempt_issues: list[ValidationIssue],
                        probe_before: tuple) -> bool:
        """Restore the tree from before ``attempt``, which was not kept, and check it again.

        The code is reverted, the findings are not: what only the discarded
        tree showed is recorded, so a real defect it exposed stays visible.
        The runtime probe's result for the restored tree (``probe_before``,
        tagged with its revision) is reused rather than measured again.
        """
        logger.warning("Phase 3: fix attempt %d is not kept (%s); restoring the tree from before it.",
                       attempt, reason)
        if not self._restore_snapshot():
            logger.error("Phase 3: the tree from before attempt %d could not be restored; "
                         "keeping the attempt's tree and reporting it as it stands.", attempt)
            return False
        self._phase3_rolled_back = True
        # The tree went back; the checklist did not. Anything whose verifier
        # no longer passes was undone by this restore and must stop reporting
        # itself complete.
        reopened = self.executor.reopen_unverifiable_tasks()
        self._runtime_probe_cache, self._runtime_probe_facts = probe_before
        self._begin_validation_round("Check of the restored earlier version")
        restored = self._collect_validation_issues()
        attempt_blockers = [i for i in attempt_issues if i.severity == "blocker"]
        only_in_discarded = sorted({i.message for i in attempt_blockers} - {i.message for i in restored})
        listed = only_in_discarded[:10]
        more = (f" (+{len(only_in_discarded) - len(listed)} more not listed)"
                if len(only_in_discarded) > len(listed) else "")
        seen_only = ("; ".join(listed) + more if listed
                     else "none - every finding in the discarded tree is also in this one")
        undone = (f" The restore also undid completed work: {len(reopened)} checklist "
                  f"item(s) verified during the attempt are open again." if reopened else "")
        undone += self._undone_workflows_note()
        self._validation_issues = self._with_model_contract(restored) + [_classify_issue(
            f"validation: Phase 3 fix attempt {attempt} was rolled back - {reason} - to the tree "
            f"from before it.{undone} Findings seen only in the discarded tree (they may "
            "still be real): " + seen_only
        )]
        restored_blockers = [i for i in restored if i.severity == "blocker"]
        self._trace.write(
            EVENT_ROLLBACK, phase="phase3", attempt=attempt, reason=reason,
            hard_blockers_after_attempt=len(_hard_blockers(attempt_blockers)),
            hard_blockers_after_rollback=len(_hard_blockers(restored_blockers)),
            total_blockers_after_rollback=len(restored_blockers),
        )
        return True

    def _invoke_phase3_fix_loop(
        self,
        blockers: list[ValidationIssue],
        is_first_attempt: bool,
    ) -> int:
        """Run one LLM fix attempt against ``blockers``; return the number
        of successful write-tool calls it made.

        The write tools accept only the files the blockers name, their
        neighbours (``repair_scope.edit_scope``) and new files while it runs;
        a blocker that names no file leaves the attempt open.
        """
        if not blockers:
            return 0
        files = self._workspace_file_list()
        named = {issue.message: named_locations(issue.message, files) for issue in blockers}
        # A module missing from the dependencies may be fixed in their manifest.
        manifests_for = frozenset(rel for issue in blockers if issue.message.startswith("missing module:")
                                  for rel, _ in named[issue.message])
        scope = (edit_scope({rel for found in named.values() for rel, _ in found}, self.output_dir, files,
                            manifests_for)
                 if all(named.values()) else None)
        self.executor.set_edit_scope(scope)
        self._trace.write(EVENT_EDIT_SCOPE, allowed=sorted(scope) if scope is not None else None)
        self._fixing_blockers = True
        try:
            return self._phase3_fix_turns(blockers, is_first_attempt, named, scope)
        finally:
            self._fixing_blockers = False
            self.executor.set_edit_scope(None)

    def _phase3_fix_turns(self, blockers: list[ValidationIssue], is_first_attempt: bool,
                          named: dict[str, list], scope: set[str] | None) -> int:
        """The turns of one fix attempt; see ``_invoke_phase3_fix_loop``.

        A fresh conversation whose prompt carries the files the run has
        edited, the previous attempt's outcome and, within a character budget,
        the current text of the files its blockers name. It ends when the model
        ends its turn, the per-attempt turn budget is spent, or
        ``_PHASE3_STAGNANT_CALLS`` calls change no source and bring no new result;
        no tool is forced. Tool calls run through ``_execute_tool_blocks`` so they are
        recorded like Phase 2's.

        The prompt lists the current blockers in priority order, capped
        in count and length (``_fix_prompt_blocker_lines``) — including any compiler's
        (``COMPILERS``) lines. When toolchain blockers are present,
        a high-salience reminder is appended instructing the LLM to
        re-run the toolchain via ``run_command`` after each edit, so
        the model verifies its own fixes instead of stopping at the
        first plausible-looking change.
        """
        # Citation/coverage obligations and model-authored tests can be wrong.
        # A verified existing implementation or corrected test need not mutate
        # production code.
        verification_only = all(issue.message.startswith((
            "requirement unverified:", "api scenario:",
            "runtime unverified:", "create unverified:", "verification setup:",
        )) for issue in blockers)

        # Only the toolchain half is needed: it drives the re-run reminder
        # below. Every blocker, toolchain or not, is in the prompt's list.
        toolchain_blockers = [
            i for i in blockers
            if i.message.startswith(COMPILER_PREFIXES)
        ]

        # The run-constant sections go in ``system``; this message holds only
        # what depends on the current tree and blockers.
        requirements = self._requirements_for_validation()
        shared = self._cached_main_loop_system()
        system = shared or self._phase3_fix_system_prompt(requirements)
        prompt_parts: list[str] = [self._dependencies_note, ""] if self._dependencies_note else []
        if shared:
            prompt_parts += [_REPAIR_START, self._repair_role(), ""]
            for heading, body in self._repair_sections(requirements):
                # Only what the shared prompt does not say already.
                if not all(line in shared for line in body.splitlines()):
                    prompt_parts += [heading, body, ""]
            listed = filter(None, map(_INVENTORY_FILE_LINE.match, self._inventory.splitlines()))
            deleted = [line["path"] for line in listed
                       if not os.path.exists(os.path.join(self.output_dir, line["path"]))]
            if deleted:
                prompt_parts += ["## Deleted since the system prompt was written (what it says of these files no "
                                 "longer holds)", *(f"  - {path}" for path in deleted), ""]
        # The workspace context the reduced prompt (``_reduced_fix_prompt``) points to instead.
        context_at = len(prompt_parts)
        inventory = build_inventory(self.output_dir, self.domain_model, self._generator_used)
        if shared:
            # The prompt itself, not ``_inventory``: on a small window it lists only directories.
            listed_before = set(shared.splitlines())
            prompt_parts += [
                "## Files and symbols the system prompt does not list as they are now (the others are as listed there)",
                "\n".join(line for line in inventory.splitlines() if line not in listed_before), "",
            ]
        else:
            prompt_parts += [
                "## Current files and symbols (use these paths; do not invent models/ or schemas/ folders)",
                inventory, "",
            ]
        # The action handlers and the model-wide mutation manifest describe
        # behaviour (a third of a measured prompt); a round that only has to
        # make the source compile or import does not need them.
        if not all(i.message.lower().startswith(_SOURCE_DEFECT_PREFIXES) for i in blockers):
            prompt_parts.extend([
                "## Actual action handlers",
                format_action_inventory(collect_action_endpoints(self.output_dir)), "",
            ])
            mutation_manifest = build_mutation_manifest(
                self.output_dir, scenario_records=self._api_scenarios.values(),
                current_revision=self._workspace_revision(),
            )
            if mutation_manifest:
                prompt_parts.extend([mutation_manifest, ""])
        prompt_parts.extend(self._focus_model_detail(blockers, scope))
        context_end = len(prompt_parts)
        if self._recent_tool_failures:
            prompt_parts.extend([
                "## Recent rejected operations (do not repeat unchanged requests)",
                json.dumps(self._recent_tool_failures, ensure_ascii=False), "",
            ])
        edited = _edited_paths(self.tool_calls_log)
        if edited:
            shown = edited[-_FIX_PROMPT_MAX_EDITED:]
            prompt_parts.extend([
                "## Files this run has edited (most recent last)",
                ", ".join(shown) + (f" (+{len(edited) - len(shown)} earlier)" if len(edited) > len(shown) else ""),
                "",
            ])
        if self._repair_last_outcome:
            prompt_parts.extend(["## Previous fix attempt", self._repair_last_outcome, ""])
        if is_first_attempt:
            prompt_parts.append(
                "Post-generation validation found these unresolved issues. "
                "Distinguish observed execution failures from unverified evidence "
                "and model judgments; resolve each against the original specification:"
            )
        else:
            prompt_parts.append("These blockers remain after the previous fix attempt:")

        prompt_parts.append("")
        prompt_parts.append(
            ("Repair in dependency order: first import/database startup, then "
             "schema/router mismatches and failed creates, then business behavior. "
             "Removing client-writable derived fields also requires implementing "
             "their server defaults/computation and updating every route/form that "
             "uses them. " if self._on_generated_stack() else
             "Repair in dependency order: first what stops the build or the start, then behavior. ")
            + "Do not delete business rules just to make startup pass. "
            "Call validate_app after each coherent change for fresh diagnostics. "
            + ("A model-authored API assertion is not the specification: inspect a "
               "failed scenario with test_api(action='get', scenario_id=...) before "
               "changing code. If its expectation contradicts the original request, "
               "correct that same scenario with a specification-grounded correction_reason. "
               if self._test_api_offered else "")
            + "Do not change correct behavior to satisfy a mistaken assertion. "
            "Do not invent authentication, new roles, or destructive data deletion "
            "from a generic usability or release requirement."
        )
        prompt_parts.extend(_fix_prompt_blocker_lines(
            sorted(blockers, key=self._repair_priority), requirements, named))
        authorization = any(issue.severity == "warning" for issue in blockers)
        if authorization:
            prompt_parts.extend(["", _AUTHORIZATION_REPAIR_NOTE])

        # A fresh conversation: nothing read in an earlier round is in it.
        self.executor.forget_shown_results()
        self.executor.keep_full_views()
        seeded = {} if verification_only else self._seed_named_files(
            [rel for issue in sorted(blockers, key=self._repair_priority)
             for rel in [*(rel for rel, _ in named.get(issue.message, [])), *self._judged_files(issue)]])
        files_at = len(prompt_parts)
        if seeded:
            prompt_parts.extend(["", "The files these blockers name, as read_file returns them now (each read_id "
                                     "is valid for replace_file_lines; quote old_text without the line-number "
                                     "gutter):"])
            prompt_parts.extend(seeded.values())
        # A named file that did not fit the budget above gets the lines around its blocker instead.
        excerpts = self._excerpts_for(blockers, shown=set(seeded))
        if excerpts:
            prompt_parts.append("")
            prompt_parts.append(
                "The offending lines, verbatim from disk. Quote old_text from "
                "here exactly — never abbreviate with '...':"
            )
            prompt_parts.extend(excerpts)
        files_end = len(prompt_parts)

        setup_only = all(issue.message.startswith("verification setup:") for issue in blockers)
        prompt_parts.append("")
        prompt_parts.append(
            "Resolve authorized dependency setup by installing with run_command, then "
            "validate_app" + ("" if setup_only else "; resolve missing evidence using current exact citations"
                              + (" or test_api" if self._test_api_offered else ""))
            + ". Do not manufacture source changes to "
            "satisfy bookkeeping; make an edit only if behavior is actually missing. "
            "The harness will recheck evidence when this attempt ends."
            if verification_only else
            "Fix actual code defects with modify_file, replace_file_lines, or write_file. "
            f"{EDIT_RECOVERY_LADDER} "
            + (f"{DESIGNED_PAGE_EXCEPTION} " if find_design_css(self.output_dir) else "")
            + "Reading first "
            "is fine, but you are not done until defects are repaired and verified. "
            "An evidence/citation error alone does not justify changing correct code."
        )
        prompt_parts.append("Act only on the blockers listed above; once validate_app reports no blocker"
                            + (" and the routes the authorization findings name are changed as said above"
                               if authorization else "") + ", end this attempt.")
        if scope is not None:
            listed = sorted(scope)
            shown = listed[:_FIX_PROMPT_MAX_SCOPE_FILES]
            prompt_parts.extend(["", (
                "This attempt may edit the files these blockers name and the files those import "
                f"or that import them: {', '.join(shown)}"
                + (f" (+{len(listed) - len(shown)} more)" if len(listed) > len(shown) else "")
                + ". It may also create new files. To edit any other file, add needed_for to that "
                "call, naming the blocker the file is needed for.")])

        # The one place the toolchain instruction is given: the diff alone does not
        # show it compiles. validate_app runs the gate's check where it can.
        if toolchain_blockers and not self.allow_shell_tools:
            cmds = self._toolchain_commands_for(toolchain_blockers)
            prompt_parts.append("")
            prompt_parts.append(
                "Shell tools are unavailable in this run, so do not call run_command; "
                "the harness re-runs these checks when this attempt ends:"
            )
            prompt_parts.append("\n".join(f"  - {c}" for c in cmds))
            prompt_parts.append(
                "Fix every reported compile / type error before ending the attempt."
            )
        elif toolchain_blockers:
            cmds = self._toolchain_commands_for(toolchain_blockers)
            cmd_lines = "\n".join(f"  - {c}" for c in cmds)
            prompt_parts.append("")
            prompt_parts.append(
                "Fix the reported compile / type errors, then call validate_app: it re-runs "
                "these checks as the end of this attempt does. Repeat until it reports none. "
                "Where it lists a check as not run, run it with run_command:"
            )
            prompt_parts.append(cmd_lines)
            prompt_parts.append(
                "Do not end the attempt while any compile / type error is still reported."
            )

        fix_prompt = "\n".join(prompt_parts)
        # What overflow recovery and a compaction carry instead: the same instructions,
        # findings, scope and commands, with the bulk replaced by references.
        brief = _reduced_fix_prompt(prompt_parts, (context_at, context_end), (files_at, files_end),
                                    list(seeded), excerpts)
        messages: list[dict] = [{"role": "user", "content": fix_prompt}]
        opening = messages[0]

        edits = 0                 # successful write-tool calls this attempt
        tools = self.tools
        prefix_tokens = estimate_prefix_tokens(system, tools)
        unconfirmed_at_reminder: set | None = None
        truncations = 0           # "emit less" retries after a max_tokens stop
        # Executed tool calls this attempt may make; its turns are guarded at the same number.
        cap = _PHASE3_FIX_CALLS
        calls_before = self._tool_calls_executed()
        # Phase 2's no-progress rule: calls since the source last changed that brought no new
        # read, result or task/scenario state (``_record_novel_*``), and what that stretch saw.
        last_revision, stalled_calls = self._workspace_revision(), 0
        seen_reads: set = set()
        seen_results: set = set()
        seen_plans: set = set()
        turn = 0
        while True:
            stop_reason = self._phase3_stop_requested()
            if stop_reason:
                logger.warning("Phase 3: %s", stop_reason)
                return edits
            if max(turn, self._tool_calls_executed() - calls_before) >= cap:
                return edits
            turn += 1
            self.total_turns += 1
            self._trace.write(EVENT_TURN_START, turn=self.total_turns, phase="phase3_fix")
            # Same compaction as Phase 2; the compacted history opens with the attempt's brief.
            messages = self._maybe_compact(messages, prefix_tokens=prefix_tokens, brief=brief)
            # The repair call is not streamed and can wait minutes for a reply: say so on the
            # run card once per later turn (a recovery retry inside the turn adds no step).
            # Turn 1 keeps the attempt's "fixing N blockers" step, which the card would otherwise
            # replace at once, since it shows only the latest step.
            if turn > 1:
                self._report_round_step(f"waiting for the model's repair reply (fix turn {turn})")
            call_started = time.monotonic()
            try:
                response, messages = self._infer_with_recovery(
                    messages,
                    lambda history: self._send_fitted(system, tools, prefix_tokens, history, lambda: self.client.chat(
                        system=system,
                        messages=history if isinstance(self.client, ClaudeLLMClient) else without_rejected_edit_drafts(history),
                        tools=tools)),
                    lambda history: self._shrink_fix_history(history, opening, brief, prefix_tokens, list(seeded)))
            except InvalidApiKeyError:
                # Same rule as Phase 2: an auth failure must PROPAGATE so the
                # runner names the key. Swallowed here it would read as
                # "repair interrupted", which tells the user nothing about the
                # one thing they can fix.
                raise
            except ContextBudgetExceeded as exc:
                # Not sent: the served window cannot hold this attempt's request even reduced.
                logger.warning("Phase 3: fix turn %d not sent: %s", turn, exc)
                self._phase3_interrupted = True
                self._phase3_interrupt_detail = str(exc)
                return edits
            except ContextWindowExceeded as exc:
                # Sent and refused as too long, also after the one recovery shortened the history:
                # as in Phase 2, a retry cannot help, so it is not reported as a provider failure.
                logger.warning("Phase 3: fix turn %d refused as too long: %s", turn, exc)
                self._phase3_interrupted = True
                self._phase3_interrupt_detail = PROVIDER_WINDOW_REFUSAL
                return edits
            except Exception as exc:
                # Surface the failure instead of silently exiting the fix
                # loop — callers and logs need to see why validation bailed.
                # No retry here on purpose: the client already spent its own
                # 5-attempt backoff (and its outage-fallback model switch)
                # before the exception reached us.
                logger.warning(
                    "Phase 3: LLM call failed on fix turn %d, aborting fix loop: %s",
                    turn, exc,
                )
                if isinstance(exc, DeadlineReached) and not exc.cancelled:
                    return edits  # no time for another turn; the attempt so far is still checked
                self._phase3_interrupted = True
                self._phase3_interrupt_detail = (str(exc) if isinstance(exc, DeadlineReached)
                                                 else f"provider call failed: {type(exc).__name__}")
                return edits
            # Repair calls can trigger the outage fallback too, as in Phase 2.
            self._notify_model_switch()
            self._trace_cost_update(self.total_turns, phase="phase3_fix")
            self._trace.write(EVENT_TURN_END, turn=self.total_turns, phase="phase3_fix",
                              **self._turn_call_facts(response, call_started))
            # A stop can arrive while a provider request is in flight. Do not
            # apply its returned mutations after cancellation. The final allowed
            # turn may still execute its tools; it is not a new provider call.
            if self._phase3_stop_requested(check_turn_budget=False):
                return edits
            if self._resend_written_tool_call(response, messages, "phase3_fix"):
                # The resend's turn ran no call: it does not use up the attempt.
                cap = max(cap, turn + 1, self._tool_calls_executed() - calls_before + 1)
                continue
            if response["stop_reason"] == "end_turn":
                # Listed creates still unread get another turn while each
                # reminder confirms at least one; otherwise the attempt ends.
                unconfirmed = self._unconfirmed_creates(blockers)
                if unconfirmed and (unconfirmed_at_reminder is None
                                    or unconfirmed < unconfirmed_at_reminder):
                    unconfirmed_at_reminder = unconfirmed
                    cap = max(cap, turn + 1, self._tool_calls_executed() - calls_before + 1)
                    if response["content"]:
                        messages.append({"role": "assistant", "content": response["content"]})
                    paths = ", ".join(f"POST {path}" for _, path in sorted(unconfirmed))
                    messages.append({"role": "user", "content": [{
                        "type": "text", "text": _PHASE3_CREATE_EVIDENCE_REMINDER.format(paths=paths)}]})
                    continue
                return edits
            if (response["stop_reason"] in ("max_tokens", "length")
                    and truncations < self._MAX_TRUNCATION_RETRIES):
                # Recoverable, as in Phase 2: drop the cut-off turn, ask for less.
                truncations += 1
                logger.warning("Phase 3: output truncated on fix turn %d; retry %d/%d",
                               turn, truncations, self._MAX_TRUNCATION_RETRIES)
                messages.append(self._truncation_retry_prompt())
                continue
            if response["stop_reason"] != "tool_use":
                # Without this the loop appends nothing and re-sends an
                # identical request until the cap. Phase 2 already breaks here.
                logger.warning(
                    "Phase 3: unexpected stop_reason %r on fix turn %d — "
                    "stopping the fix loop instead of re-sending the same "
                    "request", response["stop_reason"], turn,
                )
                self._phase3_interrupted = True
                self._phase3_interrupt_detail = (
                    f"unexpected stop_reason {response['stop_reason']!r}")
                return edits
            messages.append({"role": "assistant", "content": response["content"]})
            tool_blocks = _tool_use_blocks(response["content"])
            # Through the Phase 2 path, so the trace, recipe and sidecar see
            # these calls; the raw executor would leave no record of them.
            logged_before = len(self.tool_calls_log)
            remaining = min(self._call_budget(), calls_before + cap) - self._tool_calls_executed()
            tool_results = self._execute_tool_blocks(tool_blocks, self.total_turns - 1, remaining=remaining)
            edits += sum(
                1 for entry in self.tool_calls_log[logged_before:]
                if entry["tool"] in _WRITE_TOOLS_ON_RECORD and entry["success"]
            )
            for widening in self.executor.scope_widenings:
                logger.info("Phase 3: %s widened the attempt's files to %s: %s",
                            widening["tool"], widening["path"], widening["needed_for"])
                self._trace.write(EVENT_EDIT_SCOPE, widened=widening["path"], tool=widening["tool"],
                                  needed_for=widening["needed_for"])
            self.executor.scope_widenings.clear()
            messages.append({"role": "user", "content": tool_results})
            # The same streak/repeat guards Phase 2 and the fix cycle get.
            # Without them the bounded repair loop would run on _is_stuck
            # alone, on a tighter budget than either.
            if self._apply_edit_loop_guards(messages, where="phase 3 repair"):
                # Falling out of the loop would return ``None``, so an attempt
                # that DID write would report zero writes to the outer cycle,
                # the trace and the log.
                return edits
            revision = self._workspace_revision()
            if revision != last_revision:
                seen_reads.clear()
                seen_results.clear()
                seen_plans.clear()
            novel_read = self._record_novel_inspections(tool_blocks, tool_results, seen_reads)
            novel_result = self._record_novel_results(tool_blocks, tool_results, seen_results)
            plan = self._repair_obligations_revision()
            novel_plan = plan not in seen_plans
            seen_plans.add(plan)
            stalled_calls = (0 if revision != last_revision or novel_read or novel_result or novel_plan
                             else stalled_calls + len(tool_blocks))
            last_revision = revision
            if stalled_calls >= _PHASE3_STAGNANT_CALLS:
                logger.warning("Phase 3: fix attempt ended: no source change and no new result for %d tool calls",
                               stalled_calls)
                return edits
            if self._may_save_phase3_checkpoint():
                self._save_phase3_checkpoint()

    def _shrink_fix_history(self, history: list[dict], opening: dict, brief: str, prefix_tokens: int,
                            seeded: list[str]) -> list[dict]:
        """The smaller history of a repair attempt's one recovery inference.

        The attempt's prompt (``opening``) in its reduced form ``brief``, then the
        overflow compaction every loop shares, carrying that brief. The prompt
        alone is the whole first-turn history, so compaction by itself frees nothing.
        """
        if history and history[0] is opening and opening["content"] != brief:
            history = [{"role": "user", "content": brief}, *history[1:]]
            # The seeded file bodies are no longer in the conversation.
            self.executor.forget_shown_results()
            self.executor.forget_full_views(seeded)
        return self._maybe_compact(history, recover_overflow=True, prefix_tokens=prefix_tokens, brief=brief)

    def _unconfirmed_creates(self, blockers: list[ValidationIssue]) -> set[tuple[str, str]]:
        """Listed ``create unverified`` (backend, path) pairs no current scenario read back."""
        confirmed = self._confirmed_creates()
        listed = (_CREATE_UNVERIFIED.search(issue.message) for issue in blockers)
        return {match.groups() for match in listed if match and not confirmed(*match.groups())}

    def _may_save_phase3_checkpoint(self) -> bool:
        """Whether a repair checkpoint may be written now.

        It holds no conversation, so it must not replace the checkpoint of a
        Phase 2 that stopped early (provider error, turn cap, edit loop): that
        run stays resumable as Phase 2.
        """
        return (self._checkpoint_phase == "phase3" or self._phase2_exited_cleanly
                or self._phase2_stop_reason == "validation_required")

    def _phase3_fix_system_prompt(self, requirements: list[dict]) -> str:
        """The fix prompt's run-constant part: instructions, request, handoff, model, ledger.

        Byte-identical in every round of a run, so the provider reads it from
        its prompt cache instead of re-writing it with each round's blockers.
        The handoff is set by Phase 2 only, so it is constant here too.
        """
        parts = [self._repair_role(), f"{SYSTEM_CACHE_SPLIT} (per run)"]
        for heading, body in self._repair_sections(requirements):
            parts.extend([heading, body, ""])
        return "\n".join(parts).rstrip("\n")

    def _cached_main_loop_system(self) -> str | None:
        """The customization loop's system prompt when the provider can serve it, with the tools
        before it, from its prompt cache; else None, and the repair sends its own shorter prompt:
        a resumed run, another model or tool list, a model whose cached input costs no less, or a
        known window of which the loop's prompt takes more than half.
        """
        if self._main_loop_prefix is None:
            return None
        model, system, tools = self._main_loop_prefix
        rates = getattr(getattr(self.client, "usage", None), "pricing", None)
        if (model != getattr(self.client, "model", None) or tools != self.tools or not isinstance(rates, dict)
                or rates.get("cache_read", 0.0) >= rates.get("input", 0.0)):
            return None
        window = served_window(model)
        return system if window is None or 2 * estimate_prefix_tokens(system, tools) <= window else None

    def _repair_role(self) -> str:
        return (
            "You are fixing validation errors in generated code. "
            "Fix each issue concisely. Call validate_app after a coherent repair: it runs "
            "the checks that decide whether this attempt is kept, except the requirements "
            "judgment."
            + (" Use test_api for specification-based workflow assertions and invalid inputs."
               if self._test_api_offered else ""))

    def _repair_sections(self, requirements: list[dict]) -> list[tuple[str, str]]:
        """``(heading, body)`` of the run-constant sections a repair needs."""
        sections = []
        if self._instructions:
            sections.append(("## Original request (the authority for required behavior)", self._instructions))
        if self._phase2_inspection_handoff:
            sections.append(("## Prior inspection handoff", self._phase2_inspection_handoff))
        if self.domain_model is not None:
            serialized = serialize_domain_model(self.domain_model)
            full = to_prompt_json(serialized)
            recapped = not self._model_section_fits(full)
            sections.append(("\n".join([
                "## Domain model and conversion losses",
                "conversion_issues are NOT implemented constraints. Recover their "
                "intended behavior using actual relationship names; the original "
                "request takes precedence over conflicting model expressions.",
                *([DROPPED_RULES_NOTE] if DROPPED in serialized else []),
                *([_MODEL_RECAP_NOTE] if recapped else [])]),
                to_prompt_json(model_recap(serialized, set())) if recapped else full))
        if requirements:
            sections.append(("## Requirements to verify (including conversion recovery)",
                             _requirements_ledger.render_requirements(self._marked_retired(requirements))))
        return sections

    def _model_section_fits(self, section: str) -> bool:
        """Whether the whole serialized model may go in the repair prompt: always on an
        unknown window, else within ``_REPAIR_MODEL_WINDOW_SHARE`` of the served window."""
        window = served_window(getattr(self.client, "model", None))
        return (window is None or not any(tool["name"] == "read_model" for tool in self.tools)
                or _count_tokens(section) <= window * _REPAIR_MODEL_WINDOW_SHARE)

    def _focus_model_detail(self, blockers: list[ValidationIssue], scope: set[str] | None) -> list[str]:
        """Prompt lines with the full model detail of the classes the blockers or the
        attempt's files name, when the system prompt carries only the model recap."""
        if self.domain_model is None:
            return []
        serialized = serialize_domain_model(self.domain_model)
        if self._model_section_fits(to_prompt_json(serialized)):
            return []
        text = "\n".join([issue.message for issue in blockers] + sorted(scope or ())).lower()
        focus = {cls.name for cls in self.domain_model.get_classes()
                 if re.search(rf"(?<![a-z0-9]){re.escape(cls.name.lower())}(?![a-z0-9])", text)}
        details = model_recap(serialized, focus).get("details")
        return ["## Domain model detail of the classes these blockers name (read_model shows any other)",
                to_prompt_json(details), ""] if details else []

    def _judged_files(self, issue: ValidationIssue) -> list[str]:
        """The files the judge cited or asked to read for a requirement blocker, where they exist.

        Shown to the attempt, never added to its edit scope: for a missing screen they are
        where the judge found nothing."""
        status = requirement_status(issue.message)
        if not status:
            return []
        return _requirements_ledger.resolved_focus_paths(
            dict.fromkeys(self._workspace_file_list()),
            [path for verdict in self._requirement_verdicts if verdict.get("id") == status[0]
             for path in [*_requirements_ledger.cited_paths(verdict.get("evidence")),
                          *verdict.get("inspection_paths", [])]])

    def _seed_named_files(self, paths: list[str]) -> dict[str, str]:
        """``{path: prompt block}``: the files the blockers name, in order, read through
        ``read_file`` so a re-read in this conversation is answered with a stub. A file
        that does not fit what is left of ``_FIX_PROMPT_FILE_CHARS`` is left out unread:
        a read records the file as seen."""
        seeded: dict[str, str] = {}
        budget = _FIX_PROMPT_FILE_CHARS
        for rel in dict.fromkeys(paths):
            path = os.path.join(self.output_dir, rel)
            try:
                if os.path.getsize(path) > budget:
                    continue
                with open_plain(path, root=self.output_dir, encoding="utf-8") as handle:
                    lines = handle.read().split("\n")
            except (OSError, UnicodeDecodeError):
                continue
            # As read_file numbers it.
            if sum(len(gutter_line(n, line)) + 1 for n, line in enumerate(lines, 1)) - 1 > budget:
                continue
            # A limit: read_file outlines a large file read without a range.
            result = self.executor.execute_typed("read_file", {"path": rel, "limit": len(lines)})
            payload = result.payload if result.succeeded else {}
            content = payload.get("content")
            if not content:
                continue
            budget -= len(content)
            seeded[rel] = "\n".join(["", f"{rel} (read_id {payload.get('read_id')}, whole file):",
                                     "```", content, "```"])
        return seeded

    def _excerpts_for(
        self, blockers: list[ValidationIssue], context: int = 5, limit: int = 3,
        shown: set[str] = frozenset(),
    ) -> list[str]:
        """Numbered source windows around each blocker that names file+line, except in ``shown`` files."""
        out: list[str] = []
        seen: set[tuple[str, int]] = set()
        for issue in blockers:
            match = self._FILE_LINE_RE.search(issue.message)
            if not match:
                continue
            rel, line_no = match.group(1), int(match.group(2))
            if (rel, line_no) in seen or len(seen) >= limit or rel in shown:
                continue
            path = os.path.realpath(os.path.join(self.output_dir, rel.replace("/", os.sep)))
            workspace = os.path.realpath(self.output_dir)
            try:
                if os.path.commonpath([workspace, path]) != workspace:
                    continue
            except ValueError:
                continue
            try:
                with open_plain(path, "r", root=workspace, encoding="utf-8") as fh:
                    lines = fh.read().splitlines()
            except (OSError, UnicodeError):
                continue
            if not 1 <= line_no <= len(lines):
                continue
            seen.add((rel, line_no))
            lo = max(0, line_no - 1 - context)
            hi = min(len(lines), line_no + context)
            body = chr(10).join(
                f"{n + 1:>5}| {lines[n]}" for n in range(lo, hi)
            )
            header = f"{rel} (lines {lo + 1}-{hi}):"
            fence = "```"
            out.append(chr(10).join(["", header, fence, body, fence]))
        return out

    def _toolchain_commands_for(self, toolchain_blockers: list[ValidationIssue]) -> list[str]:
        """Delegate to the toolchain module."""
        return _toolchain_commands_for(toolchain_blockers, shell_tools=self.allow_shell_tools)

    @staticmethod
    def _repair_priority(issue: ValidationIssue) -> tuple[int, str]:
        message = issue.message.lower()
        # ``create contract:`` / ``action call:`` are the runtime gate's own
        # observed failures - the app booted and still could not take a record.
        # They belong beside the startup classes, not below a lint finding.
        if message.startswith((
            "syntax", "python contract:", "mapper config:", "application startup:",
            "missing module:", "create contract:", "action call:", "read contract:",
        )):
            return 0, message
        if message.startswith(("data contract:", "runtime unverified:")):
            return 1, message
        if message.startswith(("requirement", "task incomplete:")):
            return 3, message
        return 2, message

    def _create_snapshot(self) -> bool:
        """Snapshot the output directory as the rollback target; True on success.

        Taken before Phase 3, again once entry validation has applied its own
        rewrites, and after every kept repair attempt, so the snapshot always
        holds the tree the next attempt starts from.

        Built in a staging directory and swapped in by rename: deleting the
        existing snapshot first and copying after leaves the run with no
        rollback target at all if the copy dies partway, and this runs
        several times per Phase 3.
        """
        snapshot_path = os.path.join(self.output_dir, _SNAPSHOT_DIR)
        staging_path = os.path.join(self.output_dir, _SNAPSHOT_STAGING_DIR)
        try:
            if os.path.exists(staging_path):
                shutil.rmtree(staging_path)

            # Copy everything except the snapshot dir and the run bookkeeping
            # a rollback must never revert (see _ROLLBACK_PRESERVED).
            for item in os.listdir(self.output_dir):
                src = os.path.join(self.output_dir, item)
                # A planted link would be copied as its target's contents. Installed packages stay
                # where they are, and a restore carries them over (``_carry_over_ignored_dirs``).
                if item in _ROLLBACK_PRESERVED or item in _SNAPSHOT_IGNORED_DIRS or not is_plain_entry(src):
                    continue
                dst = os.path.join(staging_path, item)
                if os.path.isdir(src):
                    copytree_plain(src, dst, _SNAPSHOT_IGNORED_DIRS)
                else:
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    copy_plain_file(src, dst, root=self.output_dir, dst_root=self.output_dir)
            os.makedirs(staging_path, exist_ok=True)

            if os.path.exists(snapshot_path):
                shutil.rmtree(snapshot_path)
            os.replace(staging_path, snapshot_path)
            # The calls whose edits the snapshot holds; a restore discards the later ones.
            self._snapshot_calls = len(self.tool_calls_log)
            self._snapshot_task_writes = self.executor.task_writes()
            self._snapshot_check_credits = self.executor.check_credits()
            self._snapshot_generated = (self._generator_options, self._screen_output)
            self._keep_workflows()
            # The snapshot copied the sealed records: a restore puts their seal back with them.
            keep_snapshot_seal(self.output_dir)
            logger.info("Snapshot created at %s", snapshot_path)
            return True
        except Exception as e:
            logger.warning("Failed to create snapshot; the previous rollback target stays: %s", e)
            shutil.rmtree(staging_path, ignore_errors=True)
            return False

    def _restore_snapshot(self) -> bool:
        """Restore the output directory from the post-Phase-1 snapshot.

        Returns True only if the workspace now holds the snapshot's content.

        The current tree is *moved* aside and only discarded once the restore
        succeeds; if anything fails it is moved back. Deleting first and copying
        after leaves a half-erased workspace with no way back when the copy dies
        partway (full disk, locked file), which the run then packages as the
        deliverable.
        """
        snapshot_path = os.path.join(self.output_dir, _SNAPSHOT_DIR)
        # The run's shell can replace the snapshot with a link (to /proc/self, say).
        if not os.path.isdir(snapshot_path) or not is_plain_entry(snapshot_path):
            logger.warning("No snapshot to restore from")
            return False

        discard_path = os.path.join(self.output_dir, _ROLLBACK_DISCARD_DIR)
        moved: list[tuple[str, str]] = []
        try:
            if os.path.exists(discard_path):
                shutil.rmtree(discard_path)
            os.makedirs(discard_path, exist_ok=True)

            # Park the current tree instead of deleting it. Same filesystem,
            # so os.replace is a rename and costs nothing.
            for item in os.listdir(self.output_dir):
                if item in _ROLLBACK_PRESERVED:
                    continue
                src = os.path.join(self.output_dir, item)
                dst = os.path.join(discard_path, item)
                os.replace(src, dst)
                moved.append((src, dst))

            # One copy of the snapshot folder itself, not of each entry by
            # path: a link swapped in for it later is not followed either.
            copytree_plain(snapshot_path, self.output_dir, dirs_exist_ok=True)
        except Exception as e:
            logger.error("Rollback failed, reverting to the pre-rollback tree: %s", e)
            try:
                # Undo the partial restore, then put the parked tree back.
                for _src, dst in moved:
                    landed = os.path.join(self.output_dir, os.path.basename(dst))
                    if os.path.isdir(landed):
                        shutil.rmtree(landed, ignore_errors=True)
                    elif os.path.isfile(landed):
                        os.remove(landed)
                for src, dst in moved:
                    os.replace(dst, src)
                shutil.rmtree(discard_path, ignore_errors=True)
            except Exception as revert_exc:
                # Both directions failed. Say so loudly and leave the parked
                # copy in place — it is the only intact tree left.
                logger.error(
                    "Could not revert the rollback either; the Phase 2 output "
                    "is preserved under %s: %s", _ROLLBACK_DISCARD_DIR, revert_exc,
                )
            return False

        self._carry_over_ignored_dirs(discard_path)
        shutil.rmtree(discard_path, ignore_errors=True)
        restore_snapshot_seal(self.output_dir)
        if self._snapshot_calls is not None:
            for call in self.tool_calls_log[self._snapshot_calls:]:
                call["rolled_back"] = True
            self.executor.restore_task_writes(self._snapshot_task_writes)
            self.executor.restore_check_credits(self._snapshot_check_credits)
            # A component added since then is gone with its files.
            self._generator_options, self._screen_output = self._snapshot_generated
            self._restore_workflows(*self._snapshot_workflows)
        logger.info("Restored from snapshot")
        return True

    def _keep_workflows(self) -> None:
        """Take the ``test_api`` workflows as a rollback puts them back."""
        self._snapshot_workflows = ({key: dict(record) for key, record in self._api_scenarios.items()},
                                    list(self._retired_api_scenarios))

    def _restore_workflows(self, workflows: dict[str, dict], retired: list[dict]) -> None:
        """Put back the ``test_api`` workflows of the snapshot: one the discarded attempt added or
        changed tests behaviour the restored code never had. ``_undone_workflows`` names those, and
        the ones it had retired."""
        self._undone_workflows = sorted(
            str(record.get("scenario_id") or "unnamed") for key, record in self._api_scenarios.items()
            if key not in workflows or record["scenario"] != workflows[key]["scenario"]) + sorted(
            str(record.get("scenario_id") or "unnamed") for key, record in workflows.items()
            if key not in self._api_scenarios)
        self._api_scenarios = {key: dict(record) for key, record in workflows.items()}
        self._retired_api_scenarios = list(retired)

    def _undone_workflows_note(self) -> str:
        if not self._undone_workflows:
            return ""
        return (f" What the attempt did to these test workflows was undone with it: "
                f"{', '.join(self._undone_workflows[:10])}.")

    def _carry_over_ignored_dirs(self, discard_path: str) -> None:
        """Move installed dependencies (``_SNAPSHOT_IGNORED_DIRS``) from the
        parked tree back into the restored one.

        The snapshot skips them to stay small, so without this a rollback
        leaves the app with no ``node_modules`` / ``.venv`` and the next
        validation reports missing dependencies. Only restored into a
        directory that still exists; failures are logged, never raised.
        """
        for root, dirs, _files in walk_plain(discard_path):
            for name in [d for d in dirs if d in _SNAPSHOT_IGNORED_DIRS]:
                dirs.remove(name)
                rel = os.path.relpath(os.path.join(root, name), discard_path)
                target = os.path.join(self.output_dir, rel)
                if os.path.isdir(os.path.dirname(target)) and not os.path.exists(target):
                    try:
                        os.replace(os.path.join(root, name), target)
                    except OSError as exc:
                        logger.warning("Could not keep %s across the rollback: %s", rel, exc)

    def _remove_snapshot(self) -> None:
        """Clean up the snapshot directory (and any staging left by a failure)."""
        drop_snapshot_seal(self.output_dir)
        for name in (_SNAPSHOT_DIR, _SNAPSHOT_STAGING_DIR):
            path = os.path.join(self.output_dir, name)
            if os.path.isdir(path):
                try:
                    shutil.rmtree(path)
                except Exception:
                    pass

