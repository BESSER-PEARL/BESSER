"""Runner that bridges ``LLMOrchestrator`` to an SSE event stream.

The orchestrator runs synchronously in a worker thread (the app's
``SpecDrivenRuntime`` pool) and fires ``on_text`` / ``on_progress`` callbacks
from that thread. The runner uses ``loop.call_soon_threadsafe`` to push
pydantic event objects onto an ``asyncio.Queue`` owned by the main
event loop, then drains the queue from the async generator body and
yields SSE-framed bytes to the FastAPI ``StreamingResponse``.

A sibling task emits periodic ``CostEvent``s by reading
``client.usage.estimated_cost`` every ``BESSER_LLM_COST_EMITTER_INTERVAL_SECONDS``.

On successful completion the output directory is walked, zipped if it
contains more than one user file, and registered with
the runtime's ``SmartRunRegistry`` for the sibling download endpoint to serve.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import time
import threading
import uuid
import zipfile
import zlib
from collections import Counter
from dataclasses import dataclass, replace as dataclass_replace
from datetime import datetime, timezone
from itertools import chain, zip_longest
from typing import TYPE_CHECKING, Any, AsyncGenerator, Callable, Iterable, Iterator, Optional

from pydantic import ValidationError as PydanticValidationError

from besser.spec_driven_agent.errors import (
    CheckpointMismatchError,
    EmptyInstructionsError,
    InvalidApiKeyError,
    UnreadableDiagramError,
    UpstreamLLMError,
)
from besser.spec_driven_agent.execution.sandbox import sandbox_home
from besser.spec_driven_agent.execution.shell_session import close_sessions_for
from besser.spec_driven_agent.outcome import RunOutcome
from besser.utilities.workspace_fs import (
    copy_plain_file, copytree_plain, is_plain_entry, is_plain_file, open_plain, open_plain_write, walk_plain,
    write_atomic_plain,
)
from besser.spec_driven_agent.providers.llm_client import (
    DEFAULT_MODELS,
    SECOND_MODEL_SUFFIX,
    create_llm_client,
    default_model,
    free_alt_choice,
    free_secondary_choice,
    free_tier_model,
    is_free_fallback_choice,
)
from besser.llm.catalog import load_model_catalog
from besser.spec_driven_agent.pipeline.constants import (
    EXCLUDED_OUTPUT_NAMES,
    BUILD_OUTPUT_DIRS,
    INSTALLED_AND_BUILT_DIRS,
    is_excluded_output_file as _is_excluded_output_file,
)
from besser.spec_driven_agent.pipeline.model_router import SecondModel, cost_note
from besser.spec_driven_agent.pipeline.modify_run import MODEL_SYNC_ERRORS
from besser.spec_driven_agent.pipeline.orchestrator import FINISH_NOW_DETAIL, LLMOrchestrator
from besser.spec_driven_agent.planning.model_rules import DROPPED, is_dropped_by_model_change
from besser.spec_driven_agent.planning.requirements_ledger import (
    ABSENCE_KIND,
    CHANGED_EARLIER_PREFIX,
    CHANGED_LATER,
    CHANGED_LATER_PREFIX,
    COUNTEREXAMPLE,
    EVIDENCE_REFUTED,
    EXTRACTION_RETURNED_NOTHING,
    GAP_NOT_SHOWN,
    INHERITED,
    INSTRUCTION_KIND,
    NOT_JUDGED_BEFORE,
    NOT_PROVABLE,
    PREVIOUS_RUN_VERDICT,
    RETIRED_IN_RUN,
    SCOPE_AUTHORITY,
    render_counterexample,
    render_evidence,
)
from besser.spec_driven_agent.repair.scaffold_repair import ensure_frontend_scaffold
from besser.spec_driven_agent.agent.tools import get_available_generator_names
from besser.spec_driven_agent.planning.architecture import DIAGRAM_TITLE, component_model, plan_of
from besser.spec_driven_agent.run_recap import (
    CARRIED_REQUIREMENTS, COMMITS_SINCE_RUN, NO_RULES_STATED, migrate_agents_recap,
)
from besser.spec_driven_agent.run_report import RECIPE_FILENAME
from besser.spec_driven_agent.state import agent_trace, record_seal
from besser.spec_driven_agent.state.api_workflows import WORKFLOWS_FILENAME
from besser.spec_driven_agent.state.generator_output import (
    GENERATOR_OUTPUT_FILENAME,
    attach_model,
    discard_generator_output,
    stored_model,
)
from besser.spec_driven_agent.state.trace_model import (
    TRACE_MODEL_FILENAME,
    RunModel,
    build_run_trace_model,
    traced_requirement_id,
)
from besser.BUML.metamodel.traceability import ExecutionStatus
from besser.utilities.generation_trace import ElementRef, InputModel, input_model
from besser.spec_driven_agent.state.recipe_size import MAX_RECIPE_BYTES
from besser.utilities.provenance import (
    PROVENANCE_FILENAME,
    get_besser_version,
    inline_code,
    remove_readme_block,
    write_generation_provenance,
)
from besser.spec_driven_agent.validation.model_operations import ABSENT, IN_CODE, RAN
from besser.spec_driven_agent.validation.user_wording import (
    Finding, exposes_accounts, not_checked, plain_check, plain_reason, summary_lines, user_finding, user_sentence,
)
from besser.spec_driven_agent.validation.issues import (
    JUDGMENT_DEFERRED,
    NOT_DELIVERED,
    RUNTIME_NOT_RUNNABLE,
    _classify_issue,
    is_completion_issue,
    is_configured_off,
    is_not_confirmed,
    required_check_unverified,
    unresolved_defects,
)
from besser.spec_driven_agent.state.built_results import copy_results, find_built_results
from besser.spec_driven_agent.state.project_files import (
    kept_files, msbuild_files, msbuild_output, record_project_files,
)
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    LLM_TEMP_DIR_PREFIX,
    TRACE_MAX_STORED_CONTENT_BYTES,
    TRACE_MAX_TOTAL_CONTENT_BYTES,
)
from besser.utilities.web_modeling_editor.backend.services.converters import (
    component_object_to_json,
    process_component_diagram,
    trace_buml_to_json,
)
from besser.utilities.web_modeling_editor.backend.models.spec_driven import (
    SmartGenerateRequest,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
    ValidationError,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
    assemble_models_from_project,
    class_diagram_model,
    generation_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    telemetry,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.workspace_tree import (
    MAX_RUN_RECORD_BYTES,
    read_run_json,
)
from besser.utilities.web_modeling_editor.backend.services.deployment import repo_model
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_evidence
from besser.utilities.web_modeling_editor.backend.services.spec_driven.sse_events import (
    ArchitectureEvent,
    BaseSseEvent,
    ChecklistEvent,
    ChecklistItem,
    CostEvent,
    DoneEvent,
    ErrorEvent,
    FindingsEvent,
    ModelUpdateEvent,
    PhaseEvent,
    PhaseUpdateEvent,
    PlannedArchitecture,
    SimpleLlmInfo,
    StartEvent,
    StepEvent,
    TextDeltaEvent,
    ToolCallEvent,
    ToolFinishedEvent,
    UpdatedModel,
    VerificationCounts,
    VerificationItem,
    VerificationReport,
    format_sse,
)
from besser.utilities.secret_redaction import (
    redact_credentials,
    redact_data,
    redact_text,
    scrub_secret_files,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings, server_secrets

if TYPE_CHECKING:
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.runtime import (
        SpecDrivenRuntime,
    )

logger = logging.getLogger(__name__)


# Provider default models — single source in llm_client.DEFAULT_MODELS
# (kept under the old module-local name so existing imports keep working).
_DEFAULT_MODELS = DEFAULT_MODELS

_REGISTRY_SWEEP_INTERVAL_SECONDS = 60
# A run's download (the served file and its manifest) lives in ``<run dir>.download``,
# outside the tree the run's shell can write, so neither can be swapped for a link.
# Its ``besser_llm_`` prefix puts it under the run-root cleanup.
_DOWNLOAD_DIR_SUFFIX = ".download"
_DOWNLOAD_MANIFEST_NAME = "manifest.json"
_DOWNLOAD_ARTIFACT_NAME = "artifact"
# The run's ``updated_project_export``, for a process that did not run it (the push, the model endpoint).
_UPDATED_PROJECT_NAME = "updated_project.json"
# The Component diagram the run planned, likewise.
_PLANNED_DIAGRAM_NAME = "planned_architecture.json"
_DOWNLOAD_DIR_RE = re.compile(
    re.escape(LLM_TEMP_DIR_PREFIX) + r"(?P<run_id>[a-f0-9]{32})_[a-z0-9_]+" + re.escape(_DOWNLOAD_DIR_SUFFIX)
)
# Written into a run imported from GitHub: where it came from. Its ``.besser_``
# prefix keeps it out of every push and download.
GITHUB_SOURCE_FILENAME = ".besser_github_source.json"
# BESSER's own files a later run reads back, so they ride in the ZIP and the
# GitHub push: the recipe (generator, history), the line attribution, the
# generator's stored output (the base a model change is merged against), and
# the API workflows a later modify run replays.
# In a download zip: which run it is, and the commit message that keeps the run's trailers on a hand push.
DELIVERY_FILE = ".besser/delivery.json"
COMMIT_MESSAGE_FILE = ".besser/COMMIT_MSG"
CARRIED_RUN_FILES = (RECIPE_FILENAME, agent_trace.ATTRIBUTION_FILENAME, GENERATOR_OUTPUT_FILENAME,
                     WORKFLOWS_FILENAME)
_MAX_DOWNLOAD_MANIFEST_BYTES = 16 * 1024

# Error codes a run that goes on to deliver output is shown as warnings.
_WARNING_CODES = frozenset({"INCOMPLETE", "COST_CAP", "TIMEOUT"})
# The run record's warning when the operator's tier switch turned the shell off for the run.
SHELL_SWITCHED_OFF_WARNING = "The server's operator switched the shell off, so the run had no shell tools."

# Upper bound on queued SSE events so a runaway worker can't exhaust
# memory. 2048 is comfortably above the steady-state queue depth (one
# event every ~50ms for a very chatty run × a drain loop that handles
# each event in well under that), while still capping worst-case
# memory at a few MB.
_EVENT_QUEUE_MAXSIZE = 2048
# A full queue makes the worker wait for room rather than drop a run, phase,
# tool, findings or model event. Bounded so a reader that stopped without
# saying so cannot hold the worker forever; past it the event is lost, logged at
# error and counted (``CostEvent.lostEvents``). The durable store takes an event
# in milliseconds.
_EVENT_PUT_TIMEOUT_SECONDS = 30.0
# How often a waiting worker checks whether the reader has gone.
_EVENT_PUT_POLL_SECONDS = 0.25
# How long a worker that gave up waits to learn whether its put went in first:
# the cancel lands on the loop's next turn. Past it the loop no longer runs.
_EVENT_PUT_SETTLE_SECONDS = 1.0
# The only events a full queue may drop: a gap in prose or a missed cost tick
# is repaired by the next one, a lost tool or phase event is not.
_COALESCIBLE_EVENTS = (TextDeltaEvent, CostEvent)

# Build-output dirs + runtime/artifact FILE globs that must never reach the
# download zip OR a GitHub push. Fed to shutil.ignore_patterns (used by both
# the modify/continue-from-repo SEED copy and the push copy), which fnmatches
# base names, so file globs work alongside the directory names. The engine
# owns the list: its recipe manifest leaves out the same names.
_EXCLUDED_OUTPUT_DIRS = EXCLUDED_OUTPUT_NAMES


# Run records the harness writes where the run's shell can too: sealed before the agent runs,
# checked by their readers and at packaging (``record_seal``).
_SEALED_RECORDS = (agent_trace.ATTRIBUTION_FILENAME, agent_trace.START_STATE_FILENAME, GENERATOR_OUTPUT_FILENAME)


def run_download_dir(workspace: str) -> str:
    """Where the run's download and its manifest are kept: beside its workspace."""
    return workspace.rstrip("/\\") + _DOWNLOAD_DIR_SUFFIX


def _remove_run_workspace(path: str) -> None:
    """Delete a run's workspace and the sandbox ``$HOME`` beside it, keeping its download,
    ending the run's shell session first so none of its processes outlive the folder."""
    close_sessions_for(path)
    shutil.rmtree(path, ignore_errors=True)
    shutil.rmtree(sandbox_home(path), ignore_errors=True)
    record_seal.remove_seal(path)


def _remove_run_dir(path: str) -> None:
    """Delete a run's workspace, its sandbox ``$HOME`` and its download."""
    _remove_run_workspace(path)
    shutil.rmtree(run_download_dir(path), ignore_errors=True)


def drop_installed_dependencies(workspace: str) -> None:
    """Remove what a finished run installed and built: those folders and its sandbox ``$HOME``.

    Hundreds of MB that nothing reads once the run is packaged: the download, a
    push and a modify run's seed leave them out, but for the files there that they
    deliver (``built_results``), which stay.
    """
    close_sessions_for(workspace)
    shutil.rmtree(sandbox_home(workspace), ignore_errors=True)
    workspace = os.path.realpath(workspace)
    results = {os.path.join(workspace, *rel.split("/")) for rel in find_built_results(workspace).delivered}
    for rel in msbuild_files(workspace):
        with contextlib.suppress(OSError):
            os.unlink(os.path.join(workspace, *rel.split("/")))
    for root, dirs, _files in walk_plain(workspace):
        for name in [d for d in dirs if d in INSTALLED_AND_BUILT_DIRS]:
            dirs.remove(name)
            folder = os.path.join(root, name)
            if name in BUILD_OUTPUT_DIRS and any(path.startswith(folder + os.sep) for path in results):
                _remove_all_but(folder, results)
            else:
                shutil.rmtree(folder, ignore_errors=True)


def _remove_all_but(folder: str, kept: set[str]) -> None:
    """Delete everything under ``folder`` but the files ``kept`` and the folders they are in."""
    for root, dirs, files in os.walk(folder, topdown=False):
        for path in (os.path.join(root, name) for name in dirs + files):
            with contextlib.suppress(OSError):
                if os.path.isdir(path) and not os.path.islink(path):
                    os.rmdir(path)  # refused while it holds a kept file
                elif path not in kept:
                    os.unlink(path)


def _expire_run(path: str, age: float) -> bool:
    """Apply a finished run's two lifetimes; True when its download is gone too.

    The workspace (what a modify run, a push and resume read) goes after
    ``BESSER_LLM_DOWNLOAD_TTL_SECONDS``; the download, a small archive, stays
    for ``BESSER_LLM_ARCHIVE_TTL_SECONDS``.
    """
    settings = get_settings()
    if age > settings.llm_archive_ttl_seconds:
        _remove_run_dir(path)
        return True
    if age > settings.llm_download_ttl_seconds and os.path.isdir(path):
        _remove_run_workspace(path)
    return False



# The range of a ZIP entry's DOS timestamp.
_ZIP_FIRST_STAMP = (1980, 1, 1, 0, 0, 0)
_ZIP_LAST_STAMP = (2107, 12, 31, 23, 59, 58)


def _zip_plain_file(zf: zipfile.ZipFile, path: str, arcname: str, root: str) -> None:
    """Add ``path`` to ``zf`` through a link-refusing open, so a file the run's
    shell swaps for a link after the walk is left out, not read through. A failed
    write (a full disk) is raised: the ZIP would hold a cut file."""
    try:
        src = open_plain(path, "rb", root=root)
    except OSError:
        logger.warning("Left %s out of the download: no longer a plain file", arcname)
        return
    with src:
        info = os.fstat(src.fileno())
        # ZIP stores years 1980-2107 only; a file touched outside them must not fail the packaging.
        stamp = min(max(time.localtime(info.st_mtime)[:6], _ZIP_FIRST_STAMP), _ZIP_LAST_STAMP)
        entry = zipfile.ZipInfo(arcname.replace(os.sep, "/"), stamp)
        entry.external_attr = (info.st_mode & 0xFFFF) << 16  # keeps the executable bit, as zf.write does
        entry.compress_type = zipfile.ZIP_DEFLATED
        entry.file_size = info.st_size
        with zf.open(entry, "w") as dst:
            shutil.copyfileobj(src, dst)


async def _stop_helper_task(task: asyncio.Task, run_id: str) -> None:
    """Cancel one of a run's helper tasks; its own error is logged, not raised,
    so it cannot skip stopping the worker and releasing the run."""
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    except Exception:
        logger.exception("Run %s: helper task %s failed", run_id, task.get_name())


def _dir_has_user_output(path: Optional[str]) -> bool:
    """True when *path* holds at least one generated USER file.

    Mirrors ``_package_result``'s selection: excluded build/dependency dirs and
    internal ``.besser_*`` artefacts don't count. Used to salvage output when a
    run hit a late error — surface the (partial) app instead of a hard failure.
    """
    return bool(path) and next(_user_files(path), None) is not None


def _user_files(path: str) -> Iterator[str]:
    """The paths of the generated USER files in *path* (see :func:`_dir_has_user_output`)."""
    if not os.path.isdir(path):
        return
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if d not in _EXCLUDED_OUTPUT_DIRS]
        for fn in files:
            if not fn.startswith(".besser_") and not _is_excluded_output_file(fn):
                yield os.path.join(root, fn)
    for rel in kept_files(path):
        yield os.path.join(path, *rel.split("/"))


def _file_stamps(path: str) -> dict[str, tuple[int, int]]:
    """Size and modification time of every user file in *path*: equal while nothing touched them."""
    return {full: (st.st_size, st.st_mtime_ns) for full in _user_files(path) for st in [os.lstat(full)]}


# ----------------------------------------------------------------------
# What the run verified, could not verify, and shipped unenforced
# ----------------------------------------------------------------------
# Per list, so a large model can't push the recipe past MAX_RECIPE_BYTES on
# the next run that reads it back. counts carries the true totals.
_MAX_VERIFICATION_ITEMS = 25

# Per-field limits sized from real run recipes. The client renders these in
# full, so a cut here is the last one in the chain.
#   why  — the irreplaceable half ("why this rule is not enforced"); a rejected
#          OCL constraint renders up to ~750 characters, so 1200 cuts none.
#   what — validator messages; 1300 sits just over the observed p99.
#   how  — a request list or an evidence citation, which degrades gracefully,
#          so it keeps a tighter p90 bound.
_MAX_WHAT = 1300
_MAX_WHY = 1200
_MAX_HOW = 320
_TRUNCATION_MARK = " …[truncated]"
# A findings event lists this many blockers, each clipped: enough to read which
# checks failed, while a 300-error tsc run stays a small frame.
_MAX_FINDINGS_LISTED = 20
_MAX_FINDING_CHARS = 300

# ``_check_did_not_run`` / ``required_check_unverified`` wording. Follow the
# convention rather than re-deriving which checks were skipped.
_SKIPPED_CHECK_RE = re.compile(
    r"^validation(?: unverified)?: (?P<check>.+?) did not run"
    r"(?: completely)?(?: \((?P<reason>.*?)\))?"
)

# Validator prefixes from _classify_issue, split by which of the three states
# they report. A modeled operation left as an HTTP 501 placeholder, a planned
# change whose deterministic check fails, or a built file the app names and the
# download lacks, is something the delivered code does not implement; a task nothing confirmed is the opposite — unknown, not absent. Other
# prefixes (ruff, frontend/data contract, create contract) describe code that
# was built and is defective, which is a different question.
_UNENFORCED_PREFIXES = ("action contract:", "model contract:", "task incomplete:", NOT_DELIVERED)
# The ``why`` of a requirement the check could not confirm, and of a workflow that failed. A workflow
# is a test the agent wrote for its own code, not a rule the user stated: when it fails, the test or the
# app may be wrong, so it is a result to look at, not a rule shipped unenforced.
_UNCONFIRMED = "the check could not confirm it in the delivered code"
# The request's requirements came back empty twice: not a sign that it stated none.
_NOT_EXTRACTED = ("The requirements of your request could not be extracted, so the result was not checked "
                  "against them")
# The same with a class diagram: what the result was checked against instead (``_class_items``).
_CHECKED_BY_MODEL = "No requirement was read in your request, so the result was checked against your class diagram"
# The ``why`` of a requirement whose cited code the check found is not an implementation of it.
_UNSUPPORTED = "the code the check was pointed at does not do this"
# The ``why`` of a partial verdict that named no case a tester could run: not confirmed, not a defect.
_PARTIAL_UNCONFIRMED = "the check judged it partly implemented but named no failing case to test"
# A modify run's requirement the previous run had also left unmet.
_OPEN_BEFORE = "open since the previous run; this request did not concern it"
_NOT_JUDGED_BEFORE = "not checked by the previous run, and not tied to a file this request changed"
# A modify run that judged nothing carried the previous run's verdict on files it then changed.
_PREVIOUS_RUN_ONLY = "not checked on this version: the previous run found it {status}, and this run changed its files"
_CHANGED_LATER = "a newer message changes or removes it"
_WORKFLOW_FAILED = ("a test the agent wrote ran against the app and failed; it is not a rule from your "
                    "request, and the test or the app may be wrong")
# The heading of the checked-and-not-met state in BESSER_GENERATION.md: a rule missing in the
# code, a cited implementation that does not do it.
_NOT_MET = "Checked and not met"
# The heading of the advisory findings: observed, blocking nothing, no verdict.
_SEEN = "Seen, not blocking"
# Verification levels (``requirements_ledger.with_verification_levels``) at which a call to the
# running app exercised the requirement; ``unverified`` means only its source citation was checked.
_RAN_LEVELS = ("verified", "api_verified")


def _ran(verdict: dict) -> bool:
    """Whether a call to the running app exercised an implemented verdict. Recipes written before
    levels existed have none, and keep their old place among the verified."""
    return verdict.get("verification", "verified") in _RAN_LEVELS


# A judge note's citation annotation: a file path and a remark for the agent.
_CITATION_NOTE_RE = re.compile(r"\s*\[citation [^\]]*\]")
# "agent left out:": the project's agent is not in the web app, so nothing about it was checked there.
_UNCHECKED_PREFIXES = ("task unverified:", "runtime unverified:", "agent left out:", JUDGMENT_DEFERRED)


def _user_facing_cost(usage: Any, cost_usd: float) -> float:
    """The cost shown to the user: 0 when the run is not billed to them.

    The keyless tier's estimate is real spend on org credits and still drives
    the cost cap, but the user pays nothing, so the card's "No cost" is right.
    With two models it is the cost of those the user pays for.
    """
    if getattr(usage, "other_payer_cost_usd", 0.0):
        return round(usage.user_cost, 4)
    return round(cost_usd, 4) if getattr(usage, "billed_to_user", True) else 0.0


def _clip(text: Any, limit: int) -> str:
    """Collapse whitespace; cut on a word boundary and say when it cut.

    A silent mid-word cut turns "why this rule is not enforced" into a
    fragment the reader cannot tell is incomplete.
    """
    text = " ".join(str(text or "").split())
    if len(text) <= limit:
        return text
    return (text[:limit].rsplit(" ", 1)[0] or text[:limit]) + _TRUNCATION_MARK


def _item(kind: str, ident: Any, what: str, *, how: str = "", why: str = "") -> VerificationItem:
    return VerificationItem(
        kind=kind,
        id=str(ident or ""),
        what=_clip(what, _MAX_WHAT),
        how=_clip(how, _MAX_HOW) or None,
        why=_clip(why, _MAX_WHY) or None,
    )


def _class_items(operations: Any) -> list[tuple[str, VerificationItem]]:
    """One item per set of classes the app treats the same (``model_operations.class_operations``),
    with its weakest state. A missing route is a fact to look at, not a defect: no one asked for it."""
    alike: dict[tuple, list[str]] = {}
    for name, states in (operations if isinstance(operations, dict) else {}).items():
        if isinstance(states, dict) and states and set(states.values()) <= {RAN, IN_CODE, ABSENT}:
            alike.setdefault(tuple(states.items()), []).append(name)
    items = []
    for states, names in alike.items():
        by_state = {state: _listed([op for op, got in states if got == state]) for state in (RAN, IN_CODE, ABSENT)}
        what = f"Records of your class diagram ({', '.join(sorted(names))}): {_listed([op for op, _ in states])}"
        facts = [text.format(by_state[state]) for state, text in (
            (RAN, "ran against the app's API: {}"), (IN_CODE, "has a route in the code, not run: {}"),
            (ABSENT, "no route found: {}")) if by_state[state]]
        weakest = next(state for state in (ABSENT, IN_CODE, RAN) if by_state[state])
        items.append((weakest, _item("check", "", what, **{"why" if weakest == ABSENT else "how": "; ".join(facts)})))
    return items


def _listed(words: list[str]) -> str:
    return " and ".join(filter(None, [", ".join(words[:-1]), *words[-1:]]))


def _capped(items: list[VerificationItem]) -> list[VerificationItem]:
    """Truncate round-robin across kinds.

    86 unverified requirement verdicts would otherwise push the "no workflow
    was ever run" note out of the list — the same hiding this report exists
    to stop, one level down.
    """
    if len(items) <= _MAX_VERIFICATION_ITEMS:
        return items
    by_kind: dict[str, list[VerificationItem]] = {}
    for item in items:
        by_kind.setdefault(item.kind, []).append(item)
    interleaved = zip_longest(*by_kind.values())
    return [i for i in chain.from_iterable(interleaved) if i][:_MAX_VERIFICATION_ITEMS]


def _conversion_label(issue: dict) -> str:
    """The label ``_requirements_for_validation`` names the rule by."""
    return issue.get("name") or issue.get("context") or issue.get("id") or "unnamed rule"


# Agent tools that change a file; shell commands are not tracked.
_FILE_CHANGE_TOOLS = frozenset({"write_file", "modify_file", "replace_file_lines", "delete_file"})
# The card lists this many paths; the count covers the rest.
_MAX_CHANGED_FILES = 50


def _run_status(exited_cleanly: bool, stop_reason: Optional[str]) -> ExecutionStatus:
    """How the run's operation ended, for its trace: a run cut short before its loop finished
    did not succeed, whatever it delivered (its findings are in the trace's log records)."""
    if exited_cleanly:
        return ExecutionStatus.SUCCEEDED
    return {"cancelled": ExecutionStatus.CANCELLED,
            "timeout": ExecutionStatus.TIMED_OUT}.get(stop_reason or "", ExecutionStatus.FAILED)


def run_changes(recipe: dict, unchanged: Iterable[str] = ()) -> dict:
    """The ``DoneEvent`` fields that say what a run changed, read from its recipe; ``unchanged``
    are files the run delivers as it found them, whatever wrote to them meanwhile."""
    history = recipe.get("history") or []
    mode = (history[-1] if history and isinstance(history[-1], dict) else {}).get("mode")
    # Distinct files: successful edit calls (a failed or refused one changed nothing, a
    # rollback discarded a rolled-back one), the files a shell command changed, created or
    # deleted, and the files the model change regeneration wrote, merged, moved or removed.
    edited = {
        (call.get("input") or {}).get("path")
        for call in recipe.get("tool_calls") or []
        if isinstance(call, dict) and call.get("tool") in _FILE_CHANGE_TOOLS
        and call.get("success") is not False and not call.get("rolled_back")
    }
    regenerated, shell = recipe.get("regenerated_files"), recipe.get("shell_edited_files")
    shell_moved = recipe.get("shell_added_or_removed_files")
    changed = sorted(path for path in edited | set(regenerated if isinstance(regenerated, list) else [])
                     | set(shell if isinstance(shell, list) else [])
                     | set(shell_moved if isinstance(shell_moved, list) else [])
                     if isinstance(path, str) and path not in unchanged)
    model_change = recipe.get("model_change") or {}
    left = recipe.get("left_to_agent")
    left_to_agent = [{"path": e["path"], "reason": e["reason"]} for e in left if isinstance(e, dict)
                     and isinstance(e.get("path"), str) and isinstance(e.get("reason"), str)
                     ] if isinstance(left, list) else []
    return {
        "mode": "modify" if mode == "modify" else "create",
        "leftToAgent": left_to_agent[:_MAX_CHANGED_FILES],
        "changedFiles": changed[:_MAX_CHANGED_FILES],
        "changedFileCount": len(changed),
        "modelChanges": [c for c in model_change.get("changes") or [] if isinstance(c, str)]
        + _model_sync_changes(recipe),
    }


def _model_sync_changes(recipe: dict) -> list[str]:
    """What model sync added to or changed in the class diagram, worded as ``model_change`` words a change."""
    sync = recipe.get("model_sync") if isinstance(recipe.get("model_sync"), dict) else {}
    if sync.get("status") != "synced":
        return []

    def added(key: str) -> list[str]:
        return [name for name in sync.get(key) or [] if isinstance(name, str)]

    literals: dict[str, list[str]] = {}
    for name in added("added_literals"):
        enumeration, _, literal = name.partition(".")
        literals.setdefault(enumeration, []).append(literal)
    return ([f"enumeration {name} added from the request" for name in added("added_enumerations")]
            + [f"class {name} added from the request" for name in added("added_classes")]
            + [f"{name} added from the request" for name in added("added_attributes")]
            + [f"enumeration {enumeration}: {', '.join(names)} added from the request"
               for enumeration, names in literals.items()]
            + [f"association {name} added from the request" for name in added("added_associations")]
            + ["{} made {} from the request".format(*name.rsplit(": ", 1))
               for name in added("changed_optionality") if ": " in name]
            + [f"{name} is optional, as the records you have hold no value for it: make it required in the class diagram "
               "if every record must have one" for name in added("made_optional")]
            + [f"{name} is required: the app does not start on saved records without a value for it, until it has a "
               "default value or is optional" for name in added("without_value")])


# Items listed per verification state; the counts give the totals.
_SUMMARY_ITEMS_PER_STATE = 8
# Elements the summary's model-drift line names; the recipe's ``model_drift`` has them all.
_MAX_DRIFT_NAMES = 20
# ``model_sync.reason`` of a failure without a provider error, in ``BESSER_GENERATION.md``.
_MODEL_SYNC_FAILURES = {"no_answer": "the model answered without the lists of model elements",
                        "serialise_failed": "the updated class diagram could not be written"}


# The recipe's list of built files a README names and the download leaves out.
BUILT_LEFT_OUT = "built_left_out"
# Paths ``excluded_from_delivery`` lists; ``count`` has them all.
_MAX_EXCLUDED_PATHS = 50


def _excluded_from_delivery(result_path: str) -> dict:
    """What the download and the GitHub push leave out by name: folders as ``<path>/``, then files.
    A build folder is listed although a file the app opens there is delivered, but not when it
    holds the project's own files alone."""
    results = set(find_built_results(result_path).delivered)
    own = set(kept_files(result_path))

    def left_out(folder: str) -> bool:
        return any(os.path.relpath(os.path.join(root, name), result_path).replace(os.sep, "/") not in own
                   for root, _dirs, names in walk_plain(folder) for name in names)

    paths: list[str] = []
    for root, dirs, files in walk_plain(result_path):
        rel = os.path.relpath(root, result_path).replace(os.sep, "/")
        prefix = "" if rel == "." else rel + "/"
        msbuild = msbuild_output(dirs, files)
        excluded = [d for d in dirs if not d.startswith(".besser_") and (
            d in BUILD_OUTPUT_DIRS | msbuild and left_out(os.path.join(root, d))
            or d not in BUILD_OUTPUT_DIRS and _is_excluded_output_file(d))]
        dirs[:] = [d for d in dirs if not _is_excluded_output_file(d) and d not in msbuild
                   and d != agent_trace.TRACE_DIRNAME]
        paths += [f"{prefix}{d}/" for d in sorted(excluded)]
        paths += [prefix + f for f in sorted(files) if not f.startswith(".besser_") and _is_excluded_output_file(f)
                  and prefix + f not in results]
    return {"paths": paths[:_MAX_EXCLUDED_PATHS], "count": len(paths)}


def _without_workspace_paths(value: Any, roots: tuple) -> Any:
    """``value`` with the run workspace's absolute paths in its strings made relative to it."""
    prefixes = sorted({p for root in roots if root for p in (root, os.path.realpath(root))}, key=len, reverse=True)

    def strip(item: Any) -> Any:
        if isinstance(item, str):
            for prefix in prefixes:
                item = item.replace(prefix + os.sep, "").replace(prefix, ".")
            return item
        if isinstance(item, list):
            return [strip(entry) for entry in item]
        if isinstance(item, dict):
            return {key: strip(entry) for key, entry in item.items()}
        return item

    return strip(value)


def redact_recipe_models(recipe: dict, provider: str) -> None:
    """Replace the recipe's model ids with the public label: the recipe goes into GitHub pushes.

    ``usage.by_model`` entries whose models share a label are summed; a rate they disagree on is dropped.
    The run's second model has a provider of its own, and an entry of its own when both share a label.
    """
    second = recipe.get("simple_llm")
    if isinstance(second, dict):
        second["model"] = agent_trace.normalize_model_id(second.get("provider"), second.get("model"))
    usage = recipe.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    for holder, key in ((recipe, "llm_model"), (usage, "model")):
        if key in holder:
            holder[key] = agent_trace.normalize_model_id(provider, holder[key])
    for hop in usage.get("model_hops") or ():
        if isinstance(hop, dict):
            hop["model"] = agent_trace.normalize_model_id(provider, hop.get("model"))
    by_model = usage.get("by_model")
    if isinstance(by_model, dict):
        merged: dict = {}
        first_labels = {agent_trace.normalize_model_id(provider, model) or provider for model, entry in by_model.items()
                        if isinstance(entry, dict) and "provider" not in entry}
        for model, entry in by_model.items():
            if not isinstance(entry, dict):
                continue
            route = entry.get("provider") or provider
            label = agent_trace.normalize_model_id(route, model.removesuffix(SECOND_MODEL_SUFFIX)) or route
            if "provider" in entry and label in first_labels:
                label += SECOND_MODEL_SUFFIX
            if label not in merged:
                merged[label] = dict(entry)
                continue
            into = merged[label]
            for key, value in entry.items():
                if key == "pricing":
                    if into.get("pricing") != value:
                        into["pricing"] = None
                elif isinstance(value, (int, float)) and isinstance(into.get(key), (int, float)):
                    into[key] = round(into[key] + value, 4) if isinstance(value, float) else into[key] + value
        usage["by_model"] = merged


def run_summary_markdown(
    recipe: dict, verification: VerificationReport, secrets: Iterable[str] = (), *, readme: bool = False,
) -> list[str]:
    """The run section of ``BESSER_GENERATION.md``: target and verification.

    The recipe stays out of the download, so without this a downloaded run
    says nothing about what was checked. This file also goes into GitHub
    pushes, public ones included: the request text is left out, and the
    model-written values (which restate parts of it) are redacted and shown
    as code, never as links or markup.
    """
    def one_line(text: object) -> str:
        cleaned, _ = redact_text(" ".join(str(text).split()), env_style=False, secrets=secrets)
        return inline_code(cleaned)

    target = recipe.get("target") if isinstance(recipe.get("target"), dict) else None
    counts = verification.counts
    lines = ["## This run", ""]
    if target:
        lines.append(f"- Built as: {one_line(target.get('description') or target.get('kind'))}")
    generator = recipe.get("generator_used")
    lines.append(f"- Base generator: {one_line(generator) if generator else 'none, written from scratch'}")
    run = recipe.get("run") if isinstance(recipe.get("run"), dict) else None
    unchecked = run_record.not_checkable((gap.get("check"), gap.get("reason"))
                                         for gap in (run or {}).get("not_verified") or [] if isinstance(gap, dict))
    if run:
        lines.append(f"- Run: {run.get('mode')}, {run.get('mode_reason')}; ended: {run.get('stopped_by')}")
        if run.get("models"):
            lines.append(f"- Model: {', '.join(map(one_line, run['models']))} ({run.get('key_tier')})")
        if isinstance(run.get("not_done"), list):
            items = [one_line(item.get("text")) for item in run["not_done"] if isinstance(item, dict)]
            lines.append("- Not done: " + ("; ".join(items) if items else "nothing, every checklist item was closed"))
        unverified = "completed_unverified" in (run.get("outcome"), run.get("outcome_before_no_change"))
        why = str(run.get("stop_message") or "").removeprefix(run_record.NO_CHANGE_MESSAGE).strip()
        if unverified and why:
            lines.append(f"- Not verified: {one_line(why)}")
        if run.get("workflows_run") == 0 and recipe.get("requirements") and not unchecked:
            # Not a class of checks the outcome counts (the startup check may still have run the app).
            lines.append("- Not run: no test workflow ran against the app, so no requirement was confirmed "
                         "by running it")
        if run.get("outcome") == run_record.NO_CHANGE:
            lines.append("- Changed: nothing; the verification below is of the app as it was when the run started")
        if run_record.GUI_LEFT_OUT_WARNING in (run.get("warnings") or ()):
            lines.append(f"- Left out: {run_record.GUI_LEFT_OUT_WARNING}")
        lines += [f"- Left out: {warning}" for warning in run.get("warnings") or ()
                  if run_record.is_not_read_warning(warning)]
        if unchecked:
            lines.append(f"- Not checked: the app's runtime ({one_line(unchecked)})")
        off = [gap for gap in run.get("not_verified") or [] if isinstance(gap, dict) and gap.get("configured_off")
               and not run_record.is_kind_limit(gap.get("check"), gap.get("reason"))]
        if off:
            lines.append("- Checks off on this server: " + "; ".join(
                f"{one_line(gap.get('check'))} ({one_line(gap.get('reason'))})" for gap in off))
    sync = recipe.get("model_sync") if isinstance(recipe.get("model_sync"), dict) else {}
    if sync.get("status") == "failed":
        reason = MODEL_SYNC_ERRORS.get(sync.get("error_code")) or _MODEL_SYNC_FAILURES.get(sync.get("reason"))
        lines.append(f"- Model sync: failed ({reason or 'it failed'}); the class diagram may lack elements this "
                     "run's request implies")
    elif sync.get("status") == "synced":
        added = [name for key in ("added_enumerations", "added_classes", "added_attributes", "added_literals",
                                  "added_associations")
                 if isinstance(sync.get(key), list) for name in sync[key]]
        if added:
            lines.append(f"- Model sync: added {', '.join(map(one_line, added))} to the class diagram")
        made = [str(name).rsplit(": ", 1) for name in sync.get("changed_optionality") or [] if ": " in str(name)]
        if made:
            lines.append("- Model sync: made " + ", ".join(f"{one_line(name)} {state}" for name, state in made)
                         + " in the class diagram")
    drift = recipe.get("model_drift") if isinstance(recipe.get("model_drift"), dict) else {}
    differs = [name for key in ("classes", "attributes", "enumerations", "literals", "associations", "optionality")
               if isinstance(drift.get(key), list) for name in drift[key]]
    if drift.get("status") == "found" and differs:
        shown = ", ".join(map(one_line, differs[:_MAX_DRIFT_NAMES]))
        more = f" and {len(differs) - _MAX_DRIFT_NAMES} more" if len(differs) > _MAX_DRIFT_NAMES else ""
        lines.append(f"- Model drift: the code has {shown}{more}, which the class diagram lacks; "
                     "regenerating from the model would drop them")
    if readme:
        lines.append("- How to run it: see `README.md`")
    # A program no check can run has no API to confirm anything by.
    no_api = unchecked == RUNTIME_NOT_RUNNABLE and not counts.verified
    lines.append(
        "- Verification: " + ("" if no_api else f"{counts.verified} confirmed by running the app's API, ")
        + f"{counts.foundInCode} found in the code but not run, {counts.notVerified} not confirmed, "
        f"{counts.shippedUnenforced} checked and not met"
        + (f", {counts.failed} test workflow(s) ran and failed" if counts.failed else "")
        + (f", {counts.advisory} seen, not blocking" if counts.advisory else ""))
    removed, kept = (recipe.get(key) if type(recipe.get(key)) is int else 0
                     for key in ("runtime_files_removed_count", "runtime_files_not_removed_count"))
    note = recipe.get("runtime_files_note")
    if removed or kept or note:
        lines.append(
            f"- Left out: {removed} file(s) the app wrote while it was test-run"
            + (f"; {kept} more could not be removed and are still in the output" if kept else "")
            + (f" ({one_line(note)})" if note else ""))
    scratch = recipe.get("scratch_files_removed")
    if isinstance(scratch, list) and scratch:
        lines.append("- Left out: file(s) the agent wrote for its own checks, which need the run's temporary "
                     "folder or its test probe (neither is delivered): "
                     + ", ".join(one_line(path) for path in scratch[:10]))
    bound = recipe.get("temporary_path_files")
    if isinstance(bound, list) and bound:
        lines.append("- Names a temporary path: the run's folder or its tools, which do not exist after the run; "
                     "replace it with a relative path or your own: " + ", ".join(one_line(path) for path in bound[:10]))
    large = recipe.get("large_folders_from_commands")
    if isinstance(large, list) and large:
        lines.append("- Large folder(s) the agent's commands added, delivered with the app: " + ", ".join(
            one_line(folder) for folder in large[:10]) + ". One that only holds tools the run installed for itself can be deleted")
    inherited = recipe.get("large_folders_inherited")
    if isinstance(inherited, list) and inherited:
        lines.append("- Large folder(s) an earlier run's commands left in the app, delivered again: " + ", ".join(
            one_line(folder) for folder in inherited[:10]) + ". One that only holds tools a run installed for itself can be deleted")
    findings = {finding.sentence: finding for finding in map(user_finding, _issue_messages(recipe))}
    for title, items, total in ((_NOT_MET, verification.shippedUnenforced, counts.shippedUnenforced),
                                ("Ran and failed", verification.failed, counts.failed),
                                ("Not confirmed", verification.notVerified, counts.notVerified)):
        if items:
            entries = [(_summary_finding(item, findings),
                        one_line(item.what) + (f": {one_line(item.why)}" if item.why else "")) for item in items]
            shown, covered = summary_lines(entries, _SUMMARY_ITEMS_PER_STATE, quote=one_line)
            lines += ["", f"### {title}", ""]
            lines += [f"- {line}" for line in shown]
            if max(total, len(items)) > covered:
                lines.append(f"- and {max(total, len(items)) - covered} more")
    if verification.advisory:
        # One line per sentence: several lint or screen findings say the same thing.
        seen = list(Counter(one_line(item.what) for item in verification.advisory).items())
        shown = seen[:_SUMMARY_ITEMS_PER_STATE]
        lines += ["", f"### {_SEEN}", ""]
        lines += [f"- {line}" + (f" ({n} findings)" if n > 1 else "") for line, n in shown]
        rest = max(counts.advisory, len(verification.advisory)) - sum(n for _, n in shown)
        if rest > 0:
            lines.append(f"- and {rest} more")
    return lines


def _issue_messages(recipe: dict) -> list[str]:
    return [str(issue.get("message") or "") for issue in recipe.get("validation_issues") or []
            if isinstance(issue, dict)]


def _summary_finding(item: VerificationItem, findings: dict) -> Finding:
    """The group a report item merges into in the summary: by its sentence, else by its kind."""
    if item.what in findings:
        return findings[item.what]
    if item.kind == "requirement" and item.id and item.why == _UNCONFIRMED:
        return Finding(item.what, "requirement_unconfirmed", item.id)
    if item.kind == "api_workflow" and item.why == _WORKFLOW_FAILED:
        return Finding(item.what, "workflow_failed", item.id)
    return Finding(item.what)


def build_verification_report(recipe: dict, run_id: Optional[str] = None) -> VerificationReport:
    """The verification report of ``recipe`` (:func:`verification_states`)."""
    return _verification_report(verification_states(recipe, run_id))


def _verification_report(states: dict[str, list[VerificationItem]]) -> VerificationReport:
    """The report of ``states``: lists capped, counts true."""
    return VerificationReport(**{state: _capped(items) for state, items in states.items()},
                              counts=VerificationCounts(**{state: len(items) for state, items in states.items()}))


def verification_states(recipe: dict, run_id: Optional[str] = None,
                        gaps: Optional[list] = None) -> dict[str, list[VerificationItem]]:
    """Split the recipe's own evidence into the four states a count hides, uncapped, by report field.

    "we ran it and it works", "we found it in the code but did not run it",
    "we could not check" and "we checked and it is missing" are different results. A run that scored 11/11 and passed its
    booking workflow still double-sold rooms because two OCL constraints
    failed conversion; the evidence was in the recipe, flattened into
    "21 blockers".

    With ``run_id``, a requirement item carries its ``traceRef``: the id of
    its RequirementArtifact in the run's trace. ``gaps``: the run's classes of checks with no
    evidence, before the recipe has its run section; read from that section when None.
    """
    verified: list[VerificationItem] = []
    found_in_code: list[VerificationItem] = []
    not_verified: list[VerificationItem] = []
    unenforced: list[VerificationItem] = []
    failed: list[VerificationItem] = []
    advisory: list[VerificationItem] = []
    # Listed first, so a cut summary keeps them ahead of one record's link changed by another account.
    exposed: list[VerificationItem] = []

    if recipe.get("warning") and not any(
        recipe.get(key) for key in
        ("requirements", "api_scenarios", "model_conversion_issues", "validation_issues")
    ):
        # _read_recipe could not read the recipe. Empty lists here would read
        # as "there was nothing to verify".
        not_verified.append(_item(
            "check", "", "the results of this run's checks",
            why=f"the run's record could not be read ({recipe['warning']}), so they cannot be shown; "
                "the record is kept unchanged",
        ))

    verdicts = [v for v in (recipe.get("requirements") or []) if isinstance(v, dict)]
    consumed: set[int] = set()

    # 1. OCL constraints the converter rejected. These never reached the
    #    generated code. The orchestrator re-raises each as a synthetic
    #    "Recover model constraint '<label>'" requirement, so its verdict says
    #    whether the agent actually put the rule back — absent that evidence
    #    the rule ships unenforced, which is the double-booking case.
    for issue in recipe.get("model_conversion_issues") or []:
        if not isinstance(issue, dict):
            continue
        label = _conversion_label(issue)
        verdict = next(
            (v for v in verdicts
             if f"Recover model constraint '{label}'" in str(v.get("text", ""))),
            None,
        )
        if verdict is not None:
            consumed.add(id(verdict))
        what = (
            f"OCL {issue.get('kind') or 'constraint'} '{label}' on "
            f"{issue.get('context') or 'an unknown context'}: "
            f"{issue.get('expression') or issue.get('original_text') or ''}"
        )
        if verdict is not None and verdict.get("status") == "implemented":
            (verified if _ran(verdict) else found_in_code).append(_item(
                "ocl_constraint", label, what,
                how="rejected by the OCL converter, then recovered in code: "
                    + (render_evidence(verdict.get("evidence")) or "no citation"),
            ))
            continue
        if is_dropped_by_model_change(issue):
            unenforced.append(_item(
                "ocl_constraint", label, what,
                why="dropped by your model change: it uses "
                    + ", ".join(map(str, issue[DROPPED]))
                    + ", which the current model no longer has",
            ))
            continue
        why = (
            f"the OCL converter rejected it ({issue.get('reason') or 'no reason recorded'}), "
            "so it never reached the generated code"
        )
        if verdict is None:
            why += "; nothing checked whether it was re-implemented"
        else:
            why += f"; recovery verdict '{verdict.get('status')}'"
            if verdict.get("note"):
                why += f" ({verdict['note']})"
        unenforced.append(_item("ocl_constraint", label, what, why=why))

    # 2. Requirements the spec states, with Phase 3's last verdict. An
    #    "implemented" verdict has had its citation re-checked against the
    #    delivered tree by verify_evidence; "unverified" means the check did
    #    not conclude, NOT that the behaviour is absent.
    for verdict in verdicts:
        if id(verdict) in consumed:
            continue
        status = verdict.get("status")
        # A newer message changed or removed it: its new form, if any, is judged on its own, and
        # the old form is no result of this app, met or not.
        if verdict.get(RETIRED_IN_RUN) or verdict.get("kind") == INSTRUCTION_KIND:
            continue
        ident = f"R{verdict.get('id')}"
        what = str(verdict.get("text") or "")
        note = str(verdict.get("note") or "")
        if verdict.get(PREVIOUS_RUN_VERDICT) and status in ("implemented", "missing", "partial"):
            item = _item("requirement", ident, what, why=_PREVIOUS_RUN_ONLY.format(status=status))
            not_verified.append(item)
        elif status == "implemented":
            how = ("implementation cited and re-checked against the delivered "
                   f"source: {render_evidence(verdict.get('evidence')) or 'no citation'}")
            # The note names the call that exercised it, or why the API or the screens did not run.
            level = str(verdict.get("verification_note") or "")
            if level:
                # Clip the citation, not the note: a bare "implemented" would read as checked.
                how = f"{_clip(how, _MAX_HOW - len(_TRUNCATION_MARK) - len(level) - 2)}; {level}"
            item = _item("requirement", ident, what, how=how)
            (verified if _ran(verdict) else found_in_code).append(item)
        elif status == NOT_PROVABLE:
            item = _item("requirement", ident, what, why=note)
            not_verified.append(item)
        elif status == "unverified" and verdict.get(EVIDENCE_REFUTED):
            item = _item("requirement", ident, what, why=_UNSUPPORTED)
            unenforced.append(item)
        elif (status == "unverified" and verdict.get(GAP_NOT_SHOWN)) or (
                status == "partial" and not render_counterexample(verdict.get(COUNTEREXAMPLE))):
            item = _item("requirement", ident, what, why=_PARTIAL_UNCONFIRMED)
            not_verified.append(item)
        elif status in ("missing", "partial"):
            reason = (("the delivered app has what it excludes" if verdict.get("kind") == ABSENCE_KIND
                       else "the delivered code does not implement it") if status == "missing"
                      else "the delivered code implements it only partly")
            # The judge's counterexample is what shows the gap; its note is how it got there.
            # A verdict recorded before counterexamples existed keeps its note.
            shown = render_counterexample(verdict.get(COUNTEREXAMPLE)) or _CITATION_NOTE_RE.sub("", note).strip()
            item = _item("requirement", ident, what, why=f"{reason}{f'; {shown}' if shown else ''}")
            unenforced.append(item)
        else:
            # The judge's note argues about citations with the agent; the user needs the outcome.
            item = _item("requirement", ident, what, why=_UNCONFIRMED)
            not_verified.append(item)
        if verdict.get(INHERITED) or verdict.get(NOT_JUDGED_BEFORE) or verdict.get(CHANGED_LATER):
            marker = (_OPEN_BEFORE if verdict.get(INHERITED) else _NOT_JUDGED_BEFORE
                      if verdict.get(NOT_JUDGED_BEFORE) else _CHANGED_LATER)
            item.why = _clip(f"{marker}: {item.why}", _MAX_WHY)
        if run_id:
            item.traceRef = traced_requirement_id(run_id, verdict)

    # 2b. An empty ledger is not a clean one: the request stated no rule to check, or no
    #     requirement could be extracted from it, which is not the same.
    if recipe.get("business_rules_stated") is False:
        not_verified.append(_item("check", "", NO_RULES_STATED))
    elif recipe.get("requirements_source") == EXTRACTION_RETURNED_NOTHING:
        not_verified.append(_item("check", "", _CHECKED_BY_MODEL if recipe.get("class_operations") else _NOT_EXTRACTED))

    # 2c. The records of the class diagram, for a request that gave no requirement of its own.
    for bucket, item in _class_items(recipe.get("class_operations")):
        {RAN: verified, IN_CODE: found_in_code, ABSENT: not_verified}[bucket].append(item)

    # 3. API workflows — the only evidence in the recipe that something was
    #    actually RUN against the app rather than read.
    for scenario in recipe.get("api_scenarios") or []:
        if not isinstance(scenario, dict):
            continue
        report = scenario.get("report") or {}
        requests = (scenario.get("scenario") or {}).get("requests") or []
        ident = str(scenario.get("scenario_id") or "")
        what = f"Test workflow '{ident}'"
        ran = ", ".join(
            f"{r.get('method', '?')} {r.get('path', '?')}"
            for r in requests if isinstance(r, dict)
        )
        status = report.get("status")
        if status == "passed":
            verified.append(_item(
                "api_workflow", ident, what,
                how=f"a test the agent wrote passed: {len(requests)} request(s) run against the app: {ran}",
            ))
        elif status == "failed":
            # An ``api scenario:`` blocker: it ran and failed, which is not "could not check",
            # and a test the agent wrote, which is not a rule the user asked for.
            failed.append(_item("api_workflow", ident, what, why=_WORKFLOW_FAILED))
        else:
            not_verified.append(_item("api_workflow", ident, what, why="it could not be run against the app"))
    # Workflows the agent retired as replaced by another: not run at the end, so not evidence either way.
    # One that had failed says so: retiring it settled nothing.
    for retired in recipe.get("api_scenarios_retired") or []:
        # One the request retired tests what the request removed or renamed: no result of this app.
        if isinstance(retired, dict) and retired.get("retired_by") != "request":
            ident = str(retired.get("scenario_id") or "")
            reason = retired.get("reason") or "no reason given"
            if retired.get("last_status") == "failed":
                not_verified.append(_item("api_workflow", ident, f"Test workflow '{ident}' (failed, retired)",
                                          why=f"it ran against the app and failed, then the agent retired it: "
                                              f"{reason}"))
            else:
                not_verified.append(_item("api_workflow", ident, f"Test workflow '{ident}'",
                                          why=f"the agent retired it: {reason}"))

    # 3b. A run that judged its requirements but never ran the app has no
    #     runtime evidence at all. Silence here reads as "it works". A run no check
    #     can start gives that reason: a command-line tool has no API.
    run = recipe.get("run") if isinstance(recipe.get("run"), dict) else {}
    if gaps is None:
        gaps = [(gap.get("check"), gap.get("reason")) for gap in run.get("not_verified") or [] if isinstance(gap, dict)]
    if verdicts and not (recipe.get("api_scenarios") or []) and not run.get("workflows_run"):
        not_verified.append(_item(
            "check", "", "runtime behaviour of the delivered app",
            why=(run_record.not_checkable(gaps) or "no API workflow was run against it")
            + ", so nothing here shows the app behaves as specified when it runs",
        ))

    # 4. Checks that were SKIPPED. A collector returning [] on a timeout is
    #    indistinguishable from a clean result, so these must not read as
    #    passes.
    for issue in recipe.get("validation_issues") or []:
        if not isinstance(issue, dict):
            continue
        message = str(issue.get("message") or "")
        # The message is written for the agent; the report says it in the user's words.
        skipped = _SKIPPED_CHECK_RE.match(message)
        if message.startswith((CHANGED_LATER_PREFIX, CHANGED_EARLIER_PREFIX)):
            continue  # retired by the request, as its verdict above
        if skipped:
            not_verified.append(_item(
                "check", "", plain_check(skipped.group("check")),
                why=f"the check did not run ({plain_reason(skipped.group('reason') or 'no reason recorded')}), "
                    "so this result does not cover it",
            ))
        elif message.startswith(_UNCHECKED_PREFIXES):
            not_verified.append(_item("check", "", user_sentence(message)))
        elif message.startswith(_UNENFORCED_PREFIXES):
            unenforced.append(_item("requirement", "", user_sentence(message)))
        elif is_not_confirmed(message) and not message.startswith("requirement unverified:"):
            # Every other finding the counts call not confirmed (the runtime gate's "no runtime
            # evidence"); requirements are listed from their verdicts above and below.
            not_verified.append(_item("check", "", user_sentence(message)))
        elif not is_not_confirmed(message) and (issue.get("severity") or _classify_issue(message).severity) == "warning":
            # A plain warning (the stored severity, as blockerCount counts it): what a check could
            # not look at is not verified; what it saw is advisory.
            (not_verified if not_checked(message) else exposed if exposes_accounts(message) else advisory).append(
                _item("check", "", user_sentence(message)))

    # 4b. What the class diagram still has that the code no longer has (model sync adds, never
    #     removes or renames): the delivered model and the code disagree on it.
    drift = recipe.get("model_drift") if isinstance(recipe.get("model_drift"), dict) else {}
    not_in_code = drift.get("not_in_code") if isinstance(drift.get("not_in_code"), dict) else {}
    gone = [f"{prefix}{name}" for key, prefix in (("classes", "class "), ("attributes", ""),
                                                  ("associations", "association "))
            if isinstance(not_in_code.get(key), list) for name in not_in_code[key] if isinstance(name, str)]
    if gone:
        more = f" and {len(gone) - _MAX_DRIFT_NAMES} more" if len(gone) > _MAX_DRIFT_NAMES else ""
        advisory.append(_item("check", "", f"The class diagram has {', '.join(gone[:_MAX_DRIFT_NAMES])}{more}, "
                                           "which the code does not have, so the delivered model and the code "
                                           "differ there"))

    # 4c. A built file the README names: seen in the workspace, and no part of the delivery.
    left_out = [path for path in recipe.get(BUILT_LEFT_OUT) or [] if isinstance(path, str)]
    if left_out:
        advisory.append(_item("check", "", f"Built during the run and not in the download: "
                                           f"{', '.join(left_out[:_MAX_DRIFT_NAMES])}. Build it again to get it"))

    # 5. The requirements ledger can fail before producing a single verdict
    #    (extraction failed, verification budget exhausted). Its finding then
    #    lives only in validation_issues, and an empty requirements list would
    #    otherwise read as "there was nothing to check".
    if not verdicts:
        for issue in recipe.get("validation_issues") or []:
            message = str((issue or {}).get("message") or "")
            if message.startswith("requirement unverified:"):
                not_verified.append(_item(
                    "check", "", "original-specification coverage", why=user_sentence(message),
                ))
                break

    return {"verified": verified, "foundInCode": found_in_code, "notVerified": not_verified,
            "shippedUnenforced": unenforced, "failed": failed, "advisory": exposed + advisory}


# The ``open_items`` state of each open verification state, and of a blocker the report does not list.
_OPEN_STATES = {"shippedUnenforced": "not_met", "failed": "failed", "notVerified": "not_confirmed",
                "blockers": "blocker"}
# Entries ``open_items`` keeps (open ones first, then the most recently closed) and characters per ``what``.
_MAX_OPEN_ITEMS_KEPT = 100
_MAX_OPEN_ITEM_CHARS = 200
_OPEN_ITEM_FIELDS = ("id", "kind", "state", "what", "first_seen_run", "last_seen_run", "closed_in_run", "reason")
# The leading characters of a dropped checklist item's text that name it within an open item's ``what``.
_DROPPED_TASK_HEAD = 60


def _recipe_ledgers(workspace: str) -> tuple[Any, Optional[dict]]:
    """The recipe's ``open_items``, and its requirements with the request they answer (those it
    carries when it is a cancelled edit's)."""
    recipe = read_run_json(os.path.join(workspace, RECIPE_FILENAME))
    if not isinstance(recipe, dict):
        return None, None
    carried = recipe.get(CARRIED_REQUIREMENTS)
    authority = recipe.get(SCOPE_AUTHORITY)  # absent from a recipe written before it was recorded
    return recipe.get("open_items"), carried if isinstance(carried, dict) else {
        "instructions": recipe.get("instructions"), "requirements": recipe.get("requirements"),
        **({SCOPE_AUTHORITY: authority} if isinstance(authority, str) else {})}


def _unlisted_blockers(recipe: dict) -> list[VerificationItem]:
    """The recipe's blockers the verification report has no item for."""
    listed = ("requirement", "api scenario:", *_UNENFORCED_PREFIXES)
    return [_item("check", "", user_sentence(str(issue.get("message") or "")))
            for issue in recipe.get("validation_issues") or [] if isinstance(issue, dict)
            and issue.get("severity") == "blocker" and not str(issue.get("message") or "").startswith(listed)]


def _open_item_id(kind: str, what: str) -> str:
    return "oi-" + hashlib.sha256(f"{kind}\0{what}".encode("utf-8")).hexdigest()[:12]


def open_items_ledger(states: dict, previous: Any, run_id: Optional[str], dropped: Iterable = ()) -> list[dict]:
    """The recipe's ``open_items``: each open item of this run (``states``, by report field, plus
    ``blockers``) under an id from its kind and text, with the run it was first and last seen in,
    then the items of ``previous`` (the seed's ledger) this run no longer has: ``dropped`` with its
    reason when it names a checklist item this run dropped (``dropped``, the recipe's
    ``dropped_tasks``), else ``closed`` in this run unless they already were."""
    # The seed's ledger can come from a repository anyone edited: its known string fields only, bounded.
    before = {entry["id"]: {key: entry[key][:_MAX_OPEN_ITEM_CHARS] for key in _OPEN_ITEM_FIELDS
                            if isinstance(entry.get(key), str)}
              for entry in previous[:_MAX_OPEN_ITEMS_KEPT] if isinstance(entry, dict)
              and isinstance(entry.get("id"), str)} if isinstance(previous, list) else {}
    current: dict[str, dict] = {}
    for field_name, state in _OPEN_STATES.items():
        for item in states.get(field_name) or ():
            what = _clip(item.what, _MAX_OPEN_ITEM_CHARS)
            ident = _open_item_id(item.kind, what)
            if ident in current:
                continue
            earlier = before.get(ident, {})
            current[ident] = {"id": ident, "kind": item.kind, "state": state, "what": what,
                              "first_seen_run": earlier.get("first_seen_run") or run_id, "last_seen_run": run_id}
    heads = [(" ".join(str(task.get("text") or "").split())[:_DROPPED_TASK_HEAD], str(task.get("reason") or ""))
             for task in dropped if isinstance(task, dict)]

    def dropped_reason(entry: dict) -> Optional[str]:
        what = " ".join(entry.get("what", "").split())
        return next((reason for head, reason in heads if head and head in what), None)

    gone = [entry for ident, entry in before.items() if ident not in current]
    settled = [entry for entry in gone if entry.get("state") in ("closed", "dropped")]
    dropped_now, closed_now = [], []
    for entry in gone:
        if entry.get("state") in ("closed", "dropped"):
            continue
        reason = dropped_reason(entry)
        if reason is not None:
            dropped_now.append({**entry, "state": "dropped", "last_seen_run": run_id,
                                "reason": _clip(reason, _MAX_OPEN_ITEM_CHARS)})
        else:
            closed_now.append({**entry, "state": "closed", "closed_in_run": run_id})
    return [*current.values(), *dropped_now, *closed_now, *settled][:_MAX_OPEN_ITEMS_KEPT]


class _EmptyGenerationError(Exception):
    """Raised when the orchestrator returned but produced no output files.

    Not a user-facing error — mapped to the ``INTERNAL`` SSE code so
    the client knows something is wrong on our side, distinct from an
    upstream LLM failure (``UPSTREAM_LLM``) or an invalid key
    (``INVALID_KEY``).
    """


# ---------------------------------------------------------------------
# Registry of completed runs awaiting download
# ---------------------------------------------------------------------


@dataclass
class SmartRunEntry:
    """One entry in the download registry."""

    file_path: str
    file_name: str
    is_zip: bool
    temp_dir: str
    created_at: float
    # Set only by a MODIFY run whose instruction implied new domain
    # entities: the run's project export with the active ClassDiagram's
    # model replaced by the re-serialised, model-synced diagram. The push
    # endpoint prefers this over the request's projectExport so the pushed
    # buml/ stays in sync with the code. ``None`` for every other run.
    updated_project_export: Optional[dict] = None
    # The Component diagram the run planned (``planArchitecture``), for the editor to add.
    planned_diagram: Optional[dict] = None
    # True for the ZIP a spec-driven run packaged; False for an uploaded file, whose
    # BESSER run records are not trusted when a modify run seeds from it.
    packaged: bool = False


def _redacted_project_export(export: dict) -> dict:
    """``export`` without the agent's runtime credentials, as the repo's model files carry it."""
    return redact_credentials(export, yaml_fields=repo_model.AGENT_CONFIG_YAML_FIELDS)[0]


def run_updated_project_export(entry: SmartRunEntry) -> Optional[dict]:
    """The run's ``updated_project_export``, credentials redacted; an entry another process
    registered reads the copy kept with the download. None when model sync changed no model."""
    if isinstance(entry.updated_project_export, dict):
        return _redacted_project_export(entry.updated_project_export)
    export = read_run_json(os.path.join(run_download_dir(entry.temp_dir), _UPDATED_PROJECT_NAME))
    return export if isinstance(export, dict) else None


def run_planned_diagram(entry: SmartRunEntry) -> Optional[dict]:
    """The Component diagram the run planned, from memory or the copy kept with the download; None without one."""
    diagram = entry.planned_diagram or read_run_json(
        os.path.join(run_download_dir(entry.temp_dir), _PLANNED_DIAGRAM_NAME))
    return diagram if isinstance(diagram, dict) else None


class SmartRunRegistry:
    """In-memory, TTL-bounded map of ``run_id → SmartRunEntry``.

    The sibling ``GET /spec-driven/download/{run_id}`` endpoint reads entries
    non-destructively (``get``) so a failed blob fetch can be retried.
    Cleanup is owned by the periodic sweep started from the backend's
    lifespan: a run's workspace goes after ``BESSER_LLM_DOWNLOAD_TTL_SECONDS``,
    its entry and download after ``BESSER_LLM_ARCHIVE_TTL_SECONDS``.
    """

    def __init__(self) -> None:
        self._entries: dict[str, SmartRunEntry] = {}
        self._lock = asyncio.Lock()

    async def put(self, run_id: str, entry: SmartRunEntry) -> None:
        """Register ``entry``, keeping its file and manifest in the run's download dir.

        The file is copied there unless it is already there (a packaged ZIP), so
        the download no longer depends on the workspace the run's shell can
        still change. When it cannot be kept, or was never made, the run is still
        registered (push and modify read its workspace) but its download answers 404.
        """
        try:
            # Copying the artifact (tens of MB) is blocking file IO: keep it off the event loop.
            entry = await asyncio.to_thread(self._store_download, run_id, entry)
        except OSError:
            logger.warning("Run %s: its download could not be kept; /download will answer 404",
                           run_id, exc_info=True)
        async with self._lock:
            self._entries[run_id] = entry

    @staticmethod
    def _store_download(run_id: str, entry: SmartRunEntry) -> SmartRunEntry:
        download_dir = run_download_dir(entry.temp_dir)
        os.makedirs(download_dir, exist_ok=True)
        artifact = os.path.join(download_dir, _DOWNLOAD_ARTIFACT_NAME)
        if os.path.abspath(entry.file_path) != os.path.abspath(artifact):
            try:
                copy_plain_file(entry.file_path, artifact, root=entry.temp_dir, dst_root=download_dir)
            except OSError:
                # The manifest is still written: by it another process finds the run to push or edit it.
                logger.warning("Run %s: its download could not be kept", run_id, exc_info=True)
                with contextlib.suppress(OSError):
                    os.remove(artifact)
        updated_project = os.path.join(download_dir, _UPDATED_PROJECT_NAME)
        if isinstance(entry.updated_project_export, dict):
            write_atomic_plain(
                updated_project,
                json.dumps(_redacted_project_export(entry.updated_project_export), separators=(",", ":")),
                root=download_dir)
        else:
            with contextlib.suppress(FileNotFoundError):
                os.remove(updated_project)
        planned_diagram = os.path.join(download_dir, _PLANNED_DIAGRAM_NAME)
        if entry.planned_diagram is not None:
            write_atomic_plain(
                planned_diagram, json.dumps(entry.planned_diagram, separators=(",", ":")), root=download_dir)
        else:
            with contextlib.suppress(FileNotFoundError):
                os.remove(planned_diagram)
        write_atomic_plain(os.path.join(download_dir, _DOWNLOAD_MANIFEST_NAME), json.dumps({
            "version": 2,
            "runId": run_id,
            "fileName": entry.file_name,
            "isZip": entry.is_zip,
            "createdAt": entry.created_at,
            "packaged": entry.packaged,
        }, separators=(",", ":")), root=download_dir)
        return dataclass_replace(entry, file_path=artifact)

    async def restore_persisted(self) -> int:
        """Rehydrate downloadable artifacts from the run root's download dirs."""
        root = _run_workspace_root()
        now = time.time()
        restored: dict[str, SmartRunEntry] = {}
        try:
            names = os.listdir(root)
        except OSError:
            logger.warning("Could not scan run workspace root %s", root)
            return 0

        for name in names:
            entry = self._entry_from_download_dir(root, name, now)
            if entry is not None:
                restored[entry[0]] = entry[1]

        async with self._lock:
            self._entries.update(restored)
        if restored:
            logger.info(
                "SmartRunRegistry: restored %d persisted artifact(s)",
                len(restored),
            )
        return len(restored)

    def _entry_from_download_dir(
        self,
        root: str,
        name: str,
        now: float,
    ) -> Optional[tuple[str, "SmartRunEntry"]]:
        """Parse one ``<run dir>.download`` into a registry entry.

        Shared by ``restore_persisted`` (boot-time sweep of everything) and
        ``get`` (targeted lookup for a single run). Returns ``None`` for
        anything unusable -- not a download dir, no manifest, expired, neither
        a download nor a workspace left, or a manifest that does not agree
        with its directory name. A manifest in a run workspace or its sandbox
        ``$HOME`` (where releases before this one kept it, and where the run's
        shell can write one) is never read.

        Pure disk IO: the caller takes the lock.
        """
        match = _DOWNLOAD_DIR_RE.fullmatch(name)
        if match is None:
            return None
        download_dir = os.path.join(root, name)
        manifest_path = os.path.join(download_dir, _DOWNLOAD_MANIFEST_NAME)
        data = read_run_json(manifest_path, _MAX_DOWNLOAD_MANIFEST_BYTES)
        run_id = match["run_id"]
        if not isinstance(data, dict) or data.get("runId") != run_id:
            return None
        workspace = download_dir[: -len(_DOWNLOAD_DIR_SUFFIX)]
        try:
            created_at = float(data["createdAt"])
            if _expire_run(workspace, max(0.0, now - created_at)):
                return None
            artifact = os.path.join(download_dir, _DOWNLOAD_ARTIFACT_NAME)
            if not is_plain_file(artifact, root=download_dir) and not os.path.isdir(workspace):
                return None
            return run_id, SmartRunEntry(
                file_path=artifact,
                file_name=str(data["fileName"]),
                is_zip=bool(data["isZip"]),
                temp_dir=workspace,
                created_at=created_at,
                # A manifest written before the flag: only a packaged ZIP is named after its
                # run id, which the server draws after an upload is named.
                packaged=data.get("packaged") is True or (
                    "packaged" not in data and data["fileName"] == f"besser_smart_{run_id}.zip"),
            )
        except (KeyError, TypeError, ValueError):
            logger.warning("Ignoring invalid download metadata at %s", manifest_path, exc_info=True)
            return None

    async def pop(self, run_id: str) -> Optional[SmartRunEntry]:
        async with self._lock:
            return self._entries.pop(run_id, None)

    async def get(self, run_id: str) -> Optional[SmartRunEntry]:
        """Non-destructive lookup — the entry stays re-downloadable
        until the TTL sweep removes it.

        On a miss, rescan the shared workspace for this one run before giving
        up. ``restore_persisted`` only runs at boot, and since generation moved
        to its own container the process that WRITES a run is no longer the one
        that serves push-to-github / import-github-run — so every worker run
        lands after this process's one-shot scan and would otherwise 404.
        """
        async with self._lock:
            entry = self._entries.get(run_id)
        if entry is not None:
            return entry

        if not re.fullmatch(r"[a-f0-9]{32}", run_id or ""):
            return None

        # Targeted: only this run's download dirs, not a full sweep.
        root = _run_workspace_root()
        now = time.time()
        prefix = f"{LLM_TEMP_DIR_PREFIX}{run_id}_"
        try:
            names = [n for n in os.listdir(root) if n.startswith(prefix)]
        except OSError:
            return None

        for name in names:
            found = self._entry_from_download_dir(root, name, now)
            if found is None:
                continue
            found_id, found_entry = found
            async with self._lock:
                # Another coroutine may have rehydrated it meanwhile.
                self._entries.setdefault(found_id, found_entry)
                return self._entries.get(run_id)
        return None

    async def periodic_sweep(
        self,
        interval_seconds: int = _REGISTRY_SWEEP_INTERVAL_SECONDS,
    ) -> None:
        """Loop forever, sweeping expired entries every ``interval_seconds``.

        Caller is expected to start this as an ``asyncio.Task`` in the
        FastAPI lifespan and cancel it on shutdown.
        """
        while True:
            try:
                await asyncio.sleep(interval_seconds)
            except asyncio.CancelledError:
                raise

            now = time.time()
            workspace_ttl = get_settings().llm_download_ttl_seconds
            aged: list[tuple[str, SmartRunEntry, float]] = []
            async with self._lock:
                for run_id, entry in list(self._entries.items()):
                    # Clamp against backwards clock movements: if the
                    # stored ``created_at`` is in the future (system
                    # clock was adjusted after the entry was put), age
                    # is treated as 0 rather than a negative value that
                    # would let the entry live forever.
                    age = max(0.0, now - entry.created_at)
                    if age > workspace_ttl:
                        aged.append((run_id, entry, age))

            swept = 0
            for run_id, entry, age in aged:
                try:
                    # Off the loop: a large workspace or a busy shell session
                    # takes seconds to remove and would stall every stream.
                    gone = await asyncio.to_thread(_expire_run, entry.temp_dir, age)
                except Exception:
                    logger.exception(
                        "Failed to remove temp dir for expired run %s", run_id
                    )
                    continue
                if gone:
                    swept += 1
                    async with self._lock:
                        self._entries.pop(run_id, None)
            if swept:
                logger.info(
                    "SmartRunRegistry: swept %d expired spec-driven run(s)",
                    swept,
                )


# ---------------------------------------------------------------------
# Crash-recovery helpers
# ---------------------------------------------------------------------


def _run_workspace_root() -> str:
    root = get_settings().llm_run_workspace_root or tempfile.gettempdir()
    os.makedirs(root, exist_ok=True)
    return root


def create_run_workspace(run_id: str) -> str:
    """A fresh directory for ``run_id`` in the shared run workspace.

    The name is the one ``SmartRunRegistry.get`` rescans for, so a run the
    backend registers (a repo imported from GitHub) is found by the
    Spec-Driven worker when it seeds a modify run from it, and vice versa.
    """
    return tempfile.mkdtemp(prefix=f"{LLM_TEMP_DIR_PREFIX}{run_id}_", dir=_run_workspace_root())


def _locate_run_temp_dir(run_id: str) -> str | None:
    """Locate a spec-driven temp directory by ``run_id``.

    ``mkdtemp`` names temp dirs as ``{prefix}{run_id}_{suffix}`` so we
    can recover them after a process restart by scanning the system
    temp dir. Returns ``None`` when no matching directory exists — the
    caller surfaces that as "no run to resume".

    Only directories carrying a ``.besser_checkpoint.json`` are
    considered valid resume candidates; a lingering temp dir from a
    crashed mkdtemp-but-never-checkpointed run is ignored.
    """
    if not run_id:
        return None
    from besser.spec_driven_agent.state.checkpoint import CHECKPOINT_FILENAME

    tempdir = _run_workspace_root()
    prefix = f"{LLM_TEMP_DIR_PREFIX}{run_id}_"
    try:
        # A dot marks a sibling (``.sandbox-home``, ``.download``), never a
        # workspace: mkdtemp names have none, and the run's shell writes the home.
        candidates = [
            entry for entry in os.listdir(tempdir)
            if entry.startswith(prefix) and "." not in entry
        ]
    except OSError:
        return None

    for name in candidates:
        full = os.path.join(tempdir, name)
        if os.path.isdir(full) and os.path.isfile(
            os.path.join(full, CHECKPOINT_FILENAME),
        ):
            return full
    return None


# ---------------------------------------------------------------------
# Incremental modify: seed a new workspace from a previous run
# ---------------------------------------------------------------------


def _seed_workspace_from_base(base_dir: str, dest_dir: str) -> None:
    """Copy a previous run's files into a fresh workspace for editing.

    Copies ``base_dir`` into ``dest_dir`` (which already exists — the new
    run's own ``mkdtemp``), skipping build / dependency directories so a
    prior ``npm install`` / ``cargo build`` doesn't drag thousands of
    files along. The base is left untouched so it stays downloadable.

    Then strips the seed's crash-recovery internals — the copied
    ``.besser_checkpoint.json`` and ``.besser_snapshot/`` belong to the
    OLD run and would make ``modify()`` look resumable / mis-snapshotted —
    while deliberately KEEPING ``.besser_recipe.json`` so the orchestrator
    can replay the previous run's generator-file tags.
    """
    copytree_plain(base_dir, dest_dir, _EXCLUDED_OUTPUT_DIRS, dirs_exist_ok=True)
    copy_results(base_dir, dest_dir)
    _strip_seed(dest_dir)


def unpack_run_download(archive_path: str, dest_dir: str, packaged: bool) -> None:
    """Unpack a run's download into the fresh ``dest_dir``, for an edit or a push once its
    workspace has expired. When BESSER ``packaged`` it, the run files a later run reads
    (``CARRIED_RUN_FILES``) are kept, and the GitHub source record kept beside it is
    restored. Raises ``ValueError`` for an unsafe or oversized archive, which writes
    nothing, and ``FileNotFoundError`` when the download is gone."""
    from besser.utilities.web_modeling_editor.backend.services.spec_driven.github_sync import (
        _extract_generated_zip,
    )

    try:
        with zipfile.ZipFile(archive_path) as archive:
            _extract_generated_zip(archive, dest_dir, keep=frozenset(CARRIED_RUN_FILES if packaged else ()))
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        raise ValueError("The previous run's download could not be read.") from exc
    download_dir = os.path.dirname(archive_path)
    source = os.path.join(download_dir, GITHUB_SOURCE_FILENAME)
    if packaged and is_plain_file(source, root=download_dir):
        copy_plain_file(source, os.path.join(dest_dir, GITHUB_SOURCE_FILENAME), root=download_dir, dst_root=dest_dir)


def _seed_workspace_from_archive(archive_path: str, dest_dir: str, packaged: bool) -> None:
    """``_seed_workspace_from_base`` from the run's download, which holds the same tree
    (``unpack_run_download``)."""
    unpack_run_download(archive_path, dest_dir, packaged)
    _strip_seed(dest_dir)


_NO_DOWNLOAD_MESSAGE = (
    "The server could not save the download of this run. Its files are kept: you can still save them to "
    "GitHub or ask for a change."
)
_BASE_EXPIRED_MESSAGE = (
    "The previous generation has expired, so there is nothing to edit — rebuilding from scratch "
    "instead. Re-run to seed a fresh base for future edits."
)
# A resume refused for a missing or unreadable checkpoint; never the path, which stays in the log.
_NO_READABLE_CHECKPOINT_MESSAGE = (
    "This run has no readable checkpoint, so there is nothing to resume. Start a fresh run."
)
_WORKER_FILE_MISSING_MESSAGE = (
    "The run could not read a file it needs, so it was stopped. Start a fresh run."
)


def modify_base(entry: Optional[SmartRunEntry]) -> tuple[Optional[str], Optional[str]]:
    """What a modify run or a push of ``entry`` starts from: ``(workspace, None)`` while the
    workspace is kept, then ``(None, ZIP download)`` until the download expires;
    ``(None, None)`` when neither is left (or the download is not a ZIP)."""
    if entry is None or not entry.temp_dir:
        return None, None
    if os.path.isdir(entry.temp_dir):
        return entry.temp_dir, None
    if entry.is_zip and is_plain_file(entry.file_path, root=run_download_dir(entry.temp_dir)):
        return None, entry.file_path
    return None, None


def archived_recipe_text(archive_path: str) -> Optional[str]:
    """The run recipe in a run's ZIP download, or None when it has none or it is too large."""
    try:
        with zipfile.ZipFile(archive_path) as archive:
            info = archive.getinfo(RECIPE_FILENAME)
            if info.file_size > MAX_RUN_RECORD_BYTES:
                logger.warning("The run recipe in %s is over %d bytes; it was not read",
                               archive_path, MAX_RUN_RECORD_BYTES)
                return None
            return archive.read(info).decode("utf-8-sig", errors="replace")
    except KeyError:
        return None
    except (OSError, zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as exc:
        logger.warning("Could not read the run recipe in %s: %s", archive_path, exc)
        return None


def _strip_seed(dest_dir: str) -> None:
    """Remove from a modify run's seed what belonged to the previous run alone."""
    from besser.spec_driven_agent.state.checkpoint import CHECKPOINT_FILENAME

    # Drop the copied checkpoint (old run's mid-flight state).
    checkpoint = os.path.join(dest_dir, CHECKPOINT_FILENAME)
    try:
        if os.path.isfile(checkpoint):
            os.remove(checkpoint)
    except OSError:
        logger.debug("Failed to strip seed checkpoint at %s", checkpoint, exc_info=True)

    # Drop the copied snapshot dir (old run's pre-Phase-3 rollback point).
    snapshot = os.path.join(dest_dir, ".besser_snapshot")
    try:
        if os.path.isdir(snapshot):
            shutil.rmtree(snapshot, ignore_errors=True)
    except OSError:
        logger.debug("Failed to strip seed snapshot at %s", snapshot, exc_info=True)

    # The old provenance file is not user code; packaging writes a fresh one.
    with contextlib.suppress(OSError):
        os.remove(os.path.join(dest_dir, PROVENANCE_FILENAME))
    # Nor are the BESSER blocks of the README and AGENTS.md: the push renders them again.
    # A recap section an earlier push left in AGENTS.md moves to .besser/ first.
    try:
        remove_readme_block(dest_dir)
        migrate_agents_recap(dest_dir)
    except OSError:
        logger.warning("Could not strip the BESSER blocks from the seed in %s", dest_dir, exc_info=True)


# ---------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------


def _model_name(choice: Any, requested: Optional[str]) -> str:
    """The model that serves ``choice``, the request's first or second model, when it asks for ``requested``."""
    if choice.provider == "free":
        # Free tier is pinned to the server's hosted model unless the request
        # named another id the factory honors (the FALLBACK model, or an alt
        # on the primary endpoint). Mirror the factory's decision in the same
        # order, so the run card shows the model actually serving the run.
        if is_free_fallback_choice(requested):
            return (requested or "").strip()
        return free_secondary_choice(requested) or free_alt_choice(requested) or free_tier_model() or "free"
    if choice.provider == "sponsored":
        from besser.spec_driven_agent.providers.llm_client import sponsored_tier_model
        return requested or sponsored_tier_model() or "sponsored"
    return (requested or default_model(choice.provider)
            or load_model_catalog().default_model(choice.provider) or "")


class SmartGenerationRunner:
    """Drive one spec-driven generation run and yield SSE events."""

    def __init__(
        self,
        request: SmartGenerateRequest,
        *,
        runtime: SpecDrivenRuntime,
        run_id: Optional[str] = None,
        resume_run_id: Optional[str] = None,
        reserved_cancel_event: Optional[asyncio.Event] = None,
        base_run_id: Optional[str] = None,
        mode: str = "generate",
        shell_switched_off: bool = False,
    ) -> None:
        self.request = request
        # The app's registry and thread pool (``app.state.spec_driven``).
        self._runtime = runtime
        # The operator's tier kill switch named ``shell`` when this run started.
        self._shell_switched_off = shell_switched_off
        # Resuming a prior run reuses its run_id so the client can keep
        # the same identifier across the crash. Fresh runs (including a
        # modify run seeded from a previous run) get a new UUID.
        # Either way the id is hex[32] so the path regex in the cancel /
        # download / resume routes accepts it.
        if run_id and resume_run_id and run_id != resume_run_id:
            raise ValueError("run_id and resume_run_id must identify the same run")
        self.run_id = resume_run_id or run_id or uuid.uuid4().hex
        # What the run's output names it by: the run id opens its routes, so it is never published.
        self.public_run_id = run_record.public_run_id(self.run_id)
        self._resume_run_id = resume_run_id
        # Set once a resume's checkpoint is accepted, before its worker starts
        # and before the frame that follows; until then the resume can still
        # be refused and must not replace the stored run.
        self.resume_accepted = False
        self._reserved_cancel_event = reserved_cancel_event
        # Incremental modify. When ``mode == "modify"`` and
        # ``base_run_id`` still resolves to a live registry entry, this
        # run is SEEDED from that entry's files and edits them in place.
        # ``_seeded`` is flipped True once the copy succeeds; if the base
        # has expired we warn and fall back to a from-scratch ``run()``,
        # so ``_seeded`` stays False and ``run_orchestrator`` picks the
        # right entry point.
        self._base_run_id = base_run_id
        self._mode = mode
        self._seeded = False
        self.temp_dir: Optional[str] = None
        self._started_at: Optional[float] = None
        # ---- Study telemetry (run_summary) state ----
        # The request model already sanitized these (invalid values are
        # nulled, never rejected); a summary is recorded only when both
        # labels survived AND the server master switch is on.
        self._telemetry_session = getattr(request, "telemetry_session", None)
        self._telemetry_participant = getattr(request, "telemetry_participant", None)
        self._summary_recorded = False
        self._t_orchestrator: Any = None
        # How the run ended (``RunOutcome``), once the orchestrator returned with output.
        self._t_outcome: Optional[RunOutcome] = None
        self._secret_values: tuple[str, ...] | None = None
        self._t_client: Any = None
        self._t_done_payload: Optional[dict] = None
        self._t_last_error_code: Optional[str] = None
        self._t_model_requested: Optional[str] = None
        self._t_model_switched_to: Optional[str] = None
        # The model shown on the start event; the Agent Trace record's model_id.
        self._llm_model: Optional[str] = None
        # False once seeding the line attribution failed: the run then ships
        # no Agent Trace record (a person's edits would read as the AI's).
        self._attribution_ok = True
        # The base run's workspace this run was seeded from: its seal says which records it trusted.
        self._seed_dir: Optional[str] = None
        # The seed recipe's ``open_items``, which this run's recipe carries on.
        self._seed_open_items: Any = None
        self._seed_requirements: Optional[dict] = None
        # A cancel stopped Phase 2 or Phase 3 before every check ran; set before packaging.
        self._cancel_cut_work = False
        # The files an edit started from: a run that fails with them untouched has no output of its own.
        self._seed_stamps: Optional[dict[str, tuple[int, int]]] = None
        # Text files the run delivers line for line as it started (from the attribution states).
        self._unchanged_files: set[str] = set()
        # The diagrams the run reads (model assembly) and how it ended, for its trace.
        self._trace_diagrams: list = []
        self._trace_status = ExecutionStatus.SUCCEEDED
        # What was handed over when the architecture was planned (``_planned_architecture``); ``done`` repeats it.
        self._handed_architecture: Optional[tuple[PlannedArchitecture, Optional[dict]]] = None
        self._t_blockers_found: Optional[int] = None
        self._t_stream_aborted: Optional[str] = None
        # Set once the run is packaged: what ``release_disk`` may clear.
        self._packaged_workspace: Optional[str] = None
        # The run's ``done`` event and registry entry, from the moment the secret scrub (the recipe's
        # included) has finished: what the run still delivers when a later packaging step fails.
        self._scrubbed_result: Optional[tuple[DoneEvent, SmartRunEntry]] = None
        # What the run's recipe section and log lines report; see run_record.
        self._facts = run_record.RunFacts(
            mode=mode, base_run_id=base_run_id, run_id=self.run_id,
            mode_reason=run_record.RESUMED if resume_run_id else run_record.FRESH,
        )

    async def generate_and_stream(
        self,
        http_request: Any | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """Run the pipeline and yield SSE frames.

        Thin wrapper around ``_generate_and_stream_impl``. When the request
        carries valid study-telemetry labels and telemetry is enabled, the
        terminal frames are observed as they stream by and exactly one
        ``run_summary`` telemetry event is recorded once the stream ends —
        for successful AND failed runs (failures are the friction data).
        Recording is best-effort and can never affect the stream itself.
        """
        # aclosing: closing this stream closes the run, which stops its worker.
        inner = contextlib.aclosing(self._generate_and_stream_impl(http_request=http_request))
        if not self._is_study_run():
            try:
                async with inner as frames:
                    async for frame in frames:
                        yield frame
            finally:
                run_record.run_log.info(run_record.end_line(
                    self.run_id, self._facts, usage=getattr(self._t_client, "usage", None)))
            return
        try:
            async with inner as frames:
                async for frame in frames:
                    self._telemetry_observe_frame(frame)
                    yield frame
        except GeneratorExit:
            # The consumer closed the stream (client disconnect) before a
            # terminal frame was delivered.
            self._t_stream_aborted = "DISCONNECTED"
            raise
        except BaseException:
            self._t_stream_aborted = "STREAM_CRASH"
            raise
        finally:
            run_record.run_log.info(run_record.end_line(
                self.run_id, self._facts, usage=getattr(self._t_client, "usage", None)))
            self._record_run_summary()

    @property
    def refused_before_work(self) -> bool:
        """After the stream ends: True when the run was refused before its LLM client existed,
        so it spent nothing and built nothing (bad key, malformed project, no workspace)."""
        return self._t_client is None

    async def release_disk(self) -> None:
        """Drop what a packaged run installed and built; called once its slot is free.

        A run that kept its checkpoint loses them too (nothing in the editor
        resumes a packaged run): its checkpoint records it, and a resume tells
        the agent to install them again.
        """
        from besser.spec_driven_agent.state.checkpoint import mark_dependencies_removed

        workspace = self._packaged_workspace
        if not workspace:
            return
        try:
            await self._runtime.run_blocking(drop_installed_dependencies, workspace)
            await self._runtime.run_blocking(mark_dependencies_removed, workspace)
        except OSError:
            logger.warning("Run %s: its installed dependencies could not be removed", self.run_id, exc_info=True)

    def _is_study_run(self) -> bool:
        """True when this run is recorded for a research study: it carries
        both study labels AND the server's collection switch is on."""
        return bool(
            self._telemetry_session
            and self._telemetry_participant
            and telemetry.telemetry_enabled()
        )

    def _requested_llm_model(self) -> Optional[str]:
        """The model this run asks for, honouring a study session's default.

        A study session (``?study=<label>``, or the older ``?pilot=``) should start on
        ``BESSER_PILOT_LLM_MODEL``. The client cannot be relied on to send it
        (the free tier is the no-popup default, so the request often carries
        no ``llm_model``), so it is resolved here, server-side.

        An explicit ``llm_model`` always wins.
        """
        if self.request.llm_model or self.request.provider != "free":
            return self.request.llm_model
        # A sanitized-non-null participant label IS the study signal: the
        # validator nulls anything not matching the collection pattern.
        if not self.request.telemetry_participant:
            return self.request.llm_model
        from besser.spec_driven_agent.providers.llm_client import free_pilot_model

        return free_pilot_model() or self.request.llm_model

    def _ignored_overrides(self, assembled) -> list[str]:
        """The warnings of the request's plan overrides this run does not follow.

        An unknown value was dropped by the request model; a primary kind
        with no model in the project falls back to auto-detection in assembly.
        """
        notes = list(getattr(self.request, "ignored_overrides", None) or [])
        kind = getattr(self.request, "primary_kind_override", None)
        if kind and kind != assembled.primary_kind:
            notes.append(f"The plan's primary model {kind!r} (primary_kind_override) has no usable model in the project: "
                         f"it was ignored, and the run is driven by the {assembled.primary_kind} model.")
        return notes

    def _sse(self, event) -> bytes:
        """``format_sse`` that also redacts this run's own key, whatever its shape.

        Every frame passes here, so this is also where the run's facts see its
        phases, the warnings the user was shown, and how it ended.
        """
        if isinstance(event, StartEvent):
            run_record.run_log.info(run_record.start_line(
                self.run_id, self._facts, provider=self.request.provider, model=event.llmModel,
                generator=getattr(self.request, "target_generator_override", None)))
        elif isinstance(event, PhaseEvent):
            self._facts.saw_phase(event.phase, getattr(self._t_client, "usage", None))
            if event.elapsedSeconds is None:  # yielded directly, not through the worker queue
                event = event.model_copy(update=self._run_totals())
        elif isinstance(event, ErrorEvent):
            if event.code in _WARNING_CODES:
                self._facts.saw_warning(event.message)
            if event.code in ("COST_CAP", "TIMEOUT"):
                self._facts.outcome = "budget_stop"
            elif event.code == "CANCELLED":
                self._facts.outcome = "cancelled"
            elif event.code not in _WARNING_CODES:
                self._facts.outcome = "failed"
        return format_sse(event, secrets=self._secrets())

    def _secrets(self) -> tuple[str, ...]:
        """The user's own keys and the server's tokens: what the stream and the run record redact literally."""
        if self._secret_values is None:
            self._secret_values = (*self.request.resolved_api_keys(), *server_secrets())
        return self._secret_values

    def _run_totals(self) -> dict[str, Any]:
        """The run's cost, turns and elapsed seconds so far, as the ``cost`` event reports them."""
        usage = getattr(self._t_client, "usage", None)
        try:
            cost_usd = float(usage.estimated_cost) if usage is not None else 0.0
        except Exception:
            cost_usd = 0.0
        return {
            "usd": _user_facing_cost(usage, cost_usd) if usage is not None else 0.0,
            "turns": getattr(self._t_orchestrator, "total_turns", 0) or 0,
            "elapsedSeconds": round(time.monotonic() - (self._started_at or time.monotonic()), 2),
        }

    async def _generate_and_stream_impl(
        self,
        http_request: Any | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """Run the pipeline and yield SSE frames.

        The generator always emits at least a ``start`` event first so
        the client can confirm the connection is live even if the run
        fails immediately afterwards.

        If ``http_request`` (a Starlette/FastAPI ``Request``) is provided
        a watcher task polls ``is_disconnected()`` every second and
        triggers cancellation when the client drops the connection —
        otherwise the worker thread would keep calling the user's
        provider until natural completion, burning their BYOK budget
        after the browser tab is already closed.
        """
        loop = asyncio.get_running_loop()
        self._started_at = time.monotonic()
        llm_model = _model_name(self.request, self._requested_llm_model())
        simple = self.request.simple_llm

        self._llm_model = llm_model
        # ---- 1. Emit start (no api_key anywhere in the payload) --------
        yield self._sse(StartEvent(
            runId=self.run_id,
            provider=self.request.provider,
            llmModel=llm_model,
            simpleLlm=SimpleLlmInfo(provider=simple.provider, llmModel=_model_name(simple, simple.llm_model))
            if simple is not None else None,
            maxCost=self.request.max_cost_usd,
            maxRuntime=self.request.max_runtime_seconds,
        ))

        # ---- 1b. SSRF gate for the 'local' provider -------------------
        # It sends a custom OpenAI-compatible base_url. Having the server
        # open an arbitrary user URL is an SSRF surface on a shared box, so it
        # is opt-in per deploy (local / on-prem set the flag). Fail fast
        # with a clear, actionable message.
        if (any(choice.base_url for choice in self.request.llm_choices())
                and not get_settings().llm_allow_custom_base_url):
            yield self._sse(ErrorEvent(
                code="BAD_REQUEST",
                message=(
                    "Custom LLM endpoints (local) are disabled on this "
                    "deployment. Run the WME locally with "
                    "BESSER_LLM_ALLOW_CUSTOM_BASE_URL=true "
                    "to use your own gateway or model server."
                ),
            ))
            return

        # ---- 2. Create (or recover) the temp dir -----------------------
        # When resuming, we reattach to the temp dir from the crashed run
        # so the orchestrator sees its existing output + checkpoint. The
        # caller is expected to have verified (via the resume endpoint)
        # that the dir is still there; we double-check and surface a
        # clear BAD_REQUEST if it isn't — the user should start fresh.
        if self._resume_run_id:
            existing = _locate_run_temp_dir(self._resume_run_id)
            if existing is None:
                yield self._sse(ErrorEvent(
                    code="BAD_REQUEST",
                    message=(
                        "No recoverable workspace for this run_id — the "
                        "crashed run's temp directory has been swept. "
                        "Start a fresh run."
                    ),
                ))
                return
            self.temp_dir = existing
        else:
            # Every non-resume run allocates its OWN fresh workspace first.
            # For a modify run that own workspace is then seeded from
            # the base run's files — the base itself is never touched, so it
            # stays downloadable.
            try:
                self.temp_dir = tempfile.mkdtemp(
                    prefix=f"{LLM_TEMP_DIR_PREFIX}{self.run_id}_",
                    dir=_run_workspace_root(),
                )
            except OSError as exc:
                yield self._sse(ErrorEvent(
                    code="INTERNAL",
                    message="Failed to allocate a workspace for this run",
                ))
                logger.exception("mkdtemp failed for spec-driven generate run %s: %s", self.run_id, exc)
                return

            # ---- Incremental modify: seed from the base run --------
            if self._mode == "modify" and self._base_run_id:
                base_entry = await self._runtime.registry.get(self._base_run_id)
                base_dir, base_archive = modify_base(base_entry)
                if base_dir is None and base_archive is None:
                    # Base-expired fallback: the previous run's workspace and
                    # download were swept (or never existed). Warn — non-terminally —
                    # and fall through to a normal from-scratch run() so the
                    # user still gets output instead of a hard failure.
                    yield self._sse(ErrorEvent(code="INCOMPLETE", message=_BASE_EXPIRED_MESSAGE))
                    logger.info(
                        "smart-modify base %s expired for run %s; "
                        "falling back to from-scratch generation",
                        self._base_run_id, self.run_id,
                    )
                    self._facts.mode, self._facts.mode_reason = "generate", run_record.BASE_EXPIRED
                    # ``_seeded`` stays False → run_orchestrator uses run().
                else:
                    try:
                        if base_dir is not None:
                            await self._runtime.run_blocking(_seed_workspace_from_base, base_dir, self.temp_dir)
                        else:
                            await self._runtime.run_blocking(
                                _seed_workspace_from_archive, base_archive, self.temp_dir, base_entry.packaged)
                        # Before anything is built here.
                        await self._runtime.run_blocking(record_project_files, self.temp_dir)
                        self._seeded = True
                        self._seed_dir = base_dir
                        self._facts.mode_reason = run_record.EDIT
                        self._facts.seed_source = self._seed_source(base_entry, base_dir)
                        self._seed_open_items, self._seed_requirements = await self._runtime.run_blocking(
                            _recipe_ledgers, self.temp_dir)
                        # Lines that changed since the base run (a person
                        # editing the pushed repo) are attributed to a human.
                        status = await self._runtime.run_blocking(self._seed_attribution)
                        self._attribution_ok = status["status"] != "failed"
                        self._facts.attribution = status
                        self._seed_stamps = await self._runtime.run_blocking(_file_stamps, self.temp_dir)
                        logger.info(
                            "smart-modify run %s seeded from base %s",
                            self.run_id, self._base_run_id,
                        )
                    except Exception:
                        # A failed copy must not corrupt the run — warn and
                        # continue from-scratch against the (now partially
                        # populated) fresh temp dir. Clear it first so we
                        # don't edit a half-copied tree.
                        logger.exception(
                            "Failed to seed workspace for smart-modify run %s "
                            "from base %s; falling back to from-scratch",
                            self.run_id, self._base_run_id,
                        )
                        self._reset_temp_dir_after_failed_seed()
                        # Swept while being copied: it expired, it was not unreadable.
                        expired = not os.path.exists(base_dir or base_archive)
                        self._facts.mode, self._facts.mode_reason = "generate", (
                            run_record.BASE_EXPIRED if expired else run_record.BASE_NOT_COPIED)
                        yield self._sse(ErrorEvent(
                            code="INCOMPLETE",
                            message=_BASE_EXPIRED_MESSAGE if expired else (
                                "Could not copy the previous generation — "
                                "rebuilding from scratch instead."
                            ),
                        ))
                        if self.temp_dir is None:
                            yield self._sse(ErrorEvent(
                                code="INTERNAL",
                                message="Failed to allocate a workspace for this run",
                            ))
                            return

        # Before anything the agent runs can write the records. A resumed run keeps its seal.
        await self._runtime.run_blocking(record_seal.start_seal, self.temp_dir, _SEALED_RECORDS, self._seed_dir)

        # ---- 3. Assemble BUML models from the project ------------------
        try:
            assembled = await self._runtime.run_blocking(
                assemble_models_from_project,
                self.request.project,
                getattr(self.request, "primary_kind_override", None),
            )
        except (
            ConversionError,
            ValidationError,
            ValueError,
            PydanticValidationError,
        ) as exc:
            # All four map to "the user sent us a malformed project" and
            # should surface as a 400-equivalent BAD_REQUEST event. We
            # explicitly include pydantic.ValidationError so a malformed
            # ProjectInput doesn't fall through to the INTERNAL branch.
            yield self._sse(ErrorEvent(code="BAD_REQUEST", message=str(exc)))
            self._cleanup_temp_dir()
            return
        except Exception:
            logger.exception(
                "Unexpected error while assembling models for spec-driven generate run %s",
                self.run_id,
            )
            yield self._sse(ErrorEvent(
                code="INTERNAL",
                message="Internal server error",
            ))
            self._cleanup_temp_dir()
            return

        assembly_issues = getattr(assembled, "assembly_issues", []) or []
        self._trace_diagrams = list(getattr(assembled, "diagrams", None) or [])
        assembly_warnings = [
            required_check_unverified(
                "model assembly",
                f"{issue['diagram_type']} [{issue['diagram_id']}]: {issue['diagnostic']}; "
                "correct the project input and regenerate",
            ) for issue in assembly_issues
        ]
        bound_target = getattr(self.request, "target_generator_override", None)
        will_generate = not self._resume_run_id and not (self._mode == "modify" and self._seeded)
        if bound_target and will_generate:
            available_generators = get_available_generator_names(
                has_domain_model=assembled.domain_model is not None,
                has_gui_model=assembled.gui_model is not None,
                has_agent_model=assembled.agent_model is not None,
                has_state_machines=bool(assembled.state_machines),
                has_quantum_circuit=assembled.quantum_circuit is not None,
                has_object_model=assembled.object_model is not None,
                has_bpmn_model=assembled.bpmn_model is not None,
                has_nn_model=assembled.nn_model is not None,
            )
            if bound_target not in available_generators:
                details = "; ".join(
                    f"{item['diagram_type']} [{item['diagram_id']}]: {item['diagnostic']}"
                    for item in assembly_issues[:5])
                yield self._sse(ErrorEvent(
                    code="BAD_REQUEST",
                    message=(f"The selected generator {bound_target} requires a model that "
                             "is missing or could not be converted. Correct the project input "
                             "or choose a compatible generator before starting generation."
                             + (f" Assembly losses: {details}" if details else "")),
                ))
                self._cleanup_temp_dir()
                return

        # A seeded modify/fix run skips Phase 1 (no generator selection) —
        # it loads the previous app and edits it in place. Emitting
        # "Selecting generator" there is untrue, so use truthful copy while
        # keeping the valid "select" phase key. First-generation and
        # base-expired fallback (_seeded is False → run() from scratch) keep
        # "Selecting generator".
        if self._mode == "modify" and self._seeded:
            yield self._sse(PhaseEvent(phase="select", message="Loading your app"))
        else:
            yield self._sse(PhaseEvent(phase="select", message="Selecting generator"))
        if getattr(assembled, "gui_left_out", None):
            yield self._sse(ErrorEvent(code="INCOMPLETE", message=run_record.GUI_LEFT_OUT_MESSAGE))
        if getattr(assembled, "types_not_read", None):
            yield self._sse(ErrorEvent(code="INCOMPLETE", message=run_record.not_read_message(assembled.types_not_read)))
        for note in self._ignored_overrides(assembled):
            yield self._sse(ErrorEvent(code="INCOMPLETE", message=note))
        if assembly_issues:
            yield self._sse(PhaseUpdateEvent(
                phase="select", details=json.dumps(assembled.summary(), ensure_ascii=True),
            ))
            yield self._sse(ErrorEvent(
                code="INCOMPLETE",
                message=(f"{len(assembly_issues)} project diagram(s) could not be converted. "
                         "Generation will preserve the usable models, but the result cannot "
                         "be verified complete until those project inputs are corrected. "
                         + assembly_warnings[0]),
            ))

        # ---- 4. Build the LLM client (may raise on invalid key) --------
        try:
            client = await self._runtime.run_blocking(
                create_llm_client,
                provider=self.request.provider,
                api_key=self.request.resolved_api_key(),
                model=self._requested_llm_model(),
                base_url=self.request.base_url,
                # Only the request's key: never the server's (S07).
                env_key_fallback=False,
            )
        except ValueError as exc:
            yield self._sse(ErrorEvent(code="INVALID_KEY", message=str(exc)))
            self._cleanup_temp_dir()
            return
        except Exception as exc:
            logger.exception("Failed to build LLM client: %s", exc)
            yield self._sse(ErrorEvent(
                code="INTERNAL",
                message="Internal server error",
            ))
            self._cleanup_temp_dir()
            return
        self._t_client = client
        second_model = None
        if simple is not None:
            try:
                second_client = await self._runtime.run_blocking(
                    create_llm_client, provider=simple.provider, api_key=simple.resolved_api_key(),
                    model=simple.llm_model, base_url=simple.base_url, env_key_fallback=False,
                    max_retries=0,  # the first model is the retry
                )
                second_model = SecondModel(second_client, simple.provider,
                                           agent_trace.normalize_model_id(simple.provider, second_client.model))
            except ValueError as exc:
                yield self._sse(ErrorEvent(code="INVALID_KEY", message=f"The second model cannot be used: {exc}"))
                self._cleanup_temp_dir()
                return
            except Exception:
                logger.exception("Failed to build the client of the second model")
                yield self._sse(ErrorEvent(code="INTERNAL", message="Internal server error"))
                self._cleanup_temp_dir()
                return
            if note := cost_note(client):
                yield self._sse(ErrorEvent(code="INCOMPLETE", message=note))

        # ---- 5. Build the orchestrator with thread-safe callbacks ------
        # Bounded queue so a runaway orchestrator can't pile up events
        # faster than the SSE consumer drains them. When it is full the
        # worker waits for room (bounded, see _EVENT_PUT_TIMEOUT_SECONDS):
        # run, phase, tool, findings and model events are never dropped while
        # the consumer reads. Only text deltas and cost ticks are dropped, and
        # every drop is counted and reported (``CostEvent.droppedEvents``); one
        # of the others that still finds no room is lost (``CostEvent.lostEvents``).
        queue: asyncio.Queue[Optional[BaseSseEvent]] = asyncio.Queue(
            maxsize=_EVENT_QUEUE_MAXSIZE,
        )
        # Set when the drain stops reading: a waiting worker gives up at once.
        consumer_gone = threading.Event()
        drops = {"count": 0, "reported": 0, "lost": 0, "lost_reported": 0}
        drop_lock = threading.Lock()
        # Flag — mutated from the worker thread inside ``on_progress``.
        # Python assignments to dict entries are atomic with respect to
        # the GIL, so we don't need a lock for a one-shot toggle.
        phase_state: dict = {"customize_sent": False, "phase": "select"}
        # The model the run is currently served by, seeded from the start
        # event. Updated when the orchestrator reports a mid-run switch
        # (``__model_switch__`` sentinel — the provider's outage fallback)
        # so the ``model_update`` event can carry the previous name too.
        model_state: dict[str, str] = {"current": llm_model}

        def _count_drop(event: BaseSseEvent, why: str) -> None:
            with drop_lock:
                drops["count"] += 1
                first = drops["count"] == 1
            if first:
                logger.warning("Run %s: dropped a %s event (%s); later drops are counted in droppedEvents",
                               self.run_id, type(event).__name__, why)

        def _count_lost(event: BaseSseEvent, why: str) -> None:
            """A run, phase, tool, findings or model event the stream will never carry."""
            with drop_lock:
                drops["lost"] += 1
            logger.error("Run %s: lost a %s event (%s); counted in lostEvents",
                         self.run_id, type(event).__name__, why)

        def _with_drop_count(event: BaseSseEvent) -> BaseSseEvent:
            """A cost tick carries the drop and loss counts, so the reader knows its stream has gaps."""
            with drop_lock:
                count, lost = drops["count"], drops["lost"]
            if not (count or lost) or not isinstance(event, CostEvent):
                return event
            drops["reported"], drops["lost_reported"] = count, lost
            return event.model_copy(update={"droppedEvents": count or None, "lostEvents": lost or None})

        def _put(event: BaseSseEvent) -> None:
            if isinstance(event, PhaseEvent):
                phase_state["phase"] = event.phase
                # Stamped as the phase starts, not when the consumer gets to it.
                event = event.model_copy(update=self._run_totals())
            elif isinstance(event, StepEvent):
                event = event.model_copy(update={"elapsedSeconds": self._run_totals()["elapsedSeconds"]})
            if isinstance(event, _COALESCIBLE_EVENTS):
                try:
                    loop.call_soon_threadsafe(_put_droppable, event)
                except RuntimeError:
                    pass  # The loop is closed: nothing reads this run any more.
            else:
                _put_kept(event)

        def _put_droppable(event: BaseSseEvent) -> None:
            """On the loop: queue a text delta or cost tick, or count it dropped."""
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                _count_drop(event, "event queue full")

        def _put_kept(event: BaseSseEvent) -> None:
            """From the worker thread: wait for room rather than lose the event."""
            if consumer_gone.is_set():
                return
            try:
                on_loop = asyncio.get_running_loop() is loop
            except RuntimeError:
                on_loop = False
            if on_loop:
                # The loop cannot wait on itself.
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    _count_lost(event, "event queue full on the event loop")
                return
            # The put task's own end says whether the event went in: the future
            # ``run_coroutine_threadsafe`` returns can still read pending (and
            # cancel) after the put has finished.
            put: dict[str, Any] = {}
            settled = threading.Event()

            def settle(task: asyncio.Task) -> None:
                put["delivered"] = not task.cancelled() and task.exception() is None
                settled.set()

            def start() -> None:
                put["task"] = loop.create_task(queue.put(event))
                put["task"].add_done_callback(settle)

            try:
                loop.call_soon_threadsafe(start)
            except RuntimeError:
                return  # The loop is closed: nothing reads this run any more.
            deadline = time.monotonic() + _EVENT_PUT_TIMEOUT_SECONDS
            while not settled.wait(_EVENT_PUT_POLL_SECONDS):
                if consumer_gone.is_set() or time.monotonic() >= deadline:
                    try:
                        # After ``start`` (same thread, FIFO): a put still waiting
                        # for room is cancelled; one that went in stays in.
                        loop.call_soon_threadsafe(lambda: put["task"].cancel())
                    except RuntimeError:
                        return
                    if not settled.wait(_EVENT_PUT_SETTLE_SECONDS):
                        return  # The loop no longer runs: nothing reads this run any more.
                    break
            if not put["delivered"] and not consumer_gone.is_set():
                _count_lost(event, f"no room for {_EVENT_PUT_TIMEOUT_SECONDS:.0f} s")

        # Text-flow state: each LLM turn is a separate message, and the
        # model's next message starts with no whitespace ("...create the
        # router:Now let me..."). Track when tool activity ended a turn's
        # text so the next turn's first delta gets a paragraph break.
        text_state: dict[str, bool] = {"emitted": False, "break_pending": False}

        def on_text(delta: str) -> None:
            if delta:
                if text_state["break_pending"]:
                    text_state["break_pending"] = False
                    if not delta.startswith(("\n", " ")):
                        delta = "\n\n" + delta
                text_state["emitted"] = True
            _put(TextDeltaEvent(delta=delta))

        def on_phase_details(phase: str, details: str) -> None:
            """Attach details (e.g. gap task list) to an existing phase row.

            Currently only emitted for the gap phase by gap_analyzer
            after the planning LLM call returns. The frontend renders
            this behind a chevron on the spec-driven card.
            """
            if not details:
                return
            try:
                _put(PhaseUpdateEvent(phase=phase, details=details))
            except Exception:
                logger.debug(
                    "PhaseUpdateEvent emission failed (phase=%s)", phase, exc_info=True
                )

        def on_checklist(items: list[dict]) -> None:
            """The agent's checklist, for the run card."""
            _put(ChecklistEvent(items=[ChecklistItem(**item) for item in items if isinstance(item.get("id"), int)]))

        def on_architecture(record: dict) -> None:
            """The plan is settled: hand it to the editor now, while the run goes on."""
            plan, diagram = self._handed_architecture = self._planned_architecture(record)
            _put(ArchitectureEvent(plan=plan.model_copy(update={"url": None}), diagram=diagram))

        def on_findings(attempt: int, issues: list, restored: bool = False) -> None:
            """One Phase 3 validation round, for the run card's findings and repairs."""
            # The done event's definition, so the last round and the run's blocker count agree.
            blockers = [i.message for i in issues if is_completion_issue(i)]
            _put(FindingsEvent(
                attempt=attempt,
                blockers=[_clip(m, _MAX_FINDING_CHARS) for m in blockers[:_MAX_FINDINGS_LISTED]],
                blockerCount=len(blockers),
                issueCount=len(issues),
                restored=restored,
            ))

        phase_lock = threading.Lock()

        def open_customize() -> None:
            """Emit the ``customize`` phase marker once, before anything that belongs to it."""
            with phase_lock:
                if not phase_state["customize_sent"]:
                    phase_state["customize_sent"] = True
                    _put(
                        PhaseEvent(
                            phase="customize",
                            message="LLM customising generator output",
                        )
                    )

        def on_tool_activity(turn: int, tool: str, call_id: str, status: str, detail: str | None) -> None:
            if status == "executing":
                if text_state["emitted"]:
                    text_state["emitted"] = False
                    text_state["break_pending"] = True
                open_customize()
                _put(ToolCallEvent(turn=turn, tool=tool, callId=call_id, detail=detail))
            else:
                _put(ToolFinishedEvent(turn=turn, tool=tool, callId=call_id, status=status))

        def on_progress(turn: int, tool: str, status: str,
                        detail: str | None = None) -> None:
            # Any tool/phase activity ends the current turn's prose; the
            # next text delta should open a new paragraph.
            if text_state["emitted"]:
                text_state["emitted"] = False
                text_state["break_pending"] = True
            if tool == "__model_switch__":
                # The provider's outage fallback switched the run to a
                # different model (sticky for the rest of the run).
                # ``status`` carries the new model name. Surface it so
                # the run card can update its header and show a note —
                # without this, a run started on the primary model keeps
                # displaying it even though every remaining turn is
                # served by the fallback.
                previous = model_state["current"]
                model_state["current"] = status
                _put(ModelUpdateEvent(
                    model=status,
                    previousModel=previous or None,
                    reason=(
                        "quota_exhausted"
                        if getattr(client, "fallback_reason", None) == "quota_exhausted"
                        else "primary_unavailable"
                    ),
                ))
                return
            if tool == "__second_model__":
                # The first model did a simple step instead of the second one, or cannot take the effort: the run goes on.
                _put(ErrorEvent(code="INCOMPLETE", message=status))
                return
            if tool == "__validating__":
                # Phase 3 started. Fix-loop tool calls belong to this row:
                # never open a customize row after it (a run that skipped Phase 2).
                phase_state["customize_sent"] = True
                _put(PhaseEvent(phase="validate", message="Validating"))
                return
            if tool == "validation":
                # The first check's result, on the row announced above.
                self._note_validation_counts(status)
                _put(PhaseUpdateEvent(phase="validate", details="", message=status))
                return
            if tool == "__validation_step__":
                # What Phase 3 is doing now (a check round, a judge call, a fix attempt).
                _put(StepEvent(phase="validate", message=status))
                return
            if tool == "__llm_step__":
                # A call before the first phase of its own (routing, model sync,
                # requirements): its message goes on the row the card shows now.
                _put(StepEvent(phase=phase_state["phase"], message=status))
                return
            if tool == "__planning_step__":
                _put(StepEvent(phase="gap", message=status))
                return
            if tool == "__work_step__":
                # What Phase 2 is doing now, on its own row: open it if no tool call has yet.
                open_customize()
                _put(StepEvent(phase="customize", message=status))
                return
            if tool == "gap_analysis":
                # Sentinel emitted by gap_analyzer.analyze_gaps_via_llm
                # right before the planning LLM call. Surfaces the gap
                # phase in the spec-driven card; without this the user
                # sees a silent jump from `generate` to `customize`.
                _put(PhaseEvent(phase="gap", message="Analysing gaps"))
                return
            if tool == "__customize_skipped__":
                # The gap analyser judged the deterministic scaffold
                # sufficient — Phase 2 was skipped entirely. Surface it
                # so the run doesn't look like it silently dropped work.
                _put(PhaseEvent(
                    phase="customize",
                    message=f"skipped — {status}" if status else "skipped",
                ))
                return
            if turn == 0:
                if tool == "__skipped__":
                    # Phase 1 skipped — surface a clear reason on the
                    # spec-driven card so users don't think the run jumped
                    # straight to gap analysis by mistake.
                    if status == "no_generator":
                        msg = (
                            "skipped — no deterministic generator for this "
                            "stack; the LLM will scaffold from scratch"
                        )
                    elif status == "no_model":
                        msg = (
                            "skipped — no deterministic scaffold is available "
                            "for the primary model"
                        )
                    else:
                        msg = "skipped"
                    _put(PhaseEvent(phase="generate", message=msg))
                    return
                if tool == "__metadata__":
                    # Phase 0.5 wrote minimal build-config files for a
                    # from-scratch stack. Without this branch the internal
                    # sentinel leaked into the card as "running __metadata__".
                    msg = (
                        f"prepared starter build files — {status}"
                        if status else "prepared starter build files"
                    )
                    _put(PhaseEvent(phase="generate", message=msg))
                    return
                if status.startswith("failed:"):
                    # Generator failure — without this the card shows
                    # "generating" forever and the user never learns the
                    # run fell back to from-scratch LLM generation.
                    _put(PhaseEvent(phase="generate", message=f"{tool} {status}"))
                    return
                _put(PhaseEvent(phase="generate", message=f"running {tool}"))
                return
            # turn >= 1 means we're inside the LLM customization loop.
            # Emit the `customize` phase marker once, before the first
            # tool_call, so the frontend can show the transition.
            open_customize()
            if tool == "__customize_step__":
                _put(StepEvent(phase="customize", message=status))
                return
            _put(ToolCallEvent(turn=turn, tool=tool, status="executing",
                               detail=detail or None))

        # Register this run for cancellation NOW that we've cleared all
        # the early-return paths (mkdtemp / model assembly / LLM client
        # build). ``POST /spec-driven/cancel/{run_id}`` will set this
        # event and the orchestrator will stop at the next turn boundary.
        cancel_event = self._reserved_cancel_event
        if cancel_event is None:
            cancel_event = await self._runtime.active_runs.reserve(self.run_id)
        if cancel_event is None:
            yield self._sse(ErrorEvent(
                code="BAD_REQUEST",
                message=(
                    "This spec-driven generation run is already active or being resumed."
                ),
            ))
            return

        # Bridge the asyncio.Event into a thread-safe boolean check the
        # synchronous orchestrator can poll between turns.
        def should_continue() -> bool:
            return not cancel_event.is_set()

        # ``POST /spec-driven/finish/{run_id}`` sets it; Phase 2 then hands off to Phase 3.
        finish_event = self._runtime.active_runs.finish_event(self.run_id)

        def should_finish() -> bool:
            return finish_event is not None and finish_event.is_set()

        target_generator = getattr(
            self.request, "target_generator_override", None
        )
        skip_deterministic_generator = getattr(
            self.request, "skip_deterministic_generator", False
        )
        if self._mode == "modify" and not self._seeded:
            # The approved incremental plan skipped Phase 1 because it expected
            # a reusable workspace. If that base expired, rebuild with normal
            # generator selection instead of forcing an unnecessarily costly
            # LLM-only run.
            skip_deterministic_generator = False

        settings = get_settings()
        # The tier switch can only take the shell away, never turn it on.
        shell_switched_off = settings.llm_enable_shell_tools and self._shell_switched_off
        if shell_switched_off:
            logger.warning("Run %s: the tier switch turned the shell off; the run starts without shell tools",
                           self.run_id)
            self._facts.warnings.append(SHELL_SWITCHED_OFF_WARNING)
        orchestrator = LLMOrchestrator(
            llm_client=client,
            **({"simple_llm": second_model} if second_model is not None else {}),
            domain_model=assembled.domain_model,
            gui_model=assembled.gui_model,
            agent_model=assembled.agent_model,
            agent_config=assembled.agent_config,
            # The user's OpenAI key, never one for another service or gateway.
            openai_api_key=(self.request.resolved_api_key()
                            if self.request.provider == "openai" and not self.request.base_url else None),
            object_model=assembled.object_model,
            state_machines=assembled.state_machines,
            quantum_circuit=assembled.quantum_circuit,
            bpmn_model=assembled.bpmn_model,
            nn_model=assembled.nn_model,
            assembly_issues=assembly_issues,
            gui_left_out=bool(getattr(assembled, "gui_left_out", None)),
            output_dir=self.temp_dir,
            max_cost_usd=self.request.max_cost_usd,
            max_runtime_seconds=self.request.max_runtime_seconds,
            max_turns=self.request.max_turns,
            on_progress=on_progress,
            on_tool_activity=on_tool_activity,
            on_text=on_text,
            on_phase_details=on_phase_details,
            on_findings=on_findings,
            on_checklist=on_checklist,
            use_streaming=True,
            should_continue=should_continue,
            should_finish=should_finish,
            # Carry through the assembled primary so the orchestrator
            # doesn't re-detect it. ``assembled.primary_kind`` already
            # honours the user's override (if any) courtesy of
            # assemble_models_from_project.
            primary_kind=assembled.primary_kind,
            # Stamped on the run log, the recipe and the checkpoint, which ship with the output.
            run_id=self.public_run_id,
            # Honour the deploy-wide feature flags. The orchestrator
            # defaults to both on; ops can disable per deploy via the
            # BESSER_LLM_ENABLE_* env vars without a code change.
            enable_tracing=settings.llm_enable_tracing,
            enable_checkpointing=settings.llm_enable_checkpointing,
            # The full record, kept server-side when the operator asks: the recipe the user gets is
            # size-bounded.
            run_evidence=run_evidence.for_run(self.run_id, secrets=self._secrets()),
            # Heavy per-project compilers (tsc / cargo / kotlinc) are
            # opt-in for the web deployment — they were the main driver
            # of the duration/cost regression on non-Python stacks.
            enable_toolchain_validation=settings.llm_enable_toolchain_validation,
            # Close the agent's feedback loop: when Phase 3 finds BLOCKER
            # issues (syntax errors, broken Dockerfile refs, dep conflicts)
            # run the bounded fix loop instead of shipping the broken app
            # as a green success. Bounded 3x5 turns with snapshot/rollback;
            # honours the run's cancel/cost/runtime budget per fix turn.
            auto_fix_issues=settings.llm_enable_auto_fix,
            # Disable the arbitrary-shell tools by default — they are
            # user-steerable RCE / secret-exfil on a shared BYOK host. OFF by
            # default (BESSER_LLM_ENABLE_SHELL_TOOLS). The agent keeps every
            # static tool; only arbitrary `run_command` is withheld.
            allow_shell_tools=settings.llm_enable_shell_tools and not shell_switched_off,
            per_write_diagnostics=settings.llm_per_write_diagnostics,
            enable_import_smoke_check=settings.llm_enable_import_smoke_check,
            enable_requirements_ledger=settings.llm_enable_requirements_ledger,
            # The modeling assistant's requirements, when the editor sent
            # them: the ledger is built from them instead of extracted again.
            stated_requirements=(
                [item.model_dump(mode="json", exclude_none=True) for item in self.request.requirements]
                if self.request.requirements is not None else None
            ),
            followup_states_nothing_new=self.request.followup_states_nothing_new,
            # Binding generator choice from an approved preview plan. A
            # bound None explicitly skips Phase 1; an unbound None auto-selects.
            target_generator=target_generator,
            target_generator_bound=(
                target_generator is not None or skip_deterministic_generator
            ),
            # The run's original project export (ProjectInput → JSON-safe
            # dict). Used ONLY by modify()'s model-sync step to slot an
            # updated ClassDiagram into the push export; ignored by
            # run()/resume(). model_dump(mode="json") keeps datetimes as
            # ISO strings so the push can re-validate it as a ProjectInput.
            source_project_export=self._source_project_export_dict(),
            previous_domain_model=self._previous_domain_model(),
            **self._architecture_options(on_architecture),
        )
        self._t_orchestrator = orchestrator

        # ---- 5b. A resume checks its checkpoint before any worker starts --
        # The resume route keeps the stored run as it was until this passes.
        if self._resume_run_id:
            refusal: Optional[ErrorEvent] = None
            try:
                checkpoint = await self._runtime.run_blocking(
                    orchestrator.check_resumable, self.request.instructions)
                if getattr(checkpoint, "modify", None) is not None:
                    # An edit goes on as one: its workspace still holds what the previous result left open.
                    self._seeded = True
                    self._facts.mode, self._facts.base_run_id = "modify", self.request.base_run_id
                    self._seed_open_items, self._seed_requirements = await self._runtime.run_blocking(
                        _recipe_ledgers, self.temp_dir)
            except (CheckpointMismatchError, EmptyInstructionsError) as exc:
                logger.warning("Run %s: resume refused: %s", self.run_id, exc)
                refusal = ErrorEvent(code="BAD_REQUEST", message=str(exc))
            except FileNotFoundError as exc:
                # An OS error names the file; the caller gets a fixed message, the log the path.
                logger.warning("Run %s: resume refused: %s", self.run_id, exc)
                refusal = ErrorEvent(code="BAD_REQUEST", message=_NO_READABLE_CHECKPOINT_MESSAGE)
            except Exception:
                logger.exception("Run %s: could not check the checkpoint to resume", self.run_id)
                refusal = ErrorEvent(code="INTERNAL", message="Internal server error")
            if refusal is not None:
                if self._reserved_cancel_event is None:
                    await self._runtime.active_runs.release(self.run_id, cancel_event)
                self._cleanup_temp_dir()
                yield self._sse(refusal)
                return
            self.resume_accepted = True
            try:
                yield self._sse(StepEvent(phase="select", message="Resuming from the saved checkpoint"))
            except BaseException:
                # Closed here, before the drain loop's own clean-up exists.
                if self._reserved_cancel_event is None:
                    await self._runtime.active_runs.release(self.run_id, cancel_event)
                raise

        # ---- 6. Spawn the worker + the cost emitter --------------------
        async def cost_emitter() -> None:
            while True:
                try:
                    await asyncio.sleep(get_settings().llm_cost_emitter_interval_seconds)
                except asyncio.CancelledError:
                    raise
                try:
                    _put_droppable(CostEvent(
                        **self._run_totals(),
                        servedModel=getattr(client.usage, "served_model", None),
                    ))
                except Exception:
                    logger.debug("Cost tick failed for run %s", self.run_id, exc_info=True)

        async def run_orchestrator() -> str:
            try:
                if self._resume_run_id:
                    entry = orchestrator.resume
                elif self._mode == "modify" and self._seeded:
                    # Seeded modify: edit the copied files in place.
                    # (A base-expired / failed-seed fallback left _seeded
                    # False and drops through to the from-scratch run().)
                    entry = orchestrator.modify
                else:
                    entry = orchestrator.run
                # Every line the worker thread logs names the run.
                return await self._runtime.run_blocking(
                    run_record.with_run_id(self.run_id, entry), self.request.instructions
                )
            finally:
                # Sentinel: tells the drain loop to stop waiting for
                # events. On a full queue no event is evicted for it: the
                # drain loop also stops when the worker task ends, and its
                # clean-up delivers what is still queued.
                try:
                    queue.put_nowait(None)
                except asyncio.QueueFull:
                    logger.info("Run %s: event queue full at the end; the drain "
                                "stops on the worker instead of the sentinel", self.run_id)
                except Exception:
                    logger.exception(
                        "Unexpected error enqueueing spec-driven sentinel"
                    )

        emitter_task = asyncio.create_task(cost_emitter(), name="spec-driven-cost-emitter")
        worker_task = asyncio.create_task(run_orchestrator(), name="spec-driven-worker")

        # Watch for client disconnect. When the browser closes the SSE
        # stream we flip the cancel_event so the orchestrator stops at
        # its next turn boundary instead of silently burning the user's
        # LLM budget. Polling at 1Hz is well under the cost of a single
        # LLM turn so we don't waste visible wallclock time.
        async def disconnect_watcher() -> None:
            if http_request is None:
                return
            try:
                while not cancel_event.is_set():
                    try:
                        disconnected = await http_request.is_disconnected()
                    except Exception:
                        # If the transport is in a weird state, stop
                        # watching rather than spamming exceptions.
                        return
                    if disconnected:
                        logger.info(
                            "spec-driven client disconnected, cancelling run %s",
                            self.run_id,
                        )
                        cancel_event.set()
                        return
                    await asyncio.sleep(1.0)
            except asyncio.CancelledError:
                raise

        disconnect_task = asyncio.create_task(
            disconnect_watcher(), name="spec-driven-disconnect-watcher",
        )

        # Hard runtime watchdog. The orchestrator checks its runtime cap
        # only at turn boundaries, so a hung provider call (bounded by
        # the SDK timeout but still minutes) or a runaway Phase 3 could
        # exceed the cap by a lot. After max_runtime + grace, flip the
        # cancel event so the worker stops at the next opportunity; the
        # terminal event is reported as TIMEOUT, not CANCELLED.
        watchdog_fired = {"value": False}

        async def runtime_watchdog() -> None:
            # Poll rather than a single sleep so we honour the orchestrator's
            # ADAPTED runtime cap: _apply_adaptive_budget() raises
            # ``orchestrator.max_runtime_seconds`` for from-scratch runs AFTER
            # Phase 1, which is after this task starts. Reading the request cap
            # up-front (the old behaviour) would kill a legitimately-longer
            # from-scratch run at the original limit. Fall back to the request
            # cap until/unless the orchestrator raises its own.
            grace_seconds = get_settings().llm_watchdog_grace_seconds
            try:
                while True:
                    await asyncio.sleep(min(10.0, grace_seconds))
                    if cancel_event.is_set():
                        return
                    effective_cap = getattr(
                        orchestrator, "max_runtime_seconds",
                        self.request.max_runtime_seconds,
                    )
                    elapsed = time.monotonic() - (self._started_at or time.monotonic())
                    if elapsed > effective_cap + grace_seconds:
                        break
            except asyncio.CancelledError:
                raise
            if not cancel_event.is_set():
                effective_cap = getattr(
                    orchestrator, "max_runtime_seconds",
                    self.request.max_runtime_seconds,
                )
                logger.warning(
                    "spec-driven watchdog fired for run %s (cap %ds + %ds grace)",
                    self.run_id,
                    effective_cap,
                    grace_seconds,
                )
                watchdog_fired["value"] = True
                cancel_event.set()

        watchdog_task = asyncio.create_task(
            runtime_watchdog(), name="spec-driven-runtime-watchdog",
        )

        # Every stop sets cancel_event: the cancel endpoint, a disconnect, the
        # abandonment timer, the watchdog. This ends the LLM call or command
        # running at that moment instead of waiting for it to return.
        async def cancel_relay() -> None:
            await cancel_event.wait()
            await asyncio.to_thread(orchestrator.deadline.cancel)

        relay_task = asyncio.create_task(cancel_relay(), name="spec-driven-cancel-relay")

        # ---- 7. Drain the queue, yielding events ----------------------
        worker_exception: Optional[BaseException] = None
        result_path: Optional[str] = None
        aborted = False

        try:
            while True:
                get_task = asyncio.create_task(queue.get())
                try:
                    done, _pending = await asyncio.wait(
                        {get_task, worker_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                except asyncio.CancelledError:
                    get_task.cancel()
                    raise

                if get_task in done:
                    event = get_task.result()
                    if event is None:
                        # Sentinel: worker put it after finishing.
                        break
                    yield self._sse(_with_drop_count(event))
                else:
                    # Worker finished (or crashed) without a sentinel.
                    # Cancel the pending get_task; suppress only the
                    # expected CancelledError, not every exception.
                    get_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await get_task
                    # What the worker queued before it ended still precedes
                    # its result (a full queue had no room for the sentinel).
                    while not queue.empty():
                        event = queue.get_nowait()
                        if event is not None:
                            yield self._sse(_with_drop_count(event))
                    break

            # ---- 8. Collect worker result or exception -----------------
            # Specific (typed) exceptions first, then the built-in
            # fallbacks for legacy raise sites. Order matters: the typed
            # classes subclass ValueError/RuntimeError.
            try:
                result_path = await worker_task
            except (CheckpointMismatchError, EmptyInstructionsError, UnreadableDiagramError) as exc:
                worker_exception = exc
                yield self._sse(ErrorEvent(code="BAD_REQUEST", message=str(exc)))
            except FileNotFoundError as exc:
                # An OS error names the file; the caller gets a fixed message, the log the path.
                logger.warning("Run %s: the worker could not find a file: %s", self.run_id, exc)
                worker_exception = exc
                yield self._sse(ErrorEvent(
                    code="BAD_REQUEST",
                    message=_NO_READABLE_CHECKPOINT_MESSAGE if self._resume_run_id else _WORKER_FILE_MISSING_MESSAGE,
                ))
            except InvalidApiKeyError as exc:
                # A key that answered earlier in the run and is refused now (expired, revoked, over a
                # gateway's limit) keeps what the run wrote. One refused from its first call is just a
                # wrong key, whatever Phase 1 generated, and a resumed run's workspace is kept anyway.
                answered = getattr(client.usage, "api_calls", 0) - getattr(client.usage, "second_model_calls", 0)
                if not self._resume_run_id and answered and self._wrote_output():
                    result_path = self.temp_dir
                    self._facts.late_error = run_record.PROVIDER_ERROR
                    self._late_internal_error = (
                        f"The model provider rejected the API key after generating files "
                        f"({str(exc)[:300]}), so the output may be incomplete."
                    )
                    # The key of a server-paid run is not the user's to change.
                    if getattr(client.usage, "billed_to_user", True):
                        self._late_internal_error += " Check the key or enter another one before the next run."
                else:
                    worker_exception = exc
                    yield self._sse(ErrorEvent(code="INVALID_KEY", message=str(exc)))
            except (UpstreamLLMError, RuntimeError) as exc:  # incl. legacy raises
                # A provider failure after files were written must not delete
                # the paid-for workspace: package it as INCOMPLETE instead.
                if self._wrote_output():
                    result_path = self.temp_dir
                    self._facts.late_error = run_record.PROVIDER_ERROR
                    self._late_internal_error = (
                        f"The model provider failed after generating files "
                        f"({str(exc)[:300]}), so the output may be incomplete."
                    )
                else:
                    worker_exception = exc
                    yield self._sse(ErrorEvent(code="UPSTREAM_LLM", message=str(exc)))
            except Exception as exc:
                logger.exception(
                    "Unexpected error in spec-driven worker %s", self.run_id
                )
                # A late internal error must not discard output the run already
                # produced — surface the (partial) app as an INCOMPLETE result
                # instead of a hard failure, so the user gets something usable.
                # Only when files were actually written; otherwise fail as before.
                if self._wrote_output():
                    result_path = self.temp_dir
                    self._facts.late_error = run_record.INTERNAL_ERROR
                    self._late_internal_error = (
                        "The run hit an internal error after generating files, "
                        "so the output may be incomplete."
                    )
                else:
                    worker_exception = exc
                    yield self._sse(ErrorEvent(
                        code="INTERNAL",
                        message="Internal server error",
                    ))
        except BaseException:
            # The stream was closed (GeneratorExit), cancelled or crashed:
            # yielding now would swallow that or raise "ignored GeneratorExit".
            aborted = True
            raise
        finally:
            # Nothing reads the queue from here on: a waiting worker stops waiting.
            consumer_gone.set()
            for helper in (emitter_task, disconnect_task, watchdog_task):
                await _stop_helper_task(helper, self.run_id)

            if not worker_task.done():
                # The stream ended before the worker did: stop it and wait, so
                # the run id and the slot are freed only once it has stopped.
                logger.warning("Run %s: stream ended before its worker; cancelling the worker", self.run_id)
                cancel_event.set()
                await asyncio.wait({worker_task})
            await _stop_helper_task(relay_task, self.run_id)
            if aborted and not worker_task.cancelled() and worker_task.exception() is not None:
                logger.warning("Run %s: worker failed after its stream ended: %r",
                               self.run_id, worker_task.exception())

            # A caller-supplied reservation is owned by the durable stream
            # adapter, which releases it only after packaging and the terminal
            # event have finished.  A directly-consumed runner still owns and
            # releases the reservation it created itself.
            if self._reserved_cancel_event is None:
                await self._runtime.active_runs.release(self.run_id, cancel_event)

            # Drain any events the emitter enqueued between the sentinel
            # being put and the task being cancelled. These are cost
            # ticks — not critical — but missing them can make the
            # final `cost` event stale by up to the emitter interval.
            while not aborted:
                try:
                    leftover = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if leftover is None:
                    continue
                yield self._sse(_with_drop_count(leftover))
            if drops["count"]:
                logger.warning("Run %s: %d text or cost event(s) dropped because the reader fell behind",
                               self.run_id, drops["count"])
            if not aborted and (drops["count"] > drops["reported"] or drops["lost"] > drops["lost_reported"]):
                yield self._sse(_with_drop_count(CostEvent(
                    **self._run_totals(), servedModel=getattr(client.usage, "served_model", None))))

            # Terminal events are mutually exclusive: CANCELLED (or
            # TIMEOUT when the watchdog fired) is emitted ONLY when the
            # cancellation actually interrupted the run. A run cancelled
            # at the very end that still produced output falls through
            # to the normal `done` path below — emitting both signals
            # contradicted the documented contract (CANCELLED is
            # terminal) and confused clients.
            if not aborted and cancel_event.is_set() and (worker_exception is not None or not result_path):
                if watchdog_fired["value"]:
                    yield self._sse(ErrorEvent(
                        code="TIMEOUT",
                        message=(
                            "Runtime cap exceeded — the run was stopped by "
                            "the server watchdog before completing."
                        ),
                    ))
                else:
                    yield self._sse(ErrorEvent(
                        code="CANCELLED",
                        message="Spec-driven generation cancelled by user request",
                    ))

        # ---- 9. Surface cost / runtime cap warnings -------------------
        if worker_exception is None and result_path:
            elapsed = time.monotonic() - (self._started_at or time.monotonic())
            try:
                final_cost = float(client.usage.estimated_cost)
            except Exception:
                final_cost = 0.0
            # Capture the end-of-run token total for the DoneEvent (shown on the
            # card as "N tokens used" — the LLM counterpart to a deterministic
            # run's "0 tokens").
            try:
                self._final_tokens = int(client.usage.total_tokens)
            except Exception:
                self._final_tokens = 0

            # Persist the run trace to a host-mounted dir (best-effort) so
            # the per-turn detail survives the temp-workspace sweep on
            # container recreate, so a later "what did this fix run actually
            # do" stays answerable. No-op unless BESSER_INCIDENT_LOG_DIR is
            # set, or this is a study run and BESSER_TELEMETRY_DIR is.
            try:
                from besser.spec_driven_agent.state.tracing import TRACE_FILENAME
                from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
                    incidents,
                )
                incidents.persist_run_trace(
                    self.run_id, os.path.join(result_path, TRACE_FILENAME),
                    study_run=self._is_study_run(),
                )
            except Exception:
                logger.debug(
                    "Trace persistence failed for run %s", self.run_id, exc_info=True,
                )

            # Emit a final cost snapshot so the client always sees the
            # exact end-of-run usage, not the last periodic tick.
            yield self._sse(
                _with_drop_count(CostEvent(
                    usd=_user_facing_cost(client.usage, final_cost),
                    turns=getattr(orchestrator, "total_turns", 0),
                    elapsedSeconds=round(elapsed, 2),
                    servedModel=getattr(client.usage, "served_model", None),
                ))
            )

            # A run that raised after Phase 3 began skipped the settlement at its exit.
            if (getattr(self, "_late_internal_error", None)
                    and getattr(orchestrator, "phase3_started_at", None) is not None):
                orchestrator.settle_open_setup()
            # How the run ended: the engine's one record of it, never its private state.
            outcome = self._t_outcome = orchestrator.run_outcome()
            # The watchdog stops a run the way a cancel does, but nobody cancelled it.
            stopped_by_watchdog = watchdog_fired["value"]
            stop_reason = "timeout" if stopped_by_watchdog and outcome.stop == "cancelled" else outcome.stop

            # Compare against the orchestrator's EFFECTIVE caps, which
            # _apply_adaptive_budget() may have raised for from-scratch runs.
            # Using the original request caps would emit a spurious
            # COST_CAP/TIMEOUT warning on a run that completed cleanly within
            # its (adapted) budget.
            effective_cost_cap = getattr(
                orchestrator, "max_cost_usd", self.request.max_cost_usd
            )
            effective_runtime_cap = getattr(
                orchestrator, "max_runtime_seconds", self.request.max_runtime_seconds
            )
            # Measured on the runner's TOTAL elapsed/spend (Phase 1+2+3+
            # packaging), not Phase 2 alone, and it must feed the `incomplete`
            # verdict below: a run whose Phase 2 finished cleanly but whose wall
            # clock blew the cap must not report `incomplete: False` while this
            # block tells the user "Output may be incomplete".
            _cap_breach: Optional[str] = None
            # Phase 2's pre-call cost fit stops on ``cost_cap`` before a request
            # could pass the cap, so that stop usually leaves the spend under it.
            if final_cost > effective_cost_cap or stop_reason == "cost_cap":
                if getattr(client.usage, "billed_to_user", True):
                    _spend = (
                        f"${final_cost:.4f} > ${effective_cost_cap}"
                        if final_cost > effective_cost_cap
                        else f"${final_cost:.4f} spent; the next step would pass "
                             f"${effective_cost_cap}"
                    )
                    _cap_breach = (
                        f"The run reached its cost cap ({_spend}) "
                        "and was stopped before it finished."
                    )
                    cap_message = (
                        f"Cost cap reached ({_spend}). "
                        "Output may be incomplete."
                    )
                else:
                    _cap_breach = (
                        "The run reached the free tier's per-run usage limit "
                        "and was stopped before it finished."
                    )
                    cap_message = (
                        "Free tier per-run usage limit reached. "
                        "Output may be incomplete."
                    )
                yield self._sse(ErrorEvent(code="COST_CAP", message=cap_message))
            if elapsed > effective_runtime_cap:
                _cap_breach = (
                    f"The run reached its {effective_runtime_cap}s time cap "
                    f"(took {elapsed:.0f}s) and was stopped before it finished."
                )
                yield self._sse(ErrorEvent(
                    code="TIMEOUT",
                    message=(
                        f"Runtime cap reached ({elapsed:.1f}s > "
                        f"{effective_runtime_cap}s). "
                        "Output may be incomplete."
                    ),
                ))

            # ---- 9b. Honest "incomplete" signal -----------------------
            # The orchestrator returns its output dir even when Phase 2
            # was cut short (a provider rate-limit, the turn cap, a late
            # cancellation). Without this the run would be reported as an
            # unqualified success even though requested changes never ran.
            # ``validation_required`` is the normal handoff into Phase 3 and
            # counts as a clean exit, as it does in the orchestrator.
            exited_cleanly = (
                outcome.phase2_clean
                or stop_reason == "validation_required"
            )

            # Blockers include requirements found missing, not only compile/startup
            # failures; a check that reached no conclusion is not confirmed, not a blocker.
            _final_issues = outcome.findings
            _unfixed_blockers = [
                getattr(i, "message", str(i)) for i in _final_issues if is_completion_issue(i)
            ]
            # (A dependency install left undone was rewritten at Phase 3 exit as checks that did not run.)
            # A check the server has switched off is counted apart: the same on every run there.
            _off_notes = sum(1 for i in _final_issues if is_configured_off(i))
            _not_confirmed = sum(1 for i in _final_issues
                                 if is_not_confirmed(i) and not is_configured_off(i)
                                 and getattr(i, "message", i) not in assembly_warnings)
            # Assembly warnings count even if the orchestrator dropped them.
            _unfixed_blockers = list(dict.fromkeys(_unfixed_blockers + assembly_warnings))
            _gaps = [run_record.as_gap(gap) for gap in outcome.gaps]

            _late_err = getattr(self, "_late_internal_error", None)
            # Set only on a fix/modify run whose reported failure could not be
            # confirmed fixed (already a promoted blocker above); replaces the
            # generic incomplete wording.
            _fix_msg = outcome.fix_target_message
            # "Incomplete" means a known defect that stops the app working.
            # Assembly warnings carry the unverified prefix yet are a known
            # loss (a diagram never reached the generator), so add them.
            _real_defects = unresolved_defects(_unfixed_blockers) + assembly_warnings
            incomplete = (
                (not exited_cleanly)
                or bool(_real_defects)
                or bool(_late_err)
                or bool(_cap_breach)
            )
            incomplete_reason_msg: Optional[str] = None
            if incomplete and exited_cleanly and _unfixed_blockers:
                if _fix_msg:
                    # Reported failure not confirmed fixed: the persisting
                    # finding may be structural (e.g. a create form still
                    # not wired). Preserve the target-specific explanation.
                    incomplete_reason_msg = _fix_msg
                    yield self._sse(ErrorEvent(
                        code="INCOMPLETE",
                        message=(
                            incomplete_reason_msg
                            + " The downloaded output may not fully resolve it."
                        ),
                    ))
                else:
                    # Phase 2 finished cleanly, but Phase 3 left unfixed blockers.
                    # A modify run names first a hard blocker its previous version did not have.
                    _regressions = outcome.seed_regressions
                    incomplete_reason_msg = (
                        f"The app was generated, but {len(_unfixed_blockers)} unresolved "
                        "implementation or verification issue(s) remain. "
                        "The generated app is not verified complete. "
                        + (f"New since the previous version, a regression: {user_sentence(_regressions[0])}"
                           if _regressions else f"First: {user_sentence(_unfixed_blockers[0])}")
                    )
                    yield self._sse(ErrorEvent(
                        code="INCOMPLETE",
                        message=(
                            incomplete_reason_msg
                            + " The download is available for inspection and further work."
                        ),
                    ))
            # A late error names the cause itself, below.
            if not exited_cleanly and not _late_err:
                api_err = outcome.api_error[:160]
                reason_text = {
                    "api_error": (
                        "The customization loop was cut short by a provider error"
                        + (f" ({api_err})" if api_err else "")
                        + " before all requested changes were applied."
                    ),
                    "max_turns": (
                        "The customization loop reached its step limit before "
                        "finishing every requested change."
                    ),
                    "output_limit": (
                        "The customization loop stopped because the model's replies "
                        "were cut off at its output limit too often"
                        + (f" ({api_err})" if api_err else "")
                        + " before all requested changes were applied."
                    ),
                    # The orchestrator's sentence names the window, the prefix and what to change.
                    "context_window": (
                        "The customization loop stopped before all requested changes were applied: "
                        + (outcome.detail
                           or "the next request does not fit the model's context window.")
                    ),
                    "stuck_edit_loop": (
                        "The customization loop stopped because repeated edits "
                        "to the same file were not landing, so it could not "
                        "finish every requested change."
                    ),
                    "validation_required": (
                        "The customization loop handed off to validation before "
                        "finishing every requested change."
                    ),
                    "cancelled": (
                        "The run was cancelled before the customization loop finished."
                    ),
                    "cost_cap": (
                        "The run hit its cost cap before finishing every requested change."
                        if getattr(client.usage, "billed_to_user", True) else
                        "The run reached the free tier's per-run usage limit "
                        "before finishing every requested change."
                    ),
                    "timeout": (
                        "The run hit its runtime cap before finishing every requested change."
                    ),
                }
                incomplete_reason_msg = reason_text.get(
                    stop_reason, "The customization loop did not finish cleanly."
                )
                # cost_cap / timeout already emit their own dedicated warning
                # above — avoid a duplicate. Warn here for the other reasons.
                if stop_reason not in ("cost_cap", "timeout"):
                    yield self._sse(ErrorEvent(
                        code="INCOMPLETE",
                        message=(
                            incomplete_reason_msg
                            + " The downloaded output may be incomplete; you can "
                            "run the generation again to finish the remaining changes."
                        ),
                    ))

            # A late internal error that still produced output (salvaged
            # above) is surfaced as an incomplete result, not a hard failure.
            if _cap_breach and incomplete_reason_msg is None:
                # No ErrorEvent here: the COST_CAP / TIMEOUT frame above already
                # told the client. This only supplies the reason the done event
                # was previously missing.
                incomplete_reason_msg = _cap_breach

            if _late_err:
                incomplete_reason_msg = _late_err
                yield self._sse(ErrorEvent(
                    code="INCOMPLETE",
                    message=_late_err + " You can run the generation again to continue.",
                ))

            self._trace_status = _run_status(exited_cleanly, stop_reason)
            # Phase 3 records a handoff whose checklist it found closed as completed; the stop detail stays.
            finished_early = bool(self._t_outcome) and self._t_outcome.detail == FINISH_NOW_DETAIL
            self._facts.stop(
                stop_reason="finished_early" if finished_early else stop_reason,
                cancelled=cancel_event.is_set() and not stopped_by_watchdog,
                work_left=stop_reason == "validation_required", cap_breach=bool(_cap_breach),
                timed_out=elapsed > effective_runtime_cap, incomplete=incomplete,
                blocker_count=len(_unfixed_blockers), not_confirmed=_not_confirmed, cost=final_cost,
                gaps=_gaps,
            )
            # A cancel can land after Phase 2 ended cleanly. It cut the run short only when Phase 3
            # saw it and stopped; then the reason says so before anything Phase 3 left.
            cancelled = self._facts.stopped_by == run_record.CANCELLED
            cut_by_cancel = (cancelled and exited_cleanly
                             and outcome.interrupted_cause is not None)
            self._cancel_cut_work = cut_by_cancel or (cancelled and not exited_cleanly) or (
                stopped_by_watchdog and (not exited_cleanly or outcome.interrupted_cause is not None))
            if cut_by_cancel:
                incomplete = True
                incomplete_reason_msg = " ".join(filter(None, (self._facts.stop_message, incomplete_reason_msg)))

            # ---- 10. Package the result and emit `done` ---------------
            try:
                done_event, entry = await self._runtime.run_blocking(
                    self._package_or_keep, result_path
                )
                done_event.incomplete = incomplete
                done_event.incompleteReason = incomplete_reason_msg
                done_event.cancelled = cancelled
                done_event.finishedEarly = self._facts.stopped_by == run_record.FINISHED_EARLY
                # A whole class of checks that left no evidence: reported as its own
                # state, never as incomplete (which is for a known defect).
                # A class the server has switched off is reported apart (``checksOff``): it is
                # the same on every run there, so it never makes a run read "not verified".
                _run_gaps = run_record.run_gaps(_gaps)
                unverified = bool(_run_gaps) and not incomplete
                done_event.unverified = unverified
                done_event.unverifiedReason = (run_record.not_verified_message(
                    _run_gaps, updated=self._facts.mode == "modify") if unverified else None)
                # A kind limit stays in checksOff too: the editor renders only checksOff so far.
                # Each class once: ``build`` can be off and also hold sources nothing here compiled.
                done_event.checksOff = list(dict.fromkeys(kind for kind, _, off in _gaps if off))
                done_event.notCheckable = run_record.not_checkable(_gaps)
                done_event.outcome = self._facts.outcome
                done_event.notConfirmedCount = _not_confirmed
                done_event.unresolvedBlockerCount = len(_unfixed_blockers)
                # Completed-with-blockers vs cut-short need different
                # client framing: a run whose loop finished but left
                # completion-blocking issues did NOT "stop early". Only set
                # when the loop exited cleanly — a genuinely cut-short
                # run keeps 0 so clients use their cut-short copy. On a run
                # that is not incomplete it keeps its legacy meaning for the
                # released editors, "could not be verified": the blockers plus
                # the findings not confirmed, and at least one per class of
                # checks that never ran.
                done_event.blockerCount = (
                    0 if not exited_cleanly or cut_by_cancel
                    else len(_unfixed_blockers) if incomplete
                    # A switched-off check's note counts here as it always has (no change for
                    # released editors); ``checksOff`` lets new editors say it quietly.
                    else len(_unfixed_blockers) + max(_not_confirmed + _off_notes,
                                                      len(_run_gaps) if unverified else 0)
                )
                # Best-effort authorship split (generator vs. LLM) over the
                # final tree — the headline telemetry metric. Never blocks the
                # done event.
                try:
                    done_event.fileSplit = self._compute_file_split(
                        orchestrator, result_path
                    )
                except Exception:
                    logger.debug(
                        "File split computation failed for run %s",
                        self.run_id, exc_info=True,
                    )
                # Carry any MODIFY model-sync delta so the GitHub push
                # writes buml/ from the UPDATED model rather than the stale
                # request export. None for generate/resume runs (and modify
                # runs whose instruction implied no new domain entities).
                entry.updated_project_export = outcome.updated_project_export
                done_event.architecture, entry.planned_diagram = (
                    self._handed_architecture
                    or await self._runtime.run_blocking(self._planned_architecture, outcome.architecture))
                await self._runtime.registry.put(self.run_id, entry)
                self._facts.archive_written = is_plain_file(
                    os.path.join(run_download_dir(entry.temp_dir), _DOWNLOAD_ARTIFACT_NAME),
                    root=run_download_dir(entry.temp_dir))
                self._packaged_workspace = entry.temp_dir
                if not self._facts.archive_written:
                    # The files are there to edit and to push; only the download is missing.
                    if not incomplete:
                        done_event.incomplete, done_event.unverified, done_event.unverifiedReason = True, False, None
                        done_event.blockerCount = 0 if not exited_cleanly else len(_unfixed_blockers)
                    done_event.incompleteReason = " ".join(filter(None, (incomplete_reason_msg, _NO_DOWNLOAD_MESSAGE)))
                    yield self._sse(ErrorEvent(code="INCOMPLETE", message=_NO_DOWNLOAD_MESSAGE))
                # Offered only once it is kept where every process serving the run can read it.
                if entry.updated_project_export is not None and is_plain_file(
                    os.path.join(run_download_dir(entry.temp_dir), _UPDATED_PROJECT_NAME),
                    root=run_download_dir(entry.temp_dir),
                ):
                    done_event.updatedModel = UpdatedModel(
                        url=f"/besser_api/spec-driven/download/{self.run_id}/model",
                        changes=_model_sync_changes(done_event.recipe or {}),
                    )
                yield self._sse(done_event)
            except _EmptyGenerationError as exc:
                # Raised inside _package_result when the orchestrator
                # returned but produced zero user files. Surfaced with
                # its real message (previously swallowed by the generic
                # packaging branch below).
                logger.error(
                    "Spec-driven worker %s produced no output files", self.run_id
                )
                yield self._sse(ErrorEvent(code="INTERNAL", message=str(exc)))
                self._cleanup_temp_dir()
            except Exception:
                logger.exception(
                    "Failed to package spec-driven generate output for run %s", self.run_id
                )
                yield self._sse(ErrorEvent(
                    code="INTERNAL",
                    message="Failed to package generated output",
                ))
                # Finished, paid work: kept for whoever runs the server until the temp cleanup, but not
                # registered, since the secret scrub may not have finished.
                self._drop_dependencies_of_kept_workspace()
        else:
            # Worker errored — temp dir is no longer useful.
            self._cleanup_temp_dir()

    # ------------------------------------------------------------------

    def _package_or_keep(self, result_path: str) -> tuple[DoneEvent, SmartRunEntry]:
        """``_package_result``; when it fails after the secret scrub, the result without a download."""
        try:
            return self._package_result(result_path)
        except _EmptyGenerationError:
            raise
        except Exception:
            if self._scrubbed_result is None or not _dir_has_user_output(result_path):
                raise
            logger.exception("Run %s: its download could not be made; its files are kept", self.run_id)
            event, entry = self._scrubbed_result
            with contextlib.suppress(OSError):
                os.remove(entry.file_path)  # an earlier attempt's, when this run was resumed
            return event, entry

    def _with_room(self, step: Callable[[], Any]) -> Any:
        """``step()``, once more when it fails, after freeing what the run installed and built."""
        try:
            return step()
        except Exception:
            logger.warning("Run %s: a packaging step failed; trying once more", self.run_id, exc_info=True)
            self._drop_dependencies_of_kept_workspace()
            return step()

    def _package_result(self, result_path: str) -> tuple[DoneEvent, SmartRunEntry]:
        """Walk the output dir, zip if needed, read the recipe.

        Returns a tuple of ``(DoneEvent, SmartRunEntry)`` so the caller
        can both yield the event downstream and register the entry in
        the download registry.
        """
        if self.temp_dir is None:
            raise RuntimeError("Runner has no temp_dir")

        # What the app wrote while the agent test-ran it is not output. The
        # orchestrator removes it before it writes the recipe; a run that
        # ended without one still holds it, so remove it here as well.
        runtime_files: dict = {}
        remove_runtime_files = getattr(self._t_orchestrator, "remove_app_runtime_files", None)
        if remove_runtime_files is not None:
            try:
                runtime_files = remove_runtime_files()
            except Exception:
                logger.exception("Removing the app's runtime files failed for run %s", self.run_id)

        # Every line that differs from the scaffold (or from the seed) was
        # written by the LLM; attribute it before the deterministic packaging
        # steps below change anything.
        records_unchanged = self._records_unchanged(result_path)
        attribution_ok = self._attribution_ok and records_unchanged and self._reconcile_attribution(
            result_path, agent_trace.ai_contributor(self._trace_model_id(), self.public_run_id),
        )
        self._attach_generator_model(result_path)

        # An LLM-authored React frontend (the class-diagram path, where no GUI
        # model means generate_web_app is never offered) ships without a vite
        # config, so JSX compiles with the classic runtime and the page is
        # blank on "React is not defined". Write the build configuration
        # deterministically before anything leaves the workspace — the same
        # tree feeds the download zip and the GitHub push.
        try:
            frontend_repairs = ensure_frontend_scaffold(
                result_path, app_name=self.request.project.name,
                previous_app_name=self._t_outcome.seed_app_name if self._t_outcome else "",
                own_readmes=getattr(self._t_orchestrator, "own_readmes", None),
                docker=getattr(self._t_orchestrator, "writes_docker", True))
            if frontend_repairs:
                logger.info(
                    "spec-driven run %s frontend scaffold repairs: %s",
                    self.run_id, "; ".join(frontend_repairs),
                )
                if attribution_ok:
                    attribution_ok = self._reconcile_attribution(
                        result_path, agent_trace.generator_contributor(
                            "frontend_scaffold_repair", get_besser_version()),
                    )
        except Exception:
            logger.exception(
                "Frontend scaffold repair failed for run %s", self.run_id
            )

        # The download is the primary deliverable and therefore a security
        # boundary of its own. Scrub before collecting files so a populated
        # .env is never registered as a single-file download or added to a zip.
        scrub = scrub_secret_files(
            result_path,
            excluded_names=_EXCLUDED_OUTPUT_DIRS,
            secrets=self.request.resolved_api_keys(),
            also=kept_files(result_path),
        )
        if scrub.findings:
            logger.warning(
                "spec-driven run %s scrubbed %d secret finding(s); removed=%s redacted=%s",
                self.run_id,
                scrub.findings,
                list(scrub.removed_files),
                list(scrub.redacted_files),
            )

        # This run's own record when its orchestrator wrote one; else the file, which is the
        # base run's when this run failed before writing its own.
        saved = getattr(self._t_orchestrator, "saved_recipe", None)
        if isinstance(saved, dict):
            recipe, rewritable = copy.deepcopy(saved), True
        else:
            recipe, rewritable = self._read_recipe(result_path)
            if rewritable:
                # Its top-level fields are those of the run that wrote it, the last in its history.
                history = recipe.get("history")
                last = history[-1] if isinstance(history, list) and history and isinstance(history[-1], dict) else {}
                recipe.setdefault("record_run_id", last.get("run_id"))
        recipe["secret_findings"] = scrub.findings
        # Where and what kind, never a value; the count above is kept for older readers.
        recipe["secret_findings_detail"] = {
            "count": scrub.findings, "removed_files": list(scrub.removed_files),
            "redacted_files": list(scrub.redacted_files), "kinds": list(scrub.kinds),
        }
        recipe.pop("large_folders_inherited", None)  # a seed's: this run's account has it only when there is one
        recipe.update(runtime_files)
        built = find_built_results(result_path)
        recipe.pop(BUILT_LEFT_OUT, None)
        if built.left_out:
            recipe[BUILT_LEFT_OUT] = list(built.left_out)

        # Agent Trace record (.agent-trace/<run id>.json): who wrote each line
        # of the delivered files. Built after the scrub, so a redacted line
        # is attributed to the redaction and the line numbers match the
        # files that ship; written once the run section exists, which it keeps.
        # Best-effort: never blocks the download.
        trace_record = self._build_agent_trace(result_path, recipe) if attribution_ok else None
        if trace_record is None and self._facts.attribution["status"] != "failed":
            self._attribution_failed("building the Agent Trace record failed")
        states: Optional[dict] = None
        try:
            states = verification_states(recipe, self.public_run_id if self.request.traceabilityEnabled else None,
                                         gaps=self._facts.not_verified)
            verification = _verification_report(states)
        except Exception:
            # Never block the download on the report. An empty report would
            # read as "nothing to verify", so say the report itself failed.
            logger.exception("Verification report failed for run %s", self.run_id)
            verification = VerificationReport(notVerified=[VerificationItem(
                kind="check", what="everything this run did",
                why="the run's verification report could not be built",
            )], counts=VerificationCounts(notVerified=1))
        usage = getattr(self._t_client, "usage", None)
        if callable(getattr(usage, "summary", None)):
            # This run's spend: a run that failed before writing its recipe leaves the seeded base's here.
            recipe["usage"] = usage.summary()
        # As the usage: this run's second model, never the seeded base's.
        second_model = getattr(self._t_orchestrator, "simple_llm", None)
        recipe.pop("simple_llm", None)
        if second_model is not None:
            recipe["simple_llm"] = second_model.record()
        recipe["run"] = run_record.run_section(
            self._facts, self._t_orchestrator, provider=self.request.provider,
            models=getattr(usage, "served_models", None) or [getattr(self._t_client, "model", None)],
            request_chars=len(self.request.instructions), request=self.request.instructions,
            diagrams=self._trace_diagrams, usage=usage,
            second=second_model,
        )
        recipe["run"]["excluded_from_delivery"] = _excluded_from_delivery(result_path)
        redact_recipe_models(recipe, self.request.provider)
        ai_share = self._write_agent_trace(result_path, trace_record, recipe) if trace_record else None
        if ai_share is None:
            # No record: drop the state too, so a GitHub push or a modify
            # seed never carries hashes taken before the scrub, or a state
            # that misses someone's lines. The next run starts as "unknown".
            agent_trace.discard_attribution(result_path)
            recipe["run"]["lines"] = self._facts.lines = None
            if self._facts.attribution["status"] != "failed":
                self._attribution_failed("writing the Agent Trace record failed")
            recipe["run"]["attribution"] = dict(self._facts.attribution)
        else:
            agent_trace.anchor_attribution(result_path, self.public_run_id)
        recipe["verification"] = verification.model_dump(mode="json")
        # Without the report's states nothing is known closed: the seed's ledger stays as it was.
        # An edit a cancel cut short checked nothing to the end, so it leaves both of its seed's ledgers as
        # they were. A cancel that came after every check ran changes nothing here.
        cancelled = self._seeded and self._cancel_cut_work
        recipe["open_items"] = (open_items_ledger({**states, "blockers": _unlisted_blockers(recipe)},
                                                  self._seed_open_items, self.public_run_id,
                                                  recipe.get("dropped_tasks") or ())
                                if states is not None and not cancelled else self._seed_open_items)
        if cancelled and self._seed_requirements is not None:
            recipe[CARRIED_REQUIREMENTS] = self._seed_requirements
        recipe["besser_version"] = get_besser_version()
        # The in-memory recipe missed the scrub of the files above: redact it here, the
        # last step before it is written, and keep the server's paths out of it.
        recipe, recipe_redactions = self._redacted_record(recipe, result_path)
        recipe["secret_findings_detail"]["recipe_redactions"] = recipe_redactions
        recipe_path = os.path.join(result_path, ".besser_recipe.json")
        if rewritable and is_plain_file(recipe_path, root=result_path):
            try:
                self._with_room(
                    lambda: write_atomic_plain(recipe_path, json.dumps(recipe, indent=2), root=result_path))
            except OSError:
                # The file still holds the text before the redaction, and a push or an edit would carry it.
                logger.warning("Run %s: its redacted recipe could not be written; the run goes without one",
                               self.run_id, exc_info=True)
                os.remove(recipe_path)

        # Nothing written from here on needs the scrub, so a failure no longer costs the run its files.
        event = DoneEvent(
            runId=self.run_id,
            downloadUrl=f"/besser_api/spec-driven/download/{self.run_id}",
            fileName=f"besser_smart_{self.public_run_id}.zip",
            isZip=True,
            recipe=recipe,
            tokensUsed=int(getattr(self, "_final_tokens", 0) or 0),
            verification=verification,
            aiShare=ai_share,
            **run_changes(recipe, self._unchanged_files),
        )
        entry = SmartRunEntry(
            file_path=os.path.join(run_download_dir(self.temp_dir), _DOWNLOAD_ARTIFACT_NAME),
            file_name=event.fileName,
            is_zip=True,
            temp_dir=self.temp_dir,
            created_at=time.time(),
            packaged=True,
        )
        self._scrubbed_result = (event, entry)

        # Rides in the zip and the GitHub push, but is not counted as a user
        # file, so a single-file run still downloads as that one file.
        provenance_path = self._with_room(lambda: write_generation_provenance(result_path, "spec_driven_agent", {
            "base_generator": recipe.get("generator_used"),
            "base_generator_id": recipe["run"].get("generator_id"),
            "generator_calls": "; ".join(
                f"{call['generator_id']} {json.dumps(call['options'], sort_keys=True)}"
                for call in recipe["run"].get("generators") or ()),
            "llm_model": recipe.get("llm_model"),
        }, run_summary_markdown(recipe, verification, self.request.resolved_api_keys(),
                                readme=os.path.isfile(os.path.join(result_path, "README.md")))))

        # The run's trace (a fragment of the project trace), from what the run
        # persisted; built after the scrub and the attribution, like the Agent
        # Trace record, and only when the project records traces (opt-in).
        # Best-effort: never blocks the download.
        event.trace = self._write_trace_model(result_path) if self.request.traceabilityEnabled else None

        # Collect every user file. Skips internal artefacts
        # (.besser_recipe.json etc.) AND build-output directories —
        # cargo/npm runs during the customise or validate phases would
        # otherwise put thousands of dependency files (target/,
        # node_modules/) into the download zip. Symlinks are dropped, never
        # read through (os.walk does not descend into linked dirs).
        user_files: list[str] = []
        trace_files: list[str] = []
        withheld = set(built.withheld)
        for root, dirs, files in os.walk(result_path):
            dirs[:] = [d for d in dirs if d not in _EXCLUDED_OUTPUT_DIRS]
            if os.path.relpath(root, result_path) == ".":
                # Agent Trace records ride in the zip (this run's and those
                # of earlier runs on the same app) but are not user files.
                trace_root = os.path.join(root, agent_trace.TRACE_DIRNAME)
                if agent_trace.TRACE_DIRNAME in dirs and is_plain_entry(trace_root):
                    trace_files = sorted(
                        os.path.join(trace_root, name)
                        for name in os.listdir(trace_root)
                        if name.endswith(".json")
                        and is_plain_entry(os.path.join(trace_root, name))
                    )
                dirs[:] = [d for d in dirs if d != agent_trace.TRACE_DIRNAME]
            for name in files:
                # The secret scrub skips these globs, so they must not ship.
                if name.startswith(".besser_") or _is_excluded_output_file(name):
                    continue
                path = os.path.join(root, name)
                rel = os.path.relpath(path, result_path).replace(os.sep, "/")
                if path != provenance_path and is_plain_entry(path) and rel not in withheld:
                    user_files.append(path)
        # What the app opens, and the project's own source, in a folder left out above.
        user_files += [path for rel in built.delivered
                       if is_plain_file(path := os.path.join(result_path, *rel.split("/")), root=result_path)]

        if not user_files:
            # Distinct from an LLM upstream failure — the orchestrator
            # returned successfully but produced no files. Raise a
            # ValueError so the caller maps it to INTERNAL (backend
            # issue) rather than UPSTREAM_LLM (provider issue).
            raise _EmptyGenerationError("Generation produced no output files")

        # Lightweight "what was generated" summary for the UI: file count and
        # the top-level entries (the first path component of each user file,
        # deduped) — e.g. app/, requirements.txt, Dockerfile. Capped at 12 so a
        # deep tree can't bloat the event.
        event.fileCount = len(user_files)
        event.topLevel = sorted({
            os.path.relpath(p, result_path).replace(os.sep, "/").split("/", 1)[0]
            for p in user_files
        })[:12]

        if len(user_files) == 1:
            single = user_files[0]
            event.fileName, event.isZip = os.path.basename(single), False
            return event, SmartRunEntry(
                file_path=single,
                file_name=event.fileName,
                is_zip=False,
                temp_dir=self.temp_dir,
                created_at=time.time(),
            )

        delivery = self._delivery_files(recipe)
        members: dict[str, str | bytes] = {}
        for path in user_files:
            arcname = os.path.relpath(path, result_path)
            if arcname.replace(os.sep, "/") not in delivery:  # a seed's model files are stale
                members[arcname] = path
        members.update(delivery)
        members[PROVENANCE_FILENAME] = provenance_path
        trace_model_path = os.path.join(result_path, TRACE_MODEL_FILENAME)
        if event.trace is not None and is_plain_entry(trace_model_path):
            members[TRACE_MODEL_FILENAME] = trace_model_path
        members.update((os.path.relpath(path, result_path), path) for path in trace_files)
        members.update((name, path) for name in CARRIED_RUN_FILES
                       if is_plain_entry(path := os.path.join(result_path, name)) and os.path.isfile(path))
        self._with_room(lambda: self._write_download_zip(entry.file_path, result_path, members))
        # Not in the ZIP (the user's download): kept beside it for a modify run seeded from it.
        source = os.path.join(result_path, GITHUB_SOURCE_FILENAME)
        download_dir = os.path.dirname(entry.file_path)
        try:
            if is_plain_file(source, root=result_path):
                copy_plain_file(source, os.path.join(download_dir, GITHUB_SOURCE_FILENAME),
                                root=result_path, dst_root=download_dir)
        except OSError as exc:
            logger.warning("Run %s: the GitHub source record was not kept beside the download, so an "
                           "edit seeded from the download loses its repository: %s", self.run_id, exc)
        return event, entry

    @staticmethod
    def _write_download_zip(zip_path: str, result_path: str, members: "dict[str, str | bytes]") -> None:
        """Write ``members`` (zip path -> the file's path, or its content) to ``zip_path``, in the download
        dir: outside the tree the run's shell can write. A failure leaves no part of it."""
        download_dir = os.path.dirname(zip_path)
        os.makedirs(download_dir, exist_ok=True)
        try:
            with open_plain_write(zip_path, "wb", root=download_dir) as handle, \
                    zipfile.ZipFile(handle, "w", zipfile.ZIP_DEFLATED) as zf:
                for arcname, member in members.items():
                    if isinstance(member, bytes):
                        zf.writestr(arcname, member)
                    else:
                        _zip_plain_file(zf, member, arcname, result_path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(zip_path)
            raise

    def _delivery_files(self, recipe: dict) -> dict[str, bytes]:
        """What a hand push of the download needs to keep the run's record, by zip path: the model the
        run built from, as a push writes it, a delivery marker and a commit message with the run's trailers."""
        files: dict[str, bytes] = {}
        try:
            updated = self._t_outcome.updated_project_export if self._t_outcome else None
            project = updated if isinstance(updated, dict) else self.request.project.model_dump(mode="json")
            files.update(repo_model.model_files({"project": project}))
        except Exception:
            logger.warning("Run %s: the download carries no model files", self.run_id, exc_info=True)
        files[DELIVERY_FILE] = json.dumps({
            "run_id": self.public_run_id, "delivered_as": "zip",
            "packaged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "besser_version": get_besser_version(),
        }, indent=2).encode("utf-8")
        files[COMMIT_MESSAGE_FILE] = repo_model.with_origin(
            run_record.RUN_COMMIT_MESSAGE, repo_model.ORIGIN_AGENT, run_record.commit_trailers(recipe, self.public_run_id),
        ).encode("utf-8")
        return files

    def _write_trace_model(self, result_path: str) -> Optional[dict]:
        """Build the run's trace, write it as ``TRACE_MODEL_FILENAME`` and return its JSON; None
        (and no file, not even a seed's) when it cannot be built."""
        path = os.path.join(result_path, TRACE_MODEL_FILENAME)
        with contextlib.suppress(OSError):
            os.remove(path)  # a seeded workspace holds the previous run's
        try:
            trace = build_run_trace_model(
                result_path,
                run_id=self.public_run_id,
                models=self._trace_models(),
                instructions=self.request.instructions,
                provider=self.request.provider,
                agent_version=get_besser_version(),
                actor_name=getattr(self.request, "actorName", None),
                status=self._trace_status,
                excluded=_EXCLUDED_OUTPUT_DIRS,
                max_stored_content_bytes=TRACE_MAX_STORED_CONTENT_BYTES,
                max_total_content_bytes=TRACE_MAX_TOTAL_CONTENT_BYTES,
            )
            if trace is None:
                return None
            data, _findings = redact_data(trace_buml_to_json(trace), self.request.resolved_api_keys())
            write_atomic_plain(path, json.dumps(data, ensure_ascii=False), root=result_path)
            return data
        except Exception:
            logger.exception("The trace of run %s could not be built", self.run_id)
            with contextlib.suppress(OSError):
                os.remove(path)
            return None

    def _trace_models(self) -> list[RunModel]:
        """The models the run read, as its trace records them (a diagram without an id cannot be
        referenced, so it is left out)."""
        models = []
        for read in self._trace_diagrams:
            if not read.diagram_id:
                logger.warning("Run %s read a %s diagram without an id; its trace leaves it out",
                               self.run_id, read.kind)
                continue
            try:
                model = input_model(read.model, read.diagram_id, read.title or None)
            except Exception:  # a model the trace cannot walk is still recorded by its diagram
                model = InputModel(ElementRef(read.diagram_id, type(read.model).__name__,
                                              read.title or read.diagram_id))
            models.append(RunModel(read.kind, model))
        return models

    def _trace_model_id(self) -> Optional[str]:
        """``provider/model`` of the model that served the run (after any switch)."""
        model = self._t_model_switched_to or self._llm_model or self.request.llm_model
        return agent_trace.normalize_model_id(self.request.provider, model)

    def _records_unchanged(self, result_path: str) -> bool:
        """False when a command changed the attribution records the harness sealed. A changed
        generator store is removed, so no later run merges against it."""
        changed = record_seal.changed_records(result_path)
        if GENERATOR_OUTPUT_FILENAME in changed:
            logger.warning("Run %s: %s was changed outside BESSER and is not delivered",
                           self.run_id, GENERATOR_OUTPUT_FILENAME)
            discard_generator_output(result_path)
            changed.remove(GENERATOR_OUTPUT_FILENAME)
        if not changed:
            return True
        logger.warning("Run %s: %s changed outside BESSER; the run ships no Agent Trace record",
                       self.run_id, ", ".join(changed))
        self._attribution_failed(f"a run record was changed outside BESSER: {', '.join(changed)}")
        return False

    def _reconcile_attribution(self, result_path: str, contributor: dict) -> bool:
        """Attribute changed lines to ``contributor``; False if attribution failed."""
        try:
            agent_trace.reconcile_workspace(result_path, contributor, _EXCLUDED_OUTPUT_DIRS)
            return True
        except Exception:
            logger.exception("Line attribution failed for run %s", self.run_id)
            self._attribution_failed("attributing the run's lines failed")
            return False

    def _attribution_failed(self, reason: str) -> None:
        """Record that the run ships no Agent Trace record, and why; the next run's lines start as unknown."""
        self._facts.attribution = {**self._facts.attribution, "status": "failed", "reason": reason}

    def _build_agent_trace(self, result_path: str, recipe: dict) -> Optional[tuple[dict, dict]]:
        """This run's Agent Trace record and its AI-written share, or None when attribution failed."""
        try:
            state = agent_trace.reconcile_workspace(
                result_path,
                agent_trace.generator_contributor(agent_trace.SECRET_REDACTION, get_besser_version()),
                _EXCLUDED_OUTPUT_DIRS,
            )
            before = agent_trace.load_start_state(result_path)
            creators = agent_trace.creators_from_output_files(recipe.get("output_files"))
            # What commands installed in the workspace is no line a model wrote, in this run or an earlier one.
            installed = getattr(self._t_orchestrator, "installed_folders", ())
            if installed:
                written = self._t_orchestrator.written_files
                for installed_state in (before, state):
                    installed_state.credit_installed(installed, written)
                state.save(result_path)
                prefixes = tuple(f"{folder}/" for folder in installed)
                creators = {path: agent_trace.PACKAGE_MANAGER if path.startswith(prefixes) and path not in written
                            else creator for path, creator in creators.items()}
            record = agent_trace.build_trace_record(
                result_path,
                state,
                run_id=self.public_run_id,
                besser_version=get_besser_version(),
                base_generator=recipe.get("generator_used"),
                model_id=self._trace_model_id(),
                excluded=_EXCLUDED_OUTPUT_DIRS,
                creators=creators,
                before=before,
            )
            share = agent_trace.ai_share(state, self.public_run_id)
            self._unchanged_files = {rel for rel, (hashes, _) in state.files.items()
                                     if rel in before.files and before.files[rel][0] == hashes}
            by_kind = record["metadata"][agent_trace.METADATA_KEY]["lines"]
            self._facts.lines = {"total": sum(by_kind.values()), **by_kind, "ai_this_run": share["aiLinesThisRun"]}
            churn = record["metadata"][agent_trace.METADATA_KEY]["churn"]
            # A binary or over-size file has no lines to diff: compare its bytes with the run's start.
            self._facts.changed_files = (churn["files_added"] + churn["files_deleted"] + churn["files_modified"]
                                         + agent_trace.unattributed_changes(result_path, before, state,
                                                                            _EXCLUDED_OUTPUT_DIRS))
            return record, share
        except Exception:
            logger.exception("Agent Trace record failed for run %s", self.run_id)
            return None

    def _redacted_record(self, value: Any, result_path: str) -> tuple[Any, int]:
        """``value`` as the run's records keep it: workspace paths relative, the user's key, the
        server's tokens and token-shaped values redacted. Not the .env name heuristic, which would
        rewrite request text such as ``PASSWORD_MIN_LENGTH=8``."""
        return redact_data(_without_workspace_paths(value, (result_path, self.temp_dir)), self._secrets(),
                           env_style=False)

    def _write_agent_trace(self, result_path: str, built: tuple[dict, dict], recipe: dict) -> Optional[dict]:
        """Write this run's Agent Trace record with its run section and usage, which only this
        file keeps once a later run rewrites the recipe; returns the AI-written share."""
        record, share = built
        copied, _ = self._redacted_record({"run": recipe.get("run"), "usage": recipe.get("usage")}, result_path)
        record["metadata"][agent_trace.METADATA_KEY].update(copied)
        try:
            path = agent_trace.write_trace_record(result_path, record, self.public_run_id)
        except Exception:
            logger.exception("Agent Trace record failed for run %s", self.run_id)
            return None
        share["tracePath"] = os.path.relpath(path, result_path).replace(os.sep, "/")
        return share

    def _read_recipe(self, result_path: str) -> tuple[dict, bool]:
        """The recipe on disk, and whether packaging may rewrite it.

        A file that cannot be read is kept as it is, so the record it holds is
        never replaced by the packaging annotations alone.
        """
        recipe_path = os.path.join(result_path, ".besser_recipe.json")
        # Not a plain file (absent, or a link the model planted): never read through.
        if not is_plain_file(recipe_path, root=result_path):
            return {}, False
        try:
            size = os.path.getsize(recipe_path)
        except OSError:
            return {}, False
        if size > MAX_RECIPE_BYTES:
            logger.warning(
                "Skipping .besser_recipe.json for run %s: size %d exceeds %d bytes; the file is kept unchanged",
                self.run_id, size, MAX_RECIPE_BYTES,
            )
            return {"warning": f"it is {size} bytes, over the {MAX_RECIPE_BYTES}-byte limit"}, False
        data = read_run_json(recipe_path, MAX_RECIPE_BYTES)
        if isinstance(data, dict):
            return data, True
        logger.warning("Ignoring unreadable .besser_recipe.json for run %s; the file is kept unchanged", self.run_id)
        return {"warning": "it is not a JSON object"}, False

    def _seed_source(self, base_entry: SmartRunEntry, base_dir: Optional[str]) -> dict:
        """What the run was seeded from, for its run section; a GitHub import names its commit."""
        imported = base_entry.file_name == GITHUB_SOURCE_FILENAME
        source = read_run_json(os.path.join(self.temp_dir, GITHUB_SOURCE_FILENAME)) if imported else None
        sha = source.get("commitSha") if isinstance(source, dict) else None
        return {"kind": "github" if imported else "workspace" if base_dir is not None else "download",
                "run_id": run_record.public_run_id(self._base_run_id),
                "commit_sha": sha if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{40}", sha) else None}

    def _seed_attribution(self) -> dict:
        """Seed the line attribution, crediting what the commits since the base run's push changed
        to their authors (a GitHub import lists them in the recipe), and say how it went."""
        recipe = read_run_json(os.path.join(self.temp_dir, RECIPE_FILENAME))
        recipe = recipe if isinstance(recipe, dict) else {}
        status = agent_trace.seed_attribution_status(
            self.temp_dir, _EXCLUDED_OUTPUT_DIRS, agent_trace.authors_from_commits(recipe.get(COMMITS_SINCE_RUN)))
        base_run = recipe.get("run") if isinstance(recipe.get("run"), dict) else {}
        base_attribution = base_run.get("attribution") if isinstance(base_run.get("attribution"), dict) else {}
        if status["status"] == "reset_unknown" and base_attribution.get("status") == "failed":
            base_id = base_run.get("run_id")
            if not (isinstance(base_id, str) and re.fullmatch(r"[0-9a-f]{32}", base_id)):
                base_id = None
            status.update(reason="the base run's attribution failed", previous_state_run_id=base_id)
        return status

    def _reset_temp_dir_after_failed_seed(self) -> None:
        """Wipe a partially-seeded temp dir and re-allocate a clean one.

        On a copytree failure the fresh workspace may hold a half-copied
        tree; editing that would be worse than starting over. Clear it and
        re-``mkdtemp`` so the from-scratch fallback starts clean. Sets
        ``self.temp_dir`` to None if re-allocation itself fails (the caller
        then surfaces INTERNAL and returns).
        """
        old = self.temp_dir
        if old and os.path.isdir(old):
            _remove_run_dir(old)
        try:
            self.temp_dir = tempfile.mkdtemp(
                prefix=f"{LLM_TEMP_DIR_PREFIX}{self.run_id}_",
                dir=_run_workspace_root(),
            )
        except OSError:
            logger.exception(
                "Failed to re-allocate workspace after seed failure for run %s",
                self.run_id,
            )
            self.temp_dir = None

    def _attach_generator_model(self, result_path: str) -> None:
        """Store the run's class diagram with the generator's stored output, so a later
        modify run can rebuild its merge base after a BESSER upgrade (#659)."""
        if not os.path.lexists(os.path.join(result_path, GENERATOR_OUTPUT_FILENAME)):
            return
        try:
            updated = self._t_outcome.updated_project_export if self._t_outcome else None
            diagram = generation_class_diagram(self.request.project, updated)
        except Exception:
            logger.warning("Run %s: its class diagram was not stored with the generator output",
                           self.run_id, exc_info=True)
            return
        if diagram is not None:
            attach_model(result_path, diagram)

    def _previous_domain_model(self) -> Optional[Any]:
        """The model the seed's stored generator output came from (a seeded modify run), or None."""
        if self._mode != "modify" or not self._seeded or self.temp_dir is None:
            return None
        # A resumed run locates its workspace from the request's run id: read only inside the run root.
        root = os.path.realpath(_run_workspace_root())
        workspace = os.path.realpath(self.temp_dir)
        if not workspace.startswith(os.path.join(root, "")):
            logger.warning("Run %s: its workspace is outside the run root, so the stored model is not read",
                           self.run_id)
            return None
        diagram = stored_model(workspace)
        if diagram is None:
            return None
        try:
            return class_diagram_model(diagram)
        except Exception:
            logger.warning("Run %s: the class diagram stored with the generator output does not convert, "
                           "so a BESSER upgrade cannot rebuild the merge base", self.run_id, exc_info=True)
            return None

    def _planned_diagram_in_project(self) -> tuple[Optional[Any], Optional[Any]]:
        """The diagram an earlier run planned in the request's project, and its model; (None, None)
        without one. One that does not convert is left alone: the run plans a new diagram."""
        diagrams = self.request.project.diagrams.get("ComponentDiagram") or []
        # A resume sent with the project as it is now may hold this run's own: that is no earlier plan.
        diagram = next((d for d in reversed(diagrams) if d.plannedBy and d.plannedBy != self.public_run_id
                        and d.id and d.model.get("nodes")), None)
        if diagram is None:
            return None, None
        try:
            return diagram, process_component_diagram({"title": diagram.title, "model": diagram.model})
        except Exception:
            logger.warning("Run %s: the project's planned architecture does not convert; planning a new one",
                           self.run_id, exc_info=True)
            return None, None

    def _architecture_options(self, on_architecture: Callable[[dict], None]) -> dict[str, Any]:
        """The orchestrator's architecture planning arguments; none when the option is off."""
        if not self.request.planArchitecture:
            return {}
        _, model = self._planned_diagram_in_project()
        return {"plan_architecture": True, "architecture": plan_of(model) if model is not None else None,
                "on_architecture": on_architecture}

    def _planned_architecture(self, record: Optional[dict]) -> tuple[Optional[PlannedArchitecture], Optional[dict]]:
        """What the events say of the run's plan (``RunOutcome.architecture``), and the Component
        diagram to keep for the editor. Never raises: a plan that gives no valid diagram reads as failed."""
        if record is None:
            return None, None
        try:
            plan = record["plan"]
            if plan is None:
                return PlannedArchitecture(status="failed"), None
            names = [component["name"] for component in plan["components"]]
            if record["status"] == "unchanged":
                return PlannedArchitecture(status="unchanged", components=names), None
            held, current = self._planned_diagram_in_project()
            try:
                model = self._planned_component_json(plan, current)
            except Exception:
                if held is None:
                    raise
                logger.warning("Run %s: the plan does not fit the project's planned diagram; handing over a new one",
                               self.run_id, exc_info=True)
                held, model = None, self._planned_component_json(plan, None)
            diagram, _findings = redact_data({
                # The same for a resumed run, whose editor may hold the diagram already.
                "id": held.id if held is not None else str(uuid.uuid5(uuid.NAMESPACE_OID, self.public_run_id)),
                "title": held.title if held is not None else DIAGRAM_TITLE,
                "model": model, "plannedBy": self.public_run_id,
            }, self._secrets())
        except Exception:
            logger.warning("Run %s: the planned architecture gives no valid Component diagram",
                           self.run_id, exc_info=True)
            return PlannedArchitecture(status="failed"), None
        return PlannedArchitecture(
            status="updated" if held is not None else "planned", components=names,
            url=f"/besser_api/spec-driven/download/{self.run_id}/architecture",
            diagramId=diagram["id"], plannedBy=self.public_run_id,
            replaces=held.plannedBy if held is not None else None,
        ), diagram

    @staticmethod
    def _planned_component_json(plan: dict, current: Optional[Any]) -> dict:
        """``plan`` as editor JSON, applied to ``current`` when given; raises unless it reads back."""
        model = component_object_to_json(component_model(plan, current))
        process_component_diagram({"title": DIAGRAM_TITLE, "model": model})
        return model

    def _source_project_export_dict(self) -> Optional[dict]:
        """JSON-safe dict of the request's project, for modify() model-sync.

        Best-effort: a serialisation failure returns ``None`` (model-sync
        simply won't be able to build an updated push export) rather than
        breaking the run.
        """
        try:
            return self.request.project.model_dump(mode="json")
        except Exception:
            logger.debug(
                "Failed to serialise project export for model-sync; "
                "modify() will skip the push-export update",
                exc_info=True,
            )
            return None

    # ------------------------------------------------------------------
    # Study telemetry (run_summary)
    # ------------------------------------------------------------------

    def _compute_file_split(self, orchestrator: Any, result_path: str) -> dict:
        """Three-way authorship split over the run's final output tree.

        Sources of truth:

        * ``orchestrator.executor._generator_files`` — workspace-relative
          paths written by the deterministic Phase-1 generator. On a modify
          run these are re-seeded from the previous run's
          ``.besser_recipe.json`` tags, so the split stays meaningful for
          incremental edits (with the caveat that the recipe tag is binary:
          a file the LLM modified in an EARLIER run counts as
          generator-untouched again unless this run touches it too).
        * ``orchestrator.tool_calls_log`` — successful ``write_file`` /
          ``modify_file`` calls mark the files the LLM edited THIS run.
        """
        executor = getattr(orchestrator, "executor", None)
        generator_files = set(getattr(executor, "_generator_files", None) or ())
        touched = telemetry.llm_touched_paths(
            getattr(orchestrator, "tool_calls_log", None)
        )
        return telemetry.compute_file_split(
            result_path, generator_files, touched, _EXCLUDED_OUTPUT_DIRS
        )

    def _note_validation_counts(self, status: str) -> None:
        """Capture the initial Phase-3 blocker count for the run summary.

        The orchestrator reports its first validation sweep through
        ``on_progress("validation", "N blockers / M total")``; only the
        first occurrence is kept — it is the "blockers found" number
        before any auto-fix rounds ran.
        """
        if self._t_blockers_found is not None:
            return
        try:
            match = re.search(r"(\d+)\s+blocker", status or "")
            if match:
                self._t_blockers_found = int(match.group(1))
        except Exception:
            logger.debug("Could not parse validation counts", exc_info=True)

    def _telemetry_observe_frame(self, frame: bytes) -> None:
        """Track the terminal-relevant SSE frames for the run summary."""
        try:
            header = frame.split(b"\n", 1)[0]
            if header not in (
                b"event: start", b"event: done",
                b"event: error", b"event: model_update",
            ):
                return
            data_line = next(
                (ln for ln in frame.split(b"\n") if ln.startswith(b"data:")),
                None,
            )
            if data_line is None:
                return
            payload = json.loads(data_line[5:].decode("utf-8"))
            event = payload.get("event")
            if event == "start":
                self._t_model_requested = payload.get("llmModel")
            elif event == "model_update":
                self._t_model_switched_to = payload.get("model")
            elif event == "done":
                self._t_done_payload = payload
            elif event == "error":
                self._t_last_error_code = (
                    payload.get("code") or self._t_last_error_code
                )
        except Exception:
            logger.debug("Telemetry frame observation failed", exc_info=True)

    def _record_run_summary(self) -> None:
        """Record one ``run_summary`` telemetry event for this run.

        Called exactly once when the SSE stream ends, for successful AND
        failed runs. Best-effort throughout: any exception is swallowed
        and logged at debug — telemetry can never affect a run.
        """
        if self._summary_recorded:
            return
        self._summary_recorded = True
        try:
            done = self._t_done_payload
            if done is not None:
                # "success" is a completed run only; the record's other finished outcomes are their own
                # values. A cancel is stored as cancelled (run_manager), so it is recorded as one too.
                outcome = ("cancelled" if done.get("cancelled")
                           else "incomplete" if done.get("incomplete")
                           else done.get("outcome") if done.get("outcome") in run_record.FINISHED_UNCLEAN
                           else "success")
            elif self._t_last_error_code:
                outcome = f"failed:{self._t_last_error_code}"
            elif self._t_stream_aborted:
                outcome = f"failed:{self._t_stream_aborted}"
            else:
                outcome = "failed:UNKNOWN"

            orchestrator = self._t_orchestrator
            client = self._t_client
            elapsed = (
                time.monotonic() - self._started_at
                if self._started_at is not None else 0.0
            )

            tokens = 0
            cost = 0.0
            served_model = None
            # Cache breakdown: `tokens` (total) re-counts the context we re-send
            # each turn, so on a caching provider most of it is a cheap cache
            # read, not fresh compute. Recording the split lets the report show
            # the real cache hit rate instead of leaving the big total unexplained.
            input_tokens = 0
            output_tokens = 0
            cache_read_tokens = 0
            if client is not None:
                usage = getattr(client, "usage", None)
                try:
                    tokens = int(usage.total_tokens)
                except Exception:
                    tokens = 0
                try:
                    cost = round(float(usage.estimated_cost), 4)
                except Exception:
                    cost = 0.0
                try:
                    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                except Exception:
                    input_tokens = 0
                try:
                    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
                except Exception:
                    output_tokens = 0
                try:
                    cache_read_tokens = int(getattr(usage, "cache_read_tokens", 0) or 0)
                except Exception:
                    cache_read_tokens = 0
                served_model = getattr(usage, "served_model", None)

            model_requested = (
                self._t_model_requested or self.request.llm_model or ""
            )
            model_final = (
                self._t_model_switched_to or served_model or model_requested
            )

            turns = 0
            blockers_remaining: Optional[int] = None
            not_confirmed: Optional[int] = None
            if orchestrator is not None:
                turns = int(getattr(orchestrator, "total_turns", 0) or 0)
                try:
                    issues = (self._t_outcome or orchestrator.run_outcome()).findings
                    blockers_remaining = sum(1 for issue in issues if is_completion_issue(issue))
                    not_confirmed = sum(1 for issue in issues
                                        if is_not_confirmed(issue) and not is_configured_off(issue))
                except Exception:
                    blockers_remaining = None

            # Prefer the split already computed for the done event (same
            # walk, guaranteed consistent); recompute only when missing.
            file_split = (done or {}).get("fileSplit")
            if (
                not isinstance(file_split, dict)
                and done is not None
                and orchestrator is not None
                and self.temp_dir
                and os.path.isdir(self.temp_dir)
            ):
                file_split = self._compute_file_split(orchestrator, self.temp_dir)
            if not isinstance(file_split, dict):
                file_split = telemetry.compute_file_split(
                    "", None, None, _EXCLUDED_OUTPUT_DIRS
                )

            payload = {
                "run_id": self.run_id,
                "mode": "resume" if self._resume_run_id else self._mode,
                "provider": self.request.provider,
                "model_requested": model_requested,
                "model_final": model_final,
                "model_switched": bool(self._t_model_switched_to),
                "duration_seconds": round(elapsed, 1),
                "turns": turns,
                "tokens": tokens,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_tokens": cache_read_tokens,
                "estimated_cost_usd": cost,
                "files_produced": int((done or {}).get("fileCount") or 0),
                "blockers_found": self._t_blockers_found,
                "blockers_remaining": blockers_remaining,
                "not_confirmed": not_confirmed,
                "not_verified": bool((done or {}).get("unverified")),
                "checks_off": list((done or {}).get("checksOff") or []),
                "not_checkable": (done or {}).get("notCheckable"),
                "outcome": outcome,
                "file_split": file_split,
            }
            telemetry.record_event(
                self._telemetry_session,
                self._telemetry_participant,
                "run_summary",
                payload,
            )
        except Exception:
            logger.debug(
                "Failed to record run summary telemetry for run %s",
                self.run_id, exc_info=True,
            )

    def _wrote_output(self) -> bool:
        """This run left user files of its own: an edit has its seed's from the start."""
        return _dir_has_user_output(self.temp_dir) and (
            self._seed_stamps is None or _file_stamps(self.temp_dir) != self._seed_stamps)

    def _cleanup_temp_dir(self) -> None:
        """Delete this run's workspace after a failure, unless it can be resumed."""
        if self._resume_run_id:
            # The workspace is the interrupted attempt's: its files, checkpoint
            # and download outlive a failed resume, so the user can retry with
            # the right input. The 24 h temp cleanup removes it.
            logger.warning("Run %s: resume failed; keeping its workspace for another resume", self.run_id)
            if self.resume_accepted:
                # Refused before that, the attempt installed nothing: the workspace and
                # its checkpoint stay byte for byte as the previous attempt left them.
                self._drop_dependencies_of_kept_workspace()
            return
        from besser.spec_driven_agent.state.checkpoint import CHECKPOINT_FILENAME

        if self.temp_dir and os.path.isfile(os.path.join(self.temp_dir, CHECKPOINT_FILENAME)):
            # A checkpoint makes the run resumable, and an abandoned run has
            # already told its client so (``resumeAvailable``).
            logger.warning("Run %s failed after a checkpoint; keeping its workspace for resume", self.run_id)
            self._drop_dependencies_of_kept_workspace()
            return
        if self.temp_dir and os.path.isdir(self.temp_dir):
            try:
                _remove_run_dir(self.temp_dir)
            except Exception:
                logger.exception(
                    "Failed to clean up temp dir for run %s", self.run_id
                )
        self.temp_dir = None

    def _drop_dependencies_of_kept_workspace(self) -> None:
        """Keep a failed run's files for a resume, but not what it installed and built.

        Failed runs are not in the registry, so ``release_disk`` never reaches them
        and the 24 h temp cleanup is all that would remove them; a resume installs
        the dependencies again (``mark_dependencies_removed``).
        """
        from besser.spec_driven_agent.state.checkpoint import mark_dependencies_removed

        if not (self.temp_dir and os.path.isdir(self.temp_dir)):
            return
        try:
            drop_installed_dependencies(self.temp_dir)
            mark_dependencies_removed(self.temp_dir)
        except OSError:
            logger.warning("Run %s: its installed dependencies could not be removed", self.run_id, exc_info=True)
