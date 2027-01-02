"""
LLM generation orchestrator -- three-phase architecture.

Phase 1 (deterministic, no LLM):
  - Select the best generator based on available models
  - Run the generator
  - Inventory the output (what files, what they contain)
  - Analyze what the user asked for vs what was generated (gap analysis)

Phase 2 (LLM, scoped tasks):
  - Give the LLM a focused task list based on the gap analysis
  - The LLM only writes what's missing (auth, config, Docker, README)
  - Parallel tool execution when multiple independent calls are made

Phase 3 (validation & fix):
  - Validate source, startup, data entry, workflows and requirement evidence
  - Repair and recheck within the remaining turn/cost/runtime budgets
  - Preserve unresolved findings as incomplete, never verified completion
"""

import contextlib
import contextvars
import copy
import functools
import hashlib
import json
import logging
import os
import posixpath
import re as _re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from besser.BUML.metamodel.structural import DomainModel
from besser.spec_driven_agent.agent.compaction import (
    COMPACT_RESERVE_TOKENS,
    # Re-exported on purpose: callers and tests import the threshold from
    # here as well as from compaction, and assert the two agree so the
    # orchestrator's budget cannot drift from the compactor's.
    COMPACT_TOKEN_THRESHOLD,  # noqa: F401
    MIN_OUTPUT_TOKENS,
    _estimate_tokens,
    _fit_margin,
    effective_threshold,
    estimate_prefix_tokens,
    fitted_output,
    maybe_compact,
    output_reserve,
    served_window,
    _summarize_messages,
)
from besser.spec_driven_agent.model_serializer import serialize_domain_model, to_prompt_json
from besser.spec_driven_agent.planning.model_change import gone_elements, model_summary
from besser.spec_driven_agent.planning.model_rules import (
    RENAMED,
    converted_rule_fingerprints,
    is_dropped_by_model_change,
)
from besser.spec_driven_agent.planning.user_request import user_request
from besser.spec_driven_agent.run_recap import request_text
from besser.spec_driven_agent.outcome import RunOutcome, StopReason
from besser.spec_driven_agent.planning.specification import validate_specification
from besser.spec_driven_agent.agent.history_eviction import (
    evict_superseded_file_bodies,
    eviction_enabled,
    files_shown_whole,
    unseen_after_eviction,
    without_thinking_blocks,
)
from besser.spec_driven_agent.validation.frontend_contract import (
    _method_button_source_issues as _method_button_source_issues,
    collect_frontend_contract_issues,
)
from besser.spec_driven_agent.agent.design_system import design_system_section
from besser.spec_driven_agent.planning import architecture as _architecture_planning
from besser.spec_driven_agent.planning import requirements_ledger as _requirements_ledger
from besser.spec_driven_agent.repair.dependency_pins import declare_form_package, pin_requirements_file
from besser.spec_driven_agent.repair.scaffold_repair import (
    _DEFAULT_BACKEND_REQUIREMENTS as _DEFAULT_BACKEND_REQUIREMENTS,
    _IMPORT_TO_REQUIREMENT as _IMPORT_TO_REQUIREMENT,
    _ensure_requirements_txt,
    _is_dockerfile,
    besser_readmes,
    _npm_lockfile_is_stale,
    _project_can_run_npm_ci,
    _project_has_npm_lockfile,
    _strip_missing_lockfile_copy,
    ensure_frontend_scaffold,
    rewritten_build_scripts,
)
from besser.spec_driven_agent.state.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    _SNAPSHOT_DIR,
    Checkpoint,
    compute_fingerprint,
    delete_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from besser.spec_driven_agent.errors import (
    CheckpointMismatchError,
    ContextBudgetExceeded,
    ContextWindowExceeded,
    DeadlineReached,
    EmptyInstructionsError,
    InvalidApiKeyError,
    UnreadableDiagramError,
)
from besser.spec_driven_agent.planning.gap_analyzer import (
    _note_derived_enum_initial_state, _placement_advice, analyze_gaps_via_llm, derived_attribute_tasks,
    derived_attributes, task_paths,
)
from besser.spec_driven_agent.planning.action_inventory import (
    collect_action_endpoints, action_gap_tasks, action_implementation_issues, merge_action_tasks,
)
from besser.spec_driven_agent.providers.text_tool_calls import (
    MarkupStreamFilter, without_tool_call_markup, written_tool_call,
)
from besser.spec_driven_agent.providers.llm_client import (
    ClaudeLLMClient,
    FROM_SCRATCH_MAX_TOKENS,
    _is_quota_exhausted,
)
from besser.spec_driven_agent.agent.prompt_builder import (
    build_scaffold_snapshot,
    build_system_prompt,
    build_inventory,
    build_endpoint_manifest,
    enforced_invariants,
    links_skip_listeners,
    mutation_coverage_applies,
    prompt_sections,
    tool_chars,
    ROUTER_TEMPLATE_GENERATORS,
)
from besser.spec_driven_agent.planning.agent_wiring import (
    AGENT_DOMAIN_TASK, agent_data_requirement, agent_left_out_note, gui_uses_agent,
)
from besser.spec_driven_agent.planning.requested_routes import requested_route_tasks
from besser.spec_driven_agent.planning.generator_keywords import (
    default_generator,
    keyword_generator,
)
from besser.spec_driven_agent.planning.target import (
    BACKEND,
    CREATE_TOOL_PROPERTIES,
    MODIFY_STACK_PROPERTIES,
    MODIFY_TOOL_PROPERTIES,
    OTHER,
    entity_requirements,
    STACK_RULES,
    STACK_TOOL_PROPERTIES,
    TARGET_RULES,
    TARGET_TOOL_PROPERTIES,
    WEB_APP,
    Routing,
    Target,
    answer_text,
    gains_first_ui,
    json_object_in,
)
from besser.spec_driven_agent.planning.stack_metadata import (
    effective_rivals,
    routed_frontend_framework,
)
from besser.spec_driven_agent.agent.runbook import (
    find_backend,
    LARGE_FOLDER_FILES,
    RuntimeFileRemoval,
    app_runtime_files,
    large_folders_from_commands,
    remove_app_runtime_files,
    reached_new_files,
    remove_run_folder_bound_files,
    unreferenced_new_files,
)
from besser.spec_driven_agent.agent.tool_executor import (
    HARNESS_CAUSE,
    ToolExecutor,
    clip_bulk_body,
    ends_shell_session,
)
from besser.spec_driven_agent.agent.tools import (
    GENERATOR_TOOLS,
    _SHELL_TOOLS,
    dumps_for_model,
    parse_tool_result,
    tool_result_text,
)
from besser.spec_driven_agent.execution.deadline import CostCapReached, Deadline, fit_max_tokens, under_deadline
from besser.spec_driven_agent.execution.process import _safe_subprocess_env, timeout_cause
from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable, run_confined
from besser.spec_driven_agent.validation.docker_context import (
    compose_build_contexts,
    dockerfile_copy_issues,
    missing_copy_manifests,
)
from besser.spec_driven_agent.validation.acceptance import draws_screens
from besser.spec_driven_agent.validation.frontend_build import install_markers, is_web_app_manifest
from besser.spec_driven_agent.validation.model_conformance import (
    links_drawn_otherwise,
    model_drift,
    model_elements_not_in_code,
)
from besser.spec_driven_agent.validation.python_imports import (
    _declared_dependency_roots as _declared_dependency_roots,
    _import_smoke_issues,
    _import_time_server_starts,
    _unresolvable_local_imports,
)
from besser.spec_driven_agent.validation.sign_in import collect_sign_in_issues
from besser.spec_driven_agent.validation.toolchain import (
    _collapse_repeated_names,
    PYTHON_CONTRACT_REPEATED_NAME_RE,
    _collect_cargo_issues,
    _collect_go_issues,
    _collect_javac_issues,
    _collect_kotlinc_issues,
    _collect_ruff_issues,
    _collect_uncompiled_source_issues,
    drop_duplicate_python_findings,
    format_python_files,
    _collect_tsc_issues,
    _demote_tsc_without_deps,
    _is_real_undefined_name,
    _llm_edited_paths,
    _ruff_line_path,
    _tsc_project_arg,
    _RUFF_MAX_REPORTED as _RUFF_MAX_REPORTED,
    _TSC_PROBE_NAME,
    JAVAC_DEPENDENCIES_UNSEEN,
)
from besser.utilities.provenance import get_besser_version
from besser.utilities.secret_redaction import redact_trace_text
from besser.utilities.workspace_fs import open_plain, open_plain_write, walk_plain
# Preserve established imports while lower-level consumers use these leaves.
from besser.spec_driven_agent.state.built_results import find_built_results, not_delivered_issues
from besser.spec_driven_agent.validation.constructibility import CONSTRUCTED
from besser.spec_driven_agent.validation.issues import (
    DIAGRAM_LINK,
    JUDGMENT_DEFERRED,
    MODEL_CONTRACT_UNCONFIRMED,
    PHASE3_SKIPPED,
    REQUIREMENTS_NOT_EXTRACTED,
    ValidationIssue,
    _check_did_not_run,
    _classify_issue,
    _hard_blockers,
    dependency_check_issue,
    hidden_families,
    is_completion_issue,
    is_not_confirmed,
    keeps_checkpoint,
    uncompiled_language,
    RUNTIME_CHECK_UNVERIFIED,
    RECORDS_NOT_CHECKABLE,
    RUNTIME_NOT_CHECKABLE,
    RUNTIME_NOT_RUNNABLE,
    RUNTIME_DEPENDENCIES_NOT_INSTALLED,
    RUNTIME_DEPENDENCIES_NO_SANDBOX,
    required_check_unverified,
    DEPENDENCIES_NOT_INSTALLED,
    dependencies_not_installed,
    dependency_setup_not_run,
    required_dependency_setup as required_dependency_setup,
    runtime_check_unverified,
    runtime_note_unverified,
    _RUFF_BLOCKER_CODES as _RUFF_BLOCKER_CODES,
    _RUFF_LINE_RE as _RUFF_LINE_RE,
)
from besser.spec_driven_agent.validation.python_source import (
    _create_schema_router_mismatches,
    _python_files,
    python_syntax_error,
    walk_app_tree,
    _CREATE_MODEL_RE as _CREATE_MODEL_RE,
    _CREATE_FIELD_RE as _CREATE_FIELD_RE,
    _ROUTER_READ_RE as _ROUTER_READ_RE,
)
from besser.spec_driven_agent.state.agent_trace import (
    harness_writes, load_start_state, record_generated_files, split_installed,
)
from besser.spec_driven_agent.state.api_workflows import save_workflows as save_api_workflows
from besser.spec_driven_agent.state.project_files import (
    kept_files,
    record_project_files,
    shell_written_paths,
    walk_project,
    written_by_earlier_runs,
)
from besser.spec_driven_agent.state.recipe_size import bounded_recipe
from besser.spec_driven_agent.state.trace_model import generator_output_record
from besser.spec_driven_agent.state.tracing import (
    EVENT_CHECKPOINT,
    EVENT_COMPACTION,
    EVENT_ERROR,
    EVENT_COST_UPDATE,
    EVENT_EVICTION,
    EVENT_PROMPT_PREFIX,
    EVENT_GENERATOR_OUTPUT,
    EVENT_LLM_CALL,
    EVENT_PHASE_ENTER,
    EVENT_PHASE_EXIT,
    EVENT_REQUIREMENT_CITED,
    EVENT_REQUIREMENTS,
    EVENT_RUN_END,
    EVENT_RUN_START,
    EVENT_SNAPSHOT,
    EVENT_TARGET,
    EVENT_TEXT_TOOL_CALL,
    EVENT_TOOL_CALL,
    EVENT_TURN_END,
    EVENT_TURN_START,
    EVENT_VALIDATION_ISSUE,
    TRACE_FILENAME,
    NullTraceWriter,
    TraceWriter,
)

logger = logging.getLogger(__name__)

# The findings that say no requirement verdict exists for the delivered tree
# (``verification_gaps``, and the judge's deferral). The first is phase3_repair's: Phase 3
# did not run at all.
_PHASE3_SKIPPED = PHASE3_SKIPPED
_REQUIREMENTS_NOT_CHECKED = "requirement unverified: not checked,"
_REQUIREMENTS_NOT_EXTRACTED = REQUIREMENTS_NOT_EXTRACTED
_REQUIREMENTS_JUDGE_FAILED = "validation unverified: the requirements judge did not run"
_REQUIREMENTS_NO_VERDICT = (_PHASE3_SKIPPED, _REQUIREMENTS_NOT_CHECKED, _REQUIREMENTS_NOT_EXTRACTED,
                            _REQUIREMENTS_JUDGE_FAILED, JUDGMENT_DEFERRED)


def _stopped_by(text: str) -> str:
    """Which limit stopped a check, as a fixed phrase: the run record never holds a finding's text."""
    lower = text.lower()
    if "cancel" in lower:
        return "the run was cancelled"
    if "quota" in lower:
        return "the model provider's quota ran out"
    if "cost" in lower:
        return "the cost limit was reached"
    if "time" in lower:
        return "too little time was left"
    return "it was stopped before it finished"


from besser.spec_driven_agent.pipeline.constants import (  # noqa: F401
    EXCLUDED_OUTPUT_NAMES,
    FINISH_NOW_DETAIL,
    PROVIDER_WINDOW_REFUSAL,
    WORKSPACE_SKIP_DIRS,
    TOOL_INPUTS_FILENAME,
    _LOG_VALUE_BUDGET,
    _WRITE_TOOLS_ON_RECORD,
    _APPLICATION_OUTPUT_DIRS,
    _APPLICATION_PRIMARY_TOOLS,
    _EDIT_STREAK_TOOLS,
    _EDIT_TOOLS,
    _MAX_PARALLEL_WORKERS,
    _MAX_TOOLCHAIN_FIX_ITERATIONS,
    _CALLS_PER_TURN,
    _PHASE3_BUDGET_SHARE,
    _PHASE3_FIX_CALLS,
    _READONLY_TOOLS,
    _RECIPE_EXCLUDED_DIRS,
    _REDUNDANT_GENERATOR_TOOLS_BY_PRIMARY,
    _REVISION_HASH_CAP,
    _REVISION_IGNORED_DIRS,
    _REVISION_IGNORED_SUFFIXES,
    _REVISION_PATH_ONLY_SUFFIXES,
    _REVISION_PROJECT_OUTPUT_DIRS,
    _ROLLBACK_DISCARD_DIR,
    _ROLLBACK_PRESERVED,
    _RUNTIME_FAILED,
    _RUNTIME_FAILURE_PREFIXES,
    _RUNTIME_FATAL_SOURCE_PREFIXES,
    _RUNTIME_OBSERVED_FAILURE_PREFIXES,
    _RUNTIME_OK,
    _RUNTIME_UNVERIFIED,
    _RUNTIME_UNVERIFIED_PREFIXES,
    _SCAFFOLD_INSTALL_TIMEOUT_SECONDS,
    _SNAPSHOT_IGNORED_DIRS,
    _SNAPSHOT_STAGING_DIR,
    _TOOL_DETAIL_KEYS,
    _TOOL_DETAIL_MAX_CHARS,
    _runtime_verdict,
    _tool_call_detail,
    RUN_DIR_PREFIX,
    _tool_use_blocks,
    is_excluded_output_file,
)


from besser.spec_driven_agent.pipeline.edit_loop_guards import EditLoopGuardsMixin
from besser.spec_driven_agent.pipeline.generator_options import (
    generator_of,
    options_note,
    options_prompt,
    options_text,
    options_tool,
    usable_options,
)
from besser.spec_driven_agent.pipeline.model_router import SecondModel, StepClient
from besser.spec_driven_agent.pipeline.modify_run import MODEL_SYNC_ERRORS, ModifyRunMixin, model_sync_record
from besser.spec_driven_agent.pipeline.phase3_repair import Phase3RepairMixin, clip_finding, counted
from besser.spec_driven_agent.pipeline.regeneration import (
    Regeneration,
    ScreenGeneration,
    add_component,
    generate_web_app_frontend,
    screen_output,
)
from besser.spec_driven_agent.pipeline.run_progress import (
    PLANNING_STEP,
    STARTING_STEP,
    StepThrottle,
    batch_step,
    checklist_items,
)
from besser.spec_driven_agent.settings import AgentSettings

# History eviction (see history_eviction.py): stale bodies are stubbed in batches
# once the run has made _HISTORY_EVICTION_AFTER_CALLS loop calls, and every stale
# body at the compaction checkpoint. None (BESSER_LLM_HISTORY_EVICTION unset):
# on except on Anthropic's API (``eviction_enabled``). Replayed on 138 traced runs,
# batches from the first call cost more cache rewrites than they saved on runs
# under 30 calls, which end before the smaller history pays a rewrite back.
_HISTORY_EVICTION_ENABLED = AgentSettings().llm_history_eviction
_HISTORY_EVICTION_AFTER_CALLS = AgentSettings().llm_history_eviction_after_calls

# On a known served window each tool result enters the history clipped to its
# share of what the served window has left (``_result_share``). Characters per
# token is the estimator's own fallback ratio (code runs ~4.8, so this under-fills).
_CHARS_PER_TOKEN = 4
# The floor of that share: ~80 lines of code. A smaller read shows less than one
# function; the compaction before the next request frees older history instead.
_MIN_RESULT_CHARS = 4_000
# Tool results at ``_MIN_RESULT_CHARS`` that customization's history must have room
# for beside the opening message, or the prompt carries the model recap instead of the
# whole model (``_phase2_system_prompt``). Scripted on a 32,000-token window: a prefix
# that left room for ~3.3 of them stopped Phase 2 after 10 calls, ~4.3 ran 18 of 18.
_PHASE2_MIN_RESULTS_IN_HISTORY = 4
# Under this many tokens left for history by a known served window beside the whole
# customization prefix and the reply reserve, the prompt recaps its inventory and endpoint
# sections (``_phase2_system_prompt``). The window, not the compaction threshold: an
# operator's lower threshold is a cost policy and must not change the prompt. 52 free qwen4
# runs at a 60,000-token row (December 2026) had limits of 18-24k and compacted 232 times,
# about every 6 turns. A 60k or 32k window is under it at any prefix; qwen4's 100k row
# keeps ~60-65k beside a 9-28k prefix and a 128k window ~71k beside 24k, so neither recaps.
_PHASE2_ROOMY_HISTORY_TOKENS = 40_000


def _history_budget(model: str | None, reserve: int, prefix_tokens: int) -> tuple[int, int]:
    """(output reserve, history limit) of a loop whose fixed prefix is ``prefix_tokens``.

    With a measured prefix on a known window the reserve is fitted
    (``output_reserve``), so history and reply share what the prefix leaves.
    """
    if prefix_tokens:
        reserve = output_reserve(model, reserve, prefix_tokens)
    return reserve, effective_threshold(model, reserve=reserve, prefix_tokens=prefix_tokens)


# Told to a run resumed after packaging removed what it had installed.
DEPENDENCIES_REMOVED_NOTE = (
    "The installed dependencies (node_modules, virtual environments, build output) were removed after "
    "the previous run finished; install them again with run_command before validating."
)


class LLMOrchestrator(ModifyRunMixin, Phase3RepairMixin, EditLoopGuardsMixin):
    """
    Three-phase orchestrator for LLM-augmented code generation.

    Phase 1 runs deterministically (no LLM): selects generator, runs it,
    inventories output, performs gap analysis.

    Phase 2 gives the LLM a scoped task list based on the gaps. The LLM
    only implements what's missing -- it doesn't rewrite the generator output.
    Multiple independent tool calls are executed in parallel.

    Phase 3 validates the output and gives the LLM a few turns to fix issues.
    Uses snapshot/rollback if fixes make things worse.
    """

    MAX_TURNS = 120

    # How many times the end_turn checklist gate sends the model back to
    # its open items before letting the run finish anyway.
    _MAX_TASK_NUDGES = 2
    # Times per run a reply that wrote a tool call as text is sent back for the
    # real call; past it such a reply ends the turn like any text reply.
    _MAX_TEXT_TOOL_CALL_RESENDS = 3
    # Executed calls with no source change and no new result before Phase 2
    # hands off, and with no source change before it is reminded to implement.
    _PHASE2_STAGNANT_CALLS = 20
    _PHASE2_INSPECTION_CALLS = 40
    # Calls without a change to the app after which a modify run is reminded to close its checklist.
    _MODIFY_QUIET_REMINDER_CALLS = 12
    # ...and hands off: Phase 3 builds, boots and checks the app, so verifying is left to it.
    _MODIFY_QUIET_HANDOFF_CALLS = 24

    simple_llm: SecondModel | None = None
    # The client of the step that runs now, or ran last: which model answered goes to the run log.
    _step: StepClient | None = None

    def __init__(
        self,
        llm_client: ClaudeLLMClient,
        domain_model=None,
        gui_model=None,
        agent_model=None,
        agent_config: dict | None = None,
        openai_api_key: str | None = None,
        output_dir: str | None = None,
        max_turns: int | None = None,
        max_cost_usd: float = 5.0,
        max_runtime_seconds: int = 1200,
        on_progress: Callable[..., None] | None = None,
        on_text: Callable[[str], None] | None = None,
        on_phase_details: Callable[[str, str], None] | None = None,
        on_findings: Callable[..., None] | None = None,
        on_checklist: Callable[[list[dict]], None] | None = None,
        use_streaming: bool = True,
        object_model=None,
        state_machines=None,
        quantum_circuit=None,
        bpmn_model=None,
        nn_model=None,
        auto_fix_issues: bool = False,
        should_continue: Callable[[], bool] | None = None,
        should_finish: Callable[[], bool] | None = None,
        primary_kind: str | None = None,
        run_id: str = "",
        enable_tracing: bool = True,
        enable_checkpointing: bool = True,
        # Given every trace record with its uncut tool inputs and results (the
        # backend keeps them server-side); None writes nothing besides the trace.
        run_evidence: Callable[[dict], None] | None = None,
        # Both default OFF: they enable run_command, the
        # arbitrary-shell capability the hosted gate exists to withhold. Opt in
        # explicitly; generation does not need them.
        enable_toolchain_validation: bool = False,
        allow_shell_tools: bool = False,
        target_generator: str | None = None,
        target_generator_bound: bool = False,
        source_project_export: dict | None = None,
        previous_domain_model: DomainModel | None = None,
        per_write_diagnostics: bool = True,
        enable_import_smoke_check: bool = True,
        enable_requirements_ledger: bool = True,
        stated_requirements: list[dict] | None = None,
        followup_states_nothing_new: bool = False,
        assembly_issues: list[dict] | None = None,
        gui_left_out: bool = False,
        on_tool_activity: Callable[[int, str, str, str, str | None], None] | None = None,
        # Opt-in: plan the architecture before the code (``planning/architecture.py``), starting
        # from ``architecture``, the plan the project's diagram already shows.
        plan_architecture: bool = False,
        architecture: dict | None = None,
        # Given this run's plan record (``_architecture``) as soon as it is settled, and again by a resume.
        on_architecture: Callable[[dict], None] | None = None,
        # The run's second, cheaper model for its simple steps (``pipeline/model_router.py``).
        simple_llm: SecondModel | None = None,
    ):
        self.client = llm_client
        llm_client.effort = AgentSettings().llm_effort
        llm_client.on_effort_notice = self._report_notice
        self.simple_llm = simple_llm
        if simple_llm is not None:
            simple_llm.on_notice = self._report_notice
            simple_llm.client.usage.count_into(llm_client.usage, simple_llm.provider)
        self.plan_architecture = plan_architecture
        self._project_architecture = architecture
        self.on_architecture = on_architecture
        # The seed recipe's plan (modify runs), for a project that does not hold the diagram.
        self._seed_architecture: dict | None = None
        # This run's: ``{"status": "planned" | "unchanged" | "failed", "plan", "to_build"}``; None when the option is off.
        self._architecture: dict | None = None
        self.domain_model = domain_model
        # The model as the user sent it, for the recipe: a modify run's
        # model-sync adds classes to self.domain_model that the editor never sees.
        try:
            self._user_model = model_summary(domain_model) if domain_model is not None else None
        except Exception:
            self._user_model = None
        self.gui_model = gui_model
        # The project's GUI was left out as another class diagram's.
        self._gui_left_out = gui_left_out
        self._assembly_issues = [
            {key: str(issue.get(key, ""))[:limit] for key, limit in (
                ("diagram_id", 120), ("diagram_type", 80), ("diagnostic", 160), ("pages", 300),
            ) if key != "pages" or issue.get(key)}
            for issue in assembly_issues or [] if isinstance(issue, dict)
        ]
        self.agent_model = agent_model
        self.agent_config = agent_config
        self.object_model = object_model
        self.bpmn_model = bpmn_model
        self.nn_model = nn_model
        # Normalise to a list so the prompt builder can iterate uniformly.
        if state_machines is None:
            self.state_machines: list = []
        elif isinstance(state_machines, (list, tuple, set)):
            self.state_machines = [sm for sm in state_machines if sm is not None]
        else:
            self.state_machines = [state_machines]
        self.quantum_circuit = quantum_circuit
        # Classify the primary driver. Explicit override wins; otherwise we
        # pick the first populated model in the standard preference order.
        # This is the anchor for generator selection, prompt framing, and
        # the plan preview endpoint.
        self.primary_kind = primary_kind or self._auto_detect_primary_kind()
        if self.primary_kind is None:
            raise ValueError(
                "LLMOrchestrator requires at least one model (domain, gui, "
                "agent, state_machine, object, BPMN, neural network, or quantum)"
            )
        # Absolute: checks pin their cwd to it, which resolves a relative path twice.
        self.output_dir = os.path.abspath(output_dir or tempfile.mkdtemp(prefix=RUN_DIR_PREFIX))
        self.max_turns = max_turns or self.MAX_TURNS
        self.max_cost_usd = max_cost_usd
        self.max_runtime_seconds = max_runtime_seconds
        self.on_tool_activity = on_tool_activity
        self.on_progress = on_progress
        self.on_text = on_text
        self.on_phase_details = on_phase_details
        # Phase 3 reports each validation round: (attempt, issues, restored=False).
        self.on_findings = on_findings
        # The checklist each time it changes: ``run_progress.checklist_items`` rows.
        self.on_checklist = on_checklist
        self._checklist_shown: list[dict] | None = None
        self.use_streaming = use_streaming
        self.executor = ToolExecutor(
            workspace=self.output_dir,
            domain_model=domain_model,
            gui_model=gui_model,
            agent_model=agent_model,
            agent_config=agent_config,
            openai_api_key=openai_api_key,
            quantum_circuit=quantum_circuit,
            object_model=object_model,
            bpmn_model=bpmn_model,
            nn_model=nn_model,
            per_write_diagnostics=per_write_diagnostics,
            # The executor enforces this too. Hiding the tools from the
            # advertised list is not a gate: the model can name a tool it was
            # never offered, and a dispatch table alone would run it anyway.
            allow_shell=allow_shell_tools,
            # The class diagram's title names the model; the project names the app.
            app_name=(source_project_export or {}).get("name") or None,
        )
        self.executor.app_validator = self._validate_app
        self.executor.requirement_citer = self._cite_requirements
        # The run's cap and cancel, read by every LLM call and command it starts.
        self.deadline = Deadline(
            self._time_left, lambda: self._should_continue is None or self._should_continue())
        self.executor.time_left = self.deadline.work_remaining
        # Each generator call's files and traced regions go to the run log, which
        # the run trace is built from (state/trace_model.py).
        self.executor.on_generated = self._record_generator_output
        self.executor.api_tester = self._test_api
        self.executor.component_adder = self._add_component
        self.executor.source_revision = self._workspace_revision
        self._app_validation_cache: tuple[tuple, dict] | None = None
        self._api_scenarios: dict[str, dict] = {}
        # Workflows the agent retired as replaced (test_api action='retire'): no longer
        # replayed, still listed in the recipe and the run report with the reason.
        self._retired_api_scenarios: list[dict] = []
        # Give the LLM tools scoped to the models it actually has. Tools
        # that need a domain model (pydantic/sqlalchemy/django/react/…)
        # are hidden when there isn't one so the LLM doesn't waste turns
        # calling generators that will just error. See tools.get_tools_for.
        # ``allow_shell_tools=False`` drops run_command —
        # the arbitrary-shell tools. On a hosted, multi-tenant, BYOK box those
        # are user-steerable RCE (the cwd lock + denylist are UX, not a
        # sandbox), so the web runner disables them; trusted local/CLI/bench
        # runs keep them for self-verification.
        self.allow_shell_tools = allow_shell_tools
        from besser.spec_driven_agent.agent.tools import get_tools_for
        self.tools = get_tools_for(
            has_domain_model=self.domain_model is not None,
            has_gui_model=self.gui_model is not None,
            has_agent_model=self.agent_model is not None,
            has_state_machines=bool(self.state_machines),
            has_quantum_circuit=self.quantum_circuit is not None,
            has_object_model=self.object_model is not None,
            has_bpmn_model=self.bpmn_model is not None,
            has_nn_model=self.nn_model is not None,
            allow_shell=allow_shell_tools,
        )
        # Kept out of the list while no backend it can drive exists (``_offer_test_api``).
        self._test_api_tool = next((t for t in self.tools if t["name"] == "test_api"), None)
        self._test_api_offered = self._test_api_tool is not None
        # Phase 3 auto-fix policy. False = report-only (industry default
        # for static analysers — fix on request, never blindly).
        self.auto_fix_issues = auto_fix_issues
        # Phase 3 toolchain checks (tsc / cargo / kotlinc) compile real
        # projects and can add minutes of wall-clock per run. The web
        # runner can disable them (BESSER_LLM_ENABLE_TOOLCHAIN_VALIDATION);
        # library users keep the default. In-process checks always run.
        self.enable_toolchain_validation = enable_toolchain_validation
        # Phase 3 import smoke check: import the generated ORM module in a
        # subprocess and configure its mappers (~0.5s). Deliberately NOT tied
        # to allow_shell_tools - the hosted deployment has that off, and it is
        # where a mapper that fails on first use ships as a green run.
        self.enable_import_smoke_check = enable_import_smoke_check
        # Requirements ledger: the user's verbatim request turned into atomic
        # requirements once, then judged against the code on every Phase 3
        # pass (see requirements_ledger.py). ``_requirements`` is None until
        # extracted; the verdicts of the last pass go to the recipe.
        self.enable_requirements_ledger = enable_requirements_ledger
        self._requirements: list[dict] | None = None
        # Requirements the editor sent ({"id", "text", "kind"}, the modeling
        # assistant's extraction): the ledger is built from them instead of
        # extracting again, so its verdicts name the trace's requirements.
        self._stated_requirements = stated_requirements
        # The assistant's verdict that the request's newest message states nothing new.
        self._followup_states_nothing_new = followup_states_nothing_new
        # Where the ledger came from, for the recipe: "editor", "extracted",
        # EXTRACTION_RETURNED_NOTHING, REQUEST_STATES_NOTHING or None.
        self._requirements_source: str | None = None
        self._requirement_verdicts: list[dict] = []
        self._requirement_verdicts_scope = ""  # the requirements and request they answered
        self._requirement_verdicts_key = ""  # the judge's cache key (source, requirements) they answer
        # A modify run's judged files as the run found them (path -> sha256): a requirement to keep
        # behaviour as it was is met by its files left unchanged.
        self._seed_source_hashes: dict[str, str] | None = None
        # A modify run's verdicts of the previous run on the tree it delivered
        # (requirements_ledger.previous_run_verdicts); None in a create run.
        self._previous_verdicts: list[dict] | None = None
        self._previous_verdicts_on_seed = False  # given on the tree the run starts from (see _split_delivered)
        self._previous_instructions: str | None = None  # the previous run's request, from its recipe
        # The previous run's judge scope authority (its recipe's, else its request): _judge_scope_authority.
        self._previous_scope_authority: str | None = None
        # Ids of the previous run's requirements this run still holds, and whether the
        # newest messages only ask to retry or finish earlier work (then those are in scope).
        self._previous_ids: set[int] = set()
        self._follow_up_continues = False
        self._replaced_ids: set[int] = set()  # previous requirements a newer message changes or removes
        # (requirement cache key, import index): one index per judged tree; see _import_index.
        self._import_index_cache: tuple[str, _requirements_ledger.ImportIndex] | None = None
        self._requirement_judgments: dict[str, list[dict]] = {}
        self._requirement_evidence_retries: set[str] = set()
        # Cache keys a no-edit fix attempt's observations were already re-judged on (phase3_repair).
        self._requirement_attempt_rejudges: set[str] = set()
        # What a focused re-judge was asked (code, requirements, verdicts in doubt) -> what it answered.
        self._requirement_rejudge_answers: dict[str, list[dict]] = {}
        self._requirement_extraction_attempts = 0
        self._requirement_judge_failures: set[str] = set()  # cache keys whose judgment returned nothing
        self._action_endpoints = None
        self._recent_tool_failures: list[dict] = []
        # Binding Phase-1 generator choice (e.g. from a user-approved
        # preview plan). A bound ``None`` explicitly skips Phase 1; an
        # unbound ``None`` keeps auto-selection. Either bound state avoids a
        # paid selector call and executes exactly the approved plan.
        self.target_generator = target_generator
        self.target_generator_bound = (
            target_generator_bound or target_generator is not None
        )
        # Cooperative cancellation hook. The orchestrator polls this at
        # the top of each Phase 2 turn. Returning False causes the loop
        # to exit cleanly — used by the SSE runner to honour
        # ``POST /cancel-smart-gen/{run_id}`` without killing the thread.
        self._should_continue = should_continue
        # True once the user asked to finish now: Phase 2 hands off to Phase 3 at its next
        # turn boundary. Not read after Phase 2.
        self._should_finish = should_finish
        self.tool_calls_log: list[dict] = []
        # ``tool_calls_log`` length at the last snapshot (None: none taken by this process).
        self._snapshot_calls: int | None = None
        self._snapshot_task_writes: dict[int, list[str]] = {}
        self._snapshot_check_credits: set[int] = set()
        # The test_api workflows at that snapshot (kept, retired), and those the last restore took back.
        self._snapshot_workflows: tuple[dict[str, dict], list[dict]] = ({}, [])
        self._undone_workflows: list[str] = []
        self.total_turns = 0
        # (loop key, succeeded) per non-readonly call. Success matters: counting
        # names alone flags a run of SUCCESSFUL edits as a loop.
        self._recent_tool_calls: list[tuple[str, bool]] = []
        # Parallel ring buffer of (tool_name, path) entries used by the
        # per-file modify-loop guard. ``path`` is None for tools that
        # don't operate on a single file (e.g. ``list_files``,
        # ``run_command``) — those entries break any in-progress
        # modify_file streak. Kept separate from ``_recent_tool_calls``
        # so the uniform-tool ``_is_stuck`` heuristic stays independent
        # of it.
        self._recent_modify_targets: list[tuple[str, str | None]] = []
        # Tool calls in a row refused with ``cause: harness`` (_stop_phase2_if_harness_unavailable).
        self._harness_refusals_in_a_row = 0
        # Path most recently warned about — prevents the per-file
        # reminder from firing turn after turn while the LLM is still
        # working on the SAME file. Resets when a different file or
        # tool is observed.
        self._last_modify_warning_path: str | None = None
        self._phase2_inspection_handoff = ""
        # What the run card says Phase 2 is doing (run_progress.py).
        self._work_steps = StepThrottle(
            lambda step: self._emit_progress(self.total_turns, "__work_step__", step))
        # Escalation for an edit the executor has already rejected and the
        # model sends again (see _escalate_repeat_rejection): per path the
        # repeat count already acted on.
        self._repeat_escalations: dict[str, int] = {}
        self._compaction_count = 0
        # History-budget tokens the last fitted request left for its tools' results (None: unknown window).
        self._result_room_tokens: int | None = None
        self._result_chars_cap: int | None = None  # this batch's per-result share (``_result_share``)
        self._generator_used: str | None = None
        # The options the app's generator was started with, and is started with again when its files follow a
        # model change (``generator_options``). Those of the seed in a modify run.
        self._generator_options: dict = {}
        # What the request asked of the generator that it could not do, for the user and the agent.
        self._options_refused = ""
        # When Phase 1 selected a generator but the generator FAILED,
        # the reason ("<generator>: <error>") is stored here and woven
        # into the gap-analyser fallback + SSE stream, so neither the
        # user nor Phase 2 is left guessing why the scaffold is missing.
        self._phase1_failure_reason: str | None = None
        # What the run builds (planning/target.py), decided by the Phase 1
        # selector call; None keeps the pre-target behaviour.
        self.target: Target | None = None
        # Notes from formatting the LLM's Python (format_python_files), for Phase 3.
        self._format_notes: list[str] = []
        # The seed's target when this modify run builds another kind.
        self._previous_target: Target | None = None
        # A modify run: the seed recipe's target and the routing call's answer
        # (``_route_modify_request``); None when the call failed.
        self._seed_target: Target | None = None
        self._modify_routing: Routing | None = None
        # The routing call's stack no generator builds ('' for none), and
        # whether that call answered at all on this create run.
        self._unsupported_stack = ""
        self._routed = False
        # The architecture pattern the routing answer names; only the generator choice reads it.
        self._requested_architecture = ""
        self._inventory: str = ""
        # True once the client's per-call output-token limit was raised
        # above its default: by ``_apply_adaptive_budget`` for a pure
        # from-scratch ``run()``, or by ``_apply_modify_budget`` for a
        # ``modify()`` run. The legacy recipe field name is retained for
        # compatibility; cost and runtime limits are never raised.
        self._adaptive_budget_applied: bool = False
        # Output-truncation retries in this Phase 2, as a PER-RUN total.
        # Deliberately not reset on a good turn: a model that truncates
        # repeatedly is not adapting, and an unbounded allowance would let it
        # spend the cost cap rediscovering that.
        self._truncation_retries: int = 0
        self._start_time: float | None = None
        # Stored as ValidationIssue objects so the recipe captures severity.
        # Cast to strings via `[str(i) for i in self._validation_issues]`
        # when emitting JSON.
        self._validation_issues: list[ValidationIssue] = []
        # Phase 0 findings about the SPECIFICATION. Held separately because
        # Phase 3 replaces ``_validation_issues`` wholesale from
        # ``_collect_validation_issues``, which never re-derives these.
        self._model_contract_issues: list[ValidationIssue] = []
        # The paths a fresh run's generator wrote and their revision right after Phase 1.
        self._scaffold_output: tuple[frozenset[str], str] | None = None
        # True when Phase 3's repair was discarded because it ended
        # worse than it began; the recipe must not read as a clean fix.
        self._phase3_rolled_back = False
        # Last boot-and-probe outcome for the delivered backend: one of the
        # _RUNTIME_* ranks, or None when no probe result stands for the tree on
        # disk. Written by _collect_execution_issues, read by the Phase 3 gate.
        self._runtime_probe_verdict: int | None = None
        # Source revision the verdict above was computed for. A verdict from an
        # older tree is not evidence about the one being shipped.
        self._runtime_verdict_revision: str | None = None
        # (source revision, findings) for the boot probe; see _runtime_probe_issues.
        self._runtime_probe_cache: tuple[str, list[str]] | None = None
        # Per-revision check results (see _revision_cached) and frontend build verdicts.
        self._check_results: dict[tuple, list[str]] = {}
        self._frontend_build_verdicts: dict = {}
        self._previous_errors: list[str] = []  # track errors to avoid re-attempting
        # Last model name observed on the client. The provider's outage
        # fallback (``OpenAIProvider._activate_fallback``) can swap the
        # client's model mid-run; ``_notify_model_switch`` compares
        # against this after each LLM call and surfaces the change
        # through ``on_progress`` so the UI can show the actual model.
        self._last_seen_model: str | None = getattr(llm_client, "model", None)

        # Observability + crash recovery. Both are output-dir-local and
        # opt-out via the constructor flags so unit tests that don't
        # care (or that use in-memory ``tempfile.mkdtemp`` workspaces)
        # can disable them without polluting the working tree.
        self.run_id = run_id
        self._trace: TraceWriter | NullTraceWriter = (
            TraceWriter(self.output_dir, run_id=run_id, primary_kind=self.primary_kind,
                        usage=self._run_usage_counters, mirror=run_evidence)
            if enable_tracing
            else NullTraceWriter()
        )
        self._keeps_run_evidence = enable_tracing and run_evidence is not None
        self._checkpointing_enabled = enable_checkpointing
        # Fingerprint is stable over the run; compute once so resume
        # validation doesn't re-hash on every turn.
        self._project_fingerprint = compute_fingerprint(
            instructions="",  # filled in once run() knows the instructions
            primary_kind=self.primary_kind,
            domain_model=domain_model,
            state_machines=self.state_machines,
            gui_model=gui_model,
            agent_model=agent_model,
            object_model=object_model,
            quantum_circuit=quantum_circuit,
            bpmn_model=bpmn_model,
            nn_model=nn_model,
        )
        self._resume_from_turn: int = 0
        self._resume_messages: list[dict] | None = None
        # DEPENDENCIES_REMOVED_NOTE when a resume finds them removed, else "".
        self._dependencies_note = ""
        self._checkpoint_phase = "phase2"
        self._phase3_interrupted = False
        # Phase 2 ended on an exhausted provider quota: every Phase 3 call
        # would fail the same way.
        self._phase2_quota_exhausted = False
        # Why the fix loop interrupted itself, when it did: a provider failure
        # or a stop_reason the loop cannot answer. Traced so an interrupted
        # repair records what interrupted it, not only that it stopped.
        self._phase3_interrupt_detail: str = ""
        # Which rule ended the Phase 3 repair loop (an attempt not kept, no
        # edit, "attempt cap", a budget/cancellation reason, or "all
        # blockers fixed"). Traced so a run's exit can be attributed without
        # replaying the loop by hand. Report-only.
        self._phase3_exit_reason: str = "not reached"
        # What the gap analysis returned ("failed", "empty", "tasks"; None: it did not run) and how
        # many items the Phase 2 checklist started with. Report-only (RunOutcome).
        self._gap_analysis_kind: str | None = None
        self._checklist_size = 0
        # The Phase 3 round its steps are reported under ("First check",
        # "Re-check after fix attempt 2"); see _report_round_step.
        self._validation_round: str = "Validation"
        self._phase3_sweep_running = False
        # True while a Phase 3 fix attempt runs: validate_app then answers with its blockers only.
        self._fixing_blockers = False
        self._repair_progress: dict = {}
        # ``True`` once Phase 2 exits via end_turn (LLM said it's done).
        # Anything else — API error, cost cap, timeout, cancellation —
        # leaves this ``False`` so the checkpoint is preserved for a
        # possible resume. Kept separate from ``self._validation_issues``
        # because those are about Phase 3 quality, not run completion.
        self._phase2_exited_cleanly: bool = False
        # Why Phase 2 stopped: "completed" when the LLM signalled end_turn or
        # the scaffold already covered the request; otherwise another
        # ``StopReason`` value ("cancelled", "context_window", "api_error",
        # "validation_required", "output_limit", "max_turns", "timeout",
        # "cost_cap", "stuck_edit_loop", "harness_unavailable"). Empty until Phase 2 ends. Callers
        # read it through ``run_outcome()``, never directly.
        self._phase2_stop_reason: str = ""
        # Which branch produced that reason, when the reason alone is
        # ambiguous. "validation_required" is set both by the end_turn blocker
        # gate and by the bounded-inspection handoff, two exits of very
        # different character. Traced only; the runner still reads
        # ``_phase2_stop_reason``, whose values are unchanged.
        self._phase2_stop_detail: str = ""
        # Phase 2 was cut at its share of a budget while the model was working;
        # only a closed checklist then shows the work was finished.
        self._phase2_cut_at_share = False
        # Short provider error string captured when stop_reason == "api_error",
        # surfaced to the user so a rate-limit reads as such (not a mystery).
        self._phase2_api_error: str = ""
        # end_turn checklist gate: how many times we've already sent the
        # model back to its open task_list items (bounded by
        # ``_MAX_TASK_NUDGES`` so a stubborn model can't loop the budget).
        self._end_turn_task_nudges: int = 0
        # Phase 2's stall state as of its last checkpoint (see ``_run_phase2``), or as a
        # resume restored it; saved with the two counters above as ``Checkpoint.loop_state``.
        self._loop_state: dict = {}
        self._text_tool_call_resends: int = 0
        # An edit run's install of the backend's declared requirements did not complete.
        # Why a backend's requirements were not installed (a ``RUNTIME_DEPENDENCIES_*`` phrase), or None.
        self._requirements_not_installed: str | None = None
        # Why the frontend's dependencies could not be installed, or None.
        self._frontend_not_installed: str | None = None
        # The frontends (folder, package.json) the final check could not install.
        self._failed_installs: set[tuple[str, bytes]] = set()
        # Model-derived acceptance matrix (per entity: route/page/create),
        # computed by Phase 3 and saved in the recipe. Report-only.
        self._acceptance_matrix: dict | None = None
        # The run's instructions, kept for Phase 3 checks that depend on
        # what was ASKED (e.g. "web app" requested but no frontend files).
        self._instructions: str = ""

        # Incremental modify state. ``modify()`` seeds ``output_dir``
        # from a previous run's files and edits them in place instead of
        # rebuilding from scratch. ``_modify_mode`` is the single flag that
        # threads through ``_build_system_prompt`` to prepend the
        # "preserve what works" directive; it stays False on the run() /
        # resume() paths so those prompts are unaffected.
        # ``_seed_generator_used`` records which deterministic generator
        # first produced the seeded base (read back from the seed's
        # recipe) so the inventory / new recipe frame the run correctly.
        self._modify_mode: bool = False
        self._seed_generator_used: str | None = None
        # The app name the seed run recorded: the README heading BESSER wrote then.
        self._seed_app_name: str = ""
        # Unresolved blockers carried over from the seed run's recipe
        # (modify() only). A modify run must pay down the seed's known
        # debt, not just layer new edits on top of it — otherwise every
        # defect the seed run shipped survives forever because later
        # runs never look at it again.
        self._seed_unresolved_issues: list[str] = []
        # A modify run's previous version (modify_run.py): the seed recipe's findings, the
        # Phase 2 start's validate_app result with them, and the hard blockers new since.
        self._seed_recorded_issues: list[str] = []
        self._seed_baseline: list[str] | None = None
        self._seed_regressions: list[str] = []
        # The previous version's API workflows, and those of them this run keeps for the next.
        self._seed_workflows: list[dict] = []
        self._carried_seed_workflows: list[dict] = []
        # Those replayed on the delivered tree and passing, as ``_api_scenarios`` records: evidence too.
        self._replayed_seed_workflows: list[dict] = []
        # Their replay reports in Phase 3 sweeps, by (tree revision, scenario id).
        self._seed_replay_reports: dict[tuple[str, str], dict] = {}
        # Those that fail on the previous version's own tree now: their first failing request and its failures.
        self._seed_control_failures: dict[str, dict] = {}
        # The database that one of them filled there, to start the edited app on; not kept for a resume.
        self._previous_records: dict | None = None
        # The harness's checklist items an earlier run verified that this edit does not seed again.
        self._settled_seed_items: list[str] = []
        # Model-sync during modify (class-diagram only). When a
        # ``modify()`` instruction implies new domain entities (e.g. "add
        # authentication" → a ``User`` class), ``_derive_and_apply_model_deltas``
        # mutates ``self.domain_model`` IN PLACE and re-serialises an updated
        # project export here so the push writes ``buml/`` from the UPDATED
        # model. Both stay untouched on the ``run()`` / ``resume()`` paths —
        # the delta step is invoked ONLY from ``modify()`` — so from-scratch
        # generation is byte-identical. ``_source_project_export`` is the run's
        # original export (passed by the web runner); ``_updated_project_export``
        # is ``None`` unless model sync actually added an element.
        self._source_project_export: dict | None = source_project_export
        self._updated_project_export: dict | None = None
        # The elements model sync added (its LLM answer, ``_request_model_deltas``), so a resume
        # replays them; empty unless it added one.
        self._model_sync_deltas: dict = {}
        # The modify run's regeneration of the generated files (#659).
        self._regeneration: Regeneration | None = None
        # Modify runs: the pages of the GUI model's new screens, generated (web app only).
        self._screens: ScreenGeneration | None = None
        # The existing screens a modify run brought up to the models (``_follow_screens``).
        self._screens_followed: Regeneration | None = None
        # What the web app generator writes for the screens of this run's models
        # (``regeneration.screen_output``, with the BESSER version), for the recipe; the seed's.
        self._screen_output: dict | None = None
        self._seed_screen_output: dict | None = None
        # The files the regeneration wrote, merged, moved (new path) or removed; kept across a resume.
        self._regenerated_files: list[str] = []
        # Modify runs: the generated files the model change was left to the agent for, and why.
        self._left_to_agent: list[dict] = []
        # Modify runs: the screens lost their login component, and the backend its accounts.
        self._sign_in_removed = False
        # The model the app's stored generator output came from (modify runs), to
        # rebuild the merge base after a BESSER upgrade (#659).
        self._previous_domain_model = previous_domain_model
        # Every file the seed run delivered (its recipe); None without a recipe.
        self._seed_output_files: set[str] | None = None
        # Files the seed run and earlier ones deleted (``deleted_files``, and the seed run's delete calls).
        self._seed_deleted_files: set[str] = set()
        # Generator files earlier runs' LLM edited, from the seed recipe.
        self._seed_llm_modified: set[str] = set()
        # Why the model-sync call failed, for the trace and the recipe.
        self._model_sync_error: str | None = None
        # How model sync went (``ModifyRunMixin._derive_and_apply_model_deltas``), for the recipe.
        self._model_sync: dict = model_sync_record("not_applicable", "from_scratch")
        # What the workspace held before this run wrote anything (a modify
        # run's seed, an imported repository): never deleted as the app's own.
        self._files_at_start: frozenset[str] = frozenset(self._workspace_file_list())
        # The large folders among them that an earlier run's commands filled, not the app's authors.
        self._set_inherited_folders(self._find_inherited_folders())
        self.executor.large_folders = self._large_folders
        # The README BESSER wrote, at the start and since: another text is the agent's (packaging reads it too).
        self.own_readmes: set[str] = besser_readmes(self.output_dir)
        # Files the app wrote in its test runs that this run deleted from the output.
        self._runtime_files = RuntimeFileRemoval()
        # Files the agent wrote that name the run folder's path; deleted from the output.
        self._scratch_files_removed: tuple[str, ...] = ()
        # The recipe this run wrote, as written; None until _save_recipe ran.
        self.saved_recipe: dict | None = None

        # Fix/modify success gate (modify() only). When a modify run is
        # seeded by a user-reported error (a pasted traceback, a broken
        # endpoint, "it 400s"), the reported failure IS the run's success
        # criterion: the loop must attempt exactly that and must not report
        # a clean success while it is unresolved. ``_fix_target`` is the
        # parsed :class:`ReportedTarget`; ``_is_fix_run`` gates every branch
        # so from-scratch run()/resume() are byte-identical (they never set
        # these). ``_fix_target_resolved`` / ``_fix_target_message`` are the
        # end-of-run verdict the runner surfaces honestly.
        self._is_fix_run: bool = False
        self._fix_target = None  # ReportedTarget | None
        self._fix_target_resolved: bool | None = None
        self._fix_target_message: str | None = None
        # The check that exercised the target on the delivered tree, when resolved is True.
        self._fix_target_evidence: str | None = None

    _LOOP_THRESHOLD = 4
    # Tighter, per-file threshold for the modify_file streak guard.
    # Long sequences of small modify_file edits on the same path are
    # the typical "death by a thousand cuts" failure mode: the LLM
    # keeps making forward progress, so the legacy uniform-tool
    # ``_is_stuck`` warning (a soft note appended to a tool_result)
    # doesn't change behaviour. At 3 consecutive single-file edits we
    # inject a high-salience reminder before the NEXT LLM call.
    #
    # Derived, not re-declared: this guard reads the same counter
    # (``consecutive_modify_misses``) that the executor refuses on, so two
    # independent 3s in two files could be tuned apart and silently disagree.
    _PER_FILE_MODIFY_THRESHOLD = ToolExecutor._MAX_MODIFY_MISSES
    # How many output-token truncations one Phase 2 may recover from in
    # total, never reset. Past this the model is not adapting and resume is a
    # better answer than burning the cost cap.
    _MAX_TRUNCATION_RETRIES = 4

    def _auto_detect_primary_kind(self) -> str | None:
        """Pick the primary model kind from whatever is present.

        Same order as the service-layer assembler: class diagrams are
        preferred when present because they drive the most mature
        deterministic generators. We duplicate the ordering here rather
        than importing from the web-layer assembler so the orchestrator
        stays independent of the HTTP surface.
        """
        if self.domain_model is not None:
            return "class"
        if self.gui_model is not None:
            return "gui"
        if self.agent_model is not None:
            return "agent"
        if self.state_machines:
            return "state_machine"
        if self.object_model is not None:
            return "object"
        if self.bpmn_model is not None:
            return "bpmn"
        if self.nn_model is not None:
            return "nn"
        if self.quantum_circuit is not None:
            return "quantum"
        return None

    # ==================================================================
    # Main entry point
    # ==================================================================

    @ends_shell_session
    @under_deadline
    def run(self, instructions: str) -> str:
        """Run the three-phase generation. Returns path to output directory."""
        if not instructions or not instructions.strip():
            raise EmptyInstructionsError("Instructions cannot be empty")
        validate_specification(instructions)
        self._instructions = instructions

        self._start_time = time.monotonic()
        # Re-compute fingerprint now that we know the instructions — the
        # constructor-time value was hashed with an empty string.
        self._project_fingerprint = self._compute_project_fingerprint(instructions)
        self._trace.write(
            EVENT_RUN_START,
            # bounded: trace display only, never a decision input. The user's own
            # words: the modeling agent's notes come first and filled the 500.
            instructions=_requirements_ledger.original_request(instructions)[:500],
            max_cost_usd=self.max_cost_usd,
            max_runtime_seconds=self.max_runtime_seconds,
            max_turns=self.max_turns,
        )

        # -- Phase 0: the model itself ------------------------------------
        # Runs before anything is generated: a defect here is one no amount
        # of Phase 2 or Phase 3 work can repair, because the code will be a
        # faithful rendering of an impossible specification.
        self._collect_model_contract_issues()

        # -- Phase 1: Deterministic generation ----------------------------
        self._trace.write(EVENT_PHASE_ENTER, phase="phase1")
        self._run_phase1(instructions)
        self._trace.write(
            EVENT_PHASE_EXIT,
            phase="phase1",
            generator_used=self._generator_used,
        )
        # The scaffold's generator is known now: add the model findings that
        # only break what that generator emits.
        self._collect_model_contract_issues()
        self._record_scaffold_output()

        # -- Adaptive budget: raise the cap for from-scratch runs ---------
        # Must run after Phase 1 (needs ``self._generator_used``) but
        # before Phase 2, since that's the loop the raised cost/runtime
        # cap and the raised client max_tokens actually apply to.
        self._apply_adaptive_budget()

        # -- Phase 1.5: Validate Phase 1 output ---------------------------
        phase1_issues = self._validate_phase1_output()
        for issue in phase1_issues:
            self._trace.write(EVENT_VALIDATION_ISSUE, phase="phase1_5", message=issue)

        self._plan_architecture(instructions)

        # -- Phase 2: LLM customization -----------------------------------
        self._trace.write(EVENT_PHASE_ENTER, phase="phase2", compact_threshold=self._compact_threshold())
        self._run_phase2(instructions, extra_issues=phase1_issues)
        self._trace.write(
            EVENT_PHASE_EXIT, phase="phase2", turns=self.total_turns,
            stop_reason=self._phase2_stop_reason,
            stop_detail=self._phase2_stop_detail,
        )

        # Before Phase 3, so validation and the recipe describe the shipped layout.
        self._format_python_output()

        # -- Snapshot BEFORE Phase 3 (preserves all Phase 2 work) ---------
        # If Phase 3 fixes make things worse, we roll back here
        # (keeping Phase 2 work intact), not back to Phase 1.
        self._create_snapshot()
        self._trace.write(EVENT_SNAPSHOT, before_phase="phase3")

        # -- Phase 3: Validate & fix --------------------------------------
        if self._phase2_exited_cleanly or self._phase2_stop_reason == "validation_required":
            self._save_phase3_checkpoint()
        self._trace.write(EVENT_PHASE_ENTER, phase="phase3")
        self._run_phase3_validation()
        self._settle_open_setup()
        self._trace_phase3_exit()

        elapsed = time.monotonic() - self._start_time
        logger.info(
            "LLM generation finished: %d turns, %.1fs, %d tool calls, "
            "generator=%s, compactions=%d",
            self.total_turns, elapsed, len(self.tool_calls_log),
            self._generator_used or "none", self._compaction_count,
        )

        # Log cost
        logger.info("Cost: %s", self.client.usage)

        self._save_recipe(instructions, elapsed)

        # Clean up snapshot
        self._remove_snapshot()

        self._finish_checkpoint()

        self._trace_run_end(elapsed)

        return self.output_dir

    def _trace_phase3_exit(self) -> None:
        """The Phase 3 exit record, the same for a fresh and a resumed run."""
        self._trace.write(
            EVENT_PHASE_EXIT,
            phase="phase3",
            unresolved_blockers=sum(1 for i in self._validation_issues if is_completion_issue(i)),
            not_confirmed=sum(1 for i in self._validation_issues if is_not_confirmed(i)),
            exit_reason=self._phase3_exit_reason,
        )

    def _trace_run_end(self, elapsed: float, **extra: Any) -> None:
        """The run's last trace record, the same for a fresh and a resumed run; its blocker count is
        the final one (a resume's end checks run after its Phase 3 exit)."""
        self._trace.write(
            EVENT_RUN_END,
            **extra,
            elapsed_seconds=round(elapsed, 2),
            total_turns=self.total_turns,
            estimated_cost_usd=float(self.client.usage.estimated_cost),
            validation_issues=len(self._validation_issues),
            unresolved_blockers=sum(1 for i in self._validation_issues if is_completion_issue(i)),
        )

    # ==================================================================
    # Resume entry point
    # ==================================================================

    def _compute_project_fingerprint(self, instructions: str) -> str:
        """The fingerprint a checkpoint is saved with and a resume checks."""
        return compute_fingerprint(
            instructions=instructions,
            primary_kind=self.primary_kind,
            domain_model=self.domain_model,
            state_machines=self.state_machines,
            gui_model=self.gui_model,
            agent_model=self.agent_model,
            object_model=self.object_model,
            quantum_circuit=self.quantum_circuit,
            bpmn_model=self.bpmn_model,
            nn_model=self.nn_model,
        )

    def check_resumable(self, instructions: str) -> Checkpoint:
        """Load the checkpoint ``resume`` would continue, or raise why it cannot.

        Reads only; callers check before starting a resume, so a refused one
        changes nothing.

        Raises
        ------
        EmptyInstructionsError
            The instructions are empty.
        FileNotFoundError
            No readable checkpoint in the output dir — nothing to resume.
        CheckpointMismatchError
            The checkpoint's project fingerprint disagrees with the
            current project/instructions. We refuse rather than silently
            resuming against a different spec.
        """
        validate_specification(instructions)
        checkpoint = load_checkpoint(self.output_dir)
        if checkpoint is None:
            # The message reaches the caller: the workspace path stays in the server log.
            logger.warning("No readable checkpoint at %s; nothing to resume", self.output_dir)
            raise FileNotFoundError("No readable checkpoint; nothing to resume")

        expected = self._compute_project_fingerprint(instructions)
        if expected != checkpoint.project_fingerprint:
            raise CheckpointMismatchError(
                "Checkpoint fingerprint does not match the supplied "
                "project/instructions — refusing to resume. Start a "
                "fresh run if you changed the model or the request."
            )
        return checkpoint

    @ends_shell_session
    @under_deadline
    def resume(self, instructions: str) -> str:
        """Resume a previously-crashed run from its checkpoint.

        Loads ``.besser_checkpoint.json`` from ``self.output_dir`` and
        continues the saved phase. Phase 1 is skipped entirely. Repair
        checkpoints contain state, not a conversation to replay: they go
        directly to fresh validation against the current files.

        Raises what ``check_resumable`` raises.
        """
        checkpoint = self.check_resumable(instructions)
        self._instructions = instructions

        # Re-hydrate the counters that drive Phase 2 semantics.
        self._start_time = time.monotonic()
        self.total_turns = checkpoint.total_turns
        # Seed the fresh UsageTracker with what the crashed run already
        # spent — otherwise the cost cap only covers post-resume spend
        # and a crash-resume cycle could legally double the user's bill.
        try:
            self.client.usage.seed_cost(float(checkpoint.estimated_cost_usd or 0.0), checkpoint.other_payer_cost_usd)
        except (AttributeError, TypeError, ValueError):
            # Older checkpoints / mock clients without seed_cost — keep
            # resuming rather than failing the run over cost accounting.
            logger.debug("Could not seed resumed cost", exc_info=True)
        self._checkpoint_phase = checkpoint.phase
        self._resume_from_turn = checkpoint.turn if checkpoint.phase == "phase2" else 0
        if checkpoint.dependencies_removed:
            logger.warning("Resuming run %s: its installed dependencies were removed after it was packaged; "
                           "the agent is told to install them again", self.run_id)
            self._dependencies_note = DEPENDENCIES_REMOVED_NOTE
        # The resumed prompt is rebuilt from the workspace as it is now, so the
        # checkpoint's thinking blocks belong to a conversation that is gone.
        self._resume_messages = (
            self._drop_stale_thinking(checkpoint.messages, "the run was resumed")
            if checkpoint.phase == "phase2" else None
        )
        self._phase2_stop_reason = checkpoint.phase2_stop_reason
        self._phase2_exited_cleanly = checkpoint.phase2_exited_cleanly
        self._phase2_cut_at_share = checkpoint.phase2_cut_at_share
        # The interrupted run's allowances continue: a resume is not a fresh stall budget.
        self._loop_state = dict(checkpoint.loop_state)
        self._truncation_retries = self._loop_state.pop("truncation_retries", 0)
        self._end_turn_task_nudges = self._loop_state.pop("end_turn_task_nudges", 0)
        self._phase3_interrupted = False
        # On-disk changes survive interruption. Old scheduling history is only
        # relevant to those exact bytes; validation results are always rebuilt.
        self._repair_progress = (
            dict(checkpoint.repair_progress)
            if checkpoint.source_revision == self._workspace_revision() else {}
        )
        self._inventory = checkpoint.inventory
        self._generator_used = checkpoint.generator_used
        self._take_recorded_options(checkpoint.generator_options, checkpoint.generator_used)
        self.target = Target.from_payload(checkpoint.target)
        if checkpoint.modify is not None:
            self._restore_modify_state(checkpoint.modify)
        elif self._generator_used == "generate_web_app" and self.gui_model is not None:
            # Phase 1 recorded it in the process that stopped; the models are the same (``check_resumable``).
            self._screen_output = self._first_screen_output()
        self.executor._generator_files.clear()
        self.executor._generator_files.update(checkpoint.generator_files)
        if checkpoint.files_at_start is not None:
            # Else an older checkpoint: every file now present stays protected.
            self._files_at_start = frozenset(checkpoint.files_at_start)
        self.executor.lock_generators(checkpoint.locked_generators)
        self._compaction_count = checkpoint.compaction_count
        self.tool_calls_log = list(checkpoint.tool_calls_log)
        if any(call.get("tool") in _WRITE_TOOLS_ON_RECORD and call.get("success") and not call.get("rolled_back")
               and str((call.get("input") or {}).get("path")).lower().startswith("readme")
               for call in self.tool_calls_log):
            self.own_readmes.clear()  # the one on disk may be the agent's: only the recorded ones are BESSER's
        self.own_readmes.update(checkpoint.own_readmes)
        # Phase 3 keeps only what ``_model_contract_issues`` holds; the
        # checkpoint's list, restored next, replaces what this appends.
        self._collect_model_contract_issues()
        self._validation_issues = [
            ValidationIssue(i.get("severity", "warning"), i.get("message", ""))
            for i in checkpoint.validation_issues
        ]
        self._requirements = checkpoint.requirements
        self._architecture = checkpoint.architecture
        if checkpoint.routed_stack is not None:
            self._routed, self._unsupported_stack = True, answer_text(checkpoint.routed_stack)
        self._project_fingerprint = checkpoint.project_fingerprint
        from besser.spec_driven_agent.state.checkpoint import restore_api_scenarios
        self._api_scenarios = restore_api_scenarios(checkpoint.api_scenarios)
        # A resumed loop must retain the same definition of done. Rebuild the
        # harness-owned verifier callables from the current workspace/model and
        # reattach them by task text; ordinary LLM-planned tasks need no callable.
        self.executor.restore_tasks(
            checkpoint.tasks,
            verification_tasks=self._deterministic_gap_tasks(),
        )
        self._reattach_frontend_verifier()
        self.executor.restore_evidence(checkpoint.write_evidence)
        self._trace.write(
            EVENT_RUN_START,
            resumed=True,
            mode="modify" if self._modify_mode else "create",
            resume_from_turn=checkpoint.turn,
            resume_phase=checkpoint.phase,
            saved_at=checkpoint.saved_at,
        )
        self._report_architecture()  # the events of the interrupted attempt are gone

        # -- Budget: same rule as the run being resumed (``_generator_used``
        # was just restored from the checkpoint above). Resuming is the
        # common path for a run that previously broke out on a cost_cap /
        # timeout / max_tokens truncation, so this matters here too.
        if self._modify_mode:
            self._apply_modify_budget()
        else:
            self._apply_adaptive_budget()

        # Phase 1 or modify() told the executor; its per-write lint needs it.
        self.executor.set_scaffold_family(self._scaffold_family(), self._instructions)
        if checkpoint.phase == "phase2":
            if self._generator_used is None and self._routed and not self._modify_mode:
                self._drop_unused_generator_tools()
            # The scoped issues are in the system prompt, which is rebuilt:
            # recompute them against the workspace as it is now.
            phase1_issues = self._validate_phase1_output()
            for issue in phase1_issues:
                self._trace.write(EVENT_VALIDATION_ISSUE, phase="phase1_5", message=issue)
            self._trace.write(EVENT_PHASE_ENTER, phase="phase2_resume", compact_threshold=self._compact_threshold())
            self._run_phase2(instructions, extra_issues=(
                self._modify_scoped_issues(phase1_issues) if self._modify_mode else phase1_issues))
            self._trace.write(
                EVENT_PHASE_EXIT, phase="phase2_resume", turns=self.total_turns,
                stop_reason=self._phase2_stop_reason,
                stop_detail=self._phase2_stop_detail,
            )
        else:
            self._drop_redundant_generator_tools()
            self._lock_application_generators()

        self._format_python_output()
        self._create_snapshot()
        self._trace.write(EVENT_SNAPSHOT, before_phase="phase3_resume")
        if (checkpoint.phase == "phase3" or self._phase2_exited_cleanly
                or self._phase2_stop_reason == "validation_required"):
            self._save_phase3_checkpoint()
        self._trace.write(EVENT_PHASE_ENTER, phase="phase3")
        self._run_phase3_validation()
        self._settle_open_setup()
        self._trace_phase3_exit()
        self._modify_end_checks()

        elapsed = time.monotonic() - self._start_time
        self._save_recipe(instructions, elapsed)
        self._remove_snapshot()
        self._finish_checkpoint()
        self._trace_run_end(elapsed, resumed=True)
        return self.output_dir

    # ==================================================================
    # Incremental modify entry point
    # ==================================================================




    # ==================================================================
    # Fix/modify success gate (modify() only)
    # ==================================================================

    # Prefix stamped on a finding promoted because it matches the reported
    # failure. Self-contained and stable so the end-of-run gate can
    # identify a promoted finding regardless of re-collection.
    _FIX_TARGET_PREFIX = "reported-failure: "






    # ==================================================================
    # Model-sync during modify (class-diagram only)
    # ==================================================================

    # Common attribute-type spellings the LLM might return, mapped to the
    # B-UML primitive-type names (``PrimitiveDataType`` only accepts these).
    # Anything unrecognised falls back to ``str`` — a safe, lossless default.
    _PRIMITIVE_TYPE_ALIASES = {
        "str": "str", "string": "str", "text": "str", "varchar": "str",
        "char": "str", "uuid": "str", "email": "str", "url": "str",
        "int": "int", "integer": "int", "number": "int", "long": "int",
        "float": "float", "double": "float", "decimal": "float", "real": "float",
        "bool": "bool", "boolean": "bool",
        "datetime": "datetime", "timestamp": "datetime",
        "date": "date", "time": "time", "timedelta": "timedelta",
        "any": "any", "object": "any", "json": "any",
    }







    # ==================================================================
    # Phase 1: Deterministic generation (no LLM)
    # ==================================================================

    def _time_left(self) -> float | None:
        """Seconds left in the run's runtime budget; None before it starts."""
        if self._start_time is None:
            return None
        return self.max_runtime_seconds - (time.monotonic() - self._start_time)

    def _run_usage_counters(self) -> dict[str, Any]:
        """The client's cumulative token counters and the model serving it, for the run log."""
        usage = self.client.usage
        counters = {key: int(getattr(usage, key, 0) or 0) for key in (
            "api_calls", "input_tokens", "output_tokens", "cache_creation_tokens", "cache_read_tokens")}
        counters["model"] = getattr(usage, "served_model", None) or getattr(self.client, "model", None)
        return counters

    def _safe_usage_counters(self) -> dict[str, Any]:
        """:meth:`_run_usage_counters`, or ``{}`` for a client that keeps none (a test double)."""
        try:
            return self._run_usage_counters()
        except Exception:
            return {}

    def _record_generator_output(self, record: dict) -> None:
        """Log one generator call's files (see ``ToolExecutor.on_generated``)."""
        self._trace.write(EVENT_GENERATOR_OUTPUT, **record)
        if (record.get("tool") == "generate_web_app" and not self._modify_mode and self.gui_model is not None
                and self._screen_output is None):
            self._screen_output = self._first_screen_output()

    def _first_screen_output(self) -> dict | None:
        """``screen_output`` of the models a new web app is generated from, for the recipe.

        From the generation a later modify run repeats and compares with (without the project's
        agent), not from the files just written: a file the agent's presence changes then never
        counts as untouched, so it is never replaced with a version that lacks it."""
        try:
            generated, reason = generate_web_app_frontend(self.domain_model, self.gui_model, self.executor.app_name,
                                                          self._generator_options)
        except Exception as exc:
            generated, reason = None, f"{type(exc).__name__}: {exc}"
        if generated is None:
            logger.warning("The screens were not recorded, so the next modify run does not bring them "
                           "up to the models: %s", reason)
            return None
        return {"besser_version": get_besser_version(), "files": screen_output(generated)}

    def _run_phase1(self, instructions: str) -> None:
        """Select and run the best generator, then inventory the output."""
        # Almost every BESSER generator needs a domain model. When the
        # user drove generation from a state-machine / agent /
        # quantum-only project, there is nothing for Phase 1 to do —
        # skip straight to Phase 2, where the LLM writes from the
        # primary model using write_file / run_command.
        if not any((
            self.domain_model is not None,
            self.agent_model is not None,
            self.object_model is not None,
            self.quantum_circuit is not None,
            self.bpmn_model is not None,
            self.nn_model is not None,
        )):
            logger.info(
                "Phase 1: skipped (no domain_model or quantum_circuit — "
                "primary_kind=%s). LLM writes from scratch in Phase 2.",
                self.primary_kind,
            )
            if self.on_progress:
                # Surface the skip so the progress card shows a `generate`
                # row with a clear "skipped — no model" message instead of
                # silently jumping from `select` to `gap`.
                self.on_progress(0, "__skipped__", "no_model")
            self._decide_target(instructions)
            return

        generator_name = self._select_generator(instructions)

        if generator_name:  # non-empty string = use this generator
            logger.info("Phase 1: Running %s generator", generator_name)
            if self.on_progress:
                self.on_progress(0, generator_name, "generating")

            result = self._start_generator(generator_name, instructions)
            if result.get("status") == "ok":
                self._generator_used = generator_name
                self.executor.set_scaffold_family(
                    self._scaffold_family(), self._instructions)
                self.tool_calls_log.append({
                    "turn": 0, "tool": generator_name,
                    "input": dict(self._generator_options), "success": True,
                })
                self._inventory = self._options_note() + build_inventory(
                    self.output_dir, self.domain_model, generator_name, self._generator_options,
                )
                logger.info("Phase 1: Generated %d files", len(result.get("files", [])))
                if result.get("note") and self.on_phase_details:
                    self.on_phase_details("generate", result["note"])
                self._install_scaffold_frontend_dependencies()
                if self._asks_for_frontend() and not self._has_frontend_files():
                    note = (f"{generator_name} has no UI; the frontend "
                            "will be authored in the customization phase")
                    logger.info("Phase 1: %s", note)
                    if self.on_phase_details:
                        self.on_phase_details("generate", note)
            else:
                error_text = str(result.get("error") or "unknown error")
                self._phase1_failure_reason = f"{generator_name}: {error_text}"
                logger.warning("Phase 1: Generator failed: %s", error_text)
                # Surface the failure on the SSE stream — without this
                # the progress card shows "generating" forever and the
                # user never learns why the scaffold was skipped.
                if self.on_progress:
                    self.on_progress(
                        0, generator_name, f"failed: {error_text[:120]}"
                    )
        else:
            logger.info("Phase 1: No matching generator -- LLM will write from scratch")
            if self.on_progress:
                self.on_progress(0, "__skipped__", "no_generator")
            self._drop_unused_generator_tools()
            unbuilt = self._unsupported_stack and f"{self._unsupported_stack} project" or (
                self.target.description if self.target is not None and not self.target.is_web_app else "")
            if unbuilt and self.on_phase_details:
                self.on_phase_details(
                    "generate", f"No BESSER generator builds a {unbuilt}: it is written from scratch")

    def _start_generator(self, generator_name: str, instructions: str) -> dict:
        """Run the Phase 1 generator with the options that fit the request; its reply. What the request asked for
        and the generator could not do is in the reply's ``note`` and in ``_options_refused``."""
        def run() -> dict:
            try:
                return json.loads(self.executor.execute(generator_name, self._generator_options))
            except (json.JSONDecodeError, TypeError):
                return {"status": "failed", "error": "Generator returned invalid response"}

        self._generator_options = {}
        chosen, refused = self._choose_generator_options(generator_name, instructions)
        # One can need another (launcher=false needs docker=false), so a refused one is tried again after each that fits.
        waiting, tried = list(chosen), {}
        while waiting:
            name = waiting.pop(0)
            refusal = self.executor.options_refusal(generator_name, {**self._generator_options, name: chosen[name]})
            if refusal is None:
                self._generator_options[name] = chosen[name]
                waiting += tried
                tried = {}
            else:
                tried[name] = f"{options_text({name: chosen[name]})} ({refusal})"
        refused += tried.values()
        result = run()
        if result.get("status") != "ok" and self._generator_options:
            refused.append(f"{options_text(self._generator_options)} ({result.get('error')})")
            self._generator_options = {}
            result = run()
        if refused:
            self._options_refused = ("The request asked for something the generator cannot do for this app, so the app was "
                                     "generated without it: " + "; ".join(refused))[:1000]
            logger.warning("Phase 1: %s", self._options_refused)
            if result.get("status") == "ok":
                result["note"] = " ".join(filter(None, (result.get("note"), self._options_refused)))
        return result

    def _choose_generator_options(self, generator_name: str, instructions: str) -> tuple[dict, list[str]]:
        """The options of ``generator_name`` that the request asks for, from one forced call, and what is wrong with
        each one it cannot take; {} when the request names none."""
        spec = generator_of(generator_name)
        tool = options_tool(spec) if spec is not None else None
        if tool is None or not self._can_route():
            return {}, []
        with self._traced_llm_call("generator_options", step="Choosing the options of the app") as call:
            answer = self._chosen_options(tool, options_prompt(spec, user_request(instructions)))
            options, problems = usable_options(spec, answer)
            call.update(outcome="failed" if answer is None else "ok", options=options)
        if answer is None:
            logger.warning("Phase 1: no options were chosen for %s; it runs with its defaults", generator_name)
        if options:
            logger.info("Phase 1: %s runs with %s", generator_name, options_text(options))
        return options, problems

    def _chosen_options(self, tool: dict, prompt: str) -> dict | None:
        """The answer of the forced call of ``tool``, on the cheap planning model first; None without a usable one."""
        system = f"You choose the options of a code generator. Call {tool['name']}, with an empty object for none."
        messages = [{"role": "user", "content": prompt}]
        if self._client_supports_structured_chat():
            response = self._forced_chat(system, messages, tool)
        else:
            try:
                response = self.client.chat(system=system, messages=messages, tools=[tool])
            except Exception as exc:
                logger.warning("Phase 1 (LLM): %s failed (%s)", tool["name"], exc)
                response = None
        def part(block, name: str):
            return block.get(name) if isinstance(block, dict) else getattr(block, name, None)

        blocks = (response or {}).get("content", [])
        for block in blocks:
            if part(block, "type") == "tool_use":
                return part(block, "input") or {}
        return json_object_in("".join(text for block in blocks if isinstance(text := part(block, "text"), str)))

    def _forced_chat(self, system: str, messages: list[dict], tool: dict) -> dict | None:
        """The reply to a call that must use ``tool``: the cheap planning model first, then the primary one. None when
        the provider failed on both."""
        planning_model = getattr(self._step_client("routing"), "planning_model", None)
        for model_override in dict.fromkeys([planning_model, None]):
            try:
                return self.client.chat(system=system, messages=messages, tools=[tool], force_tool=tool["name"],
                                        model_override=model_override)
            except Exception as exc:
                logger.warning("Phase 1 (LLM): %s failed on %s (%s)", tool["name"], model_override or "primary", exc)
        return None

    def _options_note(self) -> str:
        """What the inventory opens with on the generator's options; "" when the request named none."""
        notes = [note for note in (options_note(self._generator_options), self._options_refused) if note]
        return "\n".join(notes) + "\n\n" if notes else ""

    def _take_recorded_options(self, recorded: Any, generator_name: Any) -> None:
        """The options an earlier run recorded for this app (its recipe can come from any repository)."""
        spec = generator_of(generator_name)
        self._generator_options, problems = usable_options(spec, recorded) if spec is not None else ({}, [])
        if problems:
            logger.warning("Recorded options of %s not used: %s", generator_name, "; ".join(problems))

    @property
    def writes_docker(self) -> bool:
        """Whether BESSER may add Docker files to the app: not when the request ruled them out."""
        return self._generator_options.get("docker") is not False

    def _add_component(self, name: str) -> dict:
        """The ``add_component`` tool."""
        if self._generator_used != "generate_web_app" or self.gui_model is None:
            return {"error": "The app has no React frontend that BESSER generated: write the component yourself."}
        started = time.time()
        added, reason = add_component(self.output_dir, name, self.domain_model, self.gui_model,
                                      self.executor.app_name, self._generator_options)
        if added is None:
            return {"error": reason}
        changes = added.changes
        # Kept with the app's options, so that a later run does not take it for one that nothing asked for.
        self._generator_options = {**self._generator_options, "components": list(dict.fromkeys(
            [*self._generator_options.get("components", []), name]))}
        if self._screen_output is not None:
            self._screen_output = {**self._screen_output, "files": {
                **self._screen_output["files"], **screen_output(added.generated)}}
        self.executor.update_generator_files(changes.written, [])
        if changes.written or changes.merged:
            self._record_generator_output(generator_output_record(
                self.output_dir, self.output_dir, changes.written + changes.merged, {}, "generate_web_app", started))
        result = {"status": "ok", "component": added.path, "files_added": changes.added,
                  "files_changed": changes.replaced + changes.merged, "packages": added.packages}
        if not changes.written and not changes.merged:
            result["note"] = "The app has it already: import it."
        elif added.packages:
            result["note"] = "The packages are declared, not installed: run npm install in web_app/frontend to use them here."
        if left := changes.left_to_agent():
            result["left_to_you"] = left
            result["changes_to_apply"] = changes.note()
        return result

    def _select_generator(self, instructions: str = "") -> str | None:
        """
        Pick the best generator using a cheap LLM call or keyword fallback.

        Tries a quick LLM call first (if available), falls back to keyword
        matching. Respects what the user asked for — if they want NestJS,
        returns None so the LLM writes from scratch.
        """
        # A binding override (user-approved preview plan) wins outright —
        # no LLM call, no keywords. Validated upstream against the
        # registered generator tools.
        if self.target_generator_bound:
            # The approved full-stack web app settles the target, so it costs
            # no call; any other approved generator (FastAPI also scaffolds a
            # mobile app's API) still needs the decision.
            if self.target_generator == "generate_web_app":
                self._record_target(Target(WEB_APP, "full-stack web app", True))
            else:
                self._decide_target(instructions)
            if self.target_generator is None:
                logger.info(
                    "Phase 1: caller explicitly selected no deterministic generator"
                )
                return None
            logger.info(
                "Phase 1: using caller-specified generator %s",
                self.target_generator,
            )
            return self.target_generator

        with self._traced_llm_call("routing", step="Routing the request"):
            llm_result = self._select_generator_with_llm(instructions)
        if self.target is None and self._can_route():
            logger.warning(
                "Phase 1: the generator selector did not decide the target; "
                "deciding it with a separate call")
            self._decide_target(instructions)

        self._refuse_unreadable_gui()
        if (llm_result == "generate_baf" and self.target is not None and self.target.is_web_app
                and default_generator(self, instructions) in ("generate_web_app", "generate_fastapi_backend")):
            logger.info("Phase 1: generate_baf answered for a web app; the agent is one part of it")
            llm_result = ""
        # A web app with designed screens is generated from them, whatever backend words the request has.
        if (llm_result in ("", "generate_fastapi_backend") and self.target is not None and self.target.is_web_app
                and self.domain_model is not None and self.gui_model is not None
                and not self._unsupported_stack and not self._requested_architecture):
            logger.info("Phase 1: %s answered for a web app with a GUI model; using generate_web_app",
                        llm_result or "NONE")
            return "generate_web_app"
        if llm_result:
            return llm_result
        # A non-web target never falls back to a web scaffold: keywords would
        # turn "a mobile app with a REST API" back into FastAPI.
        if self.target is not None and self.target.kind == OTHER:
            if llm_result is None:
                logger.warning("Phase 1: no generator decided for a %s; building from scratch",
                               self.target.description or "non-web target")
            return None
        # A stack no generator builds is written from scratch ("a REST API in
        # Go"), whether the selector said NONE or failed and the target call named it.
        if self._unsupported_stack:
            return None
        if llm_result == "":
            # A NONE from the prose protocol carries no stack field: it stands.
            if not self._routed:
                return None
            # A routed NONE for a web app or backend with no unsupported stack
            # contradicts the rules (every Python one gets a generator).
            fallback = default_generator(self, instructions)
            logger.warning("Phase 1: the selector answered NONE for a %s with no unsupported stack; "
                           "using %s", self.target.kind if self.target else "request", fallback)
            return fallback
        # No routing answer at all (the provider failed): the last-resort keywords.
        keyword_result = keyword_generator(self, instructions)
        if keyword_result:
            logger.warning("Phase 1: keyword fallback decided the generator: %s", keyword_result)
            return keyword_result

        fallback = default_generator(self, instructions)
        if fallback:
            logger.warning("Phase 1: no generator decided; defaulting to %s for the loaded models",
                           fallback)
        return fallback

    def _refuse_unreadable_gui(self) -> None:
        """Stop before anything is built: a web app without its designed screens is not the one asked for."""
        issue = next((i for i in self._assembly_issues if i["diagram_type"] == "GUINoCodeDiagram"
                      and i["diagnostic"] != "missing_domain_model"), None)
        if issue is None or self.gui_model is not None or self.target is None or not self.target.is_web_app:
            return
        where = (f"these pages hold a component that cannot be converted: {issue['pages']}" if issue.get("pages")
                 else f"diagram {issue['diagram_id']}, {issue['diagnostic']}")
        raise UnreadableDiagramError(
            f"The GUI diagram could not be read ({where}). The web app would be built without its designed "
            "screens, so nothing was generated. Correct or remove them in the GUI editor and generate again.")

    def _select_generator_with_llm(self, instructions: str) -> str | None:
        """Use a cheap LLM call to pick the best generator for Phase 1."""
        try:
            from besser.spec_driven_agent.agent.tools import get_available_generator_names

            classes = [c.name for c in self.domain_model.get_classes()] if self.domain_model else []

            # Inventory of every available editor model so the selector LLM
            # can prefer generators that match (e.g. quantum circuit → qiskit,
            # state machines present → backend with state-pattern wiring).
            available_models = [f"Domain model: {len(classes)} classes ({', '.join(classes[:10])})"]
            available_models.append(f"GUI model: {'YES' if self.gui_model else 'NO'}")
            available_models.append(f"Agent model: {'YES' if self.agent_model else 'NO'}")
            if self.object_model is not None:
                available_models.append(
                    "Object model: YES (instance data — useful as seeders / fixtures)"
                )
            else:
                available_models.append("Object model: NO")
            if self.state_machines:
                sm_names = ", ".join(getattr(sm, "name", "?") for sm in self.state_machines[:5])
                available_models.append(
                    f"State machines: YES ({len(self.state_machines)}: {sm_names}) — "
                    "behavioural specs that should drive transition guards / event handlers"
                )
            else:
                available_models.append("State machines: NO")
            if self.quantum_circuit is not None:
                available_models.append(
                    "Quantum circuit: YES — prefer generate_qiskit for the circuit code"
                )
            else:
                available_models.append("Quantum circuit: NO")
            if self.bpmn_model is not None:
                available_models.append(
                    "BPMN model: YES - prefer generate_bpmn for executable process XML"
                )
            else:
                available_models.append("BPMN model: NO")
            if self.nn_model is not None:
                available_models.append(
                    "Neural-network model: YES - choose PyTorch or TensorFlow"
                )
            else:
                available_models.append("Neural-network model: NO")

            # Build the generator menu from the tool registry, restricted
            # to generators whose required models are actually loaded.
            # Offering an unavailable generator (e.g. generate_web_app
            # with no GUI model) lets the LLM pick it, Phase 1 fails,
            # and the run silently degrades to expensive from-scratch
            # generation.
            selectable_names = get_available_generator_names(
                has_domain_model=self.domain_model is not None,
                has_gui_model=self.gui_model is not None,
                has_agent_model=self.agent_model is not None,
                has_state_machines=bool(self.state_machines),
                has_quantum_circuit=self.quantum_circuit is not None,
                has_object_model=self.object_model is not None,
                has_bpmn_model=self.bpmn_model is not None,
                has_nn_model=self.nn_model is not None,
            )
            gen_lines = [
                f"- {tool['name']} → {tool['description']}"
                for tool in GENERATOR_TOOLS
                if tool["name"] in selectable_names
            ]

            prompt = (
                f"User request: {user_request(instructions)}\n\n"
                "Available editor models:\n"
                + "\n".join(f"  • {line}" for line in available_models) + "\n\n"
                "Available BESSER generators:\n"
                + "\n".join(gen_lines) + "\n"
                "- NONE → write from scratch (anything no generator above produces: a native mobile or desktop app, a CLI, NestJS, Next.js, Spring Boot, Go, ...)\n\n"
                "RULES:\n"
                "- Pick the generator that best covers the MAIN part of the request\n"
                "- Even if the user asks for more than one thing (backend + frontend), pick the generator for the biggest part\n"
                "- generate_fastapi_backend includes SQLAlchemy + Pydantic — don't pick those separately\n"
                "- generate_web_app includes React + FastAPI + Docker — most complete if GUI available\n"
                "- A web_app target with no GUI model (and no named framework) → "
                "generate_fastapi_backend; its React frontend is written in the customization phase\n"
                "- A web_app target with a domain and a GUI model → generate_web_app, also when the request "
                "mentions a backend, an API, FastAPI or REST; choose freely only when the user asks for an "
                "architecture pattern\n"
                "- If a Quantum circuit is present and the user asks for quantum/Qiskit code → generate_qiskit\n"
                "- If state machines are present, pick the generator that fits the rest of the request — "
                "the LLM in Phase 2 will wire state transitions on top of the generator output\n"
                "- BPMN/workflow/process requests with a BPMN model: generate_bpmn\n"
                "- PyTorch/torch requests with an NN model: generate_pytorch\n"
                "- TensorFlow/Keras requests with an NN model: generate_tensorflow\n"
                "- An Agent model and a request for the agent or chatbot itself → generate_baf; for a web_app "
                "target the agent is one part of it, and the web_app rules above decide\n"
                "- JSON fixture/seed requests with an Object model: generate_json_object\n"
                "- Supabase requests with a Domain model: generate_supabase\n"
                "- Pick a generator only when its output IS what the user wants built. Answer NONE "
                "for an 'other' target (native mobile or desktop app, CLI, game, extension, embedded, "
                "bot) unless a generator above produces exactly that (e.g. Python classes for a Python "
                "library), and for a framework BESSER does not support (NestJS, Next.js, Express, "
                "Spring Boot, Go, Rust). A Python / FastAPI / Django web app or backend always gets a "
                "generator\n"
                "- A backend target ('backend', 'API', 'FastAPI' or 'REST') → generate_fastapi_backend; "
                "'Django' → generate_django for a web_app or a backend\n"
            )

            # Use the main client with a short response.
            # Skip if client doesn't look like a real provider (e.g. mock in tests).
            if not hasattr(self.client, '_client'):
                return None

            registered_names = selectable_names

            # Preferred path: the choose_generator answer (a forced tool call,
            # or the same answer as JSON text on a gateway without one), routed
            # to the cheap planning sibling when one exists. Falls back to the
            # legacy one-word protocol when neither gives a usable answer.
            routing = self._select_generator_structured(
                f"{prompt}\n{TARGET_RULES}\n{STACK_RULES}", registered_names)
            if routing is not None:
                self._record_routing(routing)
                if routing.generator in registered_names and routing.unsupported_stack:
                    logger.warning(
                        "Phase 1 (LLM): %s picked for a %s request, which no generator builds; "
                        "building from scratch", routing.generator, routing.unsupported_stack)
                    return ""
                if routing.generator == "NONE":
                    logger.info("Phase 1 (LLM): Explicitly no generator")
                    return ""
                if routing.generator in registered_names:
                    logger.info("Phase 1 (LLM): Selected %s", routing.generator)
                    return routing.generator

            response = self.client.chat(
                system="You select the best code generator. Reply with only the generator name or NONE.",
                messages=[{"role": "user", "content": (
                    f"{prompt}\nReply with ONLY the generator name or NONE. One word. Nothing else.")}],
                tools=[],
            )

            # Extract the answer
            answer = ""
            for block in response.get("content", []):
                if hasattr(block, "text"):
                    answer = block.text.strip()
                elif isinstance(block, dict) and block.get("type") == "text":
                    answer = block["text"].strip()

            answer = answer.strip().lower().replace("`", "").replace("'", "").replace('"', '')
            logger.info("Phase 1 (LLM): Raw answer: '%s'", answer[:100])

            # Match against EVERY registered generator. Sort by name
            # length descending so longer prefixes win first (e.g.
            # ``generate_python_classes`` before ``generate_python``).
            for gen in sorted(registered_names, key=len, reverse=True):
                if gen in answer:
                    logger.info("Phase 1 (LLM): Selected %s", gen)
                    return gen

            # Only treat as "no generator" if answer is exactly "none"
            # (not just contains "none" — avoids false matches)
            if answer.strip() == "none":
                logger.info("Phase 1 (LLM): Explicitly no generator")
                return ""

            logger.warning("Phase 1 (LLM): Could not parse answer: '%s'", answer[:100])
            return None  # fall through to keyword matching

        except Exception as e:
            logger.warning("Phase 1: the generator selector failed (%s)", e)
            return None

    def _client_supports_structured_chat(self) -> bool:
        """True when ``client.chat`` accepts force_tool / model_override."""
        import inspect
        try:
            sig = inspect.signature(self.client.chat)
        except (TypeError, ValueError):
            return False
        params = sig.parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return True
        return "force_tool" in params and "model_override" in params

    def _can_route(self) -> bool:
        """True when the client is a real provider that can answer ``choose_generator``."""
        return hasattr(self.client, "_client")

    def _select_generator_structured(
        self, prompt: str, registered_names: list[str], *, modify: bool = False,
    ) -> Routing | None:
        """One forced ``choose_generator`` call: the generator and what is built.

        ``modify`` adds the fields only a modify run needs (a target change, a
        failure report). A gateway that ignores ``tool_choice``, or a client with
        no forced tools, is asked for the same answer as JSON text. Returns
        ``None`` when no usable answer came back; the caller decides what to record.
        """
        run_properties = MODIFY_TOOL_PROPERTIES if modify else CREATE_TOOL_PROPERTIES
        stack_properties = MODIFY_STACK_PROPERTIES if modify else STACK_TOOL_PROPERTIES
        choose_tool = {
            "name": "choose_generator",
            "description": (
                "Decide what the user wants built, and select the best BESSER "
                "generator for it, or NONE to write from scratch."
            ),
            "input_schema": {
                "type": "object",
                # A modify run decides the change first, then the target it implies.
                "properties": {
                    **run_properties,
                    **TARGET_TOOL_PROPERTIES,
                    **stack_properties,
                    "generator": {
                        "type": "string",
                        "enum": registered_names + ["NONE"],
                    },
                },
                "required": [
                    *run_properties, *TARGET_TOOL_PROPERTIES, *stack_properties, "generator",
                ],
            },
        }
        if self._client_supports_structured_chat():
            # Both create and modify routing try the cheap planning model first,
            # falling back to the primary model on failure.
            response = self._forced_chat(
                "You select the best code generator. Call choose_generator with your selection.",
                [{"role": "user", "content": prompt}], choose_tool)
            if response is None:
                return None  # every forced call raised: the provider is failing, not the format
            routing = self._routing_in(response)
            if routing is not None:
                return routing
            # The gateway ignored tool_choice: ask for the same answer as text.
        # A client without forced tools, or a gateway that ignored them: the same
        # answer as a JSON object in plain text.
        schema = choose_tool["input_schema"]
        choices = "; ".join(f"{name} is one of {', '.join(field['enum'])}"
                            for name, field in schema["properties"].items() if "enum" in field)
        try:
            response = self.client.chat(
                system="You select the best code generator. Reply with a JSON object holding your selection.",
                messages=[{"role": "user", "content": (
                    f"{prompt}\n\nReply with ONLY a JSON object with the keys "
                    f"{', '.join(schema['required'])}; {choices}.")}],
                tools=[],
            )
        except Exception as exc:
            logger.warning("Phase 1 (LLM): the generator selector failed (%s)", exc)
            return None
        routing = self._routing_in(response)
        if routing is None:
            logger.warning("Phase 1 (LLM): the generator selector gave no usable answer")
        return routing

    @staticmethod
    def _routing_in(response: dict) -> Routing | None:
        """The choose_generator answer in a reply: its tool_use block, else a JSON object in its text."""
        texts = []
        for block in response.get("content", []):
            block_type = getattr(block, "type", None) or (
                block.get("type") if isinstance(block, dict) else None
            )
            if block_type == "tool_use":
                return Routing.from_payload(getattr(block, "input", None) or (
                    block.get("input") if isinstance(block, dict) else None
                ))
            text = getattr(block, "text", None) or (block.get("text") if isinstance(block, dict) else None)
            if isinstance(text, str):
                texts.append(text)
        return Routing.from_text("".join(texts))

    def _decide_target(self, instructions: str) -> None:
        """Decide ``self.target`` when the generator is settled without the selector.

        The same forced call as the selector, with NONE as the only generator.
        """
        if self.target is not None or not self._can_route():
            return
        with self._traced_llm_call("routing_target", step="Routing the request") as call:
            routing = self._select_generator_structured(
                f"User request: {user_request(instructions)}\n\n{TARGET_RULES}\n{STACK_RULES}\n"
                "The generator is already settled: answer generator=NONE.",
                [],
            )
            call["outcome"] = "ok" if routing is not None else "failed"
        if routing is not None:
            self._record_routing(routing)
        if self.target is None:
            # Without a target only the models (a GUI model, a frontend in the scaffold) ask for a frontend.
            logger.warning("Phase 1: target undecided; a frontend is built only if the models have one")
            self._trace.write(EVENT_TARGET, kind=None, description="target undecided")

    def _record_routing(self, routing: Routing) -> None:
        """A create run's routing answer: the target and the stack no generator builds."""
        self._record_target(routing.target)
        if routing.target is not None:
            self._routed = True
            self._unsupported_stack = routing.unsupported_stack
            self._requested_architecture = routing.architecture

    def _record_target(self, target: Target | None) -> None:
        if target is None:
            return
        self.target = target
        logger.info("Phase 1: target %s (%s)", target.kind, target.description)
        self._trace.write(EVENT_TARGET, **target.to_dict())

    # ==================================================================
    # Adaptive response sizing for from-scratch runs
    # ==================================================================

    def _apply_adaptive_budget(self) -> None:
        """Raise only the output-token ceiling for from-scratch runs.

        Called from ``run()`` / ``resume()`` after Phase 1
        has run, so ``self._generator_used`` is authoritative:

        - ``None`` means Phase 1 found nothing to run -- either there was
          no domain/quantum model at all (state-machine/agent-only
          projects), or Phase 1 explicitly decided no registered BESSER
          generator matches the request (e.g. the user asked for Next.js,
          Rust, or Kotlin -- stacks BESSER doesn't scaffold). Either way,
          Phase 2 has NOTHING to build on top of: it authors the entire
          application from nothing, which legitimately needs bigger
          individual responses than the common case (a Python scaffold
          Phase 2 only patches).
        - Anything else means a deterministic generator actually ran --
          the common, cheaper case -- so no response-size adaptation is
          needed.

        Cost and runtime are user-authorised safety rails. They are never
        changed here: a from-scratch run may need more budget, but it must
        stop at the explicit cap rather than silently spending more.
        """
        # Scaffolded runs get the wider ceiling too: a customisation turn writes
        # whole NEW files the scaffold never emitted (React pages, auth modules),
        # and can overrun a 16_384 limit on its very first turn.

        # Widen the per-call output-token limit: a from-scratch run
        # writes large files with no scaffold underneath them, which is
        # far more likely to hit the provider's default max_tokens
        # mid-``write_file`` than the scaffolded case. See
        # llm_client.FROM_SCRATCH_MAX_TOKENS for why raising the limit
        # (rather than chunking/continuing a truncated tool call) is the
        # chosen, lower-risk fix.
        try:
            current_max_tokens = self.client.max_tokens
        except (AttributeError, NotImplementedError):
            # Defensive: a test double / older client without the
            # max_tokens property. Don't fail the run over telemetry.
            current_max_tokens = None
        if current_max_tokens is not None and current_max_tokens < FROM_SCRATCH_MAX_TOKENS:
            logger.info(
                "Adaptive response sizing: raising output-token limit %d -> %d "
                "(generator_used=%s)",
                current_max_tokens, FROM_SCRATCH_MAX_TOKENS, self._generator_used,
            )
            self.client.max_tokens = FROM_SCRATCH_MAX_TOKENS
            self._adaptive_budget_applied = True


    # ==================================================================
    # Phase 1.5: Validate Phase 1 output
    # ==================================================================

    def _validate_phase1_output(self) -> list[str]:
        """
        Validate Phase 1 generator output before handing off to the LLM.

        Checks:
        - Python syntax on all .py files (ast.parse)
        - Dockerfiles reference files that actually exist

        Returns a list of issue strings to feed into gap analysis.
        """
        issues = []
        build_contexts = compose_build_contexts(self.output_dir)

        for fpath in _python_files(self.output_dir):
            syntax_error = python_syntax_error(
                fpath, os.path.relpath(fpath, self.output_dir).replace("\\", "/"))
            if syntax_error:
                issues.append(f"Fix {syntax_error[0].lower()}{syntax_error[1:]}")

        for root, files in walk_app_tree(self.output_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, self.output_dir).replace("\\", "/")

                # Check Dockerfiles reference files that exist
                if fname == "Dockerfile":
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            content = f.read()
                        issues.extend(
                            f"{issue} -- create it or fix the Dockerfile"
                            for issue in dockerfile_copy_issues(
                                self.output_dir, fpath, content, build_contexts)
                        )
                    except Exception:
                        logger.warning("Phase 1 Dockerfile check failed for %s", rel, exc_info=True)

        if issues:
            logger.warning("Phase 1 validation found %d issues: %s", len(issues), issues)
        else:
            logger.info("Phase 1 validation passed -- no issues found")

        return issues

    # ==================================================================
    # Phase 2: LLM customization (scoped tasks)
    # ==================================================================

    _GITIGNORE = (
        "# Generated by BESSER\n"
        "__pycache__/\n*.py[cod]\n*.egg-info/\n"
        ".venv/\nvenv/\nenv/\n"
        "node_modules/\ndist/\nbuild/\n.next/\n"
        "*.db\n*.sqlite\n*.sqlite3\n*.db-journal\n"
        ".env\n.env.*\n!.env.example\n"
        "*.log\n.pytest_cache/\n.DS_Store\n"
    )

    def _drop_unused_generator_tools(self) -> None:
        """Drop ``generate_*`` tools when Phase 1 routes to no BESSER generator (NONE)."""
        if self._generator_used is not None or self.target_generator_bound:
            return
        before = len(self.tools)
        self.tools = [
            t for t in self.tools
            if (t.get("name") if isinstance(t, dict) else None) not in self._GENERATOR_NAMES
        ]
        if len(self.tools) != before:
            logger.info(
                "Phase 1: dropped %d unused generator tool(s) (no BESSER generator selected)",
                before - len(self.tools),
            )

    def _drop_redundant_generator_tools(self) -> None:
        """Remove sub-generator tools the chosen primary already bundles.

        No-op unless ``self._generator_used`` is a known bundling primary
        (see ``_REDUNDANT_GENERATOR_TOOLS_BY_PRIMARY``). Prevents the Phase-2
        agent from emitting duplicate ``pydantic/`` / ``sqlalchemy/`` /
        ``rest_api/`` dirs alongside the assembled ``backend/``.
        """
        redundant = _REDUNDANT_GENERATOR_TOOLS_BY_PRIMARY.get(self._generator_used or "")
        if not redundant:
            return
        before = len(self.tools)
        self.tools = [
            t for t in self.tools
            if (t.get("name") if isinstance(t, dict) else None) not in redundant
        ]
        if len(self.tools) != before:
            logger.info(
                "Phase 2: dropped %d redundant generator tool(s) already "
                "bundled by %s (avoids duplicate output dirs)",
                before - len(self.tools), self._generator_used,
            )

    def _lock_application_generators(self) -> None:
        """Refuse the whole-application generators that would overwrite the app (#666).

        All of them once a primary built the scaffold (this run's Phase 1, or
        the seed's recorded generator in a modify run). In a modify run on any
        other seed, each one whose output folder the seed already has. A
        resumed run keeps the lock its checkpoint recorded.
        """
        if self._generator_used in _APPLICATION_PRIMARY_TOOLS:
            self.executor.lock_generators(_APPLICATION_PRIMARY_TOOLS)
        elif self._modify_mode:
            self.executor.lock_generators(
                tool for tool, folder in _APPLICATION_OUTPUT_DIRS.items()
                if os.path.isdir(os.path.join(self.output_dir, folder))
            )
        locked = self.executor.locked_generators
        if not locked:
            return
        self.tools = [
            t for t in self.tools
            if (t.get("name") if isinstance(t, dict) else None) not in locked
        ]
        logger.info("Phase 2: locked %s, the application they write already exists",
                    ", ".join(sorted(locked)))

    def _offer_test_api(self) -> None:
        """Offer test_api, and the prompt text naming it, only while the workspace holds a
        FastAPI backend it can drive. Called when a phase starts: the tool list opens the
        cached prompt prefix."""
        if self._test_api_tool is None:
            return
        try:
            # Retained scenarios can still be inspected or corrected during repair
            # when the backend has moved or temporarily cannot be discovered.
            self._test_api_offered = bool(self._api_scenarios or self._probeable_backends())
        except Exception:
            logger.warning("Backend discovery failed; test_api stays offered", exc_info=True)
            self._test_api_offered = True
        tools = [t for t in self.tools if (t.get("name") if isinstance(t, dict) else None) != "test_api"]
        if self._test_api_offered:
            names = [t.get("name") if isinstance(t, dict) else None for t in tools]
            tools.insert(names.index("validate_app") if "validate_app" in names else len(tools),
                         self._test_api_tool)
        self.tools = tools

    def _ensure_gitignore(self) -> None:
        """Write a .gitignore into the output root if the run didn't author one."""
        try:
            path = os.path.join(self.output_dir, ".gitignore")
            if not os.path.exists(path):
                with open_plain_write(path, "w", root=self.output_dir, encoding="utf-8") as fh:
                    fh.write(self._GITIGNORE)
                record_generated_files(self.output_dir, [".gitignore"], "gitignore", get_besser_version())
        except OSError:
            logger.debug("could not write .gitignore", exc_info=True)

    def _plan_architecture(self, instructions: str) -> None:
        """Opt-in: plan the architecture, which the prompts then carry (``_architecture_section``).

        One call of its own: gap analysis does not run on every build (no scaffold) and its text
        fallback could not carry a plan. Runs after the generator, whose parts are known then. A
        failure is logged and recorded; the run goes on without a plan.
        """
        if not self.plan_architecture:
            return
        self._settle_architecture(instructions)
        self._report_architecture()

    def _report_architecture(self) -> None:
        """Hand the plan to ``on_architecture``, so the user can look at it while the run goes on."""
        if self.on_architecture is None or self._architecture is None:
            return
        try:
            self.on_architecture(self._architecture)
        except Exception:
            logger.warning("on_architecture callback raised; continuing", exc_info=True)

    def _settle_architecture(self, instructions: str) -> None:
        """Set ``self._architecture``: the plan, or ``failed``."""
        self._architecture = {"status": "failed", "plan": None, "to_build": []}
        if stop := self._budget_stop_reason():
            logger.warning("Architecture planning skipped: %s", stop)
            return
        try:
            scaffold = _architecture_planning.scaffold_plan(
                self._generator_used, getattr(self._app_agent(), "name", None) or "")
            base = self._project_architecture or self._seed_architecture or scaffold
            with self._traced_llm_call("architecture", step=_architecture_planning.PLANNING_STEP) as call:
                answer = _architecture_planning.plan_architecture(
                    self._step_client("architecture"), request=user_request(instructions),
                    target=self.target.description if self.target else "",
                    generator=self._generator_used, inventory=self._inventory, plan=base,
                    edit=_requirements_ledger.latest_user_message(instructions) if self._modify_mode else "",
                    can_call=self._verification_call_allowed,
                )
                call["outcome"] = "failed" if answer is None else "ok"
            if answer is None:
                logger.warning("Architecture planning gave no usable answer; the run goes on without a plan")
                return
            plan = _architecture_planning.changed_plan(base, answer)
            _architecture_planning.component_model(plan)  # raises when it is no valid Component model
        except Exception:
            logger.warning("Architecture planning failed; the run goes on without a plan", exc_info=True)
            return
        # What the app has: the plan it was last built to, so a component the user added to the diagram
        # since is still to build. With nothing known the whole app is, which needs no item.
        built = {c["name"] for c in (
            self._seed_architecture or (base if self._modify_mode else scaffold))["components"]}
        self._architecture = {
            "status": "unchanged" if plan == self._project_architecture else "planned", "plan": plan,
            "to_build": [c["name"] for c in plan["components"] if c["name"] not in built] if built else [],
        }

    def _architecture_section(self) -> str:
        """The planned architecture for a prompt; "" without a plan."""
        plan = self._architecture and self._architecture["plan"]
        return _architecture_planning.plan_section(plan) if plan else ""

    def _run_phase2(self, instructions: str, extra_issues: list[str] | None = None) -> None:
        """Run Phase 2 with Phase 3's share of the clock held back until it returns."""
        self.deadline.hold(self.max_runtime_seconds * _PHASE3_BUDGET_SHARE)
        self._phase2_cut_at_share = False
        try:
            self._run_phase2_turns(instructions, extra_issues)
        finally:
            self.deadline.hold(0)

    def _run_phase2_turns(self, instructions: str, extra_issues: list[str] | None = None) -> None:
        """Run the Phase 2 customisation loop.

        Before starting, do ONE cheap LLM call (~$0.01) to scope the
        work into a focused task list. If that call fails, fall back to
        no checklist — the Phase 2 LLM is smart enough to plan from
        instructions alone.

        Phase 1 validator findings are passed as ``scoped_issues`` so
        they're presented as bugs to fix (separate from the user's
        feature request).
        """
        # Drop sub-generator tools already covered by the chosen primary, so
        # the agent can't scatter redundant pydantic/ sqlalchemy/ rest_api/
        # dirs next to the assembled backend/.
        self._drop_redundant_generator_tools()
        self._lock_application_generators()
        self._offer_test_api()

        # Ship a .gitignore so a pushed/cloned repo doesn't carry caches, a
        # runtime DB, node_modules, or a leaked .env. Deterministic — no LLM.
        self._ensure_gitignore()

        scoped_issues = list(extra_issues) if extra_issues else []
        if self._modify_mode:
            scoped_issues = self._modify_opening_issues(scoped_issues)
        # "Issues to fix" takes blockers only; warnings stay in validate_app, marked advisory.
        scoped_issues.extend(issue for issue in self._validate_app()["issues"]
                             if _classify_issue(issue).severity == "blocker")

        resumed = self._resume_messages is not None
        # A new conversation (or one rebuilt from a checkpoint) holds none of
        # this executor's earlier results.
        self.executor.forget_shown_results()
        if resumed:
            # No new gap analysis: resume() restored the executor's checklist.
            # It lives in the system prompt, which is rebuilt here, so show it
            # again, every item in id order (task_list addresses items by id).
            gap_tasks: list | None = []
            for task in self.executor.task_snapshot():
                closed = ("dropped" if task.get("dropped") else "done" if task["done"]
                          else "blocked" if task["blocked"] else "")
                gap_tasks.append(f"{task['text']} ({closed})" if closed else task)
            messages = list(self._resume_messages or [])
        elif budget_stop := self._budget_stop_reason():
            # Phase 1 / 1.5 can outlast a cap or a cancel; the loop below
            # records the stop reason before any call.
            logger.warning("Phase 2: gap analysis skipped: %s", budget_stop)
            gap_tasks = None
            messages = [self._kickoff_message(instructions)]
        else:
            planner_instructions = self._planner_instructions(instructions)
            with self._traced_llm_call("gap_analysis") as call:
                if self._modify_mode:  # the carried requirements the planner was handed as delivered, not as work
                    call["delivered_requirements"] = [
                        item["id"] for item in self._split_delivered(self._requirements_for_validation())[1]]
                list_the_work = functools.partial(
                    analyze_gaps_via_llm,
                    # The user's words; the notes go apart, as the ledger reads them.
                    instructions=_requirements_ledger.original_request(planner_instructions),
                    assistant_notes=_requirements_ledger.assistant_notes(planner_instructions),
                    generator_used=self._generator_used,
                    domain_model=self.domain_model,
                    # The plan first: a long inventory is cut at its end.
                    inventory="\n\n".join(filter(None, (self._architecture_section(), self._inventory))),
                    # With no generated code the list is the plan of the whole project, which is no simple step.
                    llm_client=self._step_client("gap_analysis" if self._generator_used else "project_plan"),
                    on_progress=self._planning_progress if self.on_progress else None,
                    on_phase_details=self.on_phase_details,
                    generator_failure=self._phase1_failure_reason,
                    modify_mode=self._modify_mode,
                    workspace_files=self._workspace_file_list(),
                    action_endpoints=self._expected_action_endpoints(),
                    enforced_invariants=enforced_invariants(
                        self.output_dir, self._workspace_file_list(), self.domain_model),
                    target=self.target,
                    can_call=self._verification_call_allowed,
                    routed_stack=self._unsupported_stack,
                    previous_target=self._previous_target,
                )
                gap_tasks = list_the_work()
                if (gap_tasks is None and self._step is not None and self._step.second_answered
                        and self._verification_call_allowed()):
                    gap_tasks = list_the_work()  # no task of the second model's list was usable: the first one's turn
                call["outcome"] = "failed" if gap_tasks is None else "ok"
                call["tasks"] = len(gap_tasks or [])
            self._gap_analysis_kind = "failed" if gap_tasks is None else "tasks" if gap_tasks else "empty"
            # The planner list carries the derived-enum initial-state items as text;
            # no other check covers them (see _collect_task_issues).
            enum_items = set(_note_derived_enum_initial_state(
                self.domain_model, _requirements_ledger.original_request(planner_instructions)))
            if gap_tasks and enum_items:
                gap_tasks = [{"text": t, "unchecked": True} if isinstance(t, str) and t in enum_items else t
                             for t in gap_tasks]
            # The planning call may have switched the client to its
            # outage fallback model — surface that before Phase 2 turns.
            self._notify_model_switch()
            messages = [self._kickoff_message(instructions)]

            # Short-circuit: the planner explicitly judged the scaffold
            # sufficient (empty list — distinct from None, which means
            # the analysis failed). Only trusted when a deterministic
            # generator actually ran clean and Phase 1.5 found nothing
            # to fix; Phase 3 validation still runs as the safety net.
            if (
                gap_tasks == []
                and self._generator_used
                and not scoped_issues
                # A modify run must never skip Phase 2: the user asked
                # to add/change a feature on top of the seeded app, so an
                # empty gap list ("scaffold already covers it") is never a
                # reason to no-op here. ``_modify_mode`` is False on the
                # from-scratch path, so run() is unaffected.
                and not self._modify_mode
            ):
                # The planner's prompt already refuses an empty list for auth,
                # payments, styling and the like; the harness's own tasks still
                # keep Phase 2 running.
                _needs_custom = bool(self._deterministic_gap_tasks())
                if _needs_custom:
                    logger.warning(
                        "Phase 2: gap analysis returned empty, but the harness "
                        "has its own checklist tasks; running Phase 2 anyway."
                    )
                    gap_tasks = None  # don't tell Phase 2 "no gaps were found"
                else:
                    logger.info(
                        "Phase 2: skipped — gap analysis found the %s scaffold "
                        "already covers the request",
                        self._generator_used,
                    )
                    self._phase2_exited_cleanly = True
                    self._phase2_stop_reason = "completed"
                    self._phase2_stop_detail = "scaffold already covers the request"
                    if self.on_progress:
                        self.on_progress(
                            1, "__customize_skipped__",
                            "scaffold already covers the request",
                        )
                    return

        # Seed the executor's checklist from the gap tasks PLUS the
        # harness's own deterministic items (e.g. "build the frontend"
        # when a web app was asked and the scaffold has none). The LLM
        # manages it through the ``task_list`` tool and the end_turn
        # gate below refuses to finish while items are open — "done"
        # becomes "the checklist is closed", not "the model said done".
        if not resumed:
            deterministic_tasks = self._deterministic_gap_tasks()
            if deterministic_tasks:
                logger.info(
                    "Seeding %d harness-owned checklist task(s) (e.g. %r)",
                    len(deterministic_tasks),
                    (deterministic_tasks[0].get("text")
                     if isinstance(deterministic_tasks[0], dict)
                     else deterministic_tasks[0])[:80],
                )
                gap_tasks = merge_action_tasks(
                    deterministic_tasks + (gap_tasks or []), self._expected_action_endpoints(),
                )
            if gap_tasks:
                self.executor.set_tasks(gap_tasks)
        self._checklist_size = len(self.executor.task_snapshot())
        self._report_checklist()

        system, prefix_tokens = self._phase2_system_prompt(instructions, scoped_issues, gap_tasks, messages[:1])
        # A repair starts from the same prompt and tools, which the provider has cached.
        self._main_loop_prefix = (getattr(self.client, "model", None), system, self.tools)
        _cost_warning_fired = False
        start_turn = self._resume_from_turn if resumed else 0
        # Clear resume state so a subsequent run() on the same instance
        # starts fresh.
        self._resume_from_turn = 0
        self._resume_messages = None

        # A resume continues the stall state of its checkpoint; a change to the source since
        # then (``progress_revision``) resets it on the first turn, as any source change does.
        saved = self._loop_state if resumed else {}
        last_progress_revision = saved.get("progress_revision") or self._workspace_revision()
        no_source_progress = saved.get("no_source_progress", 0)
        no_information_progress = saved.get("no_information_progress", 0)
        inspected: set[tuple[str, str]] = {tuple(item) for item in saved.get("inspected", [])}
        observed_plans = {self._repair_obligations_revision(), *saved.get("observed_plans", [])}
        observed_results: set[str] = set(saved.get("observed_results", []))
        shown_blocker_report: tuple | None = None
        inspection_nudged = saved.get("inspection_nudged", False)
        # Modify runs: calls since the last change to the app (None before the first).
        quiet_calls: int | None = saved.get("quiet_calls")
        quiet_reminded = saved.get("quiet_reminded", False)
        quiet_read: set[str] = set(saved.get("quiet_read", []))  # files read since the last change to the app

        def remember_loop_state() -> None:
            """What the next checkpoint saves of the locals above."""
            self._loop_state = {
                "progress_revision": last_progress_revision, "no_source_progress": no_source_progress,
                "no_information_progress": no_information_progress, "inspected": sorted(inspected),
                "observed_plans": sorted(observed_plans), "observed_results": sorted(observed_results),
                "inspection_nudged": inspection_nudged, "quiet_calls": quiet_calls,
                "quiet_reminded": quiet_reminded, "quiet_read": sorted(quiet_read)}
        self._phase2_inspection_handoff = ""
        call_limit = self._phase2_call_limit()
        phase2_seconds = self.deadline.work_remaining()
        budget_announced = 0.0
        for turn in range(start_turn, self._turn_guard()):
            if self._tool_calls_executed() >= call_limit:  # Phase 2's share of the work
                self._end_phase2_work_share(call_limit)
                break
            self.total_turns = turn + 1
            self._trace.write(EVENT_TURN_START, turn=turn + 1)

            # -- Cooperative cancellation -------------------------------
            # The runner sets the underlying flag when a user POSTs to
            # /cancel-smart-gen/{run_id}. Bail out at the next turn
            # boundary rather than killing the worker thread.
            if self.deadline.cancelled:
                logger.warning("Cancellation requested — stopping Phase 2 loop")
                self._phase2_stop_reason = "cancelled"
                break
            if self._finish_requested():
                self._hand_off_at_users_request()
                break

            # -- Phase 2's share of the time and spend ----------------------
            if self.deadline.out_of_time():
                self._stop_phase2_on_time()
                break
            # Checked before the call too, so no request starts on a spent share.
            cost_limit = self.max_cost_usd * (1 - _PHASE3_BUDGET_SHARE)
            if self.client.usage.estimated_cost >= cost_limit:  # reached is spent
                logger.warning(
                    "Phase 2 cost share spent before turn %d: $%.4f >= $%.4f",
                    turn + 1, self.client.usage.estimated_cost, cost_limit,
                )
                self._stop_phase2_on_spend()
                break

            logger.info("LLM generation turn %d (%d of %d tool calls made)",
                        turn + 1, self._tool_calls_executed(), call_limit)

            messages = self._maybe_compact(messages, prefix_tokens=prefix_tokens)
            if turn == start_turn:
                self._work_steps.say(STARTING_STEP)
            else:
                self._work_steps.flush()

            call_started = time.monotonic()
            try:
                response, messages = self._infer_with_recovery(
                    messages,
                    lambda history: self._send_fitted(system, self.tools, prefix_tokens, history,
                                                      lambda: self._chat_turn(system, history),
                                                      cost_limit=cost_limit),
                    lambda history: self._maybe_compact(history, recover_overflow=True,
                                                        prefix_tokens=prefix_tokens))
            except InvalidApiKeyError:
                # Auth failures must PROPAGATE so the runner names the key: INVALID_KEY,
                # or INCOMPLETE with the files when the key answered earlier in the run.
                raise
            except CostCapReached as e:
                # Not sent: the dollars left would not pay for the smallest reply.
                logger.warning("Phase 2 stopped before turn %d: %s", turn + 1, e)
                self._stop_phase2_on_spend(cap_spent=e.cap_spent)
                break
            except DeadlineReached as e:
                logger.warning("Phase 2 stopped on turn %d: %s", turn + 1, e)
                if e.cancelled:
                    self._phase2_stop_reason = "cancelled"
                else:
                    self._stop_phase2_on_time()
                break
            except ContextBudgetExceeded as e:
                # Not sent: the served window cannot hold it. A provider error would hide what to change.
                logger.warning("Phase 2 stopped before turn %d: %s", turn + 1, e)
                self._phase2_stop_reason = "context_window"
                self._phase2_stop_detail = str(e)
                break
            except ContextWindowExceeded as e:
                # Sent and refused as too long, and the one recovery inference could not shorten it
                # enough: a retry cannot help, so it is not reported as a provider failure.
                logger.warning("Phase 2 stopped on turn %d: %s", turn + 1, e)
                self._phase2_stop_reason = "context_window"
                self._phase2_stop_detail = PROVIDER_WINDOW_REFUSAL
                break
            except Exception as e:
                logger.error("LLM API call failed on turn %d: %s", turn + 1, e)
                self._phase2_stop_reason = "api_error"
                self._phase2_api_error = str(e)
                self._phase2_quota_exhausted = _is_quota_exhausted(e)
                break
            self._trace.write(EVENT_TURN_END, turn=turn + 1, **self._turn_call_facts(response, call_started))

            # The call may have switched the client to its outage
            # fallback model mid-flight — surface that to the UI.
            self._notify_model_switch()

            # -- Cost cap check (after each API call) ---------------------
            current_cost = self.client.usage.estimated_cost
            # Every turn's cost, the closing end_turn reply included. The token
            # counters show a run that re-bills its history (a low cache hit rate).
            self._trace_cost_update(turn + 1)
            if self.deadline.cancelled:
                self._phase2_stop_reason = "cancelled"
                break
            if not _cost_warning_fired and current_cost > cost_limit * 0.8:
                logger.warning(
                    "Cost at 80%% of Phase 2's share: $%.4f / $%.4f",
                    current_cost, cost_limit,
                )
                _cost_warning_fired = True
            if current_cost > cost_limit:
                logger.warning(
                    "Phase 2 cost share spent: $%.4f > $%.4f",
                    current_cost, cost_limit,
                )
                self._stop_phase2_on_spend()
                break

            if self._resend_written_tool_call(response, messages, "phase2"):
                continue
            if response["stop_reason"] == "end_turn":
                # Checklist gate: the run is not done while gap-analysis
                # items are open. Nudge the model back to work (bounded —
                # a stubborn model that ignores two nudges is let through
                # rather than looping the user's budget away; Phase 3
                # still validates whatever state it left).
                execution_report = self._validate_app()
                # Every observed blocker goes back to the model, which has the context
                # here; Phase 2 hands off only when it ends the turn again on the same
                # tree and the same blockers.
                blockers = [issue for issue in execution_report["issues"]
                            if _classify_issue(issue).severity == "blocker"]
                report_state = (self._workspace_revision(), tuple(blockers))
                open_items = self.executor.open_tasks()
                # A blocked item is work not done: it holds the gate as an open one does.
                blocked_items = self.executor.blocked_tasks()
                _has_verified_open = any(t.get("verify") for t in open_items)
                _nudge_cap = (self._MAX_TASK_NUDGES + 2 if _has_verified_open
                              else self._MAX_TASK_NUDGES)
                # Blockers do not shorten the nudges a verified open item gets: an
                # unchanged blocker report spends one of them instead of handing off.
                verified_nudge = _has_verified_open and self._end_turn_task_nudges < _nudge_cap
                report_blockers = bool(execution_report["blocker_count"])
                repeated_blockers = report_blockers and report_state == shown_blocker_report
                if repeated_blockers and not verified_nudge:
                    self._phase2_stop_reason = "validation_required"
                    self._phase2_stop_detail = "end_turn blocker gate"
                    self._phase2_exited_cleanly = False
                    break
                if report_blockers or ((open_items or blocked_items) and self._end_turn_task_nudges < _nudge_cap):
                    if report_blockers:
                        shown_blocker_report = report_state
                    if not report_blockers or repeated_blockers:
                        self._end_turn_task_nudges += 1
                    logger.info(
                        "end_turn with %d open checklist item(s), %d blocker(s) — nudge %d/%d",
                        len(open_items) + len(blocked_items), execution_report["blocker_count"],
                        self._end_turn_task_nudges, _nudge_cap,
                    )
                    # An empty end_turn reply (no text, no tool calls) is not
                    # replayed: OpenAI-compatible APIs reject an assistant
                    # message with null content and no tool calls (400), and
                    # Anthropic gets an empty turn mid-history.
                    if response["content"]:
                        messages.append(
                            {"role": "assistant", "content": response["content"]}
                        )
                    parts = []
                    if report_blockers:
                        shown = "\n".join(f"  - {issue}" for issue in blockers)
                        more = execution_report["blocker_count"] - len(blockers)
                        parts.append(
                            "Ending the turn ran validate_app, and it still reports these "
                            f"blockers:\n{shown}" + (f"\n  (+{more} more)" if more > 0 else "")
                            + "\nFix them now." + (
                                "" if _has_verified_open
                                and self._end_turn_task_nudges < _nudge_cap else
                                " Ending the turn again without changing them hands "
                                "the run to validation with them unfixed."))
                    if open_items:
                        listing = "\n".join(
                            f"  {t['id']}. {t['text']}" for t in open_items
                        )
                        parts.append(
                            "You ended the turn, but these checklist items "
                            "are still OPEN:\n"
                            f"{listing}\n"
                            "Finish each one now. If an item is already "
                            "complete, mark it with task_list(done=[...]). If "
                            "required work cannot be finished, record "
                            "task_list(blocked=[{id, reason}]). If the user did "
                            "not ask for it, close it honestly with "
                            "task_list(drop=[{id, reason}]) - never mark undone work done. End "
                            "the turn only when every item is closed."
                        )
                    if blocked_items:
                        listing = "\n".join(
                            f"  {t['id']}. {t['text']}" for t in blocked_items
                        )
                        parts.append(
                            "These checklist items are recorded as blocked, so they are "
                            f"reported as not done:\n{listing}\n"
                            "If what blocked one is now possible, do the work and mark it "
                            "done with task_list(done=[...])."
                        )
                    messages.append({
                        "role": "user",
                        "content": [{"type": "text", "text": "\n\n".join(parts)}],
                    })
                    continue
                if open_items or blocked_items:
                    # Released past its nudges with work unfinished: validation takes over, not "completed".
                    self._phase2_stop_reason = "validation_required"
                    self._phase2_stop_detail = "end_turn with unfinished checklist items"
                    self._phase2_exited_cleanly = False
                    break
                logger.info("LLM completed after %d turns", turn + 1)
                self._phase2_exited_cleanly = True
                self._phase2_stop_reason = "completed"
                break

            if response["stop_reason"] == "tool_use":
                messages.append({"role": "assistant", "content": response["content"]})

                tool_blocks = _tool_use_blocks(response["content"])
                self._work_steps.say(batch_step(
                    [(getattr(block, "name", ""), getattr(block, "input", None)) for block in tool_blocks],
                    self.executor.open_tasks()))
                calls_before, shell_changes = len(self.tool_calls_log), self.executor.shell_edits.change_count()
                remaining = call_limit - self._tool_calls_executed()
                tool_results = self._execute_tool_blocks(tool_blocks, turn, remaining=remaining)
                messages.append({"role": "user", "content": tool_results})
                self._report_checklist()
                revision = self._workspace_revision()
                source_changed = revision != last_progress_revision
                if source_changed:
                    inspected.clear()
                    observed_plans.clear()
                    observed_results.clear()
                    inspection_nudged = False  # the next stretch gets its own reminder
                novel_inspection = self._record_novel_inspections(tool_blocks, tool_results, inspected)
                novel_result = self._record_novel_results(tool_blocks, tool_results, observed_results)
                plan = self._repair_obligations_revision()
                novel_plan = plan not in observed_plans
                observed_plans.add(plan)
                # Counted in executed calls, so batching does not change how long a model may verify.
                no_source_progress = 0 if source_changed else no_source_progress + len(tool_blocks)
                no_information_progress = (0 if source_changed or novel_inspection or novel_result or novel_plan
                                           else no_information_progress + len(tool_blocks))
                last_progress_revision = revision
                if self._modify_mode:
                    turn_calls = self.tool_calls_log[calls_before:]
                    if self._changed_app(turn_calls, shell_changes):
                        quiet_calls, quiet_reminded = 0, False
                        quiet_read.clear()
                    elif quiet_calls is not None:
                        # A file's first read since the last change prepares the next edit; a repeat does not.
                        read = {posixpath.normpath(call["input"]["path"].replace("\\", "/")) for call in turn_calls
                                if call["tool"] == "read_file" and call["success"]
                                and isinstance(call.get("input"), dict) and isinstance(call["input"].get("path"), str)}
                        quiet_calls += len(tool_blocks) - len(read - quiet_read)
                        quiet_read |= read
                # After the counting above: the checkpoint keeps this turn's results, so its loop state counts them.
                cancelled = self.deadline.cancelled
                if cancelled or len(tool_blocks) >= remaining:
                    if cancelled:
                        self._phase2_stop_reason = "cancelled"
                    else:
                        self._end_phase2_work_share(call_limit)
                    remember_loop_state()
                    self._save_checkpoint_for_turn(turn + 1, messages, instructions)
                    break
                stagnant = no_information_progress >= self._PHASE2_STAGNANT_CALLS
                # The reminder is always delivered before a handoff: one turn after it, at the earliest.
                handoff = stagnant and inspection_nudged
                quiet_handoff = quiet_reminded and quiet_calls >= self._MODIFY_QUIET_HANDOFF_CALLS
                if quiet_calls is not None and quiet_calls >= self._MODIFY_QUIET_REMINDER_CALLS and not quiet_reminded:
                    quiet_reminded = True
                    messages.append(self._quiet_reminder(quiet_calls))
                if not inspection_nudged and (stagnant or no_source_progress >= self._PHASE2_INSPECTION_CALLS):
                    inspection_nudged = True
                    open_items = self.executor.open_tasks()
                    messages.append({"role": "user", "content": [{"type": "text", "text": (
                        "<system-reminder>You have made "
                        f"{no_source_progress} tool calls without changing source. New results are useful, "
                        "but inspection is bounded. "
                        "Use the code already inspected to implement one coherent missing behavior"
                        + (", or use test_api to verify behavior already present. "
                           if self._test_api_offered else ". ") +
                        "Do not make cosmetic edits to reset progress or repeat unchanged reads or commands. "
                        "If a prerequisite prevents progress, record the concrete blocker. "
                        "The next stage will retain unresolved work, not treat inspection as completion."
                        + ("\n\nThese checklist items are still OPEN; close each one with task_list as done, "
                           "blocked with its reason, or dropped if the user did not ask for it:\n"
                           + "\n".join(f"  {t['id']}. {t['text']}" for t in open_items) if open_items else "")
                        + "</system-reminder>"
                    )}]})
                if self._finish_requested():
                    handoff = True
                    self._hand_off_at_users_request()
                elif handoff:
                    self._phase2_stop_reason = "validation_required"
                    self._phase2_stop_detail = (
                        f"inspection handoff (no source change for {no_source_progress} "
                        f"tool calls, no new information for {no_information_progress})")
                    paths = sorted({path for path, _ in inspected})
                    self._phase2_inspection_handoff = (
                        f"Phase 2 inspected {len(inspected)} distinct successful source excerpts and "
                        f"{len(observed_plans)} task/scenario states since the last source change. "
                        f"No source change for {no_source_progress} tool calls; no new result for "
                        f"{no_information_progress} calls. Inspected paths: {', '.join(paths[:12]) or 'none'}"
                        + (" (additional paths omitted)" if len(paths) > 12 else "")
                        + ". This is an inspection handoff, not verification. Use the listed source and "
                        "concrete diagnostics to implement or verify the next unresolved behavior; avoid restarting a full-file tour."
                    )
                    logger.warning("Phase 2: bounded inspection/no-progress limit; switching to diagnostic-led repair")
                elif quiet_handoff:
                    handoff = True
                    self._phase2_stop_reason = "validation_required"
                    self._phase2_stop_detail = f"edit handoff (no change to the app for {quiet_calls} tool calls)"
                    logger.warning("Phase 2: %s", self._phase2_stop_detail)
                if not handoff:
                    budget_announced, reminder = self._budget_reminder(call_limit, phase2_seconds, budget_announced)
                    if reminder:
                        messages.append(reminder)

                # Per-file modify-loop guard. After the tool_results are
                # appended, check whether the LLM has just made a streak
                # of modify_file calls on a single path. If so, inject a
                # high-salience reminder as a separate user message
                # BEFORE the next LLM call, so the model sees it at
                # response-time (not buried inside a tool_result blob).
                if self._stop_phase2_if_harness_unavailable() or self._apply_edit_loop_guards(
                        messages, where="phase 2"):
                    break

                # Save a checkpoint at the end of every full turn so a
                # crash AFTER tool execution doesn't make the LLM
                # re-execute the same tool calls on resume. We save
                # after appending results so the rehydrated message
                # list starts cleanly with the next assistant turn.
                remember_loop_state()
                self._save_checkpoint_for_turn(
                    turn=turn + 1,
                    messages=messages,
                    instructions=instructions,
                )
                if handoff:
                    break
            elif response["stop_reason"] in ("max_tokens", "length"):
                # The model hit its OUTPUT token limit mid-turn (typically a
                # large write_file). That is not a provider failure — report it
                # honestly as truncation instead of the misleading
                # "unexpected stop_reason: length" provider error.
                # The truncated tool call is intentionally NOT appended to
                # ``messages`` / executed — a partial write_file's JSON
                # arguments are usually invalid, so nothing gets written to
                # disk in a half-finished state. The checkpoint from the
                # last COMPLETE turn stays on disk (Phase 2 didn't exit
                # cleanly, see ``run()``), so the run is resumable.
                current_max_tokens = getattr(self.client, "max_tokens", None)
                logger.warning(
                    "Output token limit reached on turn %d (max_tokens=%s, "
                    "adaptive_budget_applied=%s)",
                    turn + 1, current_max_tokens, self._adaptive_budget_applied,
                )
                # Recoverable: the model can simply emit less next turn, and
                # ending Phase 2 on the FIRST truncation throws whole runs away.
                # Feed the truncation back, bounded by _MAX_TRUNCATION_RETRIES.
                if self._truncation_retries < self._MAX_TRUNCATION_RETRIES:
                    self._truncation_retries += 1
                    messages.append(self._truncation_retry_prompt())
                    logger.warning(
                        "Output truncation recovery %d/%d — asking for a smaller turn",
                        self._truncation_retries, self._MAX_TRUNCATION_RETRIES,
                    )
                    continue

                # Its own stop reason: the provider answered, so it is not a provider error.
                self._phase2_stop_reason = "output_limit"
                self._phase2_api_error = (
                    "The model hit its output token limit"
                    + (f" ({current_max_tokens} tokens)" if current_max_tokens else "")
                    # A run total: a complete turn does not reset the count.
                    + f" on {self._truncation_retries + 1} turns of this run, so "
                    "the generated code may be truncated. The run can be resumed "
                    "to continue from the last completed step, or try a smaller "
                    "scope / fewer files per run."
                )
                break
            elif response["stop_reason"] == "refusal":
                # A provider safety classifier declined the turn (HTTP 200). Its
                # content may hold a cut-off tool call, so nothing is executed.
                category = response.get("refusal_category")
                logger.warning("Model refused the turn (category: %s)", category)
                self._phase2_stop_reason = "api_error"
                self._phase2_api_error = (
                    "the model declined this request"
                    + (f" (safety category: {category})" if category else "")
                    + "; rephrase it or choose another model"
                )
                break
            else:
                logger.warning("Unexpected stop_reason: %s", response["stop_reason"])
                self._phase2_stop_reason = "api_error"
                self._phase2_api_error = f"unexpected stop_reason: {response['stop_reason']}"
                break
        else:
            # No break: the runaway guard on turns ended Phase 2.
            self._phase2_stop_reason = "max_turns"
            self._phase2_stop_detail = f"turn guard reached ({self._turn_guard()} turns)"

    def _finish_requested(self) -> bool:
        return self._should_finish is not None and bool(self._should_finish())

    def _hand_off_at_users_request(self) -> None:
        """The user asked to finish now: Phase 2 hands off to Phase 3 as the edit handoff does."""
        self._phase2_stop_reason = "validation_required"
        self._phase2_stop_detail = FINISH_NOW_DETAIL
        self._phase2_exited_cleanly = False
        logger.warning("Phase 2: %s", self._phase2_stop_detail)

    def _report_checklist(self) -> None:
        """Hand the checklist to ``on_checklist`` when it differs from the last one handed over."""
        if not self.on_checklist:
            return
        items = checklist_items(self.executor.task_snapshot())
        if items == self._checklist_shown:
            return
        self._checklist_shown = items
        try:
            self.on_checklist(items)
        except Exception:
            logger.debug("on_checklist callback raised; continuing", exc_info=True)

    def _planning_progress(self, turn: int, tool: str, status: str, *rest) -> None:
        """``on_progress`` for the planning call: the run card then says what planning does."""
        self._emit_progress(turn, tool, status, *rest)
        if tool == "gap_analysis":
            self._emit_progress(turn, "__planning_step__", PLANNING_STEP)

    def _end_phase2_work_share(self, call_limit: int) -> None:
        """Phase 2 made the tool calls it may make: its share, or, with no share
        kept for repair, the whole budget, a step limit."""
        budget = self._call_budget()
        if call_limit < budget:
            self._hand_off_phase2_share("tool-call", f"{budget - call_limit} of {budget} calls")
        else:
            self._phase2_stop_reason = "max_turns"

    def _stop_phase2_on_time(self) -> None:
        """No LLM call may start in Phase 2: the runtime cap is reached, or only Phase 2's share of it."""
        if self.deadline.cap_reached():
            logger.warning("Runtime cap of %ds reached", self.max_runtime_seconds)
            self._phase2_stop_reason = "timeout"
        else:
            self._hand_off_phase2_share(
                "time", f"{self.max_runtime_seconds * _PHASE3_BUDGET_SHARE:.0f} of {self.max_runtime_seconds} s")

    def _stop_phase2_on_spend(self, cap_spent: bool = False) -> None:
        """Phase 2 spent the cost cap, or only its share of it. ``cap_spent``: what is
        left of the cap cannot pay for the next request (``CostCapReached``)."""
        if cap_spent or self.client.usage.estimated_cost >= self.max_cost_usd:
            self._phase2_stop_reason = "cost_cap"
        else:
            self._hand_off_phase2_share(
                "cost", f"${self.max_cost_usd * _PHASE3_BUDGET_SHARE:.2f} of ${self.max_cost_usd:.2f}")

    def _hand_off_phase2_share(self, meter: str, reserved: str) -> None:
        """Phase 2 used its share of one budget, not the budget: it hands off to
        validation, and Phase 3 decides how the run ends."""
        self._phase2_stop_reason = "validation_required"
        self._phase2_exited_cleanly = False
        self._phase2_cut_at_share = True
        self._phase2_stop_detail = f"{meter} share used ({reserved} reserved for {self._phase3_work()})"
        logger.warning("Phase 2: %s", self._phase2_stop_detail)

    def _phase3_work(self) -> str:
        """What Phase 3 does with the share Phase 2 leaves it."""
        return "validation and repair" if self.auto_fix_issues else "validation"

    def _tool_calls_executed(self) -> int:
        """Tool calls the model's turns executed in this run; Phase 1's generator run is not one."""
        return sum(1 for call in self.tool_calls_log if call.get("turn", 0) > 0)

    def _turn_call_facts(self, response: dict, started: float) -> dict:
        """What a ``turn_end`` records of the turn's model call: the model that served it (the
        provider's name for it when known), its stop reason and the provider's finish reason,
        and its seconds (recovery inside the turn and a fallback switch included)."""
        usage = getattr(self.client, "usage", None)
        return {"model": getattr(usage, "served_model", None) or getattr(self.client, "model", None),
                "stop_reason": response.get("stop_reason"),
                "finish_reason": response.get("provider_finish_reason"),
                "seconds": round(time.monotonic() - started, 1)}

    def _call_budget(self) -> int:
        """The run's work budget in executed tool calls."""
        return self.max_turns * _CALLS_PER_TURN

    def _turn_guard(self) -> int:
        """Turns after which the run stops whatever budget is left: a runaway guard."""
        return self.max_turns * _CALLS_PER_TURN

    def _phase2_call_limit(self) -> int:
        """Tool calls Phase 2 may make; with auto-fix on the rest is kept for Phase 3's repair loop."""
        budget = self._call_budget()
        return budget - int(budget * _PHASE3_BUDGET_SHARE) if self.auto_fix_issues else budget

    # Above this the request is not repeated as the first user message. The
    # system prompt already carries it whole ("## User request"), and a second
    # copy is re-sent on every turn: a 64k-char specification is ~16k tokens a
    # turn, on every provider that does not cache the prefix. A short request
    # stays in the user turn, where the copy costs next to nothing.
    _KICKOFF_INLINE_REQUEST_CHARS = 2_000
    _KICKOFF_POINTER = (
        "Implement the request in the \"User request\" section of your "
        "instructions. It is given there in full, word for word: work from "
        "that text, to its last line."
    )

    def _kickoff_message(self, instructions: str) -> dict:
        """The first user turn of Phase 2: the request, or a pointer to it."""
        if len(instructions) <= self._KICKOFF_INLINE_REQUEST_CHARS:
            return {"role": "user", "content": instructions}
        return {"role": "user", "content": self._KICKOFF_POINTER}

    def _truncation_retry_prompt(self) -> dict:
        """The user turn asking a truncated model to emit less (Phase 2 and 3)."""
        # The limit the cut-off request was sent with (fitted to the window), else the client's.
        current_max_tokens = getattr(self, "_sent_max_tokens", None) or getattr(self.client, "max_tokens", None)
        limit = getattr(self.client, "output_limit", None)
        if isinstance(limit, int) and isinstance(current_max_tokens, int):
            current_max_tokens = min(limit, current_max_tokens)
        return {"role": "user", "content": [{
            "type": "text",
            "text": (
                "Your previous response was CUT OFF at the output "
                "token limit"
                + (f" ({current_max_tokens} tokens)"
                   if current_max_tokens else "")
                + ", so it was discarded and NOTHING was written to "
                "disk. Do not repeat it as-is. Emit a SMALLER turn: "
                "one file per tool call, and at most one or two tool "
                "calls in this turn. Continue from where you left "
                "off — re-state only what you still need to write."
            ),
        }]}

    def _changed_app(self, calls: list[dict], shell_changes: int) -> bool:
        """Whether ``calls`` landed a write tool on, or a shell command edited (after the first
        ``shell_changes`` command changes), a file of the app: one there at the start or a
        generator's, one a task names, or a new file the app names by path. A new file nothing
        names by path, such as a check script the run wrote for itself, is not one."""
        paths = {posixpath.normpath(call["input"]["path"].replace("\\", "/")) for call in calls
                 if call["tool"] in _WRITE_TOOLS_ON_RECORD and call["success"]
                 and isinstance(call.get("input"), dict) and isinstance(call["input"].get("path"), str)}
        paths.update(self.executor.shell_edits.edited(since=shell_changes))
        earlier, named = self._files_at_start | self.executor._generator_files, self._task_named_paths()
        new = paths - earlier - named
        if paths - new:
            return True
        reached = reached_new_files(self.output_dir, earlier, named) if new else set()
        return any(os.path.isfile(os.path.join(self.output_dir, path)) and (reached is None or path in reached)
                   for path in new)

    def _task_named_paths(self) -> set[str]:
        return {path for task in self.executor.task_snapshot() for path in task_paths(task["text"])}

    def _scratch_files(self) -> list[str]:
        """New files no task and no other delivered file names."""
        return unreferenced_new_files(self.output_dir, self._files_at_start | self.executor._generator_files,
                                      self._task_named_paths())

    def _quiet_reminder(self, calls: int) -> dict:
        """Sent once a modify run has gone ``calls`` tool calls without changing the app."""
        open_items = self.executor.open_tasks()
        return {"role": "user", "content": [{"type": "text", "text": (
            f"<system-reminder>The last {calls} tool calls changed no file of the app."
            + ("\nThese checklist items are still OPEN:\n"
               + "\n".join(f"  {t['id']}. {t['text']}" for t in open_items)
               + "\nClose each one that is finished with task_list(done=[...]), record one you cannot "
               "finish as blocked with its reason, and drop one the user did not ask for."
               if open_items else "")
            + "\nvalidate_app is the check for this change. If you make no further change to the app, "
            "the run moves on to its final checks.</system-reminder>"
        )}]}

    @staticmethod
    def _record_novel_results(tool_blocks, tool_results, seen) -> bool:
        """Credit a successful result of any tool but ``read_file`` that was not
        seen before; a failed call or command is no progress. Digits and UUIDs are
        masked, so ports, ids, timings and timestamps do not make a repeated
        command look new."""
        names = {block.id: block.name for block in tool_blocks}
        novel = False
        for result in tool_results:
            name, content = names.get(result.get("tool_use_id")), result.get("content")
            if name in (None, "read_file") or not isinstance(content, str):
                continue
            try:
                payload = json.loads(content)
            except (TypeError, ValueError):
                payload = None
            if isinstance(payload, dict) and (payload.get("error") or payload.get("success") is False
                                              or payload.get("exit_code") not in (None, 0)):
                continue
            masked = _re.sub(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}|[0-9]+", "0", content)
            key = hashlib.sha256(f"{name}\0{masked}".encode("utf-8")).hexdigest()
            if key not in seen and len(seen) < 1000:
                seen.add(key)
                novel = True
        return novel

    # Shares of Phase 2's budget at which the model is told what is left.
    _BUDGET_REMINDER_AT = (0.5, 0.75, 0.9)

    def _budget_reminder(self, call_limit: int, phase2_seconds: float | None,
                         announced: float) -> tuple[float, dict | None]:
        """The highest share of Phase 2's budget now used, and the message telling the
        model what is left when it passed a share not announced yet. Sent after tool
        results, never in the system prompt, so the cached prefix does not change."""
        calls_left = call_limit - self._tool_calls_executed()
        cost_limit = self.max_cost_usd * (1 - _PHASE3_BUDGET_SHARE)
        spent = self.client.usage.estimated_cost
        seconds_left = self.deadline.work_remaining()
        used = max(1 - calls_left / call_limit, spent / cost_limit if cost_limit > 0 else 0.0,
                   1 - seconds_left / phase2_seconds if seconds_left is not None and phase2_seconds else 0.0)
        reached = max((mark for mark in self._BUDGET_REMINDER_AT if used >= mark), default=0.0)
        if reached <= announced:
            return announced, None
        left = [f"{max(0, calls_left)} tool calls"]
        if seconds_left is not None:
            left.append(f"{max(0.0, seconds_left) / 60:.0f} minutes")
        if spent > 0:  # a model with no price reports none
            left.append(f"${max(0.0, cost_limit - spent):.2f}")
        text = (f"<system-reminder>{reached:.0%} of this phase's budget is used. About {', '.join(left)} "
                f"remain before the run moves on to {self._phase3_work()}. Keep working through the open "
                "items. Record any you cannot finish with what remains as blocked in task_list, with "
                "the reason; never mark undone work done."
                "</system-reminder>")
        return reached, {"role": "user", "content": [{"type": "text", "text": text}]}

    @staticmethod
    def _record_novel_inspections(tool_blocks, tool_results, seen) -> bool:
        """Credit successful new read output, not new arguments or failed reads."""
        blocks = {block.id: block for block in tool_blocks}
        novel = False
        for result in tool_results:
            block = blocks.get(result.get("tool_use_id"))
            if block is None or block.name != "read_file" or not isinstance(block.input, dict):
                continue
            payload = parse_tool_result(result.get("content", ""))
            if not isinstance(payload, dict) or payload.get("error") or not isinstance(payload.get("content"), str):
                continue
            content = payload["content"]
            path = block.input.get("path")
            if not content.strip() or not isinstance(path, str):
                continue
            path = os.path.normcase(os.path.normpath(path.replace("\\", "/"))).replace("\\", "/")
            key = (path, hashlib.sha256(content.encode("utf-8")).hexdigest())
            if key not in seen and len(seen) < 1000:
                seen.add(key)
                novel = True
        return novel

    # Keys worth keeping in the trace when a tool reports them. Without them
    # a failed call records only ``status: error`` with no reason, and the
    # failure cannot be diagnosed afterwards.
    _TRACE_DIAG_TEXT = ("error", "note", "advice", "warning", "matched_by",
                        "did_you_mean", "diagnostic_message", "rejection_kind", "edit_recovery", "cause")
    _TRACE_DIAG_MAX_CHARS = 400

    def _emit_progress(self, turn: int, tool: str, status: str,
                       detail: str | None = None) -> None:
        """Fire ``on_progress``, tolerating a callback that predates `detail`.

        ``on_progress`` is public API of a published package, so a caller may
        still supply the original three-argument callback. Passing four
        arguments unconditionally would raise TypeError for them; the detail is a
        diagnostic nicety and must never break a run.
        """
        if not self.on_progress:
            return
        if not getattr(self, "_progress_takes_detail", True):
            try:
                self.on_progress(turn, tool, status)
            except Exception:
                logger.debug("on_progress callback raised; continuing", exc_info=True)
            return
        try:
            self.on_progress(turn, tool, status, detail)
        except TypeError:
            self._progress_takes_detail = False
            try:
                self.on_progress(turn, tool, status)
            except Exception:
                logger.debug("on_progress callback raised; continuing", exc_info=True)
        except Exception:
            logger.debug("on_progress callback raised; continuing", exc_info=True)

    @classmethod
    def _trace_diagnostics(cls, result: str) -> dict:
        """Bounded diagnostic fields from a tool result, for the trace.

        Deliberately truncated: a trace line must stay greppable, and
        ``did_you_mean`` can carry a whole file excerpt. Never raises — a
        malformed result must not break the run it is describing.
        """
        try:
            obj = json.loads(result)
        except (json.JSONDecodeError, TypeError, ValueError):
            return {}
        if not isinstance(obj, dict):
            return {}
        diag: dict = {}
        for key in cls._TRACE_DIAG_TEXT:
            value = obj.get(key)
            if value:
                text = value if isinstance(value, str) else str(value)
                if len(text) > cls._TRACE_DIAG_MAX_CHARS:
                    text = text[:cls._TRACE_DIAG_MAX_CHARS] + "…[truncated]"
                diag[key] = text
        # Per-write diagnostics are a list; the COUNT is the useful signal,
        # the bodies are already in the tool_result the model saw.
        findings = obj.get("diagnostics")
        if isinstance(findings, list) and findings:
            diag["diagnostics_count"] = len(findings)
        return diag

    # Tools whose effect is a WRITE to a specific path. Two of these on the
    # same path inside one turn must not run concurrently: each does
    # read -> transform -> write, so racing them silently drops the earlier
    # edit (last writer wins).
    # With ``add_component``, which writes the generator's files too.
    _GENERATOR_NAMES = frozenset(tool["name"] for tool in GENERATOR_TOOLS) | {"add_component"}
    _WRITE_TOOLS = frozenset({"modify_file", "replace_file_lines", "write_file", "delete_file"})
    # Tools that read the whole workspace rather than one path. In a batch that
    # writes, each sees exactly the writes the model put before it.
    _WORKSPACE_READ_TOOLS = frozenset({"list_files", "search_in_files"})

    def _serial_key(self, block, written_paths: frozenset[str] = frozenset()) -> str:
        """Group shell calls together and order file access on paths written in this batch."""
        name = getattr(block, "name", "")
        args = getattr(block, "input", None)
        # Shell calls share the workspace, its venv and the probe's state file;
        # run in parallel they killed each other's processes and crossed ports.
        if name in _SHELL_TOOLS:
            return "shell"
        if (name in self._WRITE_TOOLS or name == "read_file") and isinstance(args, dict):
            path = args.get("path")
            if isinstance(path, str) and path.strip():
                normalized = os.path.normcase(
                    os.path.normpath(path.replace("\\", "/").strip())
                ).replace("\\", "/")
                key = "path:" + normalized
                if name != "read_file" or key in written_paths:
                    return key
        return "id:" + str(getattr(block, "id", id(block)))

    def _execute_tool_blocks(self, tool_blocks: list, turn: int, *, remaining: int | None = None) -> list[dict]:
        """
        Execute tool call blocks, in parallel where that is SAFE.

        For a path written in this batch, reads and writes run in model order;
        a search or listing sees the writes before it and none after it.
        Independent file groups still run concurrently.

        Args:
            tool_blocks: List of tool_use content blocks from the LLM response.
            turn: Current turn number.
            remaining: Maximum calls this batch may dispatch, in the model's order.

        Returns:
            List of tool_result dicts, ordered to match ``tool_blocks``.
        """
        # Set before any block runs so every tool_call event in this turn can
        # report it. A model that emits ONE call per turn needs ~4x the turns of
        # one that batches, which makes MAX_TURNS mean wildly different things
        # per model — invisible unless this is recorded.
        self._blocks_in_turn = len(tool_blocks)
        # Calls finish (and are traced) out of order; this keeps the model's.
        self._batch_index = {id(block): index for index, block in enumerate(tool_blocks)}
        self._result_chars_cap = self.executor.result_chars_cap = self._result_share(len(tool_blocks))
        try:
            if remaining is None or len(tool_blocks) <= remaining:
                return self._run_tool_blocks(tool_blocks, turn)

            # Admit in model order before validation reordering or parallel dispatch.
            remaining = max(0, remaining)
            logger.warning("Tool-call budget admits %d of %d calls in turn %d", remaining, len(tool_blocks), turn + 1)
            results = self._run_tool_blocks(tool_blocks[:remaining], turn)
            results.extend(self._skipped_tool(block, "tool-call budget reached") for block in tool_blocks[remaining:])
            return results
        finally:
            self._result_chars_cap = self.executor.result_chars_cap = None

    def _result_share(self, calls: int) -> int | None:
        """Characters each of ``calls`` results may bring into the history: an equal share
        of what the last fitted request left of the served window, at least
        ``_MIN_RESULT_CHARS``. None on an unknown window: the tools' fixed caps apply."""
        room, self._result_room_tokens = getattr(self, "_result_room_tokens", None), None
        if room is None:
            return None
        return max(_MIN_RESULT_CHARS, room * _CHARS_PER_TOKEN // max(1, calls))

    @staticmethod
    def _skipped_tool(block, reason: str) -> dict:
        return {"type": "tool_result", "tool_use_id": block.id,
                "content": dumps_for_model({"status": "skipped", "error": reason})}

    def _run_tool_blocks(self, tool_blocks: list, turn: int) -> list[dict]:
        """``_execute_tool_blocks`` without the per-turn bookkeeping, so the
        validation split below can recurse without resetting the batch count."""
        if not tool_blocks:
            return []

        if len(tool_blocks) == 1:
            return [self._run_one_tool(tool_blocks[0], turn)]

        # Validation must see the completed batch, not race an in-flight edit.
        validation_names = {"validate_app", "test_api", "task_list"}
        validations = [b for b in tool_blocks if getattr(b, "name", None) in validation_names]
        if validations:
            results = self._run_tool_blocks([b for b in tool_blocks if b not in validations], turn)
            results.extend(self._run_one_tool(b, turn) for b in validations)
            order = {b.id: index for index, b in enumerate(tool_blocks)}
            return sorted(results, key=lambda result: order[result["tool_use_id"]])

        # A generator can replace several files. Complete work on either side
        # of it in model order. Shell calls also need this barrier around writes.
        names = [getattr(block, "name", None) for block in tool_blocks]
        exclusive = self._GENERATOR_NAMES
        if not self._WRITE_TOOLS.isdisjoint(names):
            exclusive = exclusive | _SHELL_TOOLS
        if not exclusive.isdisjoint(names):
            results = []
            start = 0
            for index, name in enumerate(names):
                if name in exclusive:
                    results.extend(self._run_tool_blocks(tool_blocks[start:index], turn))
                    results.append(self._run_one_tool(tool_blocks[index], turn))
                    start = index + 1
            results.extend(self._run_tool_blocks(tool_blocks[start:], turn))
            return results

        # A search or listing is a barrier between the writes on either side
        # of it. Consecutive workspace reads hold no write, so they stay parallel.
        if not self._WRITE_TOOLS.isdisjoint(names) and not self._WORKSPACE_READ_TOOLS.isdisjoint(names):
            first = next(i for i, name in enumerate(names) if name in self._WORKSPACE_READ_TOOLS)
            end = first
            while end < len(names) and names[end] in self._WORKSPACE_READ_TOOLS:
                end += 1
            results = self._run_tool_blocks(tool_blocks[:first], turn)
            results.extend(self._run_tool_blocks(tool_blocks[first:end], turn))
            results.extend(self._run_tool_blocks(tool_blocks[end:], turn))
            return results

        written_paths = frozenset(self._serial_key(b) for b in tool_blocks
                                  if getattr(b, "name", None) in self._WRITE_TOOLS)
        groups: dict[str, list] = {}
        for block in tool_blocks:
            groups.setdefault(self._serial_key(block, written_paths), []).append(block)

        serialized = sum(1 for blocks in groups.values() if len(blocks) > 1)
        if serialized:
            logger.info(
                "Executing %d tool calls in %d group(s); %d group(s) serialized "
                "(same write target)", len(tool_blocks), len(groups), serialized,
            )
        else:
            logger.info("Executing %d tool calls in parallel", len(tool_blocks))

        def _run_group(blocks: list) -> list[dict]:
            # Sequential within a group so same-path edits compose. Keep one
            # result per call even if tracing/progress code around a tool raises
            # unexpectedly; a sibling result must never disappear.
            return [self._run_one_tool(block, turn) for block in blocks]

        tool_results: list[dict] = []
        with ThreadPoolExecutor(max_workers=_MAX_PARALLEL_WORKERS) as pool:
            # Each group runs in a copy of this thread's context: the run's deadline and id.
            futures = {pool.submit(contextvars.copy_context().run, _run_group, blocks): blocks
                       for blocks in groups.values()}
            for future in as_completed(futures):
                blocks = futures[future]
                try:
                    tool_results.extend(future.result())
                except Exception as e:
                    logger.error("Parallel tool execution failed for %s: %s",
                                 getattr(blocks[0], "name", "?"), e)
                    for block in blocks:
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": dumps_for_model({"error": f"Execution failed: {e}"}),
                        })

        # Restore the model's block order so tool_result pairing is stable.
        block_id_order = {block.id: i for i, block in enumerate(tool_blocks)}
        tool_results.sort(key=lambda r: block_id_order.get(r["tool_use_id"], 0))
        return tool_results

    def _run_one_tool(self, block, turn: int) -> dict:
        try:
            return self._execute_single_tool(block, turn)
        except Exception as exc:
            logger.exception("Tool orchestration failed for %s", getattr(block, "name", "?"))
            return {"type": "tool_result", "tool_use_id": block.id,
                    "content": dumps_for_model({"error": f"Execution failed: {exc}"})}

    def _execute_single_tool(self, block, turn: int) -> dict:
        """Execute a single tool call and return the tool_result dict."""
        if self.deadline.cancelled:
            return self._skipped_tool(block, "the run was cancelled")
        # "" for a call that names no tool: the executor refuses it by name.
        tool_name = getattr(block, "name", None) or ""
        logger.info("Executing tool: %s", tool_name)

        if tool_name not in _READONLY_TOOLS:
            # Loop detection keys on (tool, path) when the tool targets a
            # file: a from-scratch run legitimately calls write_file
            # dozens of times in a row on DIFFERENT paths — that is
            # progress, not a loop. Same tool on the SAME path (or a
            # path-less tool like run_command repeated verbatim by name)
            # still trips the guard.
            loop_key = tool_name
            if isinstance(block.input, dict):
                raw_loop_path = block.input.get("path")
                if isinstance(raw_loop_path, str) and raw_loop_path.strip():
                    loop_key = f"{tool_name}:{raw_loop_path.replace(chr(92), '/').strip()}"
        elif tool_name == "task_list":
            # Bookkeeping is not a loop when it works, which is why task_list
            # is read-only for loop purposes. A streak of REFUSED calls (e.g.
            # marking items done one per turn while their checks fail) is a
            # loop. _is_stuck only fires when every call in the window
            # failed, so a healthy batch still never trips it.
            loop_key = "task_list"
        else:
            loop_key = None

        # Track (tool, path) for the per-file modify streak guard. We record
        # ALL tools so that unrelated work between modify calls breaks the
        # streak. ``read_file`` captures its path too: re-reading the very
        # file you have just failed to edit is part of the flail, not a
        # break from it; treating it as a break lets a modify/read
        # alternation on one file run unchecked.
        # ``replace_file_lines`` counts as an edit: the recovery ladder
        # steers a flailing model straight into it, so recording it as a
        # path-less tool would let reaching recovery disarm this guard.
        # Every other tool gets ``path=None`` and so trips the check in
        # ``_consecutive_modify_on_same_file``.
        target_path = None
        if tool_name in _EDIT_STREAK_TOOLS and isinstance(block.input, dict):
            raw_path = block.input.get("path")
            if isinstance(raw_path, str):
                # Normalise for stable comparison across mixed
                # separators (Windows ``\`` vs POSIX ``/``).
                target_path = raw_path.replace("\\", "/").strip()
        self._recent_modify_targets.append((tool_name, target_path))
        # Room for the threshold's worth of modify calls PLUS an interleaved
        # read after each, so the alternating shape still fits the window.
        _window = self._PER_FILE_MODIFY_THRESHOLD * 4
        if len(self._recent_modify_targets) > _window:
            self._recent_modify_targets = self._recent_modify_targets[-_window:]

        activity = self.on_tool_activity
        detail = (_tool_call_detail(tool_name, block.input, getattr(self, "_blocks_in_turn", 1))
                  if activity or self.on_progress else None)
        call_id = uuid.uuid4().hex if activity else ""

        def publish(status: str) -> None:
            if activity:
                try:
                    activity(turn + 1, tool_name, call_id, status, detail)
                except Exception:
                    logger.debug("Tool activity callback raised", exc_info=True)

        if activity:
            publish("executing")
        elif self.on_progress:
            self._emit_progress(turn + 1, tool_name, "executing", detail)

        started = time.monotonic()
        if self.deadline.cancelled:
            publish("skipped")
            return self._skipped_tool(block, "the run was cancelled")
        try:
            execution = self.executor.execute_typed(tool_name, block.input, offered_tools=self.tools)
        except Exception:
            publish("error")
            raise
        publish("done" if execution.succeeded else "error")
        seconds = round(time.monotonic() - started, 3)
        # The project's own file in a folder a build writes to: the delivery keeps it by this record.
        if tool_name in _WRITE_TOOLS_ON_RECORD and execution.succeeded or tool_name in _SHELL_TOOLS:
            self._record_project_files(tool_name, block.input)
        # A landed edit may have satisfied a checkable item. Close it here
        # rather than making the model spend turns arguing for it.
        if execution.succeeded and tool_name in _WRITE_TOOLS_ON_RECORD:
            if isinstance(block.input, dict) and isinstance(block.input.get("path"), str):
                self.executor.shell_edits.note_write(posixpath.normpath(block.input["path"].replace("\\", "/")))
            closed = self.executor.autoclose_verified_tasks()
            if closed:
                execution.payload["checklist_closed"] = closed
                logger.info("Auto-closed %d verified checklist item(s): %s",
                            len(closed), [item["id"] for item in closed])
        # read_file clips itself, so its read_id never covers lines the model did not see.
        cap = getattr(self, "_result_chars_cap", None)
        if cap is not None and tool_name != "read_file":
            clip_bulk_body(execution.payload, cap)
        result = tool_result_text(tool_name, target_path or "", execution.payload)
        success = execution.succeeded
        # A call the server could not run is no step of the model's: neither _is_stuck nor the
        # per-file streak sees it, and Phase 2 stops on a run of them instead. A read between
        # refusals neither counts nor resets (it fixes nothing, and reads may run in parallel
        # with run_command; anything else runs serially with it, so the count is deterministic).
        harness = not success and execution.payload.get("cause") == HARNESS_CAUSE
        if harness:
            self._harness_refusals_in_a_row += 1
        elif tool_name not in _READONLY_TOOLS:
            self._harness_refusals_in_a_row = 0
        if harness:
            loop_key = None
            entry = (tool_name, target_path)
            for index in range(len(self._recent_modify_targets) - 1, -1, -1):
                if self._recent_modify_targets[index] == entry:
                    del self._recent_modify_targets[index]
                    break

        if loop_key is not None:
            self._recent_tool_calls.append((loop_key, success))
            # Cap the ring buffer so long runs don't leak memory. Keeping
            # 2x the loop threshold is plenty — _is_stuck() only checks
            # the tail.
            if len(self._recent_tool_calls) > self._LOOP_THRESHOLD * 2:
                self._recent_tool_calls = self._recent_tool_calls[-self._LOOP_THRESHOLD * 2 :]

        if loop_key is not None and not success and self._is_stuck():
            logger.warning("Possible loop: %s", tool_name)
            try:
                result_obj = json.loads(result)
            except (json.JSONDecodeError, TypeError):
                result_obj = result
            if not isinstance(result_obj, dict):
                result_obj = {"result": result_obj}
            result_obj["warning"] = (
                f"'{tool_name}' has failed {self._LOOP_THRESHOLD} times in a row "
                "on the same target. Do not repeat it; take a different action."
                if tool_name != "task_list" else
                f"{self._LOOP_THRESHOLD} task_list calls in a row were refused. "
                "Marking an item done is bookkeeping, not progress, and the "
                "checklist will keep refusing items you have not implemented. "
                "Stop closing items: open the file named by the next unresolved "
                "task and make the change; a checked item closes by itself once its check passes."
            )
            result = dumps_for_model(result_obj)

        if not success:
            try:
                failure = json.loads(result)
            except (TypeError, ValueError):
                failure = {}
            self._recent_tool_failures.append({
                "tool": tool_name,
                "path": block.input.get("path", "") if isinstance(block.input, dict) else "",
                "error": str(failure.get("error", execution.status))[:600],
                "rejection_kind": str(failure.get("rejection_kind", ""))[:80],
            })
            self._recent_tool_failures = self._recent_tool_failures[-8:]

        logged_input = _trace_safe_input(tool_name, block.input)
        self.tool_calls_log.append({
            "turn": turn + 1, "tool": tool_name,
            "input": logged_input,
            "success": success,
            "status": execution.status,
        })
        if tool_name in _WRITE_TOOLS_ON_RECORD and self._trace.path:
            self._record_full_tool_input(turn + 1, tool_name, block.input, success, execution.status)
        self._trace.write(
            EVENT_TOOL_CALL,
            # Unredacted but for test_api header values: the record redacts it, the run's own key first.
            uncut=({"input": _without_header_values(tool_name, block.input), "result": result}
                   if self._keeps_run_evidence else None),
            turn=turn + 1,
            tool=tool_name,
            success=success,
            status=execution.status,
            seconds=seconds,
            input=logged_input,
            # How many calls the model batched into this turn (1 = no batching).
            blocks_in_turn=getattr(self, "_blocks_in_turn", 1),
            batch_index=getattr(self, "_batch_index", {}).get(id(block), 0),
            **({"call_id": call_id} if call_id else {}),
            # What the model was told, redacted and bounded.
            result=_trace_result_excerpt(result),
            # WHY it failed, and which edit tier matched when it succeeded —
            # see _trace_diagnostics for why this is not optional.
            **_redact_for_trace(self._trace_diagnostics(result)),
        )

        return {
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": result,
        }

    # ==================================================================
    # Checkpointing
    # ==================================================================

    def _save_checkpoint_for_turn(
        self,
        turn: int,
        messages: list[dict],
        instructions: str,
        *,
        phase: str = "phase2",
    ) -> None:
        """Persist mid-run state so a crash after ``turn`` can recover.

        No-op when checkpointing was disabled in the constructor (tests).
        Failures are logged at debug level — instrumentation must not
        break the run.
        """
        if not self._checkpointing_enabled:
            return
        try:
            from besser.spec_driven_agent.state.checkpoint import api_scenario_snapshot
            if phase not in {"phase2", "phase3"}:
                raise ValueError("Unknown checkpoint phase")
            self._checkpoint_phase = phase
            ckpt = Checkpoint(
                schema_version=CHECKPOINT_SCHEMA_VERSION,
                run_id=self.run_id,
                instructions=instructions,
                primary_kind=self.primary_kind,
                turn=turn,
                total_turns=self.total_turns,
                messages=messages if phase == "phase2" else [],
                tool_calls_log=self.tool_calls_log,
                validation_issues=[
                    {"severity": i.severity, "message": i.message}
                    for i in self._validation_issues
                ],
                inventory=self._inventory,
                generator_used=self._generator_used,
                target=self.target.to_dict() if self.target else None,
                estimated_cost_usd=float(self.client.usage.estimated_cost),
                other_payer_cost_usd=float(getattr(self.client.usage, "other_payer_cost_usd", 0.0) or 0.0),
                compaction_count=self._compaction_count,
                project_fingerprint=self._project_fingerprint,
                saved_at=time.time(),
                tasks=self.executor.task_snapshot(),
                api_scenarios=api_scenario_snapshot(self._api_scenarios.values()),
                phase=phase,
                source_revision=self._workspace_revision() if phase == "phase3" else "",
                phase2_stop_reason=self._phase2_stop_reason,
                phase2_exited_cleanly=self._phase2_exited_cleanly,
                phase2_cut_at_share=self._phase2_cut_at_share,
                repair_progress=self._repair_progress if phase == "phase3" else {},
                loop_state={"truncation_retries": self._truncation_retries,
                            "end_turn_task_nudges": self._end_turn_task_nudges,
                            **self._loop_state} if phase == "phase2" else {},
                locked_generators=sorted(self.executor.locked_generators),
                modify=self._modify_checkpoint_state(),
                generator_files=sorted(self.executor._generator_files),
                files_at_start=sorted(self._files_at_start),
                own_readmes=sorted(self.own_readmes),
                write_evidence=self.executor.evidence_snapshot(),
                requirements=self._requirements,
                architecture=self._architecture,
                routed_stack=self._unsupported_stack if self._routed else None,
                generator_options=self._generator_options,
            )
            path = save_checkpoint(self.output_dir, ckpt)
            if path:
                self._trace.write(EVENT_CHECKPOINT, turn=turn, phase=phase, path=path)
            else:
                # A failed write leaves no file, and the contract is that the
                # file's ABSENCE means the run finished cleanly. So a run that
                # crashed with a broken checkpoint write looks exactly like one
                # that succeeded, and silently stops being resumable. Say so in
                # the trace, which is the documented place to read a run back.
                self._record_checkpoint_loss(
                    turn, phase, "the checkpoint file could not be written")
        except Exception as exc:
            logger.debug("Checkpoint write failed on turn %d: %s", turn, exc)
            self._record_checkpoint_loss(turn, phase, f"{type(exc).__name__}: {exc}")

    def _record_checkpoint_loss(self, turn: int, phase: str, reason: str) -> None:
        """Record that this run is no longer resumable, and why."""
        logger.warning(
            "Checkpoint not written on turn %s (%s): %s - this run is not resumable",
            turn, phase, reason,
        )
        self._trace.write(
            EVENT_ERROR, turn=turn, phase=phase, reason=reason,
            detail="checkpoint not written; run is not resumable",
        )

    def _save_phase3_checkpoint(self) -> None:
        """Persist repair state without replaying a repair transcript on resume."""
        self._checkpoint_phase = "phase3"
        self._save_checkpoint_for_turn(
            self.total_turns, [], self._instructions, phase="phase3",
        )

    def _finish_checkpoint(self) -> None:
        """Keep recovery state until both customization and validation finished, and while a
        finding is left that a resume could settle (``keeps_checkpoint``)."""
        if (self._phase2_exited_cleanly and not self._phase3_interrupted
                and not any(keeps_checkpoint(issue) for issue in self._validation_issues)):
            delete_checkpoint(self.output_dir)
        elif self._checkpoint_phase == "phase3":
            self._save_phase3_checkpoint()
        elif self._checkpointing_enabled:
            # An unfinished Phase 2 must remain resumable as Phase 2. Refresh
            # costs/tasks after validation without replacing its conversation.
            checkpoint = load_checkpoint(self.output_dir)
            if checkpoint is not None:
                self._save_checkpoint_for_turn(
                    checkpoint.turn, checkpoint.messages, self._instructions,
                )

    # ==================================================================
    # Phase 3: Post-generation validation & fix
    # ==================================================================




    def _with_model_contract(
        self, issues: list[ValidationIssue],
    ) -> list[ValidationIssue]:
        """Phase 3 findings with the Phase 0 model-contract ones kept in front.

        Every wholesale reassignment of ``_validation_issues`` goes through
        here. Without it a clean Phase 3 would erase the mandatory-creation-cycle
        blocker and the run would report ``incomplete: false``.
        """
        return list(self._model_contract_issues) + list(issues)



    # Blocker classes that mean the application does not start at all: the
    # ORM will not map, a module will not import, a name is undefined. Unlike
    # a missing feature these are never a reasonable price for a repair.
    _STARTUP_BLOCKER_PREFIXES = (
        "mapper config:", "application startup:", "python contract:",
        "missing module:",
    )



    # Findings this prefix carries are the Phase 3 exit gate's own verdict on
    # the delivered application, not one more item in the list.
    _RUNTIME_GATE_PREFIX = "runtime gate:"





    _FILE_LINE_RE = _re.compile(
        r"(?<![\w./\\-])([\w./\\-]+\.\w+)(?: line |:|\()(\d+)"
    )





    # Python contract findings reported per file. Applied after repeated names
    # collapse, so a "(+N more uses)" count is exact.
    _PYTHON_CONTRACT_MAX_PER_FILE = 25

    def _collect_execution_issues(self) -> list[str]:
        """Cheap source checks first, then isolated startup/data-entry probes.

        This path never calls an LLM, installs packages, or grants shell access.
        It is available during editing as well as at the final verification gate.
        """
        from besser.spec_driven_agent.validation.write_diagnostics import (
            diagnose_written_content,
            undefined_name_check_skipped,
        )

        raw: list[str] = []
        python_files = _python_files(self.output_dir)
        if python_files:
            raw.extend(undefined_name_check_skipped())
        for path in python_files:
            rel = os.path.relpath(path, self.output_dir).replace("\\", "/")
            try:
                with open(path, encoding="utf-8-sig") as fh:
                    source = fh.read()
            except (OSError, UnicodeError):
                continue
            findings = [f"python contract: {rel} line {finding.get('line', 1)}: {finding['message']}"
                        for finding in diagnose_written_content(
                            rel, source, workspace=self.output_dir, limit=sys.maxsize)]
            raw.extend(_collapse_repeated_names(findings, PYTHON_CONTRACT_REPEATED_NAME_RE)
                       [:self._PYTHON_CONTRACT_MAX_PER_FILE])
        raw.extend(_create_schema_router_mismatches(self.output_dir))
        raw.extend(_unresolvable_local_imports(self.output_dir))
        raw.extend(_import_time_server_starts(self.output_dir))
        from besser.spec_driven_agent.validation.frontend_schema import collect_frontend_schema_issues

        raw.extend(collect_frontend_schema_issues(self.output_dir))
        try:
            from besser.spec_driven_agent.validation.api_call_shapes import collect_api_call_issues

            raw.extend(collect_api_call_issues(self.output_dir))
        except Exception as exc:
            logger.warning("API call shape validation failed", exc_info=True)
            raw.append(_check_did_not_run("the API call shape check", f"it crashed: {type(exc).__name__}"))
        try:
            from besser.spec_driven_agent.validation.method_parameters import collect_method_parameter_issues

            raw.extend(collect_method_parameter_issues(self.output_dir))
        except Exception as exc:
            logger.warning("Method parameter validation failed", exc_info=True)
            raw.append(_check_did_not_run("the method parameter check", f"it crashed: {type(exc).__name__}"))
        # Only a finding that PROVES the app cannot boot may skip the probe.
        # Skipping on any static finding (a frontend field, a schema mismatch)
        # means a weak model, which always leaves something static behind,
        # never gets a runtime verdict, and a route that crashes on every call
        # ships unnoticed.
        if any(item.startswith("missing module:") for item in raw):
            self._record_runtime_verdict(None)
            return list(dict.fromkeys(raw))
        if self.enable_import_smoke_check:
            raw.extend(self._runtime_probe_issues())
            # Guessed fixtures can legitimately violate business rules. Keep
            # that unknown distinct from a crash, and let a real create/read
            # scenario supply evidence without weakening application validation.
            raw.extend(self._collect_api_scenario_issues())
            raw = self._apply_scenario_evidence(raw)
            # A clean list only counts as OK when a backend was actually booted;
            # "no backend here" must never read as "the app works".
            try:
                probed = bool(self._probeable_backends())
            except Exception:
                logger.warning("Backend discovery failed; no runtime verdict", exc_info=True)
                probed = False
            self._record_runtime_verdict(_runtime_verdict(raw) if probed else None)
        elif any(os.path.basename(p) == "main_api.py" for p in _python_files(self.output_dir)):
            self._record_runtime_verdict(None)
            # Disabled by configuration: no edit can turn the checks on, so this
            # is a warning that withholds "verified", not a blocker to repair.
            raw.append(runtime_check_unverified(
                "backend startup and data entry", "these checks are disabled for this run"))
        else:
            # Nothing to boot in this workspace: the gate has no claim to make.
            self._record_runtime_verdict(None)
        return list(dict.fromkeys(raw))

    def _record_runtime_verdict(self, verdict: int | None) -> None:
        """Store the boot-and-probe outcome with the tree it was measured on."""
        self._runtime_probe_verdict = verdict
        self._runtime_verdict_revision = self._workspace_revision() if verdict is not None else None

    def _authorization_issues(self) -> list[str]:
        """The two-account check's warnings, for the run's report.

        Phase 3 sweeps only, on the backends the probe booted for this tree, so
        the agent's ``validate_app`` never shows them and no repair is asked for.
        """
        facts = getattr(self, "_runtime_probe_facts", None)
        if not facts or facts[0] != self._workspace_revision():
            return []
        from besser.spec_driven_agent.validation.authorization_probe import authorization_issues

        return self._revision_cached("authorization", (), lambda: authorization_issues(
            self.output_dir, facts[1], self._instructions, self.domain_model))

    def _runtime_probe_issues(self) -> list[str]:
        """Import-smoke + constructibility findings, cached per source revision.

        The probe boots the app in a subprocess and can take up to 90s per
        backend. Phase 3 re-validates after every fix attempt, and the loop is
        entitled to every turn Phase 2 left, so an uncached probe adds minutes
        of wall clock per run for an answer that cannot have changed while the
        source did not. ``_validate_app`` already caches its own call this way.
        """
        revision = self._workspace_revision()
        cached = getattr(self, "_runtime_probe_cache", None)
        if cached and cached[0] == revision:
            return list(cached[1])
        if self._phase3_sweep_running and self._backends_to_start():
            self._report_round_step("starting the app's backend and creating test records")
        issues: list[str] = []
        mapper_issues = _import_smoke_issues(self.output_dir)
        issues.extend(mapper_issues)
        if not any(i.startswith("mapper config:") for i in mapper_issues):
            try:
                from besser.spec_driven_agent.validation.constructibility import (
                    collect_constructibility_report,
                )
                probe = collect_constructibility_report(self.output_dir, self.domain_model)
                issues.extend(probe["issues"])
                # The runtime facts themselves, not just their rendering - see
                # _phase3_tree_score.
                self._runtime_probe_facts = (revision, probe["backends"])
            except Exception as exc:
                logger.warning("Constructibility probe crashed; runtime unverified", exc_info=True)
                issues.append(runtime_check_unverified(
                    "the constructibility probe", f"it crashed: {type(exc).__name__}: {exc}"))
        issues.extend(self._django_check_issues(revision))
        # A probe that did not run (no sandbox, a timeout, a harness dependency
        # missing) is an unknown no edit can settle: a warning that still
        # refuses verified completion, never a blocker that buys repair rounds.
        issues = [runtime_note_unverified(item) if item.startswith("validation:") else item
                  for item in issues]
        self._runtime_probe_cache = (revision, list(issues))
        return issues

    def _django_check_issues(self, revision) -> list[str]:
        """``manage.py check``, ``makemigrations`` and ``migrate`` of each Django project
        (``django_check.py``); its per-project outcome is kept for ``_started_on_delivered_tree``."""
        from besser.spec_driven_agent.validation import django_check

        try:
            report = django_check.collect_django_report(self.output_dir)
        except Exception as exc:
            logger.warning("Django startup check crashed; runtime unverified", exc_info=True)
            self._django_check_facts = (revision, [])
            return [runtime_check_unverified(django_check.CHECK_NAME, f"it crashed: {type(exc).__name__}: {exc}")]
        self._django_check_facts = (revision, report["projects"])
        return report["issues"]

    def _django_projects(self) -> list[str]:
        """Django projects the startup check runs (``django_check.django_projects``)."""
        from besser.spec_driven_agent.validation.django_check import django_projects

        return django_projects(self.output_dir)

    def _django_started(self) -> bool:
        """A Django project passed ``check`` and ``migrate`` on the delivered tree."""
        facts = getattr(self, "_django_check_facts", None)
        return bool(facts and facts[0] == self._workspace_revision()
                    and any(project.get("boot") == "ok" for project in facts[1]))

    def _exercised_calls(self) -> set[tuple]:
        """``(backend, method, path)`` of each call a passing scenario made on the current source
        that acted: a 2xx whose body says the call did not act, or was cut, is not such a call."""
        from besser.spec_driven_agent.validation.api_probe import declares_failure

        revision = self._workspace_revision()
        return {
            (record["report"].get("backend"), response.get("method"), str(response.get("path", "")))
            for record in self._api_scenarios.values()
            if record["revision"] == revision and record["report"].get("status") == "passed"
            for response in record["report"].get("responses", [])
            if isinstance(response.get("status"), int)
            and 200 <= response["status"] < 300
            and not response.get("truncated")
            and not declares_failure(response.get("json"))
        }

    def _action_route_tested(self, contract) -> bool:
        """A passing ``test_api`` scenario on the current source called this action task's route."""
        from besser.spec_driven_agent.planning.mutation_inventory import route_serves

        method, route = contract[2], contract[3]
        prefix = next((item.router_prefix or "" for item in self._expected_action_endpoints()
                       if (item.path, item.function, item.http_method, item.route) == tuple(contract)), "")
        return any(called == method and route_serves(prefix + route, called_path)
                   for _backend, called, called_path in self._exercised_calls())

    def _apply_scenario_evidence(self, raw: list[str]) -> list[str]:
        """Retire probe unknowns a retained ``test_api`` workflow actually proved.

        A guessed fixture refused with 4xx, or an action state the probe cannot
        construct, is not evidence of a defect - but it is not evidence of a
        working app either. Only a spec-derived scenario that created a record
        and read it back retires one. Where nothing retires it, the finding is
        re-prefixed ``runtime unverified:``: not confirmed, listed for the user,
        never a blocker.
        """
        from besser.spec_driven_agent.planning.mutation_inventory import route_serves
        from besser.spec_driven_agent.validation.api_probe import confirmed_create_paths

        revision = self._workspace_revision()
        current = [record for record in self._api_scenarios.values()
                   if record["revision"] == revision]
        confirmed = {(record["report"].get("backend"), path)
                     for record in current
                     for path in confirmed_create_paths(record["report"])}
        exercised = {(backend, path) for backend, method, path in self._exercised_calls() if method == "POST"}

        def settled(match, evidence) -> bool:
            # The probe prints the route template; a scenario records the path it called.
            return bool(match) and any(backend == match.group(1) and route_serves(match.group(2), path)
                                       for backend, path in evidence)

        checked: list[str] = []
        for item in raw:
            if item.startswith("create unverified: "):
                if settled(_re.match(r"create unverified: (.+?): POST (\S+) -", item), confirmed):
                    continue
                item = "runtime unverified: " + item
            elif item.startswith("action unverified: "):
                # Same shape as the create side.
                if settled(_re.match(r"action unverified: (.+?): POST (\S+) -", item), exercised):
                    continue
                item = "runtime unverified: " + item
            checked.append(item)
        return checked

    def _probeable_backends(self) -> list[str]:
        """Generated FastAPI services the constructibility probe can drive.

        Raises when discovery fails: "no backend" would silence the runtime
        gate, so the caller decides (the gate fails closed).
        """
        from besser.spec_driven_agent.validation.constructibility import _fastapi_backends

        return _fastapi_backends(self.output_dir)

    # Findings one validate_app result lists, most urgent first; the rest are counted.
    _VALIDATE_APP_MAX_ISSUES = 40
    # Dropped passing checks a refused test_api correction names; the rest are counted.
    _DROPPED_CHECKS_SHOWN = 8

    def _acceptance_matrix_issues(self) -> list[str]:
        """Compute and keep the acceptance matrix; its missing cells as warnings."""
        if self.target is not None and not self.target.is_web_app:
            logger.info("Acceptance matrix not applicable to a %s target", self.target.kind)
            return []
        try:
            from besser.spec_driven_agent.validation.acceptance import build_acceptance_matrix, matrix_issues
            self._acceptance_matrix = build_acceptance_matrix(self.output_dir, self.domain_model,
                                                              gui_model=self.gui_model)
            return matrix_issues(self._acceptance_matrix)
        except Exception as exc:
            logger.warning("Acceptance matrix computation failed", exc_info=True)
            return [_check_did_not_run("the acceptance matrix", f"it crashed: {type(exc).__name__}")]

    def _frontend_form_issues(self) -> list[str]:
        """Create-form checks: the probes never render a page, so a form that cannot save passes them."""
        try:
            from besser.spec_driven_agent.validation.frontend_forms import collect_frontend_form_issues
            return collect_frontend_form_issues(self.output_dir)
        except Exception as exc:
            logger.warning("Frontend form validation failed", exc_info=True)
            return [_check_did_not_run("the frontend form check", f"it crashed: {type(exc).__name__}")]

    def _validate_app(self) -> dict:
        """The final gate's deterministic checks (:meth:`_verify_workspace`), for the agent.

        The requirements judgment is not run again: its last verdicts are listed.
        """
        from besser.spec_driven_agent.validation.ui_probe import NOT_RUN_PREFIX

        # Phase 3's last requirement judgment (no new call): a blocker the run holds is
        # never answered with "verified". Empty until the judge has run.
        ledger = [issue for issue in _requirements_ledger.ledger_issues(self._requirement_verdicts)
                  if _classify_issue(issue).severity == "blocker" or is_not_confirmed(issue)]
        fixing = self._fixing_blockers
        if fixing:
            ledger = [issue for issue in ledger if _classify_issue(issue).severity == "blocker"]

        # An install changes findings without changing the revision.
        def cache_key() -> tuple:  # nor does building a file the app names
            return (self._workspace_revision(), tuple(ledger), self._install_state(), fixing,
                    tuple(not_delivered_issues(self.output_dir)))

        if self._app_validation_cache and self._app_validation_cache[0] == cache_key():
            return self._app_validation_cache[1]
        checked = self._verify_workspace()
        if ledger and self._requirement_cache_key(self._requirements_to_judge()) != self._requirement_verdicts_key:
            # Judged on other source than the judge would read now: the edit may have settled
            # it, and finishing judges it again. An edit the judge does not read changes nothing.
            ledger = [f"{_ADVISORY_PREFIX}judged before your latest edits; it is re-judged when you finish: {issue}"
                      for issue in ledger]

        def skipped(issue: ValidationIssue) -> bool:
            return is_not_confirmed(issue) or issue.message.startswith(NOT_RUN_PREFIX)

        # A warning is reported, not refused: say so.
        shown = [issue if issue.severity == "blocker" or skipped(issue)
                 else ValidationIssue(issue.severity, f"{_ADVISORY_PREFIX}{issue.message}")
                 for issue in checked]
        issues = sorted([*shown, *map(_classify_issue, ledger)],
                        key=lambda issue: (issue.severity != "blocker", self._repair_priority(issue)))
        blockers = [issue for issue in issues if issue.severity == "blocker"]
        # A check that reached no conclusion or did not run is a warning, not a pass.
        unverified = any(skipped(issue) for issue in issues)
        if fixing:
            # A fix attempt acts on blockers only; a re-judged ledger blocker stays listed.
            issues = [issue for issue in issues if issue.severity == "blocker"
                      or issue.message.startswith(f"{_ADVISORY_PREFIX}judged before your latest edits")]
        not_confirmed_step = (
            "Findings marked unverified are not confirmed, not defects: do not edit working code for them. "
            "A check that did not run cannot be settled by a source edit. "
            + ("For create unverified (guessed fixtures), "
               "each listed endpoint needs a test_api scenario that creates the record with valid unique fixtures "
               "and then, in that same scenario, GETs it by id under the same path; a scenario holds at most "
               "20 requests, so split the endpoints across several scenarios; do not remove "
               "business validation to satisfy guessed samples. " if self._test_api_offered else ""))
        result = {
            "verified": not blockers and not unverified,
            "blocker_count": len(blockers),
            # Each finding is cut as the fix prompt cuts it: one api scenario
            # report alone ran to 2,500 chars.
            "issues": [clip_finding(issue.message) for issue in issues[:self._VALIDATE_APP_MAX_ISSUES]],
            "remaining_issue_count": max(0, len(issues) - self._VALIDATE_APP_MAX_ISSUES),
            "scope": ("the deterministic checks that decide the run, as at the end; type check, frontend "
                      "build and screen check only where they can run, else listed as not run; not the "
                      "requirements judgment, whose last verdicts are listed; not complete business acceptance"),
            "next_step": ("Repair concrete failures and call validate_app again. "
                          + (not_confirmed_step if unverified and not fixing else "")).rstrip() if blockers else
                         "No blocker remains: end this attempt. The harness checks everything again when "
                         "it ends." if fixing else
                         (not_confirmed_step + "Verify the remaining user requirements and business workflows "
                          "before completion.") if unverified else
                         "These checks pass. Verify the remaining user requirements and business workflows before completion.",
        }
        self._app_validation_cache = (cache_key(), result)
        return result

    def _test_api(self, args: dict) -> dict:
        """Run and retain bounded declarative workflow checks, never arbitrary commands."""
        action = args.get("action", "run")
        if action not in ("run", "list", "get", "retire"):
            return {"error": "action must be run, list, get, or retire"}
        scenario_id = args.get("scenario_id")
        if scenario_id is not None and (not isinstance(scenario_id, str) or not scenario_id.strip() or len(scenario_id) > 80):
            return {"error": "scenario_id must be a nonempty workflow name of at most 80 characters."}
        if action == "retire":
            return self._retire_api_scenario(scenario_id, args.get("correction_reason"))
        if action == "list":
            revision = self._workspace_revision()
            # A modify run's previous-version workflows too, until this run runs or retires one under its id.
            seeds = [record for record in map(self._previous_version_workflow,
                                              [workflow["scenario_id"] for workflow in self._seed_workflows])
                     if record is not None]
            return {"scenarios": [{"scenario_id": record.get("scenario_id"),
                                   "backend": record["scenario"].get("backend"),
                                   "request_count": len(record["scenario"]["requests"]),
                                   "last_status": record["report"].get("status"),
                                   "current_revision": record["revision"] == revision,
                                   **({"previous_version": True} if record.get("previous_version") else {})}
                                  for record in [*self._api_scenarios.values(), *seeds]],
                    "next_step": "Use action=get with scenario_id to inspect exact expectations before a repair."}
        previous = (self._api_scenarios.get("named:" + scenario_id) or self._previous_version_workflow(scenario_id)
                    if scenario_id else None)
        if action == "get":
            if previous is None:
                return {"error": "Unknown scenario_id; use action=list to find retained workflows."}
            # Return a detached snapshot; inspecting a test must not mutate it or
            # turn a stale report into fresh verification.
            from besser.spec_driven_agent.validation.api_probe import redact_scenario_headers

            return json.loads(json.dumps({
                "scenario_id": scenario_id, **previous["scenario"],
                "requests": redact_scenario_headers(previous["scenario"]["requests"]),
                "last_report": previous["report"],
                "current_revision": previous["revision"] == self._workspace_revision(),
                "correction_history": previous.get("correction_history", []),
                **({"previous_version": (
                    "A workflow that passed on the previous version. If this run's request changed what it "
                    "tests, run the corrected workflow under this scenario_id with correction_reason: it "
                    "replaces this one. Otherwise fix the app.")} if previous.get("previous_version") else {}),
                "authority": "Original user specification. A generated assertion can be wrong; explain any correction against that specification.",
            }))
        if not self.enable_import_smoke_check:
            return {"error": "Runtime execution is disabled; API workflows have not been verified."}
        from besser.spec_driven_agent.validation.api_probe import _MAX_REQUESTS as _MAX_SCENARIO_REQUESTS
        from besser.spec_driven_agent.validation.api_probe import probe_api_scenario

        if args.get("requests") == []:
            return {"error": "A scenario needs at least one request; to rerun a saved one, give only its scenario_id."}
        if "requests" not in args:
            if previous is None:
                return {"error": "Provide requests for a new workflow, or scenario_id to replay a retained one."}
            if "backend" in args and args["backend"] != previous["scenario"].get("backend"):
                return {"error": "Changing a scenario backend requires its requests and correction_reason."}
            args = {**args, **previous["scenario"]}
        # Freeze the caller's values: later argument mutations must not silently
        # weaken retained assertions or bypass explicit scenario correction.
        try:
            scenario = json.loads(json.dumps({"requests": args.get("requests"), "backend": args.get("backend")}, allow_nan=False))
        except (ValueError, TypeError, RecursionError):
            return {"error": "Scenario arguments must be finite JSON values."}
        scenario_id = scenario_id or "scenario-" + hashlib.sha256(json.dumps(scenario, sort_keys=True).encode()).hexdigest()[:16]
        key = "named:" + scenario_id
        previous = self._api_scenarios.get(key) or self._previous_version_workflow(scenario_id)
        if (previous is not None and previous.get("submitted_requests") == scenario["requests"]
                and previous["scenario"].get("backend") == scenario["backend"]):
            # The model's own list again after a restore: the same scenario, restored checks kept.
            scenario = json.loads(json.dumps(previous["scenario"]))
        changed = previous is not None and previous["scenario"] != scenario
        reason = args.get("correction_reason")
        if changed and (not isinstance(reason, str) or not reason.strip()):
            return {"error": "Changing a saved scenario requires correction_reason explaining the mistaken test; do not relax the original specification."}
        old_requests = previous["scenario"]["requests"] if changed else []
        dropped = _dropped_passing_requests(old_requests, previous["report"], scenario["requests"]) if changed else []
        restored = [_scenario_request_label(old_requests[index]) for index in dropped]
        shown = "; ".join(restored[:self._DROPPED_CHECKS_SHOWN]) + (
            f" (+{len(restored) - self._DROPPED_CHECKS_SHOWN} more)"
            if len(restored) > self._DROPPED_CHECKS_SHOWN else "")
        refused = (f"Correction refused: it drops checks that passed in this scenario's last run: "
                   f"{shown}. Resubmit the full scenario with only the failing requests fixed, or "
                   "run those checks under their own scenario_id.")
        submitted = scenario["requests"]
        if dropped:
            # The checks that passed go back at the end, so the correction costs no turn (r12-p61).
            requests = _with_requests_appended(submitted, old_requests, dropped)
            if requests is None or len(requests) > _MAX_SCENARIO_REQUESTS:
                return {"error": refused}
            scenario["requests"] = requests
        # A previous-version workflow's replacement takes that one's place: no cap.
        if key not in self._api_scenarios and previous is None and len(self._api_scenarios) >= 10:
            return {"error": "Ten workflow scenarios are already retained. Rerun an existing scenario or use validate_app."}
        revision = self._workspace_revision()
        report = probe_api_scenario(self.output_dir, scenario["requests"], backend=scenario["backend"])
        ran = report.get("boot") != "not_started"
        if dropped and ran and report.get("boot") != "ok":
            # The re-added checks did not run (the app did not boot): saved, they would read
            # as failing and the next correction could drop them. Keep the saved scenario.
            return {"error": f"{refused} The app did not boot, so the re-added checks did not run and the "
                             "correction was not saved.", "report": report}
        if dropped and _failed_requests(report) & set(range(len(submitted), len(scenario["requests"]))):
            # Re-added after the corrected requests changed the state, a check that passed in
            # its own place can fail on a correct app; saving that would let the next correction
            # drop it as failing. Keep the saved scenario, as before the restore existed.
            return {"error": f"{refused} Re-added at the end they failed, so the correction was not saved.",
                    "report": report}
        # Invalid tool arguments must not become impossible-to-repair app failures. A previous-version
        # workflow replayed as it is stays the previous version's: only a correction replaces it.
        if ran and not (previous is not None and previous.get("previous_version") and not changed):
            history = list(previous.get("correction_history", [])) if previous else []
            if changed:
                report["correction"] = {"reason": reason[:1000], "previous_status": previous["report"].get("status")}
                history.append(report["correction"])
            self._api_scenarios[key] = {"scenario": scenario, "scenario_id": scenario_id, "revision": revision,
                                        "report": report, "correction_history": history[-5:]}
            # Run again under its id, a retired workflow is a retained one again.
            self._retired_api_scenarios = [entry for entry in self._retired_api_scenarios
                                           if entry["scenario_id"] != scenario_id]
            if dropped:
                self._api_scenarios[key]["submitted_requests"] = submitted
            elif previous is not None and not changed and previous.get("submitted_requests") is not None:
                self._api_scenarios[key]["submitted_requests"] = previous["submitted_requests"]
            self._app_validation_cache = None
        if scenario_id:
            report["scenario_id"] = scenario_id
        if dropped and ran:  # ran here means it booted: anything else returned above
            report["restored_checks"] = (f"Your correction left out checks that passed last run; they were "
                                         f"added back at the end and passed: {shown}. Rerun this scenario "
                                         "by scenario_id alone; resending your own list keeps them too.")
        return report

    def _retire_api_scenario(self, scenario_id: str | None, reason: Any) -> dict:
        """Stop replaying a workflow another one replaced; the report still lists it, with the reason."""
        record = (self._api_scenarios.get("named:" + scenario_id) or self._previous_version_workflow(scenario_id)
                  if scenario_id else None)
        if record is None:
            return {"error": "Unknown scenario_id; use action=list to find retained workflows."}
        if not isinstance(reason, str) or not reason.strip():
            return {"error": "Retiring a workflow requires correction_reason: why it no longer tests the "
                             "specification, e.g. the scenario that replaced it."}
        self._api_scenarios.pop("named:" + scenario_id, None)
        self._retired_api_scenarios.append({"scenario_id": scenario_id, "reason": reason.strip()[:1000],
                                            "last_status": record["report"].get("status")})
        self._app_validation_cache = None
        logger.warning("Run %s: test workflow %r retired by the agent (%s)", self.run_id, scenario_id,
                       reason.strip()[:200])
        return {"retired": scenario_id,
                "note": "It no longer runs or blocks completion; the run's report lists it as retired, with this reason."}

    def _collect_api_scenario_issues(self) -> list[str]:
        """Replay retained scenarios against changed source so old green results cannot hide regressions."""
        from besser.spec_driven_agent.validation.api_probe import DID_NOT_RUN_BOOTS

        revision = self._workspace_revision()
        issues = []
        for index, record in enumerate(list(self._api_scenarios.values()), 1):
            if record["revision"] != revision:
                # Asked before each boot: a cancel must not wait for every replay. Not replayed, the
                # workflow is an unknown on this tree and keeps its old revision, so it is replayed later.
                if not self._checks_allowed():
                    issues.append(runtime_check_unverified(
                        f"api scenario {record.get('scenario_id') or f'workflow {index}'}",
                        "validation was stopped or its budget exhausted"))
                    continue
                record["report"] = self._test_api({**record["scenario"], "scenario_id": record.get("scenario_id")})
                record["revision"] = revision
            report = record["report"]
            if report.get("status") != "passed":
                detail = report.get("error") or json.dumps({
                    "assertion_failures": report.get("assertion_failures", []),
                    "request_errors": [{"path": response.get("path"), "error": response["error"]}
                                       for response in report.get("responses", []) if response.get("error")],
                })
                scenario_id = record.get("scenario_id") or f"workflow {index}"
                if report.get("boot") in DID_NOT_RUN_BOOTS:
                    # Kept and replayed on the next revision, but a scenario
                    # that never ran is no evidence the app is wrong.
                    issues.append(runtime_check_unverified(f"api scenario {scenario_id}", detail[:500]))
                    continue
                issues.append(
                    f"api scenario: {scenario_id} failed: {detail[:2500]}. "
                    "Inspect its exact requests and expected values with test_api(action='get', "
                    f"scenario_id={scenario_id!r}). The original specification is authoritative: "
                    "fix the application if its behavior is wrong; if the generated test is wrong, "
                    "resubmit this scenario with correction_reason grounded in the specification; "
                    "if another scenario replaced it, retire it with test_api(action='retire', "
                    f"scenario_id={scenario_id!r}, correction_reason=...)."
                )
        return issues

    def _repair_build_configuration(self) -> None:
        """Write the frontend build configuration and run instructions; their lines are the harness's."""
        project_name = (self._source_project_export or {}).get("name") or ""
        with harness_writes(self.output_dir, "frontend_scaffold_repair", EXCLUDED_OUTPUT_NAMES):
            repairs = ensure_frontend_scaffold(self.output_dir, app_name=project_name,
                                               previous_app_name=self._seed_app_name,
                                               own_readmes=self.own_readmes, docker=self.writes_docker)
        for repair in repairs:
            logger.info("Auto-fixed: %s", repair)

    def _collect_validation_issues(self) -> list[ValidationIssue]:
        """Collect all validation issues from the output directory.

        Returns ``ValidationIssue`` records with severity. The
        Phase 3 fix loop only acts on ``blocker`` items when
        ``auto_fix_issues`` is enabled.
        """
        # Names its steps on the run card (``_report_round_step``).
        self._phase3_sweep_running = True
        try:
            return self._verify_workspace(sweep=True)
        finally:
            self._phase3_sweep_running = False

    def _verify_workspace(self, sweep: bool = False) -> list[ValidationIssue]:
        """Every deterministic check that decides the run, most urgent first.

        ``validate_app`` and end_turn run it as it is, and it writes no source
        file (a build still writes its output folder). The Phase 3 sweep (``sweep=True``, every Phase 3 check
        and re-check) first stops the agent's processes and applies the
        deterministic repairs, and adds the requirements judgment, the
        checklist's findings and the authorization check. Outside the sweep the
        findings are those of the tree the repairs would leave, and tsc does not
        run on a project whose dependencies the agent can install until it
        installs them: a not-run note naming the install, never a blocker.
        """
        if sweep:
            # The checks run in fresh sandboxes, but they read and build this
            # workspace: nothing the model left running may write to it meanwhile.
            self.executor.stop_shell_processes()
        # Repair the build configuration BEFORE looking for defects in it.
        # The class-only path never asks the model for a Vite config: across
        # 192 recorded class-only runs, 192 had none and 96 also had a JSX
        # file with no React import, which is a guaranteed blank page. This
        # writes the config (with @vitejs/plugin-react, which is also what
        # makes the missing import harmless), so the fix loop neither sees
        # nor pays to repair a defect we can settle for free - and, unlike
        # the packaging-time hook, it puts back a config a Phase 3 edit
        # deleted. Idempotent; it never overwrites what a project already has.
        # Only the sweep repairs: mid-Phase 2 a written config would shadow the one
        # the model has yet to write.
        if sweep:
            self._repair_build_configuration()
            self._install_for_the_final_check()
        build_contexts = compose_build_contexts(self.output_dir)
        restored = self._restore_scaffold_requirements(build_contexts, write=sweep)
        raw_issues: list[str] = [
            required_check_unverified(
                "model assembly",
                f"{issue['diagram_type']} [{issue['diagram_id']}]: {issue['diagnostic']}; "
                "correct the project input and regenerate",
            ) for issue in self._assembly_issues
        ]
        raw_issues.extend(not_delivered_issues(self.output_dir))

        for fpath in _python_files(self.output_dir):
            syntax_error = python_syntax_error(
                fpath, os.path.relpath(fpath, self.output_dir).replace("\\", "/"))
            if syntax_error:
                raw_issues.append(syntax_error)

        for root, files in walk_app_tree(self.output_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, self.output_dir).replace("\\", "/")

                # Check Dockerfiles, including multi-service layouts
                # (Dockerfile.frontend / Dockerfile.backend), not only the
                # exact name "Dockerfile".
                if _is_dockerfile(fname):
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            content = f.read()
                        # npm ci without a lock file, or with one behind its
                        # package.json -> should be npm install.
                        # Searched across the WHOLE project, not just beside the
                        # Dockerfile: a root Dockerfile.frontend typically COPYs
                        # from a frontend/ subdirectory, so its own directory alone
                        # would miss lockfiles that exist.
                        if "npm ci" in content:
                            if not _project_can_run_npm_ci(self.output_dir):
                                # Auto-fix this common mistake
                                # Later repairs must start from this content, or
                                # they write ``npm ci`` back.
                                content = content.replace("npm ci", "npm install")
                                if sweep:
                                    with harness_writes(self.output_dir, "dockerfile_repair", EXCLUDED_OUTPUT_NAMES), \
                                            open_plain_write(fpath, "w", root=self.output_dir, encoding="utf-8") as f:
                                        f.write(content)
                                    logger.info("Auto-fixed: %s: npm ci -> npm install (no up-to-date lock file)", rel)
                        # COPY of a package-lock.json that does not exist is a
                        # HARD build failure ("failed to compute cache key"), and
                        # the LLM cannot write a lockfile - npm resolves it from
                        # the registry. Strip the reference; package.json alone
                        # is enough for `npm install`.
                        if "package-lock.json" in content and not _project_has_npm_lockfile(
                            self.output_dir
                        ):
                            stripped = _strip_missing_lockfile_copy(content)
                            if stripped != content and sweep:
                                with harness_writes(self.output_dir, "dockerfile_repair", EXCLUDED_OUTPUT_NAMES), \
                                        open_plain_write(fpath, "w", root=self.output_dir, encoding="utf-8") as f:
                                    f.write(stripped)
                                logger.info(
                                    "Auto-fixed: %s: dropped COPY of a "
                                    "package-lock.json that does not exist", rel,
                                )
                            content = stripped

                        # COPY sources resolve against the build context.
                        raw_issues.extend(dockerfile_copy_issues(
                            self.output_dir, fpath, content, build_contexts, restored))
                    except Exception:
                        logger.warning("Dockerfile check failed for %s", rel, exc_info=True)

        # Known runtime-incompatible pairs (dependency_pins.py). pip resolves
        # them without complaint, so the dry-run below cannot catch them.
        for root, files in walk_app_tree(self.output_dir) if sweep else ():
            for fname in files:
                if fname == "requirements.txt":
                    fpath = os.path.join(root, fname)
                    rel = os.path.relpath(fpath, self.output_dir).replace("\\", "/")
                    try:
                        # A deterministic repair: the pinned lines are the harness's, not the model's.
                        with harness_writes(self.output_dir, "dependency_pin", EXCLUDED_OUTPUT_NAMES):
                            notes = (declare_form_package(fpath, self.output_dir)
                                     + pin_requirements_file(fpath, self.output_dir))
                        for note in notes:
                            logger.info("Auto-fixed: %s: %s", rel, note)
                    except Exception:
                        logger.warning("dependency pin check failed for %s", rel, exc_info=True)

        # Dependency resolution may execute untrusted build backends and
        # access the network. Keep it behind the same explicit shell-tools
        # trust gate as run_command, and in the same
        # sandbox: network on (pip must reach the index), everything else
        # confined like run_command.
        if self.allow_shell_tools:
            for root, files in walk_app_tree(self.output_dir):
                for fname in files:
                    if fname == "requirements.txt":
                        req_path = os.path.join(root, fname)
                        rel = os.path.relpath(req_path, self.output_dir).replace("\\", "/")
                        # Its verdict holds while the file is unchanged.
                        raw_issues.extend(self._revision_cached(
                            f"pip [{rel}]", (), lambda rel=rel: self._pip_dry_run_issues(rel),
                            source=self._files_revision(lambda path, rel=rel: path == rel)))

        # Static checks catch per-project compile errors that would
        # otherwise only surface at deploy time. ruff is near-instant
        # and always runs; the project compilers (tsc / cargo /
        # kotlinc) can add minutes of wall-clock and are gated behind
        # ``enable_toolchain_validation`` so the web deployment can
        # opt out per deploy. Required TS/frontend checks record an explicit
        # verification gap when opted out; optional lint remains advisory.
        raw_issues.extend(self._collect_frontend_contract_issues())
        raw_issues.extend(_method_button_source_issues(self.output_dir))
        raw_issues.extend(action_implementation_issues(
            self.output_dir, self._expected_action_endpoints(),
        ))
        try:
            from besser.spec_driven_agent.validation.endpoint_coherence import (
                collect_endpoint_coherence_issues,
            )

            # Warning severity: _classify_issue deliberately leaves this prefix
            # at the conservative warning default. Promote to blocker only after
            # a measured false-positive review.
            raw_issues.extend(collect_endpoint_coherence_issues(self.output_dir))
        except Exception as exc:
            logger.warning("Endpoint coherence validation failed", exc_info=True)
            raw_issues.append(_check_did_not_run(
                "the endpoint coherence check", f"it crashed: {type(exc).__name__}"))
        raw_issues.extend(self._collect_framework_switch_issues())
        raw_issues.extend(self._collect_missing_frontend_issue())
        raw_issues.extend(self._collect_data_contract_issues())
        raw_issues.extend(self._collect_model_conformance_issues())
        raw_issues.extend(collect_sign_in_issues(self.output_dir, self._sign_in_removed))
        raw_issues.extend(self._diagram_link_issues())

        # Model-derived acceptance matrix: per entity — route present,
        # page present, create wired. REPORT-ONLY (warnings + recipe
        # field): a GUI-scoped run may legitimately omit entities, so
        # these are visibility, never blockers. It measures web routes and
        # pages, so it says nothing about a native or CLI target. Outside the
        # sweep it waits for a frontend, and a GUI model's screens are the user's
        # scope: the agent is not asked for pages they did not model.
        if sweep or (self.gui_model is None and self._has_frontend_files()):
            raw_issues.extend(self._acceptance_matrix_issues())

        execution_issues = self._collect_execution_issues()
        if sweep:
            extraction_attempted = self._requirement_extraction_attempts
            # Only an observed failure defers the judge; an unverified create or
            # action (e.g. a guessed POST refused by login) says nothing about the app.
            if not self.enable_requirements_ledger or not _hard_blockers(
                    [i for i in map(_classify_issue, execution_issues) if i.severity == "blocker"]):
                raw_issues.extend(self._collect_requirement_issues())
            else:
                raw_issues.append(f"{JUDGMENT_DEFERRED} until startup/data-entry blockers are fixed")
            # An enabled ledger that extracted nothing verified nothing. Saying so
            # is the difference between "the user asked for nothing" and "we never
            # looked". Asked after the judge step, whose own extraction attempt may have succeeded.
            if (self.enable_requirements_ledger and self._requirements is None
                    and extraction_attempted):
                raw_issues.append(_check_did_not_run(
                    "the requirements ledger",
                    f"{self._requirement_extraction_attempts} extraction attempt(s) on "
                    f"{getattr(self.client, 'model', 'this model')} returned nothing",
                ))
            # Open checklist items are Phase 2's own end-turn gate, not findings yet.
            raw_issues.extend(self._collect_task_issues())
        raw_issues.extend(self._collect_ruff_issues())
        raw_issues.extend(execution_issues)
        if sweep:
            raw_issues.extend(self._authorization_issues())
            if self._modify_mode:
                # The previous version's workflows: one that fails now is a regression to repair.
                raw_issues.extend(self._seed_regression_issues(execution_issues))
        # The TS collector reports a relevant disabled check as unknown; it
        # never enables tooling. Already-authorized dependency setup is an
        # actionable verification prerequisite, not a request for source edits.
        raw_issues.extend(self._collect_tsc_issues() if sweep else self._collect_tsc_issues(installed_only=True))
        raw_issues.extend(self._format_notes)
        raw_issues.extend(self._agent_left_out_issues())
        raw_issues.extend(_collect_uncompiled_source_issues(
            self.output_dir,
            frozenset({".rs", ".kt", ".java", ".go"}) if self.enable_toolchain_validation else frozenset()))
        if self.enable_toolchain_validation:
            raw_issues.extend(self._collect_cargo_issues())
            raw_issues.extend(self._collect_kotlinc_issues())
            raw_issues.extend(self._collect_javac_issues())
            raw_issues.extend(self._collect_go_issues())
        else:
            logger.info(
                "Phase 3: toolchain validation (tsc/cargo/kotlinc/javac) disabled "
                "for this run"
            )

        # Every import a generated frontend makes must resolve to a file it
        # ships or a package it declares, and a JSX file needs React in scope
        # unless the project configures the automatic runtime. Pure
        # filesystem: no install, no bundler, no shell, so unlike
        # ``frontend_build`` below it runs in every configuration.
        #
        # The probe boots the backend and drives HTTP; it never renders a page,
        # so a blank frontend can carry a perfect probe score.
        # ``React is not defined`` is a runtime error in a bundle that builds
        # cleanly, which is why the build check cannot substitute for this.
        from besser.spec_driven_agent.validation.frontend_resolution import (
            collect_frontend_resolution_issues,
        )
        raw_issues.extend(collect_frontend_resolution_issues(self.output_dir))
        raw_issues.extend(self._frontend_form_issues())

        from besser.spec_driven_agent.validation.frontend_build import collect_frontend_build_issues
        build_verdicts = self._frontend_build_verdicts
        remaining = self.max_runtime_seconds - (
            time.monotonic() - self._start_time if self._start_time is not None else 0)
        if (sweep and self.enable_toolchain_validation and self.allow_shell_tools
                and any(rel.rpartition("/")[2] == "package.json" for rel in self._workspace_file_list())):
            self._report_round_step("building the frontend")
        raw_issues.extend(collect_frontend_build_issues(
            self.output_dir, enabled=self.enable_toolchain_validation,
            allow_shell=self.allow_shell_tools, source_revision=self._frontend_revision,
            build_verdicts=build_verdicts, can_run=self._checks_allowed,
            timeout=remaining, rewritten_builds=None if sweep else rewritten_build_scripts(self.output_dir),
        ))
        raw_issues.extend(self._collect_screen_issues())
        if not sweep:
            # The install is the agent's to run when it chooses; only the final check holds the run for it.
            raw_issues = [dependency_setup_not_run(issue) if issue.startswith("verification setup:") else issue
                          for issue in raw_issues]

        issues = [_classify_issue(s) for s in drop_duplicate_python_findings(raw_issues)]
        # For the duration of a fix/modify run, promote findings that match
        # the user-reported target from warning to blocker so the Phase 3
        # fix loop is driven to resolve them and the success gate keys on
        # them. Non-matching findings keep their severity. No-op on
        # from-scratch runs (``_is_fix_run`` is only set in modify()).
        return sorted(self._promote_fix_target_findings(issues), key=self._repair_priority)

    _SCAFFOLD_FAMILIES = {
        "generate_fastapi_backend": "fastapi",
        "generate_web_app": "fastapi",
        "generate_rest_api": "fastapi",
        "generate_django": "django",
    }

    #: Scaffolds whose database.py checks the OCL rules the schemas cannot (ocl_invariants.py),
    #: and whose tables enforce the ``allInstances()->isUnique`` ones as unique columns.
    _COMMIT_CHECKING_GENERATORS = ("generate_fastapi_backend", "generate_web_app")

    def _scaffold_family(self) -> str | None:
        return self._SCAFFOLD_FAMILIES.get(self._generator_used or "")

    #: Generators of one part of that stack, which belong to no scaffold family.
    _STACK_PART_GENERATORS = ("generate_react", "generate_rest_api", "generate_sqlalchemy", "generate_pydantic")

    def _on_generated_stack(self) -> bool:
        """The app is on the stack BESSER generates (FastAPI, React): a generator wrote it, or
        this run writes it and the user named no other. The prompts name its tools only then."""
        if (self._scaffold_family() or self._generator_used in self._STACK_PART_GENERATORS
                or find_backend(self.output_dir)):
            return True
        # A modified project with no recorded target is one no BESSER run built.
        if (self._generator_used or self._unsupported_stack
                or (self._modify_mode and self._seed_target is None)):
            return False
        return self.target is None or self.target.kind != OTHER

    def _restore_scaffold_requirements(self, build_contexts: dict[str, str], write: bool = True) -> set[str]:
        """Put back a requirements.txt a Phase 2 edit deleted from a FastAPI scaffold.

        A repair step, run before validation (which only reports). The default
        it writes is the FastAPI stack, so only that scaffold family gets it,
        and only where a Dockerfile's COPY resolves in the build context.
        Returns the paths restored; with ``write=False``, those it would restore.
        """
        restored: set[str] = set()
        if self._scaffold_family() != "fastapi":
            return restored
        workspace = os.path.realpath(self.output_dir)
        for root, dirs, files in walk_plain(self.output_dir):
            dirs[:] = [d for d in dirs if d not in ("node_modules", ".git", _SNAPSHOT_DIR)]
            for fname in files:
                if not _is_dockerfile(fname):
                    continue
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        content = f.read()
                except OSError:
                    continue
                for path in missing_copy_manifests(fpath, content, build_contexts):
                    target = os.path.dirname(path)
                    inside = os.path.realpath(target).startswith(workspace + os.sep)
                    if not (os.path.basename(path) == "requirements.txt" and inside and os.path.isdir(target)):
                        continue
                    if write:
                        # A deterministic repair: its lines are the harness's, not the model's.
                        with harness_writes(self.output_dir, "scaffold_requirements_restore", EXCLUDED_OUTPUT_NAMES):
                            written = _ensure_requirements_txt(target)
                        if not written:
                            continue
                        logger.info("Auto-fixed: restored missing %s", os.path.relpath(path, self.output_dir))
                    restored.add(path)
        return restored

    def _install_for_the_final_check(self) -> None:
        """Install the packages of the frontends the final check builds or type-checks, where the
        agent left none (it often tidies ``node_modules`` away). Asking the model to run
        ``npm install`` cost a repair attempt that changed no line. A failed install is not
        repeated for the same ``package.json``: the check then asks for it as before."""
        if not (self.enable_toolchain_validation and self.allow_shell_tools and self._checks_allowed()):
            return
        listed = set(self._workspace_file_list())
        needed: dict[str, bytes] = {}
        for rel in listed:
            folder = os.path.join(self.output_dir, os.path.dirname(rel))
            manifest = os.path.join(folder, "package.json")
            if os.path.basename(rel) != "package.json" or os.path.isdir(os.path.join(folder, "node_modules")):
                continue
            if is_web_app_manifest(manifest) or f"{rel.removesuffix('package.json')}tsconfig.json" in listed:
                try:
                    with open_plain(manifest, "rb") as handle:
                        needed[os.path.normpath(folder)] = handle.read()
                except OSError:
                    continue
        needed = {folder: text for folder, text in needed.items() if (folder, text) not in self._failed_installs}
        if not needed:
            return
        self._report_round_step("installing the frontend's packages")
        self._install_scaffold_frontend_dependencies(require_sandbox=self._modify_mode, only=frozenset(needed))
        self._failed_installs |= {(folder, text) for folder, text in needed.items()
                                  if not os.path.isdir(os.path.join(folder, "node_modules"))}

    def _install_scaffold_frontend_dependencies(self, *, require_sandbox: bool = False,
                                                only: frozenset[str] | None = None) -> None:
        """Install the deterministic frontend's declared packages, once.

        The scaffold ships a package.json and no node_modules, so the first
        thing the model tries against the frontend fails, and discovering why
        costs many turns and a large share of the run's spend. The validator
        deliberately refuses to install (it must report
        the workspace, not change it -- see ``test_validation_honesty``), so
        this belongs here, at scaffold time, where writing files is the point.

        Best-effort on failure: the model can still install through
        ``run_command``, and ``collect_frontend_build_issues`` still reports an
        uninstalled frontend, with the install's failure as its reason
        (``_frontend_not_installed``). An edit run, whose sandbox home starts
        empty, installs with ``require_sandbox`` as for its backend. ``only``: these folders, for
        the final check, which leaves the app's lockfile as it is.
        """
        import subprocess

        if not self.allow_shell_tools:
            return  # same authorization the model's install tool runs under
        npm = shutil.which("npm") or shutil.which("npm.cmd")
        if not npm:
            return
        for folder, dirs, files in walk_plain(self.output_dir):
            dirs[:] = [d for d in dirs if d not in ("node_modules", ".git")]
            if "package.json" not in files or os.path.isdir(
                    os.path.join(folder, "node_modules")):
                continue
            if only is not None and os.path.normpath(folder) not in only:
                continue
            reason = RUNTIME_DEPENDENCIES_NOT_INSTALLED
            # A lockfile pins every version; no install scripts (registry code), which the
            # generated frontend builds and renders without (S06 kill experiment). npm ci refuses a
            # lockfile behind its package.json (an earlier run or a person added a package there).
            stale = _npm_lockfile_is_stale(folder)
            if stale:
                logger.warning("The lockfile of %s is behind its package.json; npm install updates it",
                               os.path.relpath(folder, self.output_dir))
            has_lockfile = bool({"package-lock.json", "npm-shrinkwrap.json"} & set(files))
            command = "ci" if has_lockfile and not stale else "install"
            try:
                # Sandboxed on a private network like run_command: a continued repo
                # supplies its own package.json.
                result = run_confined(
                    [npm, command, "--ignore-scripts", "--no-audit", "--no-fund",
                     *(["--no-package-lock"] if only is not None and command == "install" else [])], cwd=folder,
                    workspace=self.output_dir, network=True,
                    env=_safe_subprocess_env(),
                    timeout=_SCAFFOLD_INSTALL_TIMEOUT_SECONDS, require_sandbox=require_sandbox,
                )
                failure = f"npm exited with status {result.returncode}" if result.returncode else ""
            except SandboxUnavailable as exc:
                failure, reason = f"sandbox unavailable: {exc}", RUNTIME_DEPENDENCIES_NO_SANDBOX
            except (subprocess.TimeoutExpired, OSError) as exc:
                failure = str(exc)
            if failure:
                logger.warning("Frontend dependency install skipped for %s: %s", folder, failure)
                self._frontend_not_installed = reason
            else:
                logger.info("Installed frontend dependencies in %s", os.path.relpath(folder, self.output_dir))

    def _install_backend_requirements(self) -> None:
        """Install what each backend the probe starts declares in its ``requirements.txt``.

        An edit run starts in a fresh sandbox home, without the packages its base run
        installed there. Same command the runbook gives the agent, under the sandbox and time
        limit of the scaffold install, and only where a sandbox confines it: never into the
        server's own Python. A backend not installed sets ``_requirements_not_installed``; the
        run goes on. pip may build sdists (not wheels-only: the generated agent's BAF pin pulls
        one in, S06), so their build code runs, on the sandbox's private network.
        """
        try:
            backends = self._probeable_backends()
        except Exception:
            logger.warning("Backend discovery failed; its requirements were not installed", exc_info=True)
            backends = []
        for folder in backends:
            if not os.path.isfile(os.path.join(folder, "requirements.txt")):
                continue
            rel = os.path.relpath(folder, self.output_dir)
            if not self.allow_shell_tools:
                logger.warning("Requirements of %s not installed: shell tools are off on this server", rel)
                self._requirements_not_installed = RUNTIME_DEPENDENCIES_NOT_INSTALLED
                continue
            reason = RUNTIME_DEPENDENCIES_NOT_INSTALLED
            try:
                result = run_confined(
                    [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], cwd=folder,
                    workspace=self.output_dir, network=True, env=_safe_subprocess_env(),
                    timeout=_SCAFFOLD_INSTALL_TIMEOUT_SECONDS, require_sandbox=True,
                )
                failure = (((result.stderr or result.stdout or "").strip()[-300:]
                            or f"pip exited with status {result.returncode}") if result.returncode else "")
            except SandboxUnavailable as exc:
                failure, reason = str(exc), RUNTIME_DEPENDENCIES_NO_SANDBOX
            except (subprocess.TimeoutExpired, OSError) as exc:
                failure = str(exc)
            if failure:
                logger.warning("Requirements of %s not installed: %s", rel, failure)
                self._requirements_not_installed = self._requirements_not_installed or reason
            else:
                logger.info("Installed the requirements of %s", rel)

    def _collect_framework_switch_issues(self) -> list[str]:
        """BLOCKER when generated code imports a rival framework.

        A weak model can rewrite a FastAPI scaffold into a Flask hybrid via
        write_file (bypassing delete protection) and ship an unbootable mix.
        The HARD-CONSTRAINTS prompt forbids this; Phase 3 enforces it.
        """
        family = self._scaffold_family()
        # A rival the USER asked for is the request, not a switch.
        rivals = effective_rivals(family, self._instructions)
        if not rivals:
            return []
        offenders: list[str] = []
        for root, files in walk_app_tree(self.output_dir):
            for fname in files:
                if not fname.endswith(".py"):
                    continue
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, self.output_dir).replace("\\", "/")
                if rel.startswith(".besser_"):
                    continue
                try:
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                except Exception:
                    continue
                for rival in rivals:
                    if _re.search(rf"^[^\S\n]*(?:from|import)\s+{rival}\b", content, _re.MULTILINE):
                        offenders.append(f"{rel} (imports {rival})")
                        break
        if not offenders:
            return []
        shown = ", ".join(offenders[:6])
        more = f" (+{len(offenders) - 6} more)" if len(offenders) > 6 else ""
        return [
            f"frontend contract: framework switch — the scaffold is {family} "
            f"but these files import a rival framework: {shown}{more}. "
            f"Remove the rewrite and extend the existing {family} app."
        ]

    def _asks_for_frontend(self) -> bool:
        """The run must author a web frontend: a ``web_app`` target, or, with no target
        decided, a GUI model."""
        if self.target is not None:
            return self.target.is_web_app
        return self.gui_model is not None

    def _has_frontend_files(self) -> bool:
        for root, files in walk_app_tree(self.output_dir):
            # Not the harness's folders: a snapshot, the tree a rollback parks.
            if os.path.relpath(root, self.output_dir).replace("\\", "/").startswith(".besser_"):
                continue
            for fname in files:
                if fname.endswith((".js", ".jsx", ".ts", ".tsx", ".html")) or fname == "package.json":
                    return True
        return False

    def _has_script_frontend_files(self) -> bool:
        """A ``package.json`` or a script or component source: what a single-page app is made of."""
        for root, files in walk_app_tree(self.output_dir):
            if os.path.relpath(root, self.output_dir).replace("\\", "/").startswith(".besser_"):
                continue
            if any(name == "package.json" or name.endswith(_SCRIPT_FRONTEND_EXTS) for name in files):
                return True
        return False

    def _has_pages(self) -> bool:
        """Frontend files, or pages in a language the checks do not read (ERB, Razor, ...)."""
        from besser.spec_driven_agent.validation.acceptance import holds_unread_pages

        return self._has_frontend_files() or holds_unread_pages(self.output_dir)

    def _missing_pages_would_show(self) -> bool:
        """Whether no pages found means none exist: a new app's frontend is a script one unless its
        stack says otherwise, and so is one over a backend the checks read. Another stack, or the
        app a modify run got, may draw its pages in code or in an unknown format."""
        stack = self._unsupported_stack or ""
        if (not stack and not self._modify_mode or routed_frontend_framework(stack)
                or "react" in stack.lower() or self._scaffold_family()):
            return True
        try:
            return bool(build_endpoint_manifest(self.output_dir) or self._django_projects()
                        or not self._workspace_file_list())
        except Exception:
            return True

    def _frontend_written(self) -> bool:
        """The verifier of a frontend item; raises when it cannot tell, which is no failed check."""
        if self._has_pages():
            return True
        if self._missing_pages_would_show():
            return False
        raise RuntimeError("no check here reads this stack's pages")

    _FRONTEND_CHECKLIST_TASK = (
        "Create the React frontend (none exists yet) — write these files "
        "with write_file: frontend/package.json (react, react-dom, "
        "react-router-dom, vite), frontend/index.html, "
        "frontend/src/main.jsx, frontend/src/App.jsx (router with a home "
        "route + nav), frontend/src/api.js (fetch helpers for the backend "
        "routes), and per entity frontend/src/pages/<Entity>List.jsx with "
        "a table plus working Create/Edit/Delete wired to the API. This "
        "task cannot be marked done until frontend files exist on disk."
    )
    _FRONTEND_TASK_FILES_CLAUSE = "This task cannot be marked done until frontend files exist on disk."

    def _frontend_task_text(self) -> str:
        """The item's text: React and Vite unless the routing answer names another
        stack, then its frontend framework or, when it names none, the stack itself.
        A Django scaffold without a GUI model has no templates: the item asks for them."""
        if self._scaffold_family() == "django":
            return (
                "Create the Django pages (none exist yet) — write with write_file the "
                "templates (a base template with a nav, extended by every page), views and "
                "urls for a home page and, per entity, a list page with a table plus working "
                f"Create/Edit/Delete forms. {self._FRONTEND_TASK_FILES_CLAUSE}")
        framework = routed_frontend_framework(self._unsupported_stack)
        if framework == "React" or (not self._unsupported_stack and (
                not self._modify_mode or self._on_generated_stack()
                or gains_first_ui(self._previous_target, self.target))):
            return self._FRONTEND_CHECKLIST_TASK
        if not framework:
            stack = (f"the stack the user asked for ({self._unsupported_stack})" if self._unsupported_stack
                     else "the framework this project already uses")
            return (
                f"Create the web frontend (none was found) with {stack} — write its files with write_file: the pages or "
                "templates that stack uses, a home page with a nav, and per entity a list page with "
                "a table plus working Create/Edit/Delete that save through the backend. "
                f"{self._FRONTEND_TASK_FILES_CLAUSE}")
        return (
            f"Create the {framework} frontend (none exists yet) — write its files with "
            f"write_file: the project manifest and entry point {framework} uses, an app "
            "shell with a router (a home route + nav), an API module (fetch helpers for "
            "the backend routes), and per entity a list page with a table plus working "
            f"Create/Edit/Delete wired to the API. {self._FRONTEND_TASK_FILES_CLAUSE}")

    def _routed_entity_pages(self, cell: str = "page") -> dict[str, bool | str | None]:
        """{class: its acceptance-matrix ``cell`` (``page``, or ``screen``)} for each model class
        with a backend route, association classes left out: they are edited inline."""
        from besser.BUML.metamodel.structural import AssociationClass
        from besser.spec_driven_agent.validation.acceptance import build_acceptance_matrix

        linked = {cls.name for cls in self.domain_model.get_classes() if isinstance(cls, AssociationClass)}
        matrix = build_acceptance_matrix(self.output_dir, self.domain_model, screens=cell == "screen") or {}
        return {cls: cells.get(cell) for cls, cells in sorted(matrix.items())
                if cells.get("route") and cls not in linked}

    def _frontend_checklist_task(self) -> dict:
        """The 'build the frontend' item. With no GUI model the LLM authors the
        screens: the item names the routed classes, and closes on an app with at
        least one entity screen, not on its first file. Classes left without a page
        stay acceptance warnings. With a GUI model (or no routes yet) any frontend
        file closes it."""
        routed = list(self._routed_entity_pages()) if self.gui_model is None and self.domain_model else []
        if not routed:
            # Only a routed stack naming a script framework other than React rules out server templates as its pages.
            return {"text": self._frontend_task_text(), "verify": self._has_script_frontend_files
                    if routed_frontend_framework(self._unsupported_stack) not in ("", "React")
                    else self._frontend_written}
        text = self._frontend_task_text().replace(self._FRONTEND_TASK_FILES_CLAUSE, (
            f"Build a screen for each class with backend routes ({', '.join(routed)}) unless the request "
            "scopes the UI to fewer screens, in which case the request wins."))
        return {"text": text, "verify": self._frontend_has_entity_screen}

    def _reattach_frontend_verifier(self) -> None:
        """Give a restored frontend item its verifier, matched on the stable prefix.

        ``restore_tasks`` matches verifiers by exact text, and the text names the
        routed classes (and changed between versions); the item is also seeded only
        while no frontend file exists, so a frontend written before the crash would
        leave it with none.
        """
        if not self._asks_for_frontend():
            return
        verify = self._frontend_checklist_task()["verify"]
        # The text both variants start with: the routed classes follow it.
        prefix = self._frontend_task_text().split(self._FRONTEND_TASK_FILES_CLAUSE)[0].rstrip()
        for task in getattr(self.executor, "_tasks", []):
            if task.get("verify") is None and task["text"].startswith(prefix):
                task["verify"] = verify

    def _frontend_has_entity_screen(self) -> bool:
        """Frontend files exist, at least one routed class has a screen (a component named
        for it, or a generic one its metadata drives: a file that only links to or names
        the class is none), and the app renders a route that can serve home (files alone,
        if no class is routed or the matrix does not read the app's pages).

        The route check: an ``entities.js`` naming every class marks each one as a
        page in the matrix, before any screen exists (r10-p81, r11-p81).
        """
        from besser.spec_driven_agent.validation.acceptance import NOT_READ

        # A routed stack naming a script framework rules out server templates as its pages.
        if not (self._has_script_frontend_files() if routed_frontend_framework(self._unsupported_stack)
                else self._has_pages()):
            return False
        screens = self._routed_entity_pages("screen")
        return (not screens or NOT_READ in screens.values()
                or (True in screens.values() and self._frontend_route_serves_home()))

    def _frontend_route_serves_home(self) -> bool:
        """``frontend_contract``'s home-route signal: a route that is an index, "/" or computed."""
        from besser.spec_driven_agent.validation.frontend_contract import _CodeFiles, _route_may_serve_home

        files = []
        for root, names in walk_app_tree(self.output_dir):
            for name in names:
                if not name.endswith((".js", ".jsx", ".ts", ".tsx")):
                    continue
                path = os.path.join(root, name)
                try:
                    if os.path.getsize(path) > _FRONTEND_SOURCE_MAX_BYTES:
                        continue
                    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
                        files.append((os.path.relpath(path, self.output_dir).replace("\\", "/"), handle.read()))
                except OSError:
                    continue
        return bool(_route_may_serve_home(_CodeFiles(files)))

    def _diagram_link_issues(self) -> list[str]:
        """``diagram link:`` for each link the code holds otherwise than the user drew it, unless a
        requirement carries the user's own words for the change (``changes_link``)."""
        if self.domain_model is None:
            return []
        asked = {item.get(_requirements_ledger.CHANGES_LINK_FIELD)
                 for item in [*(self._requirements or []), *(self._previous_verdicts or [])]}
        try:
            differing = links_drawn_otherwise(self.output_dir, self.domain_model)
        except Exception as exc:
            logger.warning("The links of the class diagram were not compared with the code", exc_info=True)
            return [_check_did_not_run("the comparison of the class diagram's links with the code",
                                       f"it crashed: {type(exc).__name__}")]
        # The editor's requirements do not say whether one of them asks to change a link.
        unasked = (" No requirement read from the request asks for this."
                   if self._requirements_source == "extracted" else "")
        return [f"{DIAGRAM_LINK} The app does not keep the link {name} as the class diagram draws it: {what}.{unasked}"
                for name, what in differing if name not in asked]

    def _agent_left_out_issues(self) -> list[str]:
        """``agent left out:`` when the web app generator's output on disk has no agents folder
        while the project has an agent: what was generated, whatever the GUI model says now."""
        generated = self._generator_used == "generate_web_app" or any(
            call.get("tool") == "generate_web_app" and call.get("success") for call in self.tool_calls_log)
        web_app = os.path.join(self.output_dir, _APPLICATION_OUTPUT_DIRS["generate_web_app"])
        if (generated and self.agent_model is not None and os.path.isdir(web_app)
                and not os.path.isdir(os.path.join(web_app, "agents"))):
            return [agent_left_out_note(self.agent_model.name)]
        return []

    def _app_agent(self):
        """The agent model when it is part of the app: without a GUI, when a screen
        uses it, or when the run targets the agent (as its primary kind or through
        the BAF generator); else None. A GUI left out as another class diagram's
        still counts as a GUI that does not use the agent."""
        targets_agent = (self.primary_kind == "agent"
                         or "generate_baf" in (self._generator_used, self.target_generator))
        if self.agent_model is None or targets_agent:
            return self.agent_model
        if self.gui_model is None:
            return None if self._gui_left_out else self.agent_model
        return self.agent_model if gui_uses_agent(self.gui_model) else None

    def _deterministic_gap_tasks(self) -> list[str]:
        """Checklist items the harness ADDS regardless of the planner.

        With a backend-only scaffold, no layer
        explicitly ORDERS the frontend — the gap planner assumes the
        scaffold has screens, and prompt Rule 15 is prose a terse model
        skips. Making it a checklist item puts it behind the end_turn
        gate, which is enforcement, not prose.
        """
        tasks: list = []
        if self._asks_for_frontend() and not self._has_pages():
            # Cheat-proof: done is refused until the frontend exists.
            tasks.append(self._frontend_checklist_task())
        if not self._modify_mode and agent_data_requirement(self._app_agent(), self.domain_model):
            # The requirements judge checks it in Phase 3 (agent_data); a modify
            # run's app already has an agent, so only the judge applies there.
            tasks.append(AGENT_DOMAIN_TASK.format(agent=self.agent_model.name))
        if self._architecture and self._architecture["to_build"]:
            tasks.append(_architecture_planning.BUILD_TASK.format(
                components=", ".join(self._architecture["to_build"])))
        # Its check only shows the handler is no longer a stub; the item asks for a test of it.
        tasks.extend({**task, "evidence": lambda key=task["_action_contract"]: self._action_route_tested(key)}
                     for task in action_gap_tasks(self.output_dir, self._expected_action_endpoints()))
        # Only a passing workflow's checked result verifies these two kinds of item (see
        # _collect_task_issues). An edit does not seed again one the previous run verified.
        settled = self._seed_verified_tasks() if self._modify_mode else frozenset()
        rules = self._unenforced_rule_tasks()
        self._settled_seed_items = [text for text in rules if text in settled]
        tasks.extend({"text": text, "unchecked": True, "evidence": lambda text=text: self._rule_refusal_seen(text)}
                     for text in rules if text not in settled)
        if not self._modify_mode and self._scaffold_family() == "fastapi":
            tasks.extend({"text": text, "unchecked": True, "evidence": self._derived_attributes_read}
                         for text in derived_attribute_tasks(self.domain_model))
            # A path the user wrote must exist verbatim, whatever the planner judged.
            tasks.extend(requested_route_tasks(
                self.output_dir, _requirements_ledger.original_request(self._instructions)))
        tasks.extend(self._conversion_recovery_tasks())
        return tasks

    def _conversion_recovery_tasks(self) -> list:
        """The one checklist item per rejected model constraint.

        The text is the requirement's own, so the requirements judge can close
        it (``_collect_task_issues``). On a FastAPI scaffold a planning note says
        where the check can run: a rule reading related rows needs the router
        handler and the database session, not a Pydantic validator.
        """
        tasks: list = []
        for item in self._requirements_for_validation():
            if not item.get("conversion_issue_id"):
                continue
            if self._scaffold_family() == "fastapi":
                tasks.append({"text": item["text"], "planning_notes": [
                    _placement_advice(item["text"], "the generated Pydantic schemas (pydantic_classes.py)")]})
            else:
                tasks.append(item["text"])
        return tasks

    def _expected_action_endpoints(self):
        # Keep initial obligations even if a handler is deleted, and discover
        # handlers introduced after an initially empty/from-scratch scaffold.
        known = {(item.path, item.http_method, item.route, item.router_binding, item.router_prefix): item
                 for item in self._action_endpoints or []}
        for item in collect_action_endpoints(self.output_dir):
            known.setdefault((item.path, item.http_method, item.route, item.router_binding, item.router_prefix), item)
        self._action_endpoints = list(known.values())
        return self._action_endpoints

    def _collect_task_issues(self) -> list[str]:
        """A finding per checklist item no check closed."""
        conversion_requirements = [item for item in self._requirements_for_validation()
                                   if item.get("conversion_issue_id")]
        verified_conversion_texts, verified_ids = set(), set()
        steps = [task for task in self.executor.open_tasks() + self.executor.blocked_tasks()
                 + self.executor.unverified_tasks() if task.get("requirements")]
        if self.enable_requirements_ledger and (conversion_requirements or steps):
            # Phase 3 may implement a rule without closing its Phase 2 task.
            # Only the current source+requirements judgment can discharge it;
            # a stale verdict or a task_list claim cannot.
            verdicts = self._requirement_judgments.get(
                self._requirement_cache_key(self._requirements_to_judge()), [],
            )
            verified_ids = {item["id"] for item in _requirements_ledger.verify_evidence(
                verdicts, self.output_dir,
            ) if item["status"] == "implemented"}
            verified_conversion_texts = {item["text"] for item in conversion_requirements
                                         if item["id"] in verified_ids}
        # A step the agent closed is confirmed when the judge finds every requirement it delivers in the
        # source. An open or blocked one is not: it may hold work no requirement names.
        for task in steps:
            if task["done"] and not task.get("blocked") and not task.get("blocked_reason"):
                shown = verified_ids.issuperset(task["requirements"])
                task["verification"] = "evidence_checked" if shown else "unverified"
        # A Phase 3 edit can satisfy a formerly open or blocked item: settle
        # every item from the current tree first, never from a claim. An item
        # with a check is judged on the tree the run ends with, not where it closed.
        self.executor.reopen_unverifiable_tasks()
        self.executor.autoclose_verified_tasks()
        self.executor.close_finished_blocked_tasks()
        issues = []
        stubs: list[str] | None = None  # the ``action contract:`` findings, read once if needed
        for task in self.executor.open_tasks() + self.executor.blocked_tasks():
            if task["text"] in verified_conversion_texts:
                task.update(done=True, blocked=False, verification="evidence_checked")
                task.pop("blocked_reason", None)
                continue
            if task.get("unchecked") and task.get("evidence") is not None and _evidence_holds(task["evidence"]):
                # A passing workflow showed what it asks, whether or not the agent closed it.
                task.update(done=True, blocked=False, verification="verified")
                task.pop("blocked_reason", None)
                continue
            text = task["text"]  # Verbatim: the fix prompt cites a requirement's exact text by id.
            verify = task.get("verify")
            try:
                failed = verify is not None and not verify()
            except Exception:
                failed = False  # The check could not run: unknown, not a defect.
            if failed:
                if task.get("_action_contract") and stubs is None:
                    stubs = action_implementation_issues(self.output_dir, self._expected_action_endpoints())
                if not _action_already_reported(task.get("_action_contract"), stubs or ()):
                    issues.append(
                        f"task incomplete: task {task['id']} is not done: {text}. Its deterministic "
                        "check fails on the current source; implement the required work."
                    )
                continue
            blocked = (f" The agent recorded it as blocked: {task['blocked_reason']}."
                       if task.get("blocked_reason") else "")
            # Only an observed failure blocks: an item nothing closed is reported, not repaired.
            issues.append(
                f"task unverified: task {task['id']} was not confirmed: {text}.{blocked} "
                f"{_named_file_edits(task, self.output_dir)}Nothing closed it; the other checks still cover the app."
            )
        # A closed item whose check needs a test as well: verified only by a passing one.
        for task in self.executor.settle_evidence():
            if task.get("unchecked"):
                continue  # said below
            called = " ".join(task.get("_action_contract", ())[2:4]) or "its route"
            issues.append(
                f"task unverified: task {task['id']} was implemented, not tested: {task['text']}. "
                f"No passing test_api scenario called {called} on the current source."
            )
        # An item seeded unchecked that no passing workflow showed: a close on the model's word alone is said.
        for task in self.executor.unverified_tasks():
            if task.get("unchecked"):
                issues.append(
                    f"task unverified: task {task['id']} was closed by the agent, not checked: "
                    f"{task['text']}. No passing workflow showed it."
                )
        # Any other item closed on the model's word, with no check and no evidence: said once,
        # the items the model added itself apart from the planned ones.
        word_only, added_word_only = [], []
        for task in self.executor.unverified_tasks():
            if (task.get("unchecked") or task.get("verify") is not None or task.get("evidence") is not None
                    or task.get("verification", "unverified") != "unverified"):
                continue
            if task.get("blocked_reason"):  # closed by close_finished_blocked_tasks: its own line, with its reason
                issues.append(
                    f"task unverified: task {task['id']} was not confirmed: {task['text']}. A file it names was "
                    f"deleted after the agent recorded the item as blocked ({task['blocked_reason']}). "
                    "No check confirmed the rest."
                )
            else:
                (added_word_only if task.get("added") else word_only).append(task["id"])
        for ids, whose in ((word_only, ""), (added_word_only, " the agent added")):
            if ids:
                issues.append(
                    f"task unverified: {len(ids)} checklist item{'s' if len(ids) > 1 else ''}{whose} "
                    f"{'were' if len(ids) > 1 else 'was'} closed with no check: {', '.join(map(str, ids))}. "
                    "No check showed their work."
                )
        return issues

    def _passing_workflows(self) -> list[dict]:
        """The ``test_api`` records, a modify run's replayed ones included, that passed on the current source."""
        revision = self._workspace_revision()
        return [record for record in [*self._api_scenarios.values(), *self._replayed_seed_workflows]
                if record["revision"] == revision and record["report"].get("status") == "passed"]

    def _rule_refusal_seen(self, text: str) -> bool:
        """A passing workflow step expected a refusal and got one whose body names a modeled rule
        ``text`` quotes: the refusal that rule's checklist item asks for."""
        names = [constraint.name for constraint in getattr(self.domain_model, "constraints", None) or []
                 if f"'{constraint.name}'" in text]
        for record in self._passing_workflows() if names else ():
            for response in record["report"].get("responses") or []:
                status = response.get("status") if isinstance(response, dict) else None
                if (isinstance(status, int) and 400 <= status < 500 and _asserted(record["scenario"], response)
                        and any(name in json.dumps(response.get("json", response.get("text")), default=str)
                                for name in names)):
                    return True
        return False

    def _derived_attributes_read(self) -> bool:
        """A passing workflow read each derived attribute of the model with a value its default
        cannot give, in a response of its class's routes, and never sent it: it was computed."""
        records = self._passing_workflows()
        for cls, attr in derived_attributes(self.domain_model):
            default = attr.default_value if attr.default_value is not None else _TYPE_ZERO.get(attr.type.name)
            if not any(_computed_value_read(record, cls.name, attr.name, default) for record in records):
                return False
        return bool(records)

    def _unenforced_rule_tasks(self) -> list[str]:
        """One task per modeled OCL rule the generators could not enforce.

        The pydantic generator declines a constraint that spans relationships
        and leaves a NOTE in the schema (pydantic_classes_template.py.j2). The
        rule is the user's own words in the model, so it is checklist work,
        not a comment that can be shipped unimplemented. FastAPI scaffolds
        only - the placement names one of their files.
        """
        if self._scaffold_family() != "fastapi" or self.domain_model is None:
            return []
        from besser.generators.backend.ocl_invariants import collect_computed, collect_invariants
        from besser.generators.pydantic_classes.ocl_utils import parse_ocl_constraint
        from besser.generators.python_names import router_modules
        from besser.generators.sql_alchemy import SQLAlchemyGenerator
        from besser.spec_driven_agent.planning.model_rules import deferred_collection_minimum
        # The modular backend's database.py checks these, and its unique columns refuse a
        # duplicate, before each commit.
        checked_at_commit = set()
        commits = self._generator_used in self._COMMIT_CHECKING_GENERATORS
        if commits:
            checked_at_commit = ({rule["name"] for rule in (*collect_invariants(self.domain_model),
                                                            *collect_computed(self.domain_model))}
                                 | {constraint.name for constraint, _ in
                                    SQLAlchemyGenerator(self.domain_model).get_unique_invariants()})
        modules = router_modules(self.domain_model)
        # Where database.py has the session events, extensions.py is run by every route (RULES_PLACE),
        # except in an app of an older version, whose routers write a link without running it.
        in_one_place = commits and not links_skip_listeners(self.output_dir, find_backend(self.output_dir) or ".")
        tasks: list[str] = []
        for constraint in list(getattr(self.domain_model, "constraints", None) or []):
            context = getattr(constraint, "context", None)
            if context is None or getattr(constraint, "language", "OCL") != "OCL":
                continue
            if constraint.name in checked_at_commit:
                continue
            try:
                parsed = parse_ocl_constraint(constraint, self.domain_model, from_tree=not commits)
            except Exception:
                parsed = None
            if not (isinstance(parsed, dict) and parsed.get("skipped")):
                continue
            cls = context.name
            deferred = deferred_collection_minimum(constraint)
            enforced = constraint.expression
            if deferred is not None:
                end, others = deferred
                if not others:
                    enforced = None
                else:
                    enforced = (f"{' and '.join(others)} (the rest of the rule; its minimum on "
                                f"{end.name} is reported, not enforced)")
            if enforced is not None:
                tasks.append(
                    f"Enforce the modeled rule '{constraint.name}' of {cls} - OCL: "
                    f"{enforced}. The generators could not express it "
                    "(it spans relationships), so nothing enforces it yet: implement "
                    + (f"it in extensions.py, in listeners on {cls} and on each class whose change can break it, "
                       if in_one_place else
                       f"the check in the create and update endpoints of routers/{modules[cls]}.py "
                       "and in every modeled method that changes the values involved, ")
                    + "and refuse a violating request with HTTP 400 naming the rule."
                )
            if deferred is not None:
                # Refused at creation, the record could never be created; refused
                # at removal, its related records could never be deleted or moved.
                tasks.append(
                    f"Report the modeled rule '{constraint.name}' of {cls} - OCL: "
                    f"{constraint.expression}. Each {end.type.name} needs a {cls} first, so a {cls} "
                    f"can exist before any of its {end.name}: never refuse creating or "
                    f"editing a {cls}, or deleting or moving one of its {end.name}, because of this "
                    f"minimum, and show a {cls} below it as incomplete wherever it is listed. A later "
                    f"step that needs a complete {cls} (submitting, confirming or starting it) may "
                    "refuse an incomplete one with HTTP 400 naming the rule."
                )
        return tasks

    def _collect_missing_frontend_issue(self) -> list[str]:
        """BLOCKER when the user asked for a web app and got no frontend.

        Otherwise 'build a hotel reservation web app' can ship an API-only
        tree — presence of a backend reads as success.
        Fires only when the request asks for a UI (``_asks_for_frontend``)
        AND the workspace holds no page at all (``_has_pages``). On a stack whose
        pages may be in a form nothing here reads, that is a check that did not run.
        """
        if not self._asks_for_frontend() or self._has_pages():
            return []
        if not self._missing_pages_would_show():
            return [_check_did_not_run("the missing-frontend check", "no check here reads this stack's pages")]
        return [
            "frontend contract: the instructions request a web app / "
            "frontend, but the output contains no frontend files at all "
            "(no js/ts/html, no package.json). Build the frontend — a "
            "backend-only tree does not satisfy a web-app request."
        ]

    def _collect_data_contract_issues(self) -> list[str]:
        """Sweep the workspace with the model-derived data-contract lint.

        Same checks the executor already ran per-write (contract_checks
        module) — this catches what slipped through anyway: files the
        model wrote before a violation pattern existed in them, Phase 1
        scaffold output, and violations introduced by one edit into
        another file's assumptions. Blocker findings feed the Phase 3
        fix loop via the ``data contract:`` prefix; advisory findings
        are reported as warnings.
        """
        try:
            from besser.spec_driven_agent.validation.contract_checks import (
                build_data_contract,
                collect_inverted_end_issues,
                collect_undeclared_attribute_issues,
                lint_file,
            )
            contract = build_data_contract(self.domain_model)
        except Exception as exc:
            # Returning [] here reported "no data-contract violations" when the
            # truth was that the contract could not be built and nothing was
            # checked. Say which it is.
            logger.warning("Data-contract check could not run: %s", exc, exc_info=True)
            return [_check_did_not_run("the data-contract check", str(exc)[:200])]
        if contract is None:
            # A legitimately empty contract (no domain model / no classes):
            # nothing to check, not a failure.
            return []

        issues: list[str] = []
        exts = (".py", ".js", ".jsx", ".ts", ".tsx")
        for root, files in walk_app_tree(self.output_dir):
            for fname in files:
                if not fname.endswith(exts):
                    continue
                fpath = os.path.join(root, fname)
                rel = os.path.relpath(fpath, self.output_dir).replace("\\", "/")
                if rel.startswith(".besser_"):
                    continue
                try:
                    if os.path.getsize(fpath) > 1_000_000:
                        continue
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                except Exception:
                    continue
                for finding in lint_file(rel, content, contract):
                    prefix = "data contract:" if finding.blocker else "data contract (advisory):"
                    issues.append(
                        f"{prefix} {finding.path} line {finding.line}: {finding.message}"
                    )

        # Two workspace-wide sweeps, not per-file lints: the bad read and the
        # declaration that would excuse it live in different files, so neither
        # can be decided from one file's text. Both score zero false positives
        # on known-working apps, and both return finished ``data contract:``
        # messages.
        issues.extend(collect_inverted_end_issues(self.output_dir, contract))
        issues.extend(collect_undeclared_attribute_issues(self.output_dir, contract))
        return issues

    def _planner_instructions(self, instructions: str) -> str:
        """The request, then the requirements ledger as numbered lines.

        The planner already reads the verbatim spec and still skips
        requirements. A numbered list is something to diff against, not
        prose to skim. The
        extraction happens here, once per run, so Phase 2 and Phase 3 hold
        the model to the same list.
        """
        if self.enable_requirements_ledger and self._requirements is None:
            self._extract_requirements(instructions)
        requirements = self._requirements_for_validation()
        if not requirements:
            return instructions
        return (
            f"{instructions}\n\n"
            "## Requirements the user stated (each is verified after generation)\n\n"
            f"{self._rendered_requirements(requirements)}"
        )

    def _rendered_requirements(self, requirements: list[dict]) -> str:
        """``R<n>.`` lines for the planner and the Phase 2 prompt; in an edit, those the previous
        run delivered come last, introduced as work done rather than work to do."""
        requirements = self._marked_retired(requirements)
        to_do, delivered = self._split_delivered(requirements)
        if not delivered:
            return _requirements_ledger.render_requirements(requirements)
        return "\n\n".join(filter(None, [
            _requirements_ledger.render_requirements(to_do),
            "Delivered by the previous run: keep them working, and plan no task for them unless the new "
            "request changes them.\n\n"
            + _requirements_ledger.render_requirements(delivered),
        ]))

    def _marked_retired(self, requirements: list[dict]) -> list[dict]:
        """``requirements`` with the text of each one a newer message or model change retired, in this
        run or an earlier one, marked so: its old form is no work, and what it names may be gone."""
        retired = self._replaced_ids | {item["id"] for item in self._previous_verdicts or []
                                        if item.get(_requirements_ledger.RETIRED_IN_RUN)}
        return [{**item, "text": item["text"] + _RETIRED_MARK} if item["id"] in retired else item
                for item in requirements]

    def _split_delivered(self, requirements: list[dict]) -> tuple[list[dict], list[dict]]:
        """``requirements`` split into those to plan and those the previous run delivered: in an
        edit, its "implemented" verdicts whose cited files, and the files they rest on, are
        unchanged since, and that no message changed. Phase 3 still judges them all.

        None is delivered when the verdicts were not given on the seeded tree, or when the model
        changed: a file the code depends on outside the cited files' imports (the backend under a
        frontend citation) can then have changed without the fingerprint showing it."""
        change = getattr(self, "_model_change", None)
        if not self._previous_verdicts_on_seed or self._model_sync_deltas or (
                change is not None and (change.changes or change.removed or change.added or change.renamed)):
            return list(requirements), []
        delivered_ids = {item["id"] for item in self._previous_verdicts or []
                         if item["id"] in self._previous_ids and item["id"] not in self._replaced_ids
                         and not item.get(_requirements_ledger.RETIRED_IN_RUN)
                         and item["status"] == "implemented" and self._fingerprint_unchanged(item)}
        return ([item for item in requirements if item["id"] not in delivered_ids],
                [item for item in requirements if item["id"] in delivered_ids])

    def _requirements_for_validation(self) -> list[dict]:
        """Keep rejected model rules as obligations, independent of LLM extraction.

        Do not insert them into the executable model or turn failed extraction
        into a successful empty ledger. Model losses remain visible even when
        the planner omits them or a checklist item is dropped.
        """
        requirements = list(self._requirements or [])
        next_id = max((item["id"] for item in requirements), default=0) + 1
        for issue in getattr(self.domain_model, "conversion_issues", []) or []:
            if not isinstance(issue, dict) or is_dropped_by_model_change(issue):
                continue  # dropped by the user's model change: reported, not recovered
            expression = issue.get("expression") or issue.get("original_text") or ""
            source = issue.get("source") or {}
            label = issue.get("name") or issue.get("context") or issue.get("id") or "unnamed rule"
            contract_kind = issue.get("kind") or "constraint"
            target = issue.get("context") or "unknown context"
            if issue.get("method"):
                target += f"::{issue['method']}"
            if contract_kind == "postcondition":
                obligation = "The action must guarantee the intended state or result after successful execution. "
            elif contract_kind == "precondition":
                obligation = "The action must check the intended condition before execution and refuse when it fails. "
            else:
                obligation = "The application must enforce the intended behavior and reject violations. "
            rename = issue.get(RENAMED)
            follow = (f"The model renamed {rename['from']} to {rename['to']} since the last run: "
                      "keep the rule and enforce it on the new name. " if rename else "")
            text = (
                f"Recover model constraint '{label}' rejected during conversion. "
                f"Contract: {contract_kind} on {target}. {obligation}{follow}"
                "Use the actual model/API relationship names. "
                "Resolve conflicts in favor of the original user specification "
                "and its requirements above; the rejected expression is source "
                "intent, not executable code. "
                f"Original OCL: {expression}. Conversion reason: {issue.get('reason', 'unknown')}. "
                f"Source diagram: {source.get('diagram_title') or source.get('diagram_id') or 'unknown'}; "
                f"element: {source.get('element_id') or 'unknown'}. "
                "Verify the runtime enforcement, not just the presence of a model, "
                "comment, task completion claim, or renamed expression. If the "
                "intended behavior cannot be recovered from the original spec and "
                "model, keep it unresolved rather than inventing a rule."
            )
            requirements.append({
                "id": next_id, "kind": "action" if contract_kind == "postcondition" else "rule",
                "text": text,
                "conversion_issue_id": issue.get("id") or f"conversion-{next_id}",
            })
            next_id += 1
        return requirements

    def _requirements_to_judge(self) -> list[dict]:
        """What Phase 3 judges: the validation list, the agent's use of the
        model's data, and the per-entity checks of a non-web app (reported,
        never planned as obligations)."""
        requirements = self._requirements_for_validation()
        derived = [item for item in [agent_data_requirement(self._app_agent(), self.domain_model)] if item]
        if not self._generator_used:
            # A BESSER generator built the base (a BAF chatbot, Python classes):
            # per-entity screens are not what it delivers.
            derived += entity_requirements(self.target, self.domain_model)
        next_id = max((item["id"] for item in requirements), default=0) + 1
        return requirements + [{"id": next_id + i, **item} for i, item in enumerate(derived)]

    def _collect_requirement_issues(self) -> list[str]:
        """``requirement:`` blockers for what the user asked for and the code
        does not do: the check of the app against the request itself, which
        catches planned-but-unimplemented and never-planned requirements.
        """
        if not self.enable_requirements_ledger:
            findings = ([required_check_unverified(
                "original-specification coverage", "requirements ledger is disabled",
            )] if _requirements_ledger.original_request(self._instructions).strip() else [])
            findings.extend(
                required_check_unverified("model conversion recovery", f"{item['text']} Requirements ledger is disabled")
                for item in self._requirements_for_validation() if item.get("conversion_issue_id")
            )
            return findings
        if self._requirements is None:
            self._report_round_step("listing the requirements in the request")
            self._extract_requirements(self._instructions)
        if self._requirements is None:
            if (_requirements_ledger._is_real_provider(self.client)
                    or getattr(self.domain_model, "conversion_issues", None)):
                return [
                    f"{_REQUIREMENTS_NOT_EXTRACTED}; "
                    "the original specification has not been checked. Do not "
                    "treat this as an empty requirement list or verified completion."
                ]
            return []  # Offline clients cannot run the optional LLM judge.
        requirements = self._requirements_to_judge()
        if not requirements:
            return []
        cache_key = self._requirement_cache_key(requirements)
        imports = self._import_index(cache_key)
        scope = self._requirement_scope(requirements)
        if self._previous_verdicts and not self._requirement_verdicts_scope:
            self._seed_previous_verdicts(requirements)  # first pass, also after a resume
        kept = self._requirements_still_verified(scope, imports)
        digest, digest_gaps, _shown = _requirements_ledger.judge_digest_details(
            # Sized for the first model, which gets the step when the code is too long for the second.
            self.output_dir, requirements, self._step_client("judge_digest"),
            original_spec=self._judge_scope_authority(),
            stylesheets=_requirements_ledger.shows_stylesheets(requirements),
            recheck_paths=self._recheck_paths(requirements, kept, scope))
        verdicts = self._requirement_judgments.get(cache_key)
        checked = None  # the check of a fresh judgment, reused below when nothing was kept
        # A judge outage is an unknown no code edit settles: a warning that
        # still refuses verified completion, not a blocker that buys repair rounds.
        judge_failed = required_check_unverified(
            "the requirements judge",
            "it returned no verdicts; coverage of the original specification has not been verified",
        )
        cuts = self.deadline.cuts  # a judge call the deadline stopped is not a judge failure

        def judge_stopped() -> str:
            reason = (self._budget_stop_reason()
                      or (self.deadline.last_cut if self.deadline.cuts != cuts else "verification stopped"))
            return (f"{_REQUIREMENTS_NOT_CHECKED} {reason}; "
                    "original-specification coverage is not verified.")
        if verdicts is None:
            if not self._verification_call_allowed():
                return [judge_stopped()]
            if cache_key in self._requirement_judge_failures:
                return [judge_failed]  # the same prompt already failed; asking again re-rolls a full-price call
            if len(self._requirement_judge_failures) >= _requirements_ledger.JUDGE_FAILED_ROUNDS_PER_RUN:
                logger.warning("Requirements ledger: the judge returned nothing on %d revisions; "
                               "not asked again this run", len(self._requirement_judge_failures))
                return [f"{judge_failed} It failed on {len(self._requirement_judge_failures)} "
                        "revisions and is not asked again this run."]
            to_judge = [item for item in requirements if item["id"] not in kept]
            if to_judge:
                self._report_round_step(
                    f"checking {len(to_judge)} of {counted(len(requirements), 'requirement')} against the code "
                    f"({len(kept)} unchanged since the last check)" if kept else
                    f"checking {counted(len(to_judge), 'requirement')} against the code")
            with self._traced_llm_call("requirements_judge") as call:
                verdicts = _requirements_ledger.judge_coverage(
                    to_judge, digest, self._step_client("requirements_judge"),
                    original_spec=self._judge_scope_authority(),
                    can_call=self._verification_call_allowed, element_names=self._model_element_names(),
                ) if to_judge else []
                call.update(_judge_outcome(to_judge, verdicts))
                if kept:
                    call["carried"] = sorted(kept)  # earlier verdicts kept without a call: their files are unchanged
                if verdicts:
                    checked = _requirements_ledger.verify_evidence(verdicts, self.output_dir, imports)
                    call.update(_citation_outcome(verdicts, checked))
            if verdicts is not None and kept:
                logger.info("Requirements ledger: %d verdict(s) kept, their cited files are unchanged; "
                            "%d judged again", len(kept), len(to_judge))
                verdicts = sorted([*kept.values(), *verdicts], key=lambda item: item["id"])
                checked = None
        if verdicts is None:
            if not self._verification_call_allowed() or self.deadline.cuts != cuts:
                return [judge_stopped()]  # a stop mid-judgment is not a judge failure
            self._requirement_judge_failures.add(cache_key)
            return [judge_failed]
        # Cache successful judgments only, keyed to the full bytes of the judged
        # source, not the clipped prompt. An unchanged app must not 'improve' by chance.
        self._requirement_judgments[cache_key] = verdicts
        if len(self._requirement_judgments) > 8:
            self._requirement_judgments.pop(next(iter(self._requirement_judgments)))
        self._requirement_verdicts = checked if checked is not None else _requirements_ledger.verify_evidence(
            verdicts, self.output_dir, imports,
        )
        # A partial/missing/unverified verdict about a file the digest left out or cut
        # was not judged on the code; it joins the focused round with that file shown
        # (the judge is told to answer unverified for code it was not shown).
        # An unverified absence is settled below, never by showing more code.
        # Nor is a verdict carried from the previous run on files this run left unchanged.
        carried = self._carried_previous_verdicts()
        withheld = getattr(digest_gaps, "withheld", frozenset())
        # Unless the judge itself was unsure and names a file it was shown only as a contract.
        unsure = {item["id"] for item in verdicts if item["status"] == "unverified"
                  and _requirements_ledger.named_digest_gaps(item, withheld)}
        rejudgeable = [item for item in self._requirement_verdicts
                       if not (item.get("kind") == _requirements_ledger.ABSENCE_KIND and item["status"] == "unverified"
                               and item["id"] not in unsure)
                       and item["id"] not in carried]
        unseen = {item["id"]: _requirements_ledger.named_digest_gaps(item, digest_gaps)
                  for item in rejudgeable if item["status"] in ("partial", "missing", "unverified")}
        unseen = {rid: paths for rid, paths in unseen.items() if paths}
        # A partial that would block is one judgment: the focused re-judge, shown the gap it claims,
        # confirms it, so a blocker rests on two agreeing verdicts (b5 run 4: a partial whose own note
        # concluded "implemented" blocked, and no edit could retire it).
        # In a run with two models the first model also confirms a "missing" of the second.
        confirm = {item["id"] for item in rejudgeable
                   if item["status"] == "partial" and item.get(_requirements_ledger.COUNTEREXAMPLE)
                   or item["status"] == "missing" and self.simple_llm is not None}
        unknown_ids = {item["id"] for item in rejudgeable if item["status"] == "unverified"} | set(unseen) | confirm
        if (unknown_ids and cache_key not in self._requirement_evidence_retries
                and len(self._requirement_judge_failures) < _requirements_ledger.JUDGE_FAILED_ROUNDS_PER_RUN
                and self._verification_call_allowed()):
            # Bad citations and unseen files need a bounded way to recover without
            # gratuitous code edits. Rejudge only those entries once per revision;
            # never reroll other missing/verified judgments on unchanged source.
            self._requirement_evidence_retries.add(cache_key)
            replacements = self._rejudge_unknown(requirements, unknown_ids, unseen, imports, withheld=withheld)
            if replacements:
                verdicts = [replacements.get(item["id"], item) for item in verdicts]
                self._requirement_judgments[cache_key] = verdicts
                self._requirement_verdicts = _requirements_ledger.verify_evidence(verdicts, self.output_dir, imports)
        self._requirement_verdicts = _requirements_ledger.scope_to_output(
            _requirements_ledger.settle_uncitable(self._requirement_verdicts, self.output_dir, imports,
                                                  self._seed_source_hashes),
            self._ui_in_scope())
        if self._previous_verdicts:
            previous = [item for item in self._previous_verdicts if item["id"] in self._previous_ids]
            # A requirement the judge skipped is not a new warning while the files it cited are unchanged
            # (unless a new message changed it).
            never_judged = {item["id"] for item in previous if item.get(_requirements_ledger.NEVER_JUDGED)}
            # Without the seed's hashes (a resume that lost them) no change can be tied to this run.
            touched = _requirements_ledger.rests_on_changed_files(
                [item for item in self._requirement_verdicts if item["id"] in never_judged],
                self.output_dir, self._seed_source_hashes) if never_judged and self._seed_source_hashes else frozenset()
            self._requirement_verdicts = _requirements_ledger.mark_inherited(
                _requirements_ledger.keep_unanswered_implemented(
                    self._requirement_verdicts, [item for item in previous if item["id"] not in self._replaced_ids],
                    self.output_dir),
                previous, inherit=not self._follow_up_continues, changed=frozenset(self._replaced_ids),
                touched=touched)
        self._requirement_verdicts_scope = scope
        self._requirement_verdicts_key = cache_key
        return _requirements_ledger.ledger_issues(self._requirement_verdicts)

    def _cite_requirements(self, citations) -> list[dict]:
        """``validate_app`` citations: the agent's ``{requirement, path, line}`` source lines for a
        requirement the judge found implemented whose citation quoted only part of one line
        (``CITED_FRAGMENT_LINES``). Each must be that whole line, and is checked like the
        judge's; verified, they replace its citation in the current judgment. A refuted
        citation (``EVIDENCE_REFUTED``) cannot be replaced: any working line would verify, so
        a missing implementation could be cleared by citing unrelated code."""
        key = self._requirement_verdicts_key
        judged = self._requirement_judgments.get(key) or []
        stale = judged and self._requirement_cache_key(self._requirements_to_judge()) != key
        cited: dict = {}
        results = []
        for index, citation in enumerate(citations[:20] if isinstance(citations, list) else [citations]):
            rid = _requirements_ledger._verdict_id(citation.get("requirement")) if isinstance(citation, dict) else None
            if rid is None or not all(isinstance(citation.get(k), str) and citation[k].strip() for k in ("path", "line")):
                results.append({"citation": index, "accepted": False,
                                "reason": "a citation is {requirement: <id>, path: <file>, line: <whole source line>}"})
                continue
            cited.setdefault(rid, []).append({"path": citation["path"].strip(), "line": citation["line"]})
        for rid, evidence in cited.items():
            raw = next((item for item in judged if item["id"] == rid), None)
            current = next((item for item in self._requirement_verdicts if item["id"] == rid), None)
            if not judged:
                reason = "the requirements have not been judged yet; there is no citation to replace"
            elif stale:
                reason = "the source changed since the last judgment; it is judged again when this attempt ends"
            elif not (raw and current and raw.get("status") == "implemented" and current.get("status") == "unverified"):
                reason = "only a requirement the judge found implemented, whose citation was rejected, can be cited"
            else:
                reason = _requirements_ledger.cites_fragment_lines(current, evidence, self.output_dir)
            if not reason:
                [checked] = _requirements_ledger.verify_evidence(
                    [{**raw, "evidence": evidence, "note": ""}], self.output_dir, self._import_index(key))
                reason = checked["note"] if checked["status"] != "implemented" else ""
            results.append({"requirement": rid, "accepted": not reason, **({"reason": reason} if reason else {})})
            if reason:
                continue
            self._trace.write(EVENT_REQUIREMENT_CITED, requirement=rid, evidence=evidence)
            note = " ".join(f"{raw.get('note') or ''} The fix agent supplied the citation.".split())
            judged = [{**raw, "evidence": evidence, "note": note} if item["id"] == rid else item for item in judged]
            self._requirement_judgments[key] = judged
            self._requirement_verdicts = [{**checked, "note": note} if item["id"] == rid else item
                                          for item in self._requirement_verdicts]
        return results

    def _rejudge_unknown(self, requirements: list[dict], unknown_ids: set[int], unseen: dict[int, list[str]],
                         imports: _requirements_ledger.ImportIndex, observed: str = "",
                         withheld: frozenset[str] = frozenset()) -> dict[int, dict]:
        """The focused re-judge of the unknown verdicts: their files shown, each requirement's
        taken in turn; one more round for an answer naming a file that round left out
        (``_REJUDGE_ROUNDS``). Returns the raw verdicts that replace the first judge's.

        Only a verified "implemented" replaces a verdict as it is: the focused digest omits
        most of the app, so a missing/partial from it proves no absence, except about a
        refuted citation (``EVIDENCE_REFUTED``), whose file it shows whole, and a partial or
        missing about a first partial that showed no gap (``GAP_NOT_SHOWN``), and one after the judge
        asked for a file it had been shown only as a contract or not at all though there was room
        (``withheld``) and now got it whole: it is the first answer given on that code. A first partial does not
        outlive an answer that is unverified or an uncited implemented; a gap a round of this
        call showed does (two judgments reported it), until a verified "implemented". Otherwise the
        CHECKED first verdict keeps its status and takes the re-judge's citation (when it
        gave one), note and inspection paths: the first judge's note ("risk_service.py was
        not provided") is stale (r12-p81), and a raw first "implemented" with the re-judge's
        empty citation is not a verdict anyone gave (r13-p81).

        ``observed``: what a fix attempt that edited nothing observed, sent with every verdict
        (``ATTEMPT_OBSERVED``).
        """
        files = _requirements_ledger._source_files(self.output_dir)
        checked = {item["id"]: item for item in self._requirement_verdicts}
        first = dict(checked)
        # The files named first, then those the requirement is about by the app's structure.
        structure = _requirements_ledger.structural_files(self.output_dir)
        # The files each requirement names, which a round's calls are split by (focus_batches).
        own = {rid: [*unseen.get(rid, []), *checked[rid].get("inspection_paths", []),
                     *_requirements_ledger.cited_paths(checked[rid].get("evidence"))] for rid in sorted(unknown_ids)}
        focus = {rid: [*own[rid], *_requirements_ledger.structural_focus(checked[rid], structure)] for rid in own}
        judged_files = _requirements_ledger._source_files(self.output_dir, structural=True)
        # The withheld files each requirement's answers so far asked for.
        asked = {rid: set(withheld.intersection(unseen.get(rid, []))) for rid in own}
        replacements: dict[int, dict] = {}
        shown_gaps: set[int] = set()  # an earlier round of this call confirmed each, counterexample checked
        for round_number in range(1, _REJUDGE_ROUNDS + 1):
            answers: dict[int, dict] = {}
            named: dict[int, list[str]] = {}
            # One call per batch (at most _REJUDGE_CALLS_PER_ROUND), each shown its requirements' own files first.
            for index, batch in enumerate(_requirements_ledger.focus_batches(
                    {rid: own[rid] for rid in focus}, judged_files, _REJUDGE_CALLS_PER_ROUND)):
                if index and not self._verification_call_allowed():
                    break
                own_paths = _requirements_ledger.focus_paths_in_turn([own[rid] for rid in batch])
                focus_paths = list(dict.fromkeys([
                    *own_paths,
                    *_requirements_ledger.focus_paths_in_turn([focus[rid] for rid in batch])]))
                shown_files = _requirements_ledger.resolved_focus_paths(judged_files, focus_paths)
                to_rejudge = [item for item in requirements if item["id"] in batch]
                previous = [{**checked[rid], **({_requirements_ledger.ATTEMPT_OBSERVED: observed} if observed else {})}
                            for rid in batch]
                focused_digest, gaps, shown = _requirements_ledger.judge_digest_details(
                    self.output_dir, to_rejudge, self._step_client("judge_digest"),
                    original_spec=self._judge_scope_authority(),
                    previous_verdicts=previous, focus_paths=focus_paths, recheck_paths=own_paths)
                # The same question about the same code: another edit changed nothing this call would show.
                question = hashlib.sha256(json.dumps([focused_digest, self._judge_scope_authority(), observed, to_rejudge, [
                    [item["status"], item.get("evidence"), item.get(_requirements_ledger.COUNTEREXAMPLE)]
                    for item in previous]], sort_keys=True).encode("utf-8")).hexdigest()
                answered = self._requirement_rejudge_answers.get(question)
                if answered is not None:
                    logger.info("Requirements ledger: %d requirement(s) judged again on unchanged code; "
                                "the earlier answer stands", len(to_rejudge))
                    repair = copy.deepcopy(answered)
                    repaired = _requirements_ledger.verify_evidence(repair, self.output_dir, imports)
                else:
                    self._report_round_step(
                        f"checking {counted(len(to_rejudge), 'requirement')} again with the relevant files shown")
                    with self._traced_llm_call("requirements_rejudge") as call:
                        repair = _requirements_ledger.judge_coverage(
                            to_rejudge, focused_digest, self._step_client("requirements_rejudge"),
                            original_spec=self._judge_scope_authority(),
                            previous_verdicts=previous, can_call=self._verification_call_allowed,
                            element_names=self._model_element_names(),
                        )
                        call.update(_judge_outcome(to_rejudge, repair), round=round_number)
                        repair = [_requirements_ledger.with_claimed_expected(item, checked[item["id"]])
                                  for item in repair or []]
                        repaired = _requirements_ledger.verify_evidence(repair, self.output_dir, imports)
                        if repair:
                            self._requirement_rejudge_answers[question] = copy.deepcopy(repair)
                            call.update(_citation_outcome(repair, repaired))
                valid_ids = {item["id"] for item in repaired if item["status"] == "implemented"}
                where = f"Judged again with {', '.join(shown_files)} shown" if shown_files else "Judged again on the whole app"
                for item, verified in zip(repair, repaired):
                    rid = item["id"]
                    # An instruction to the builder the guard let through: recorded, never judged.
                    if rid in valid_ids or item.get("kind") == _requirements_ledger.INSTRUCTION_KIND:
                        replacements[rid] = item
                        continue
                    if rid in shown_gaps and verified["status"] != "partial":
                        continue  # says less than the round that showed the gap: that is no evidence against it
                    gap_not_shown = first[rid].get(_requirements_ledger.GAP_NOT_SHOWN)
                    first_on_code = (first[rid]["status"] == "unverified" and asked[rid]
                                     and asked[rid] <= shown - gaps)
                    base = {key: value for key, value in first[rid].items()
                            if key not in (*_requirements_ledger.VERDICT_FINGERPRINT_KEYS,
                                           _requirements_ledger.EVIDENCE_UNLOCATED,
                                           _requirements_ledger.CITED_FRAGMENT_LINES, _requirements_ledger.EVIDENCE_REFUTED,
                                           _requirements_ledger.GAP_NOT_SHOWN, _requirements_ledger.COUNTEREXAMPLE,
                                           _requirements_ledger.NO_VERDICT)}
                    if checked[rid].get(_requirements_ledger.NO_VERDICT) and item.get(_requirements_ledger.NO_VERDICT):
                        base[_requirements_ledger.NO_VERDICT] = True  # no judge has answered it this run
                    cited = bool(_requirements_ledger.render_evidence(item.get("evidence")).strip(": "))
                    # Its own "implemented" is kept and re-checked, so the reason is about its citation.
                    # Its missing or partial settles a refuted citation, whose file it was shown whole;
                    # its partial or missing settles a first partial that showed no gap, as a partial whose
                    # counterexample is checked again below. An uncited "implemented"
                    # or an "unverified" replaces a first partial: the later round does not confirm it.
                    status = ("implemented" if item.get("status") == "implemented" and cited
                              else item["status"] if first[rid].get(_requirements_ledger.EVIDENCE_REFUTED)
                              and item.get("status") in ("missing", "partial")
                              else "partial" if gap_not_shown and item.get("status") in ("missing", "partial")
                              else item["status"] if first_on_code and item.get("status") in ("missing", "partial")
                              else "unverified" if (base["status"] == "partial" or gap_not_shown)
                              and item.get("status") in ("unverified", "implemented")
                              else base["status"])
                    from_answer = status in ("missing", "partial") and (
                        gap_not_shown or first_on_code or first[rid].get(_requirements_ledger.EVIDENCE_REFUTED))
                    counterexample = (item if from_answer else first[rid]).get(_requirements_ledger.COUNTEREXAMPLE)
                    if counterexample and status in ("missing", "partial"):
                        base[_requirements_ledger.COUNTEREXAMPLE] = counterexample
                    # Without a citation of its own the first one stays, and so does why it failed.
                    reason = "" if cited else _check_reason(str(first[rid].get("note") or ""))
                    replacements[rid] = {**base, "status": status,
                                         "evidence": item["evidence"] if cited else base.get("evidence", ""),
                                         "inspection_paths": item.get("inspection_paths", []),
                                         "note": f"{where}: {item.get('note') or 'no note'}"
                                                 + (f" {reason}" if reason else "")}
                    if status == item.get("status") == "partial":
                        # A partial kept on the re-judge's note blocks on the re-judge's counterexample, or none.
                        replacements[rid].pop(_requirements_ledger.COUNTEREXAMPLE, None)
                        if item.get(_requirements_ledger.COUNTEREXAMPLE):
                            replacements[rid][_requirements_ledger.COUNTEREXAMPLE] = item[
                                _requirements_ledger.COUNTEREXAMPLE]
                    checked[rid] = verified
                # A file this call did not show whole (left out or cut), named by an answer that is
                # not a verified implemented. The schema files a focused digest shows are not.
                left_out = (frozenset(files) - shown) | gaps
                for item in repaired:
                    if item["id"] not in valid_ids:
                        answers[item["id"]] = item
                        named[item["id"]] = _requirements_ledger.named_digest_gaps(item, left_out)
                        asked[item["id"]].update(withheld.intersection(named[item["id"]]))
            named = {rid: paths for rid, paths in named.items() if paths}
            if not named or not self._verification_call_allowed():
                break
            shown_gaps = {item["id"] for item in _requirements_ledger.verify_evidence(
                list(replacements.values()), self.output_dir, imports) if item["status"] == "partial"}
            # The files the answer relied on stay shown, also those this round showed for another requirement.
            own = {rid: [*paths, *_requirements_ledger.named_digest_gaps(answers[rid], frozenset(files)), *own[rid]]
                   for rid, paths in named.items()}
            focus = {rid: [*own[rid], *focus[rid]] for rid in named}
        return replacements

    def _model_element_names(self) -> frozenset[str]:
        """The domain model's type names: a requirement naming one is never an instruction to the builder."""
        return frozenset(getattr(element, "name", "") for element in
                         getattr(getattr(self, "domain_model", None), "types", None) or ())

    def _requirements_still_verified(self, scope: str,
                                     imports: _requirements_ledger.ImportIndex) -> dict[int, dict]:
        """The last pass's verified verdicts whose cited files, and the files
        those import or are mounted by, are byte-identical (no call): an edit
        elsewhere must not re-roll them. An edit to a cited file can break the
        behaviour while the cited line survives. In a modify run, also the
        previous run's unmet verdicts on files this run left unchanged."""
        if scope != self._requirement_verdicts_scope:
            return {}
        # A verdict recorded before dependency hashes existed has none to check.
        previous = [item for item in self._requirement_verdicts
                    if item.get("status") == "implemented" and self._fingerprint_unchanged(item)]
        kept = {item["id"]: item for item in _requirements_ledger.verify_evidence(previous, self.output_dir, imports)
                if item["status"] == "implemented"}
        return {**self._carried_previous_verdicts(), **kept}

    def _recheck_paths(self, requirements: list[dict], kept: dict[int, dict], scope: str) -> list[str] | None:
        """The files the open verdicts of this run's last judgment name; None when a requirement to
        judge has no such verdict, so the judge needs the whole app (also after a resume)."""
        if not self._requirement_judgments or scope != self._requirement_verdicts_scope:
            return None
        verdicts = {item["id"]: item for item in self._requirement_verdicts
                    if not item.get(_requirements_ledger.NO_VERDICT)}
        to_judge = [item["id"] for item in requirements if item["id"] not in kept]
        if any(rid not in verdicts for rid in to_judge):
            return None
        return _requirements_ledger.focus_paths_in_turn([
            [*verdicts[rid].get("inspection_paths", []), *_requirements_ledger.cited_paths(verdicts[rid].get("evidence"))]
            for rid in to_judge])

    def _carried_previous_verdicts(self) -> dict[int, dict]:
        """A modify run's unmet verdicts of the previous run whose named files, and the files
        those rest on, this run left byte-identical: kept as they were, without a judge call.
        None when the new messages ask to finish earlier work: then they are judged and repaired."""
        if self._follow_up_continues:
            return {}
        return _requirements_ledger.about_unchanged_code(
            [item for item in self._previous_verdicts or []
             if item["id"] in self._previous_ids and item["status"] != "implemented"], self.output_dir)

    def _fingerprint_unchanged(self, verdict: dict) -> bool:
        """The verdict records file hashes, and every one of them still matches."""
        hashes = {**(verdict.get("dependency_file_hashes") or {}), **(verdict.get("cited_file_hashes") or {})}
        return bool(verdict.get("cited_file_hashes")) and all(
            digest and _requirements_ledger.cited_file_hash(os.path.join(self.output_dir, rel)) == digest
            for rel, digest in hashes.items())

    def _format_python_output(self) -> None:
        """Format the Python files the LLM wrote whole (``write_file``) in this run.

        A file it only edited keeps its author's layout, generator files keep
        the templates' own, and a modify run leaves the existing app alone. A
        formatter that could not run is reported by Phase 3.
        """
        if self._modify_mode:
            return
        generated = {os.path.normcase(os.path.join(self.output_dir, p)) for p in self.executor._generator_files}
        written = sorted(
            os.path.relpath(path, self.output_dir).replace("\\", "/")
            for path in self._llm_edited_paths_by(frozenset({"write_file"}))
            if path.endswith(".py") and path not in generated
        )
        app_files = [rel for rel in written if not rel.startswith(("..", _SNAPSHOT_DIR, ".besser_"))]
        self._format_notes = format_python_files(self.output_dir, app_files)
        for note in self._format_notes:
            logger.warning("Phase 2: %s", note)

    def _ui_in_scope(self) -> bool:
        """A UI the user asked for but the tree lacks keeps UI requirements in scope."""
        return bool(
            self._has_frontend_files() or self._asks_for_frontend()
            or (self.target is not None and self.target.has_user_interface))

    def _collect_frontend_contract_issues(self) -> list[str]:
        # Its route and HTTP-write checks describe a React web app.
        if self.target is not None and not self.target.is_web_app:
            return []
        return collect_frontend_contract_issues(self.output_dir)

    def _import_index(self, cache_key: str) -> _requirements_ledger.ImportIndex:
        """The import index of the judged tree ``cache_key`` names (it carries the
        tree's fingerprint), reused until that tree changes."""
        if self._import_index_cache is None or self._import_index_cache[0] != cache_key:
            self._import_index_cache = (cache_key, _requirements_ledger.ImportIndex(self.output_dir))
        return self._import_index_cache[1]

    def _requirement_cache_key(self, requirements: list[dict]) -> str:
        """What the judge answers: the source it reads, the requirements and
        the specification. An edit elsewhere (README, a pin, a test) cannot
        change its verdicts, so it must not pay for a new judgment."""
        return hashlib.sha256(json.dumps([
            _requirements_ledger.judged_source_fingerprint(self.output_dir),
            requirements, self._instructions,
        ], sort_keys=True).encode("utf-8")).hexdigest()

    def _extract_requirements(self, instructions: str) -> None:
        if self._stated_requirements is not None:
            self._requirements = _requirements_ledger.stated_requirements_ledger(
                self._stated_requirements, instructions,
                newest_states_nothing_new=self._followup_states_nothing_new)
            self._stated_requirements = None  # decided once: used, or extract below
            if self._requirements is not None:
                self._requirements_source = "editor"
                # The assistant's verdict that the newest message only asks to retry or fix.
                self._follow_up_continues = self._followup_states_nothing_new and bool(
                    _requirements_ledger.later_messages(instructions))
                self._adopt_previous_verdicts(self._matched_previous_ids(self._requirements))
                self._trace.write(EVENT_REQUIREMENTS, source="editor", items=self._requirements)
                return
        # One initial attempt and one recovery attempt; failed extraction stays
        # unknown instead of being cached forever as a successful empty list.
        if self._requirement_extraction_attempts >= 2 or not self._verification_call_allowed():
            return
        # A modify run keeps the previous run's requirements and extracts only the messages since.
        previous = self._previous_requirements()
        follow_up = None
        self._requirement_extraction_attempts += 1
        before = self._safe_usage_counters()
        with self._traced_llm_call("requirements_extraction", step="Reading the requirements") as call:
            if previous:
                follow_up = _requirements_ledger.extract_follow_up(
                    previous, instructions, self._previous_instructions, self._step_client("requirements_extraction"),
                    can_call=self._verification_call_allowed, element_names=self._model_element_names(),
                    last_attempt=self._requirement_extraction_attempts >= 2, domain_model=self.domain_model)
                self._requirements = follow_up["requirements"] if follow_up else None
            if previous and follow_up is None and self._verification_call_allowed():
                # The follow-up call failed: judge the whole request, as a run without a previous ledger.
                logger.warning("Requirements ledger: the follow-up extraction returned nothing; "
                               "extracting the whole request instead")
                self._previous_verdicts = None
                self._requirement_extraction_attempts += 1
                self._requirements = _requirements_ledger.extract_requirements(
                    instructions, self._step_client("requirements_extraction"),
                    can_call=self._verification_call_allowed,
                    element_names=self._model_element_names(),
                    last_attempt=self._requirement_extraction_attempts >= 2, domain_model=self.domain_model)
            elif not previous:
                self._requirements = _requirements_ledger.extract_requirements(
                    instructions, self._step_client("requirements_extraction"),
                    can_call=self._verification_call_allowed,
                    element_names=self._model_element_names(),
                    last_attempt=self._requirement_extraction_attempts >= 2, domain_model=self.domain_model)
            call["outcome"] = "failed" if self._requirements is None else "ok"
            call["requirements"] = len(self._requirements or [])
        if follow_up is not None:
            self._continue_previous_ledger(previous, follow_up)
        # A request that says something and extracted to nothing, or a reply with no usable
        # list, is asked once more now: Phase 2 plans against the ledger. An empty list the
        # extraction confirmed (the request only names the app) is the answer.
        names_only_the_app = isinstance(self._requirements, _requirements_ledger.NoRequirementStated)
        found_nothing = (self._requirements == [] and follow_up is None and not names_only_the_app
                         and bool(_requirements_ledger.original_request(instructions).strip()))
        if ((found_nothing or self._requirements is None) and self._requirement_extraction_attempts < 2
                and self._verification_call_allowed()):
            logger.warning("Requirements ledger: the extraction %s; asking once more",
                           "found no requirement in the request" if found_nothing else "returned nothing")
            self._requirements = None
            return self._extract_requirements(instructions)
        if self._requirements is not None:
            if found_nothing:
                logger.warning("Requirements ledger: the extraction found no requirement in the request twice")
            self._requirements_source = (_requirements_ledger.EXTRACTION_RETURNED_NOTHING if found_nothing
                                         else _requirements_ledger.REQUEST_STATES_NOTHING if names_only_the_app
                                         else "extracted")
            after = self._safe_usage_counters()
            # The extraction's own tokens, so the run trace can give the
            # RequirementExtraction its LLM call (and not count them twice).
            self._trace.write(
                EVENT_REQUIREMENTS, source="extracted", items=self._requirements,
                extraction_usage={key: after[key] - before.get(key, 0)
                                  for key in after if isinstance(after[key], int)},
                model=after.get("model"),
            )
        else:
            # extract_requirements has five silent None paths; an empty list
            # in the recipe would read as "the user asked for nothing" rather
            # than "we never looked".
            logger.warning(
                "Requirements ledger: extraction returned nothing on attempt %d "
                "(model %s); requirement verification will not run",
                self._requirement_extraction_attempts, getattr(self.client, "model", "?"),
            )

    def _derived_requirement_texts(self) -> set[str]:
        """The texts of the requirements a run derives from the model and the agent, not the request."""
        requirements, self._requirements = self._requirements, []
        try:
            return {item["text"] for item in self._requirements_to_judge()}
        finally:
            self._requirements = requirements

    def _previous_requirements(self) -> list[dict]:
        """The previous run's own requirements (its ledger without the items this run derives
        again from the model and the agent): ``[]`` outside a modify run or without a ledger."""
        if not self._previous_verdicts:
            return []
        derived = self._derived_requirement_texts()
        kept = ("id", "text", "kind", "ref", _requirements_ledger.CHANGES_LINK_FIELD)
        return [{key: item[key] for key in kept if key in item}
                for item in self._previous_verdicts if item["text"] not in derived]

    def _continue_previous_ledger(self, previous: list[dict], follow_up: dict) -> None:
        """The ledger: the previous run's requirements, then the new messages' own, numbered
        after them. One a new message changes or removes stays, judged as usual: unmet, it is
        reported as changed by that message, never as a regression (an extraction that names
        too many must not empty the ledger)."""
        next_id = max(item["id"] for item in previous) + 1
        self._requirements = previous + [{**item, "id": next_id + i} for i, item in enumerate(self._requirements)]
        self._follow_up_continues = follow_up["continues"]
        self._replaced_ids = set(follow_up["replaces"])
        if self._replaced_ids:
            logger.info("Requirements ledger: the new messages change R%s of the previous run",
                        ", R".join(map(str, sorted(self._replaced_ids))))
        self._adopt_previous_verdicts({item["id"]: item["id"] for item in previous})

    def _matched_previous_ids(self, requirements: list[dict]) -> dict[int, int]:
        """Previous id -> id in ``requirements`` (the editor's) of the same requirement: the
        same trace artifact when the previous one names one, else the same text."""
        by_ref = {item["ref"]: item["id"] for item in requirements if item.get("ref")}
        by_text = {item["text"]: item["id"] for item in requirements}
        matched = {item["id"]: by_ref.get(item["ref"]) if item.get("ref") else by_text.get(item["text"])
                   for item in self._previous_requirements()}
        return {old: new for old, new in matched.items() if new is not None}

    def _adopt_previous_verdicts(self, current_id: dict[int, int]) -> None:
        """Keep the previous verdicts of the requirements this run still holds, under their ids
        here (``current_id``: previous id -> id), and of the derived requirements by text."""
        if not self._previous_verdicts:
            return
        derived = self._derived_requirement_texts()
        derived_ids = {item["text"]: item["id"] for item in self._requirements_to_judge() if item["text"] in derived}
        ledger = [item for item in self._previous_verdicts if item["text"] not in derived]
        self._previous_ids = {current_id[item["id"]] for item in ledger
                              if item["id"] in current_id and item.get("kind") != "verification"}
        self._previous_verdicts = (
            [{**item, "id": current_id[item["id"]]} for item in ledger if item["id"] in current_id]
            + [{**item, "id": derived_ids[item["text"]]} for item in self._previous_verdicts
               if item["text"] in derived_ids])
        self._replaced_ids |= self._superseded_by_model_change()

    def _seed_previous_verdicts(self, requirements: list[dict]) -> None:
        """Start the kept-verdict check from the previous run's verdicts on the tree it
        delivered: a requirement whose files this run leaves unchanged is not judged again."""
        self._requirement_verdicts = [item for item in self._previous_verdicts or []
                                      if item["status"] == "implemented"]
        self._requirement_verdicts_scope = self._requirement_scope(requirements)

    def _judge_scope_authority(self) -> str:
        """The request the judge treats as its scope authority. In a modify run that carries the
        previous ledger, a follow-up message sent alone extends the previous run's authority
        (``judge_scope_authority``); the editor's composed request, and every other run, is its own."""
        if not self._previous_verdicts:
            return self._instructions
        return _requirements_ledger.judge_scope_authority(self._instructions, self._previous_scope_authority)

    def _requirement_scope(self, requirements: list[dict]) -> str:
        """What a set of verdicts answered: the requirements and the request."""
        return json.dumps([requirements, self._instructions], sort_keys=True)

    def _checks_allowed(self) -> bool:
        """A deterministic check may start: not cancelled, and time before the cap
        for it. Checks are free, so spend does not stop them (LLM calls need more,
        see ``_budget_stop_reason``)."""
        return not (self.deadline.cancelled or self.deadline.checks_out_of_time())

    def _verification_call_allowed(self) -> bool:
        """Do not start a paid extraction/judgment after a stop or spend cap,
        or with too little time left for it to finish."""
        return not self._budget_stop_reason()

    @staticmethod
    def _is_project_tool_output(rel: str, names_by_dir: dict[str, set[str]]) -> bool:
        """Whether ``rel`` lies in a ``_REVISION_PROJECT_OUTPUT_DIRS`` folder
        that sits at the workspace root or next to its tool's manifest."""
        parts = rel.split("/")[:-1]
        for depth, part in enumerate(parts):
            manifests = _REVISION_PROJECT_OUTPUT_DIRS.get(part)
            if manifests is None:
                continue
            if depth == 0:
                return True
            siblings = names_by_dir.get("/".join(parts[:depth]), ())
            if any(name == manifest or (manifest.startswith(".") and name.endswith(manifest))
                   for name in siblings for manifest in manifests):
                return True
        return False

    def _workspace_revision(self) -> str:
        """Hash every authored file's path and content.

        Runtime outputs (``_REVISION_IGNORED_SUFFIXES`` / ``_DIRS`` /
        ``_PROJECT_OUTPUT_DIRS``) and the files packaging removes as the app's
        own writes (``app_runtime_files``) are skipped entirely, and data the app writes
        counts by path only; ``_workspace_file_list`` has already dropped
        dependency dirs and ``.besser_*``. A file is hashed up to
        ``_REVISION_HASH_CAP`` bytes plus its size, so a large asset cannot
        stall the check.
        """
        return self._files_revision()

    def _frontend_revision(self) -> str:
        """The revision of what a type check or frontend build can read: every file
        but Python sources and the rest of a Python project's folder (one holding a
        ``requirements.txt`` or ``pyproject.toml`` and neither a frontend nor holding
        one). The workspace revision when no folder holds a ``package.json`` or ``tsconfig.json``."""
        files = self._workspace_file_list()

        def folders(*names: str) -> set[str]:
            return {rel.rpartition("/")[0] for rel in files if rel.rpartition("/")[2] in names}

        def under(rel: str, folder: str) -> bool:
            return not folder or rel.startswith(folder + "/")

        frontends = folders("package.json", "tsconfig.json")
        if not frontends:
            return self._workspace_revision()
        backends = {folder for folder in folders("requirements.txt", "pyproject.toml") - frontends - {""}
                    if not any(under(frontend, folder) for frontend in frontends)}
        return self._files_revision(lambda rel: not rel.endswith(".py") and (
            any(under(rel, folder) for folder in frontends) or not any(under(rel, folder) for folder in backends)))

    def _files_revision(self, keep: Callable[[str], bool] | None = None) -> str:
        """:meth:`_workspace_revision` of the files ``keep`` accepts, all when None."""
        fingerprint = hashlib.sha256()
        workspace = os.path.realpath(self.output_dir)
        rels = sorted(self._workspace_file_list())
        # What packaging deletes as the app's own writes (a generated key) is no source.
        written = self._written_paths()
        runtime = set(app_runtime_files(workspace, written | self._files_at_start,
                                        self.executor.command_app_files)[0])
        # A build rewrites a ``dist`` the repository tracks: only what a tool wrote there is an edit.
        runtime.update(set(kept_files(workspace)) - written)
        names_by_dir: dict[str, set[str]] = {}
        for rel in rels:
            folder, _, name = rel.rpartition("/")
            names_by_dir.setdefault(folder, set()).add(name)
        for rel in rels:
            if keep is not None and not keep(rel):
                continue
            if (rel in runtime or rel.lower().endswith(_REVISION_IGNORED_SUFFIXES)
                    or _REVISION_IGNORED_DIRS.intersection(rel.split("/")[:-1])
                    or self._is_project_tool_output(rel, names_by_dir)):
                continue
            path = os.path.realpath(os.path.join(workspace, rel))
            try:
                if os.path.commonpath([workspace, path]) != workspace:
                    continue
            except ValueError:
                continue
            fingerprint.update(rel.encode("utf-8"))
            if rel.lower().endswith(_REVISION_PATH_ONLY_SUFFIXES):
                fingerprint.update(b"\0")
                continue
            try:
                with open(path, "rb") as source:
                    fingerprint.update(source.read(_REVISION_HASH_CAP))
                    fingerprint.update(str(os.fstat(source.fileno()).st_size).encode())
            except OSError:
                fingerprint.update(b"<unreadable>")
            fingerprint.update(b"\0")
        return fingerprint.hexdigest()


    def _collect_ruff_issues(self) -> list[str]:
        """Delegate to the toolchain module. The warn-once flag is run state,
        so it is passed in and read back out."""
        issues, self._warned_ruff_missing = _collect_ruff_issues(
            self.output_dir, self.tool_calls_log, _WRITE_TOOLS_ON_RECORD,
            getattr(self, "_warned_ruff_missing", False),
        )
        return issues

    def _llm_edited_paths(self) -> set[str]:
        """Delegate to the toolchain module."""
        return self._llm_edited_paths_by(_WRITE_TOOLS_ON_RECORD)

    def _llm_edited_paths_by(self, tools: frozenset[str]) -> set[str]:
        """Absolute, normalised paths the LLM wrote with these tools."""
        return _llm_edited_paths(self.output_dir, self.tool_calls_log, tools)

    @staticmethod
    def _ruff_line_path(line: str) -> str:
        """Delegate to the toolchain module."""
        return _ruff_line_path(line)

    # Skips that a compiler run reports next to its verdict and whose cause is
    # in the cache key (node_modules markers, the tree). Any other "did not
    # run" - timeout, no sandbox, launch failure, unfetched crates, no network,
    # a missing or disabled tool - keeps the result out of the cache: a later
    # attempt may run, and those skips cost seconds, not minutes.
    _STABLE_SKIP_REASONS = (
        "dependencies are not installed; only partial source checks are possible",
        "Android module: the build server has no Android SDK",
        JAVAC_DEPENDENCIES_UNSEEN,
    )

    def _revision_cached(self, check: str, inputs: tuple, collect: Callable[[], list[str]],
                         source: str | None = None) -> list[str]:
        """``collect()``'s findings, reused for the same tree and ``inputs``.

        Phase 3 re-validates after no-edit rounds and after a rollback
        restore; tsc, cargo, kotlinc and the pip dry-run cost up to 30-180 s
        each for an answer that cannot have changed. A failure is a verdict
        and is reused too; a result holding a check that did not run is not.
        Keyed by revision, not just the latest one, so a restored tree hits;
        ``source`` is the revision of the files the check reads, when it reads
        fewer than the whole tree. In memory only, per run, like
        ``_runtime_probe_issues``.
        """
        results = self._check_results
        key = (check, source or self._workspace_revision(), inputs)
        if key in results:
            return list(results[key])
        issues = collect()
        if not any(issue.startswith("validation")
                   and not any(reason in issue for reason in self._STABLE_SKIP_REASONS)
                   for issue in issues):
            results[key] = list(issues)
        return issues

    def _collect_screen_issues(self) -> list[str]:
        """Open the screens of each frontend whose build passed on this tree (``ui_probe.py``).

        Cached per tree like :meth:`_revision_cached`; a check that did not run
        is not, unless no edit can change that (no browser, turned off). The
        screens that threw and showed nothing go to the trace as blocker candidates.
        """
        from besser.spec_driven_agent.validation.ui_probe import (
            BLOCKER_CANDIDATES,
            NOT_RUN_PREFIX,
            collect_screen_report,
            not_run,
        )

        revision = self._workspace_revision()
        # A build verdict is keyed (folder, frontend revision, install markers, script); None is a pass.
        frontend = self._frontend_revision()
        built = tuple(sorted({key[0] for key, verdict in self._frontend_build_verdicts.items()
                              if key[1] == frontend and verdict is None}))
        if not built:
            return []
        key = ("screens", revision, built)
        if key in self._check_results:
            return list(self._check_results[key])
        if not self._verification_call_allowed():
            return [not_run("validation was stopped or its budget exhausted")]
        remaining = self.max_runtime_seconds - (
            time.monotonic() - self._start_time if self._start_time is not None else 0)
        self._trace.write(EVENT_PHASE_ENTER, phase="phase3_screens")
        report = collect_screen_report(self.output_dir, list(built), timeout=remaining,
                                       domain_model=self.domain_model)
        self._trace.write(EVENT_PHASE_EXIT, phase="phase3_screens", screens=len(report["screens"]),
                          seconds=report["seconds"], **{BLOCKER_CANDIDATES: report["candidates"]},
                          exit_reason=f"{len(report['screens'])} screen(s) opened in {report['seconds']}s")
        stable = (not_run("no browser available"), not_run("turned off on this server"))
        if all(not issue.startswith(NOT_RUN_PREFIX) or issue in stable for issue in report["issues"]):
            self._check_results[key] = list(report["issues"])
        return report["issues"]

    def _pip_dry_run_issues(self, rel: str) -> list[str]:
        """``pip install --dry-run`` of one requirements file, sandboxed."""
        try:
            result = run_confined(
                [sys.executable, "-m", "pip", "install",
                 "--dry-run", "-r", "requirements.txt", "--quiet"],
                workspace=self.output_dir, network=True,
                timeout=30,
                cwd=os.path.dirname(os.path.join(self.output_dir, rel)),
                # Never expose provider keys / OAuth secrets to a
                # (possibly untrusted) requirements.txt's build
                # backend, which pip may execute to resolve sdists.
                env=_safe_subprocess_env(),
            )
        except SandboxUnavailable as exc:
            return [_check_did_not_run(f"the dependency check for {rel}", str(exc))]
        except Exception as exc:
            # A timeout is "not checked", never "no conflict".
            reason = (timeout_cause(exc, "timed out after 30s")
                      if isinstance(exc, subprocess.TimeoutExpired)
                      else type(exc).__name__)
            return [_check_did_not_run(f"the dependency check for {rel}", reason)]
        issue = dependency_check_issue(rel, result.stderr) if result.returncode != 0 else None
        return [issue] if issue else []

    def _collect_tsc_issues(self, installed_only: bool = False) -> list[str]:
        """Delegate to the toolchain module, once per frontend revision, install
        state and compiler choice (host ``tsc``/``npm``, a project-local ``tsc``).

        ``installed_only``: a project whose dependencies the agent can install
        is not compiled until they are; the install is asked for.
        """
        local_tsc = os.path.join("node_modules", ".bin", "tsc.cmd" if os.name == "nt" else "tsc")
        installs = tuple(
            (folder, install_markers(os.path.join(self.output_dir, folder)),
             os.path.isfile(os.path.join(self.output_dir, folder, local_tsc)))
            for folder in sorted({rel.rpartition("/")[0] for rel in self._workspace_file_list()
                                  if rel.rpartition("/")[2] == "tsconfig.json"}))
        tools = tuple(shutil.which(name) for name in ("tsc", "tsc.cmd", "npm", "npm.cmd"))
        # The first install marker is node_modules itself.
        skip_uninstalled = installed_only and any(markers[0] is None for _, markers, _ in installs)

        def type_check() -> list[str]:
            if installs and self._phase3_sweep_running:
                self._report_round_step("type-checking the TypeScript code")
            return _collect_tsc_issues(
                self.output_dir, self.allow_shell_tools,
                self.enable_toolchain_validation, _RECIPE_EXCLUDED_DIRS,
                without_dependencies=not skip_uninstalled,
            )
        return self._revision_cached(
            "tsc", (self.allow_shell_tools, self.enable_toolchain_validation, tools, installs, skip_uninstalled),
            type_check, source=self._frontend_revision() if installs else None)

    @classmethod
    def _collapse_repeated_names(cls, err_lines: list[str]) -> list[str]:
        """Delegate to the toolchain module."""
        return _collapse_repeated_names(err_lines)

    # Tests read the probe name off the class.
    _TSC_PROBE_NAME = _TSC_PROBE_NAME

    def _tsc_project_arg(self, project_dir: str, deps_installed: bool):
        """Delegate to the toolchain module."""
        return _tsc_project_arg(project_dir, deps_installed)

    @classmethod
    def _is_real_undefined_name(cls, line: str) -> bool:
        """Delegate to the toolchain module."""
        return _is_real_undefined_name(line)

    def _demote_tsc_without_deps(
        self, err_lines: list[str], rel: str, issues: list[str]
    ) -> list[str]:
        """Delegate to the toolchain module."""
        return _demote_tsc_without_deps(err_lines, rel, issues)

    def _collect_cargo_issues(self) -> list[str]:
        """Delegate to the toolchain module, once per tree."""
        return self._revision_cached("cargo", (), lambda: _collect_cargo_issues(self.output_dir))

    def _collect_kotlinc_issues(self) -> list[str]:
        """Delegate to the toolchain module, once per tree."""
        return self._revision_cached("kotlinc", (), lambda: _collect_kotlinc_issues(self.output_dir))

    def _collect_javac_issues(self) -> list[str]:
        """Delegate to the toolchain module, once per tree."""
        return self._revision_cached("javac", (), lambda: _collect_javac_issues(self.output_dir))

    def _collect_go_issues(self) -> list[str]:
        """Delegate to the toolchain module, once per tree."""
        return self._revision_cached("go", (), lambda: _collect_go_issues(self.output_dir))

    # ==================================================================
    # Snapshot / Rollback
    # ==================================================================




    # ==================================================================
    # Interactive error feedback
    # ==================================================================

    @under_deadline
    def fix_error(self, error_message: str) -> str:
        """
        Fix a user-reported error. The LLM analyzes it and either:
        - Explains what the user should do (environment issues)
        - Fixes the code (code bugs)

        Returns the LLM's explanation/summary of what it did, or a
        "Fix cycle stopped: <reason>" message when a cap, cancellation or
        a failed/truncated/declined call ended the cycle first.
        """
        if not error_message or not error_message.strip():
            raise ValueError("Error message cannot be empty")

        # Check if this looks like an actual error (not a question)
        error_keywords = {"error", "traceback", "exception", "failed", "fatal",
                          "cannot", "not found", "denied", "refused", "timeout",
                          "syntax", "import", "module", "attribute", "type"}
        lower = error_message.lower()
        is_error = any(kw in lower for kw in error_keywords)

        if not is_error:
            return (
                "That doesn't look like an error message. "
                "Paste the actual error/traceback from your terminal."
            )

        # Check if we already tried to fix this exact error.
        # Extract the actual error line (last meaningful line), not the
        # traceback boilerplate which looks similar across different errors.
        lines = [ln.strip() for ln in error_message.strip().splitlines() if ln.strip()]
        error_line = ""
        for line in reversed(lines):
            # Skip traceback frame lines and empty lines
            if line and not line.startswith(("File ", "^", "Traceback", "---")):
                error_line = line[:200]
                break
        if not error_line:
            error_line = error_message.strip()[:200]

        already_tried = False
        for prev in self._previous_errors:
            if prev == error_line:
                already_tried = True
                break
        self._previous_errors.append(error_line)

        # A fix request is a new request: it gets a full runtime window, not
        # what generate() left of its own (which also bounds run_command),
        # and a quota that was exhausted then may have been topped up since.
        self._start_time = time.monotonic()
        self._phase2_quota_exhausted = False

        retry_note = ""
        if already_tried:
            retry_note = (
                "\n\nYour previous fix did not change this error. Read the file and line the error "
                "names. If the code there is correct, it is an environment issue: leave the code and "
                "tell the user what to do (restart, rebuild, clear cache, reset database). Otherwise "
                "fix the code there.\n"
            )

        fix_prompt = (
            "The user ran the generated code and got this error:\n\n"
            f"```\n{error_message}\n```\n\n"
            f"{retry_note}"
            "Decide whether this is a code bug (syntax, import, logic, config) or an "
            "environment issue (stale DB, old Docker volume, env var, port conflict). "
            "Fix a code bug with modify_file; for an environment issue, tell the user what "
            "to do instead of changing code. End with a summary of what you did or what "
            "the user should do."
        )
        system = (
            "You are debugging an error. Not all errors need code fixes. "
            "If it's an environment issue (stale data, 'already exists', "
            "'connection refused'), explain what the user should do. "
            "If it's a code bug, fix it."
        )
        messages: list[dict] = [{"role": "user", "content": fix_prompt}]
        self.executor.forget_shown_results()
        self.executor.keep_full_views()

        max_fix_turns = 10
        llm_explanation = ""

        def stopped(reason: str, turns_done: int) -> str:
            # Every early exit says why, and whether anything was changed.
            progress = (f"after {turns_done} turn(s); check the files it changed"
                        if turns_done else "no change was made")
            logger.warning("Fix cycle stopped (%s), %s", reason, progress)
            note = f"\n\nThe model's last note: {llm_explanation}" if llm_explanation else ""
            return f"Fix cycle stopped: {reason} ({progress}).{note}"

        # Interactive repair is a fresh request with its own ten-turn window.
        call_limit = self._tool_calls_executed() + min(self._call_budget(), max_fix_turns * _CALLS_PER_TURN)
        for turn in range(max_fix_turns):
            budget_stop = self._budget_stop_reason()
            if budget_stop:
                return stopped(budget_stop, turn)
            remaining = call_limit - self._tool_calls_executed()
            if remaining <= 0:
                return stopped("the fix cycle tool-call budget was spent", turn)
            self.total_turns += 1

            try:
                response, messages = self._infer_with_recovery(messages, lambda history: self._chat_turn(system, history))
            except InvalidApiKeyError:
                # The caller must report the bad key, not a fix summary.
                raise
            except DeadlineReached as e:
                return stopped(str(e), turn)
            except Exception as e:
                logger.error("Fix cycle API call failed: %s", e)
                return stopped(f"the LLM call failed: {e}", turn)

            # Fix-cycle calls can trigger the outage fallback too.
            self._notify_model_switch()

            if self.deadline.cancelled:
                return stopped("the run was cancelled", turn)

            # Capture LLM's text explanation
            for block in response.get("content", []):
                if hasattr(block, "text") and block.text:
                    llm_explanation = without_tool_call_markup(block.text)

            if self._resend_written_tool_call(response, messages, "fix_cycle"):
                continue
            stop_reason = response["stop_reason"]
            if stop_reason == "end_turn":
                logger.info("Fix cycle completed after %d turns", turn + 1)
                return llm_explanation or "Fix cycle completed."

            if stop_reason in ("max_tokens", "length"):
                # Like Phase 2, a truncated tool call is not executed.
                return stopped("the model hit its output token limit", turn)
            if stop_reason == "refusal":
                category = response.get("refusal_category")
                return stopped("the model declined this request"
                               + (f" (safety category: {category})" if category else ""), turn)
            if stop_reason != "tool_use":
                return stopped(f"unexpected stop_reason: {stop_reason}", turn)

            messages.append({"role": "assistant", "content": response["content"]})
            tool_blocks = _tool_use_blocks(response["content"])
            tool_results = self._execute_tool_blocks(tool_blocks, self.total_turns - 1, remaining=remaining)
            if self.deadline.cancelled:
                return stopped("the run was cancelled", turn + 1)
            messages.append({"role": "user", "content": tool_results})

            # Per-file modify-loop guard (mirrors Phase 2). The fix
            # cycle is the most common offender — the LLM gets a
            # single error to fix and starts dribbling out one-line
            # modify_file calls instead of rewriting the file.
            if self._apply_edit_loop_guards(messages, where="fix cycle"):
                return stopped("the same edit was refused repeatedly", turn + 1)

        return stopped(f"the {max_fix_turns}-turn limit was reached before the model finished", max_fix_turns)

    def _budget_stop_reason(self) -> str:
        """Why the run may not start another billable call, or "" if it may.

        A cap exactly reached is spent; a call is not started with less time
        left than it needs (``Deadline.out_of_time``).
        """
        if self.deadline.cancelled:
            return "the run was cancelled"
        if self.max_cost_usd is not None and self.client.usage.estimated_cost >= self.max_cost_usd:
            return (f"the ${self.max_cost_usd:.2f} cost cap is spent "
                    f"(${self.client.usage.estimated_cost:.2f} used)")
        if self._phase2_quota_exhausted:
            return "the provider quota is exhausted"
        if self.deadline.out_of_time():
            return f"too little of the {self.max_runtime_seconds}s runtime cap is left"
        return ""

    # ==================================================================
    # Delegating methods
    # ==================================================================

    def _build_system_prompt(
        self,
        instructions: str,
        scoped_issues: list[str] | None = None,
        gap_tasks: list[str] | None = None,
        recap_model: bool = False,
        recap_sections: bool = False,
    ) -> str:
        """Delegate to prompt_builder module.

        ``instructions`` is the user's verbatim request — embedded in the
        prompt so the LLM plans its own work. ``scoped_issues`` are
        validator findings from Phase 1 that the LLM must address as
        concrete bugs (not user requests). ``gap_tasks`` is the optional
        focused checklist produced by the cheap gap-analyzer LLM call.
        """
        # Optionally inline small scaffold files (BESSER_LLM_INLINE_SCAFFOLD=1)
        # to save the first read_file turns. OFF by default: the copy is a
        # per-run constant, so after the model edits a file it is stale, and
        # quoting from it produces modify_file misses. Like other coding agents,
        # file text reaches the model only through read_file, which is current;
        # reads batch four to a turn.
        scaffold_snapshot = ""
        if (
            AgentSettings().llm_inline_scaffold
            and self._generator_used
        ):
            try:
                scaffold_snapshot = build_scaffold_snapshot(self.output_dir)
                # Inlined files count as read: a miss on any other file is a
                # quote from memory and the executor says so.
                self.executor.mark_known(
                    _re.findall(r"^### `(.+?)`$", scaffold_snapshot, _re.M)
                )
            except Exception:
                logger.debug("Scaffold snapshot build failed", exc_info=True)

        # Exact backend endpoint manifest so the LLM-authored frontend targets
        # real routes instead of reconstructing (and drifting from) them. Best
        # effort — never let a parse failure abort prompt construction.
        endpoint_manifest = ""
        requirements = self._requirements_for_validation()
        # Empty counts as known only when this process ran the extraction and it
        # returned a list; failed, skipped or restored-on-resume is unknown (None).
        known_empty = self._requirements is not None and self._requirement_extraction_attempts > 0
        known_requirements = requirements if requirements or known_empty else None
        try:
            endpoint_manifest = build_endpoint_manifest(
                self.output_dir,
                response_model=(self.domain_model if self._generator_used in ROUTER_TEMPLATE_GENERATORS
                                else None),
                mutation_coverage=mutation_coverage_applies(self.domain_model, known_requirements),
                use_client=True,
                recap=recap_sections,
                generated=self._on_generated_stack(),
            )
        except Exception:
            logger.debug("Endpoint manifest build failed", exc_info=True)

        design_system = ""
        try:
            design_system = design_system_section(self.output_dir, self.gui_model)
        except Exception:
            logger.debug("Design system section build failed", exc_info=True)

        return build_system_prompt(
            domain_model=self.domain_model,
            gui_model=self.gui_model,
            agent_model=self.agent_model,
            inventory=f"{self._inventory}\n\n{self._dependencies_note}" if self._dependencies_note else self._inventory,
            instructions=instructions,
            scoped_issues=scoped_issues or [],
            gap_tasks=gap_tasks or [],
            max_turns=self.max_turns,
            object_model=self.object_model,
            state_machines=self.state_machines,
            quantum_circuit=self.quantum_circuit,
            bpmn_model=self.bpmn_model,
            nn_model=self.nn_model,
            primary_kind=self.primary_kind,
            scaffold_snapshot=scaffold_snapshot,
            endpoint_manifest=endpoint_manifest,
            requirements=self._rendered_requirements(requirements),
            # ``_modify_mode`` is False on the run()/resume() paths, so the
            # from-scratch prompt stays byte-identical; only ``modify()``
            # flips it to prepend the "preserve what works" directive.
            modify_mode=self._modify_mode,
            design_system=design_system,
            architecture=self._architecture_section(),
            target=self.target,
            previous_target=self._previous_target,
            routed_stack=self._unsupported_stack if self._routed else None,
            scaffold_family=self._scaffold_family(),
            generated_stack=self._on_generated_stack(),
            # Without both, the runtime-verification runbook never renders.
            allow_shell=self.allow_shell_tools,
            output_dir=self.output_dir,
            runbook_in_scope=self._runbook_in_scope(gap_tasks, scoped_issues or []),
            recap_model=recap_model,
            recap_sections=recap_sections,
        )

    def _phase2_system_prompt(self, instructions: str, scoped_issues: list[str] | None,
                              gap_tasks: list[str] | None, opening: list[dict]) -> tuple[str, int]:
        """Customization's system prompt and its prefix tokens (with the tool schemas).

        On a known served window that leaves the history under ``_PHASE2_ROOMY_HISTORY_TOKENS``
        beside the whole prefix and the reply reserve, the inventory and endpoint sections are recapped
        (``recap_sections``). The whole domain model goes in, unless the window cannot hold
        the prefix beside a minimal reply, the ``opening`` message and
        ``_PHASE2_MIN_RESULTS_IN_HISTORY`` tool results (such a run stops within its
        first calls) and the model is past the repair prompt's share of the window
        (``_model_section_fits``): then the prompt carries the model recap and
        ``read_model`` answers the rest. When even that prefix does not fit, the
        pre-send check stops Phase 2 with ``context_window`` as before. Unknown windows,
        and windows with the room, get the prompt unchanged.
        """
        generated = self._on_generated_stack()
        rules = (
            ("\nAfter each coherent backend change call validate_app. It returns actual "
             "startup and data-entry failures, even when shell tools are disabled. "
             if generated else
             "\nAfter each coherent change call validate_app. It returns the failures the harness can observe. ")
            + "Ending "
            "your turn runs it by itself: call it after code changes, never just before you finish. "
            + ("Fix import/DDL errors first, then schema-router contracts and business "
               "behavior. Schema edits require updating all consumers and forms. " if generated else
               "Fix what stops the build or the start first, then behavior. ")
            + ("Use test_api to exercise complete workflows with persisted values and negative "
               "cases from the original specification, not just health endpoints. Read routes "
               "and request schemas first. " if self._test_api_offered else "")
            + "Never announce the app is functional before verification."
        )

        def build(**recap: bool) -> tuple[str, int]:
            system = self._build_system_prompt(
                instructions=instructions, scoped_issues=scoped_issues, gap_tasks=gap_tasks, **recap) + rules
            return system, estimate_prefix_tokens(system, self.tools)

        system, prefix_tokens = build()
        model = getattr(self.client, "model", None)
        window = served_window(model)
        if window is None:
            return self._traced_prefix(system, prefix_tokens, recap_model=False)
        history_limit = window - output_reserve(model, self._compaction_reserve(), prefix_tokens) - prefix_tokens
        recap_sections = history_limit < _PHASE2_ROOMY_HISTORY_TOKENS
        if recap_sections:
            whole_tokens = prefix_tokens
            system, prefix_tokens = build(recap_sections=True)
            logger.info(
                "Customization prompt recaps its inventory and endpoint sections: beside the whole "
                "~%d-token prefix %s's %d-token window leaves a %d-token history budget (under %d); "
                "recapped ~%d", whole_tokens, model, window, history_limit, _PHASE2_ROOMY_HISTORY_TOKENS,
                prefix_tokens)
        if self.domain_model is None:
            return self._traced_prefix(system, prefix_tokens, recap_model=False, recap_sections=recap_sections)
        history_room = window - prefix_tokens - _fit_margin(prefix_tokens) - MIN_OUTPUT_TOKENS
        history_needed = (_estimate_tokens(opening)
                          + _PHASE2_MIN_RESULTS_IN_HISTORY * _MIN_RESULT_CHARS // _CHARS_PER_TOKEN)
        if (history_room >= history_needed
                or self._model_section_fits(to_prompt_json(serialize_domain_model(self.domain_model)))):
            return self._traced_prefix(system, prefix_tokens, recap_model=False, recap_sections=recap_sections)
        system, recapped_tokens = build(recap_model=True, recap_sections=recap_sections)
        logger.warning(
            "Customization prompt carries the model recap and read_model: with the whole model its "
            "~%d-token prefix leaves %d tokens of %s's %d-token window for history (needs %d); "
            "with the recap ~%d", prefix_tokens, history_room, model, window, history_needed,
            recapped_tokens)
        return self._traced_prefix(system, recapped_tokens, recap_model=True, recap_sections=recap_sections)

    def _traced_prefix(self, system: str, prefix_tokens: int, *, recap_model: bool,
                       recap_sections: bool = False) -> tuple[str, int]:
        """``(system, prefix_tokens)``, after tracing their make-up (``EVENT_PROMPT_PREFIX``)."""
        tools = {t["name"]: tool_chars(t) for t in self.tools if isinstance(t, dict)}
        self._trace.write(
            EVENT_PROMPT_PREFIX, phase="phase2", system_chars=len(system),
            sections={name: len(text) for name, text in prompt_sections(system).items()},
            tools_chars=sum(tools.values()), tools=tools, recap_model=recap_model,
            recap_sections=recap_sections, prefix_tokens=prefix_tokens)
        return system, prefix_tokens

    def _infer_with_recovery(self, messages: list[dict], infer: Callable[[list[dict]], dict],
                             shrink: Callable[[list[dict]], list[dict]] | None = None) -> tuple[dict, list[dict]]:
        """Retry one rejected inference with a smaller history. Tools only run after this returns.

        A request the pre-send check refused (``ContextBudgetExceeded``) is that one
        rejection; when its prefix alone leaves no room, no history helps and it
        propagates. ``shrink`` makes the smaller history (default: overflow compaction).
        """
        try:
            return infer(messages), messages
        except ContextWindowExceeded as error:
            if reason := self.deadline.stop_reason():
                raise self.deadline.reached(reason) from None
            if self._budget_stop_reason():
                raise
            if isinstance(error, ContextBudgetExceeded) and not error.history_can_help:
                raise
            smaller = (shrink or (lambda history: self._maybe_compact(history, recover_overflow=True)))(messages)
            if smaller is messages or _estimate_tokens(smaller) >= _estimate_tokens(messages):
                raise
            if reason := self.deadline.stop_reason():
                raise self.deadline.reached(reason) from None
        return infer(smaller), smaller

    def _maybe_compact(self, messages: list[dict], *, recover_overflow: bool = False,
                       prefix_tokens: int = 0, brief: str | None = None) -> list[dict]:
        """Evict stale file bodies, then delegate to the compaction module.

        With history eviction on (``eviction_enabled``), stale file bodies and
        old check results are stubbed in batches (``evict_superseded_file_bodies``)
        once the run has made ``_HISTORY_EVICTION_AFTER_CALLS`` loop calls, so the
        cached prefix is rewritten once per batch, not every turn. At the
        compaction threshold every stale body is stubbed at once, however
        young, which often avoids the lossy summary below; the newest read of
        a file not edited since is kept. The files stay on disk, re-readable.
        ``brief`` opens a compacted history verbatim (see ``maybe_compact``).
        """
        model = getattr(self.client, "model", None)
        reserve, history_limit = _history_budget(model, self._compaction_reserve(), prefix_tokens)
        estimated_tokens = _estimate_tokens(messages)
        evicted = 0
        if eviction_enabled(_HISTORY_EVICTION_ENABLED, anthropic_cache=isinstance(self.client, ClaudeLLMClient)):
            original = messages
            before = estimated_tokens
            reason = "superseded"
            # total_turns counts the call about to be made.
            if max(self.total_turns - 1, 0) >= _HISTORY_EVICTION_AFTER_CALLS:
                messages, evicted = evict_superseded_file_bodies(messages)
            if evicted:
                estimated_tokens = _estimate_tokens(messages)
            if recover_overflow or estimated_tokens >= history_limit:
                messages, more = evict_superseded_file_bodies(
                    messages, stale_after_turns=0, batch_share=0, min_batch_chars=0)
                if more:
                    evicted, reason = evicted + more, "threshold"
                    estimated_tokens = _estimate_tokens(messages)
            if evicted:
                # write_file needs the whole file seen; a stubbed last copy is not seen.
                self.executor.forget_full_views(unseen_after_eviction(original, messages))
                self._eviction_count = getattr(self, "_eviction_count", 0) + 1
                logger.info("Eviction (%s): stubbed %d stale body/bodies, history ~%d -> ~%d tokens",
                            reason, evicted, before, estimated_tokens)
                self._trace.write(EVENT_EVICTION, turn=self.total_turns, stubbed=evicted,
                                  reason=reason, tokens_before=before, tokens_after=estimated_tokens)
        result, did_compact = maybe_compact(
            messages=messages,
            tool_calls_log=self.tool_calls_log,
            output_dir=self.output_dir,
            domain_model=self.domain_model,
            gui_model=self.gui_model,
            agent_model=self.agent_model,
            state_machines=self.state_machines,
            object_model=self.object_model,
            quantum_circuit=self.quantum_circuit,
            bpmn_model=self.bpmn_model,
            nn_model=self.nn_model,
            primary_kind=self.primary_kind,
            # Clamps the threshold to the model's context window — the
            # fixed default overflows genuinely small local models long
            # before it trips. See compaction.py for why the window table
            # must never guess LOW.
            model=model,
            reserve=reserve,
            # Carried through the summary: without it the model resumes after a
            # compaction unable to see the checklist the end_turn gate is
            # blocking on, the blockers it is meant to be fixing, or the
            # non-negotiable id/server-owned-field rules.
            work_state=self._compaction_work_state,
            estimated_tokens=estimated_tokens,
            recover_overflow=recover_overflow,
            history_limit=history_limit,
            brief=brief,
        )
        if did_compact:
            # write_file needs the whole file in view; the summary holds no file text.
            self.executor.keep_full_views(files_shown_whole(result))
            self._compaction_count += 1
            after = _estimate_tokens(result)
            self._trace.write(EVENT_COMPACTION, turn=self.total_turns,
                              tokens_before=estimated_tokens, tokens_after=after, history_limit=history_limit,
                              prefix_tokens=prefix_tokens, provider_overflow=recover_overflow)
            step = "__validation_step__" if self.phase3_started_at is not None else "__customize_step__"
            self._emit_progress(self.total_turns, step,
                                f"Summarized earlier work. Estimated history size fell from "
                                f"{estimated_tokens:,} to {after:,} tokens.")
        if did_compact or evicted:
            result = self._drop_stale_thinking(result, "the history was compacted")
            # Earlier read results may be gone: no "unchanged since" stubs.
            self.executor.forget_shown_results()
        return result

    def _compaction_reserve(self) -> int:
        """Output headroom of the next response: the run's raised max_tokens,
        not only the COMPACT_RESERVE_TOKENS floor."""
        return max(COMPACT_RESERVE_TOKENS, int(getattr(self.client, "max_tokens", 0) or 0))

    def _send_fitted(self, system: str, tools: list[dict], prefix_tokens: int, history: list[dict],
                     send: Callable[[], dict], cost_limit: float | None = None) -> dict:
        """Send one loop request with ``max_tokens`` fitted to a known served window
        and to the dollars left under ``cost_limit`` (default: the run's cost cap).

        Raises ``ContextBudgetExceeded`` instead of sending a request the window
        cannot hold, and ``CostCapReached`` instead of one the dollars left cannot
        pay a reply for. Records how much of the served window is left for the
        results of the tools the reply calls (``_result_share``).
        """
        with fitted_output(self.client, system, tools, history):
            windowed = getattr(self.client, "max_tokens", None)
            affordable = self._cost_fitted_max_tokens(windowed, prefix_tokens, history, cost_limit)
            if affordable != windowed:
                logger.info("Output reservation fitted to the dollars left: max_tokens %d -> %d",
                            windowed, affordable)
                self.client.max_tokens = affordable
            try:
                # What a cut-off reply was cut at: the client's own value is restored on exit.
                self._sent_max_tokens = getattr(self.client, "max_tokens", None)
                response = send()
            finally:
                if affordable != windowed:
                    self.client.max_tokens = windowed
        self._result_room_tokens = None
        model = getattr(self.client, "model", None)
        window = served_window(model)
        if window is not None:
            # Room in the served window beside the prefix and the next reply. Not the
            # compaction threshold: that is a cost policy, and compaction runs before
            # the next request anyway.
            used = prefix_tokens + _estimate_tokens(
                history + [{"role": "assistant", "content": response.get("content") or []}])
            self._result_room_tokens = (window - output_reserve(model, self._compaction_reserve(), prefix_tokens)
                                        - used - _fit_margin(used))
        return response

    def _cost_fitted_max_tokens(self, requested: Any, prefix_tokens: int, history: list[dict],
                                cost_limit: float | None) -> Any:
        """``requested`` capped at the output tokens the dollars left under ``cost_limit`` buy
        after this request's input, so one call cannot overshoot the limit by its reservation.

        The input is priced at the higher of the route's input and cache-write rates, with the
        window fit's margin: cache reads and guessed usage never make the estimate optimistic.
        A $0 route, a client without a price or an int ``max_tokens``, or no limit: unchanged.

        Raises:
            CostCapReached: they buy less than ``MIN_OUTPUT_TOKENS`` (or ``requested`` when smaller).
        """
        limit = self.max_cost_usd if cost_limit is None else cost_limit
        usage = getattr(self.client, "usage", None)
        rates = getattr(usage, "pricing", None)
        if limit is None or not isinstance(requested, int) or not isinstance(rates, dict):
            return requested
        output_rate = rates.get("output", 0.0)
        input_rate = max(rates.get("input", 0.0), rates.get("cache_write", 0.0))
        if output_rate <= 0:   # the dollars do not bound the reply ($0 route: request unchanged)
            return requested
        input_tokens = prefix_tokens + _estimate_tokens(history)
        input_tokens += _fit_margin(input_tokens)
        spent_after_input = usage.estimated_cost + input_tokens * input_rate / 1_000_000
        affordable = fit_max_tokens(limit - spent_after_input, output_rate)
        if affordable >= requested:
            return requested
        needed = min(requested, MIN_OUTPUT_TOKENS)
        if affordable >= needed:
            return affordable
        cap_left = (limit if self.max_cost_usd is None else self.max_cost_usd) - spent_after_input
        raise CostCapReached(
            f"Request not sent: ${max(0.0, limit - usage.estimated_cost):.4f} left under the ${limit:.2f} "
            f"cost limit buys under {needed:,} reply tokens beside the request's ~{input_tokens:,} input tokens.",
            cap_spent=fit_max_tokens(cap_left, output_rate) < needed)

    def _compact_threshold(self) -> int:
        """The compaction threshold this run's model resolves to now."""
        return effective_threshold(getattr(self.client, "model", None), reserve=self._compaction_reserve())

    def _drop_stale_thinking(self, messages: list[dict], why: str) -> list[dict]:
        """Remove thinking blocks whose conversation is no longer what is sent.

        See ``without_thinking_blocks``: replayed after the history or the
        system prompt changed, they fail the request on current Claude models.
        """
        messages, removed = without_thinking_blocks(messages)
        if removed:
            logger.info("Dropped %d thinking block(s): %s", removed, why)
        return messages

    def _compaction_work_state(self) -> dict:
        """Open work a compaction must not summarize away."""
        return {
            "tasks": self.executor.task_snapshot(),
            "blockers": [i.message for i in self._validation_issues
                         if i.severity == "blocker"],
            "contract_rules": self._data_contract_rules(),
        }

    def _data_contract_rules(self) -> list[str]:
        """The model-derived id/server-owned rules, as short lines.

        Same source as the system prompt's data-contract section
        (``contract_checks.build_data_contract``) and the same rules
        ``_collect_data_contract_issues`` enforces.
        """
        try:
            from besser.spec_driven_agent.validation.contract_checks import build_data_contract

            contract = build_data_contract(self.domain_model)
        except Exception:
            logger.debug("Data contract extraction failed", exc_info=True)
            return []
        if contract is None:
            return []
        rules = [
            f"`{cls}.{attr}` is {type_name} in EVERY layer - path param, column, "
            "foreign key, schema and TypeScript interface; never parseInt a string id"
            for cls, (attr, type_name) in sorted(contract.pk_types.items())
        ]
        rules.append(
            "a surrogate id (class with no declared id attribute), created_at/updated_at "
            "and every is_derived attribute are server-owned: never in a create schema "
            "or create form, always computed; a declared id attribute is client-supplied"
        )
        rules.append(
            "an unimplemented method must fail visibly, never return a fake success"
        )
        return rules

    def _summarize_messages(self, messages: list[dict]) -> str:
        """Delegate to compaction module."""
        return _summarize_messages(messages, self.tool_calls_log, self.output_dir)

    # ==================================================================
    # Model-switch visibility
    # ==================================================================

    def _step_client(self, purpose: str):
        """The client that does the step ``purpose``: the run's own without a second model."""
        if self.simple_llm is None:
            return self.client
        self._step = StepClient(self.client, self.simple_llm, purpose)
        return self._step

    def _report_notice(self, message: str) -> None:
        """Tell the user that the first model did a step of the second one, or cannot take the effort."""
        self._emit_progress(0, "__second_model__", message)

    def _notify_model_switch(self) -> None:
        """Surface a mid-run model change to the progress channel.

        The provider's outage fallback (``OpenAIProvider._activate_fallback``)
        swaps the client's model sticky-for-the-run when the primary
        endpoint stays down past the retry budget. That happens inside a
        ``chat``/``chat_stream`` call, so the orchestrator only sees it
        afterwards: compare ``self.client.model`` against the last value
        we saw and, on change, emit the ``__model_switch__`` sentinel via
        ``on_progress`` (the SSE runner translates it into a
        ``model_update`` event). Cheap enough to call after every LLM
        call; a no-op when nothing changed.
        """
        current = getattr(self.client, "model", None)
        if not current or current == self._last_seen_model:
            return
        logger.info(
            "LLM model changed mid-run: %s -> %s",
            self._last_seen_model, current,
        )
        self._last_seen_model = current
        if self.on_progress:
            try:
                self.on_progress(0, "__model_switch__", current)
            except Exception:
                logger.debug(
                    "on_progress failed for model switch", exc_info=True
                )

    # ==================================================================
    # Streaming
    # ==================================================================

    def _call_streaming(self, system: str, messages: list[dict]) -> dict:
        collected_content = []
        stop_reason = "end_turn"
        refusal_category = None
        finish_reason = None
        shown = MarkupStreamFilter(self.on_text)
        for event in self.client.chat_stream(
            system=system, messages=messages, tools=self.tools,
        ):
            if event["type"] == "text_delta" and self.on_text:
                shown.feed(event["text"])
            elif event["type"] == "message_done":
                stop_reason = event.get("stop_reason", "end_turn")
                refusal_category = event.get("refusal_category")
                finish_reason = event.get("provider_finish_reason")
                if event.get("content"):
                    collected_content = event["content"]
        shown.close()
        if shown.cut:
            logger.warning("The reply's text held tool-call markup; kept out of the streamed text")
        return {"stop_reason": stop_reason, "content": collected_content,
                "refusal_category": refusal_category, "provider_finish_reason": finish_reason}

    def _resend_written_tool_call(self, response: dict, messages: list[dict], phase: str) -> bool:
        """True when an end_turn reply wrote a tool call as text and the model was
        asked to send it again (``messages`` extended); False otherwise.

        Text is never executed, so without this the call is lost and the turn
        counts as the model's last word. Bounded by ``_MAX_TEXT_TOOL_CALL_RESENDS``.
        """
        if response.get("stop_reason") != "end_turn":
            return False
        tool = written_tool_call(response.get("content"))
        if tool is None:
            return False
        if self._text_tool_call_resends >= self._MAX_TEXT_TOOL_CALL_RESENDS:
            logger.warning("%s: the reply wrote a %r call as text again; %d resend(s) spent, "
                           "taking it as a text reply", phase, tool, self._text_tool_call_resends)
            return False
        self._text_tool_call_resends += 1
        logger.warning("%s: the reply wrote a %r call as text, which does not run; asking for "
                       "the real call (%d/%d)", phase, tool, self._text_tool_call_resends,
                       self._MAX_TEXT_TOOL_CALL_RESENDS)
        self._trace.write(EVENT_TEXT_TOOL_CALL, tool=tool, phase=phase,
                          resend=self._text_tool_call_resends)
        messages.append({"role": "assistant", "content": response["content"]})
        messages.append({"role": "user", "content": [{"type": "text", "text": (
            f"Your last reply wrote a call to `{tool}` as text (`<invoke name=...>` markup). "
            "Text in a reply is never executed, so that call did not run and nothing changed. "
            "Send it again as a real tool call through the tool-calling interface, with its "
            "arguments as JSON. Never write a tool call in your reply text.")}]})
        return True

    # ==================================================================
    # Loop detection
    # ==================================================================

    # ``DomainModel.validate`` warnings that make any generated CRUD app
    # unusable, whichever stack builds it. Matched case-insensitively on the
    # message start, like ``_classify_issue``.
    _MODEL_CONTRACT_WARNING_PREFIXES = (
        "mandatory creation cycle",
        "class names differ only in case",
        "attribute names differ only in case",
    )
    # Warnings about what one family of BESSER generators emits: each was
    # observed to stop that scaffold from loading (SyntaxError, a
    # Django system-check error), and is harmless to others,
    # so it is promoted only once the generator that built the scaffold is known.
    _SCAFFOLD_CONTRACT_WARNING_PREFIXES = {
        "fastapi": ("subclass declares 'id'", "class-typed attribute"),
        "django": (
            "python keyword name", "empty enumeration", "foreign key column clash",
            "subclass declares 'id'", "attribute 'id' is not the identifier",
        ),
    }

    def _collect_model_contract_issues(self) -> None:
        """Promote the domain model's errors and its fatal warnings to blockers.

        ``DomainModel.validate`` only warns about, e.g., a mandatory creation
        cycle: an association with 1..1 on both ends is legal UML, and
        BESSER's own ``user_reference_domain_model`` ships three of them. Here
        the intent IS to generate a CRUD API, and a cycle makes that API
        unusable — if ``BookingCreate`` requires a ReservedRoom id while
        ``ReservedRoomCreate`` requires a Booking id, neither class can ever
        be created. Every validation error is promoted too: an invalid
        identifier or a dangling type is broken code whatever is generated.

        Deliberately NOT part of ``_collect_validation_issues``: the Phase 3
        fix loop edits code, and no edit to the generated code can repair the
        specification it was generated from. Surfacing it early is the whole
        value. Run before Phase 1 and again once the scaffold's generator is
        known (``_SCAFFOLD_CONTRACT_WARNING_PREFIXES``); a finding already
        recorded is not recorded twice.

        Kept in ``_model_contract_issues`` as well, because Phase 3 REPLACES
        ``_validation_issues`` with what ``_collect_validation_issues``
        returns; ``_with_model_contract`` carries these across that.
        """
        if self.domain_model is None:
            return
        try:
            result = self.domain_model.validate(raise_exception=False)
        except Exception:
            logger.warning("Phase 0: domain-model validation raised; model contract not checked",
                           exc_info=True)
            return
        prefixes = self._MODEL_CONTRACT_WARNING_PREFIXES + self._SCAFFOLD_CONTRACT_WARNING_PREFIXES.get(
            self._scaffold_family() or "", ())
        findings = list(result.get("errors", [])) + [
            warning for warning in result.get("warnings", [])
            if warning.lower().startswith(prefixes)
        ]
        recorded = {issue.message for issue in self._model_contract_issues}
        for finding in findings:
            issue = _classify_issue(f"model contract: {finding}")
            if issue.message in recorded:
                continue
            self._model_contract_issues.append(issue)
            self._validation_issues.append(issue)
            logger.warning("Phase 0: %s", issue.message)
            self._trace.write(
                EVENT_VALIDATION_ISSUE, phase="phase0",
                severity=issue.severity, message=issue.message,
            )

    def _workspace_file_list(self) -> list[str]:
        """Every file in the output tree, relative and ``/``-separated.

        Feeds the gap analyser's path repair. Unlike the inventory string
        (capped at 30 entries) this is the complete list, which is the
        point: the paths a planner invents are the ones it could not see.
        """
        files: list[str] = []
        try:
            for root, _dirs, fnames in walk_project(self.output_dir, _RECIPE_EXCLUDED_DIRS):
                for f in fnames:
                    if f.startswith(".besser_"):
                        continue
                    rel = os.path.relpath(os.path.join(root, f), self.output_dir)
                    files.append(rel.replace("\\", "/"))
        except Exception:
            # Path repair is a best-effort assist, never a run blocker.
            logger.debug("Workspace walk failed; skipping path repair", exc_info=True)
            return []
        return files


    # Repeats of an edit the executor already rejected, per path. Advisory
    # guards alone let a model alternate read_file / modify_file for dozens of
    # turns. Aider stops after three reflections and hands the prompt to a
    # human; headless, the runtime has to change editing strategy, not
    # permanently close the file before the model has a way to recover.
    # Ignoring recovery remains bounded.
    _REPEAT_FORCE_AT = 3
    _REPEAT_STOP_AT = 7
    # ``executor.last_repeat`` also reports refusals counted per TARGET
    # (same path + same anchor, redrafted text) once they pass the executor's
    # own _TARGET_REPEAT_AT, through this same channel. So _REPEAT_STOP_AT is
    # deliberately also the target-refusal ceiling: seven refusals at one
    # anchor with no successful edit in between is a dead loop, whether the
    # model resent identical text or seven different drafts. Named so it reads
    # as a decision rather than an accident of the shared channel.
    _TARGET_REFUSAL_STOP_AT = _REPEAT_STOP_AT



    def _record_full_tool_input(
        self, turn: int, tool_name: str, tool_input: object, success: bool, status: str,
    ) -> None:
        """Append the UNTRUNCATED input of a write tool to the sidecar. The
        trace, checkpoint and recipe are bounded by ``_sanitize_for_log``;
        this is where a run's real edits can be read back and cut into
        fixtures."""
        try:
            row = {"turn": turn, "tool": tool_name, "success": success,
                   "status": status, "input": tool_input}
            with open_plain_write(os.path.join(self.output_dir, TOOL_INPUTS_FILENAME), "a",
                                  root=self.output_dir, encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
        except Exception:
            logger.debug("tool-input sidecar write failed", exc_info=True)




    # ==================================================================
    # Recipe
    # ==================================================================

    @staticmethod
    def _load_recipe_history(recipe_path: str) -> list[dict]:
        """Read the session history from an existing recipe, best-effort.

        Legacy recipes (written before the history field existed) get one
        entry synthesized from their own instructions + tool log, so a
        modify run still sees the seed run.
        """
        if not os.path.isfile(recipe_path):
            return []
        try:
            with open_plain(recipe_path, "r", encoding="utf-8") as fh:
                prior = json.load(fh)
        except Exception:
            return []
        if not isinstance(prior, dict):
            return []
        history = prior.get("history")
        if isinstance(history, list) and history:
            # Each run rewrites the earlier entries: bound them as a new one is bounded.
            return [_bounded_history_entry(h) for h in history if isinstance(h, dict)]
        # Legacy recipe — synthesize the seed entry.
        instructions = prior.get("instructions")
        if not isinstance(instructions, str) or not instructions.strip():
            return []
        touched = sorted({
            (tc.get("input") or {}).get("path")
            for tc in prior.get("tool_calls", []) or []
            if isinstance(tc, dict)
            and tc.get("tool") in ("write_file", "modify_file", "replace_file_lines")
            and isinstance((tc.get("input") or {}).get("path"), str)
        })
        return [{
            # bounded: recipe history display only
            "instructions": instructions[:_MAX_HISTORY_REQUEST_CHARS],
            "saved_at": "",
            "mode": "create",
            "files_touched": touched[:_MAX_HISTORY_FILES],
        }]

    def _usage_counters(self) -> dict:
        """The client's cumulative call, token, reasoning and cost counters (empty without a tracker).

        ``reasoning_chars`` and ``reasoning_api_calls`` only once a reply carried reasoning text.
        """
        usage = getattr(self.client, "usage", None)
        if usage is None or not hasattr(usage, "summary"):
            return {}
        counters = {key: value for key, value in usage.summary().items()
                    if key in ("api_calls", "reasoning_chars", "reasoning_api_calls") or key.endswith("_tokens")}
        return {**counters, "cost_usd": float(usage.estimated_cost)}

    def _trace_cost_update(self, turn: int, **extra) -> None:
        """A ``cost_update`` with the cumulative cost and token counters after a loop turn."""
        counters = self._usage_counters()
        cost = counters.pop("cost_usd", None)
        if cost is None and getattr(getattr(self.client, "usage", None), "estimated_cost", None) is not None:
            cost = float(self.client.usage.estimated_cost)
        self._trace.write(EVENT_COST_UPDATE, turn=turn, estimated_cost_usd=cost, **extra,
                          **{key: value for key, value in counters.items()
                             if key.endswith("_tokens") or key.startswith("reasoning_")})

    @contextlib.contextmanager
    def _traced_llm_call(self, purpose: str, step: str | None = None):
        """One ``llm_call`` trace event for the provider calls made inside the block.

        The caller may set ``outcome`` and counts on the yielded dict. Nothing is
        written when the block made no call and reports no failure. ``step`` is
        shown on the run card while the call runs. Every call site passes through
        here, so this is also where an outage fallback during the call is reported
        (the early routing, model-sync and requirements calls precede the loops
        that otherwise notice it).
        """
        if step:
            self._emit_progress(0, "__llm_step__", step)
        before = self._usage_counters()
        self._step = None
        call: dict = {"outcome": "ok"}
        try:
            yield call
        except Exception:
            call["outcome"] = "error"
            raise
        finally:
            after = self._usage_counters()
            delta = {key: value - before.get(key, 0) for key, value in after.items()}
            if "cost_usd" in delta:
                delta["cost_usd"] = round(delta["cost_usd"], 6)
            if delta.get("api_calls") or call["outcome"] != "ok":
                models = {"model": getattr(self.client, "model", None)}
                if self.simple_llm is not None:
                    models = self._step.who() if self._step is not None else models
                elif planning := getattr(self.client, "planning_model", None):
                    models["planning_model"] = planning  # gap analysis and the judge try it first
                self._trace.write(EVENT_LLM_CALL, purpose=purpose, **models, **call, **delta)
            self._notify_model_switch()

    def _checks_that_ran(self) -> dict:
        """What ran on the delivered tree: a passing frontend build, and the calls of the
        API workflows that passed on it (a modify run's replayed ones included) that reached their handler (a request-validation
        422 did not) and whose result the workflow checked (an expected status or value)."""
        from besser.spec_driven_agent.validation.api_probe import request_validation_refusal

        revision = self._workspace_revision()
        passed = [record for record in [*self._api_scenarios.values(), *self._replayed_seed_workflows]
                  if record["revision"] == revision and record["report"].get("status") == "passed"]
        # A build verdict is keyed (folder, frontend revision, install markers, script); None is a pass.
        frontend = self._frontend_revision()
        builds = [verdict for key, verdict in self._frontend_build_verdicts.items() if key[1] == frontend]
        return {
            "frontend_build": ("passed" if any(verdict is None for verdict in builds) else "failed" if builds
                               else "not_run" if self._has_frontend_files() else "none"),
            "exercised": {(str(response.get("method", "")).upper(), str(response.get("path", "")))
                          for record in passed for response in record["report"].get("responses") or []
                          if isinstance(response, dict) and response.get("path")
                          and _asserted(record["scenario"], response)
                          and not request_validation_refusal(response)},
            "workflows_passed": len(passed),
        }

    # The note of a verdict an earlier version was judged with, the delivered one was not.
    _NOT_JUDGED_ON_DELIVERED = "not judged on the delivered version of the app"

    def _recorded_verdicts(self) -> list[dict]:
        """The verdicts the recipe and the report show. When the judge did not run on the
        delivered tree (``verification_gaps``' requirements class) the last verdicts answer an
        earlier version: none of them shows anything about this one, so each is unverified.
        When no judgment of this run completed (the verdicts are at most the previous run's,
        seeded), the requirements are recorded as ``_unjudged_requirements`` says."""
        verdicts = self._requirement_verdicts
        messages = [issue.message for issue in self._validation_issues]
        if not any(m.startswith(_REQUIREMENTS_NO_VERDICT) for m in messages):
            return verdicts
        if not verdicts or not self._requirement_verdicts_key:
            return self._unjudged_requirements()
        try:
            if self._requirement_cache_key(self._requirements_to_judge()) == self._requirement_verdicts_key:
                return verdicts
        except Exception:
            logger.warning("Could not tell which version the requirement verdicts answer", exc_info=True)
        return [{key: value for key, value in verdict.items() if key not in (
                    _requirements_ledger.EVIDENCE_REFUTED, _requirements_ledger.CITED_FRAGMENT_LINES)}
                | ({"status": "unverified", "note": self._NOT_JUDGED_ON_DELIVERED}
                   if verdict.get("status") in ("implemented", "missing", "partial", "unverified") else {})
                for verdict in verdicts]

    def _unjudged_requirements(self) -> list[dict]:
        """What the judge would have answered, each unverified with why no judge did: recorded
        (never a finding), so the report and the next edit keep the list. A requirement a modify
        run carried keeps the previous run's verdict: this run has nothing to replace it with. On
        files this run changed it is marked ``PREVIOUS_RUN_VERDICT``: the report does not show it
        as this version's."""
        if self._requirements is None:
            return []
        try:
            reason = next((why for kind, why, _ in self.verification_gaps() if kind == "requirements"), "")
            if not reason and any(issue.message.startswith(JUDGMENT_DEFERRED) for issue in self._validation_issues):
                reason = "the app must start and save data first"
            note = f"not judged: {reason}" if reason else "not judged"
            carried = {item["id"]: item if self._fingerprint_unchanged(item)
                       else {**item, _requirements_ledger.PREVIOUS_RUN_VERDICT: True}
                       for item in self._previous_verdicts or []
                       if item["id"] in self._previous_ids and item["id"] not in self._replaced_ids}
            return [carried[item["id"]] if carried.get(item["id"], {}).get("text") == item["text"]
                    else {**_requirements_ledger._verdict_identity(item["id"], item), "status": "unverified",
                          "evidence": "", "note": note, _requirements_ledger.NEVER_JUDGED: True}
                    for item in self._requirements_to_judge()]
        except Exception:
            logger.warning("Could not record the requirements no judge answered", exc_info=True)
            return []

    def _settle_open_setup(self) -> None:
        """At Phase 3 exit, a ``verification setup:`` the agent left undone becomes what it now is:
        checks that did not run (``validation unverified:``). Rewritten once here, so the trace,
        the recipe, the counts, telemetry and the report all read it the same way. The scaffold's
        model findings are re-read against the delivered tree here too."""
        self._validation_issues = [
            _classify_issue(dependencies_not_installed(issue.message))
            if issue.message.startswith("verification setup:") else issue
            for issue in self._validation_issues]
        self._settle_scaffold_contract()

    def _record_scaffold_output(self) -> None:
        paths = frozenset(self.executor._generator_files)
        self._scaffold_output = (paths, self._files_revision(paths.__contains__))

    def _settle_scaffold_contract(self) -> None:
        """Re-read each scaffold-family ``model contract:`` finding against the delivered tree.

        Each predicts that the generator's output does not load. It stays a blocker while that
        output is unchanged, is gone once the delivered app started, and is otherwise not
        confirmed: the code was changed and no check started it.
        """
        prefixes = self._SCAFFOLD_CONTRACT_WARNING_PREFIXES.get(self._scaffold_family() or "", ())
        stale = [issue for issue in self._model_contract_issues
                 if issue.message.removeprefix("model contract:").strip().lower().startswith(prefixes)]
        if not stale:
            return
        if self._scaffold_output is not None:
            paths, revision = self._scaffold_output
            if self._files_revision(paths.__contains__) == revision:
                return
        started = self._started_on_delivered_tree()
        replaced = {issue.message: None if started else _classify_issue(
                        MODEL_CONTRACT_UNCONFIRMED + " " + issue.message.removeprefix("model contract:").strip())
                    for issue in stale}
        logger.warning("Phase 3 exit: %d scaffold model finding(s) %s", len(stale),
                       "dropped: the delivered app started" if started
                       else "not confirmed: the code changed and nothing started it")
        self._model_contract_issues = [i for i in self._model_contract_issues if i.message not in replaced]
        settled = [replaced.get(issue.message, issue) for issue in self._validation_issues]
        self._validation_issues = [issue for issue in settled if issue is not None]

    def _runtime_evidence(self) -> tuple[list[dict], list[dict]]:
        """The backends the probe started on the delivered tree, and the reports of the
        ``test_api`` workflows run on it."""
        revision = self._workspace_revision()
        facts = getattr(self, "_runtime_probe_facts", None)
        booted = [backend for backend in (facts[1] if facts and facts[0] == revision else [])
                  if backend.get("boot") == "ok"]
        reports = [record["report"] for record in self._api_scenarios.values()
                   if record.get("revision") == revision and isinstance(record.get("report"), dict)]
        return booted, reports

    def _never_started(self) -> bool:
        """A backend to start, and nothing started it on the delivered tree: no probe
        boot and no ``test_api`` workflow that booted it or passed."""
        try:
            if not self._probeable_backends() and not self._django_projects():
                return False
        except Exception:
            logger.warning("Backend discovery failed; the app counts as never started", exc_info=True)
        return not self._started_on_delivered_tree()

    def _started_on_delivered_tree(self) -> bool:
        """A probe boot, a Django project that passed ``check`` and ``migrate``, or a ``test_api``
        workflow that booted the app or passed, on the delivered tree."""
        booted, reports = self._runtime_evidence()
        return bool(booted) or self._django_started() or any(report.get("boot") == "ok" or report.get("status") == "passed"
                                   for report in reports)

    def run_outcome(self) -> RunOutcome:
        """How this run ended, built once ``run``, ``resume`` or ``modify`` returned or raised.

        Reads the state directly, so a renamed attribute raises here and a stop reason outside
        ``StopReason`` raises ``ValueError``: neither can read as ``completed``. The gaps fail
        closed: a summary that could not be computed is itself a gap.
        """
        try:
            gaps = tuple(self.verification_gaps())
        except Exception:
            logger.warning("Could not tell which checks left no evidence", exc_info=True)
            gaps = (("checks", "the check summary could not be computed", False),)
        return RunOutcome(
            stop=StopReason(self._phase2_stop_reason) if self._phase2_stop_reason else None,
            detail=self._phase2_stop_detail,
            api_error=self._phase2_api_error,
            phase2_clean=self._phase2_exited_cleanly,
            phase3_exit=self._phase3_exit_reason,
            interrupted_cause=self._phase3_interrupt_detail if self._phase3_interrupted else None,
            findings=tuple(self._validation_issues),
            gaps=gaps,
            generator=self._generator_used,
            seed_regressions=tuple(self._seed_regressions),
            api_scenarios=dict(self._api_scenarios),
            fix_target_message=self._fix_target_message,
            updated_project_export=self._updated_project_export,
            seed_app_name=self._seed_app_name,
            compactions=self._compaction_count,
            tool_calls=self._tool_calls_executed(),
            phase3_seconds=self.phase3_seconds,
            gap_analysis=self._gap_analysis_kind,
            checklist_size=self._checklist_size,
            architecture=self._architecture,
        )

    def settle_open_setup(self) -> None:
        """The Phase 3 exit settlement, for a run that raised after Phase 3 began and so skipped it."""
        self._settle_open_setup()

    def verification_gaps(self) -> list[tuple[str, str, bool]]:
        """Each class of checks that left no evidence at all on the delivered tree, with why.

        ``(class, reason, configured_off)``: ``requirements`` (no verdict on this tree: the
        extraction or the judge failed, or it was stopped), ``runtime`` (the backend was never
        started), ``records`` (it started, but no entity was created and no workflow created a
        record; a Django project that started, where no check creates one, is ``records`` with
        ``RECORDS_NOT_CHECKABLE``, marked ``configured_off``) or ``build`` (a frontend with a
        ``package.json`` was never built, ``draws_screens``; or compiled
        sources nothing compiled, ``uncompiled_language``, marked ``configured_off``). The reasons
        are fixed phrases, never an error's text: the run record carries them.
        ``configured_off`` marks a class the server has switched off (the ledger, the startup
        check, the build check or shell tools): a property of the server, not of this run.
        Individual findings that are not confirmed are not gaps. Only the FastAPI backends the
        probe drives and the Django projects ``django_check.py`` starts count for ``runtime``: a
        server the run built that no check can start is
        ``runtime`` with ``RUNTIME_NOT_CHECKABLE``, another program (an ``other`` target) with
        ``RUNTIME_NOT_RUNNABLE``, both marked ``configured_off``, since no edit can give it evidence.
        """
        from besser.spec_driven_agent.validation.api_probe import confirmed_create_paths

        messages = [str(getattr(issue, "message", issue)) for issue in self._validation_issues]
        skipped = next((m for m in messages if m.startswith(_PHASE3_SKIPPED)), None)
        gaps: list[tuple[str, str, bool]] = []
        if (not self.enable_requirements_ledger
                and _requirements_ledger.original_request(self._instructions).strip()):
            gaps.append(("requirements", "the requirements check is off on this server", True))
        for message in messages:
            if message.startswith((_PHASE3_SKIPPED, _REQUIREMENTS_NOT_CHECKED)):
                gaps.append(("requirements", _stopped_by(message), False))
            elif message.startswith(_REQUIREMENTS_NOT_EXTRACTED):
                gaps.append(("requirements", "your request could not be turned into requirements", False))
            elif message.startswith(_REQUIREMENTS_JUDGE_FAILED):
                gaps.append(("requirements", "the requirements check returned no verdict", False))
            else:
                continue
            break
        if self._never_started():
            gaps.append(("runtime", "the startup check is off on this server", True)
                        if not self.enable_import_smoke_check and not skipped else
                        ("runtime", _stopped_by(skipped) if skipped else self._never_started_reason(messages), False))
        elif unprobeable := self._unprobeable_reason():
            gaps.append(("runtime", unprobeable, True))
        else:
            booted, reports = self._runtime_evidence()
            entities = [entry for backend in booted for entry in (backend.get("entities") or {}).values()]
            if (entities and not any(entry.get("verdict") in CONSTRUCTED for entry in entities)
                    and not any(confirmed_create_paths(report) for report in reports)):
                gaps.append(("records", "every create the check tried was refused", False))
            elif not booted and self._django_started():
                gaps.append(("records", RECORDS_NOT_CHECKABLE, True))
        unbuilt = [os.path.join(self.output_dir, rel) for rel in self._workspace_file_list()
                   if rel.rpartition("/")[2] == "package.json"
                   and self._checks_that_ran()["frontend_build"] == "not_run"]
        frontend = any(is_web_app_manifest(path) or draws_screens(os.path.dirname(path)) for path in unbuilt)
        uncompiled = {language for language in map(uncompiled_language, messages) if language}
        build_off = not (self.enable_toolchain_validation and self.allow_shell_tools)
        if frontend and build_off:
            gaps.append(("build", "the build check is off on this server", True))
        elif frontend:
            gaps.append(("build", (self._frontend_not_installed or "its dependencies were not installed")
                         if any(m.startswith("verification setup:") or DEPENDENCIES_NOT_INSTALLED in m
                                for m in messages)
                         else _stopped_by(skipped) if skipped else "the build did not run", False))
        elif unbuilt and any(rel.endswith(".ts") for rel in self._workspace_file_list()) and (
                build_off or any(family == "toolchain" for family, _ in hidden_families(messages))):
            uncompiled.add("TypeScript")  # a Node program without screens: an Express server, a CLI
        if uncompiled:
            # Set by the server's toolchain, like a check switched off: no edit or resume gives it evidence.
            gaps.append(("build", f"nothing on this server compiled its {' and '.join(sorted(uncompiled))} code", True))
        return gaps

    def _unprobeable_reason(self) -> str | None:
        """Why no runtime check can start what the run built, or None. It built a server (a
        whole-application generator, a web app or backend target) or another program (an
        ``other`` target), and the workspace holds no backend the probe drives."""
        kind = getattr(self.target, "kind", None)
        if self._generator_used in _APPLICATION_OUTPUT_DIRS or kind in (BACKEND, WEB_APP):
            reason = RUNTIME_NOT_CHECKABLE
        elif kind == OTHER:
            reason = RUNTIME_NOT_RUNNABLE
        else:
            return None
        try:
            return None if self._probeable_backends() or self._django_projects() else reason
        except Exception:
            logger.warning("Backend discovery failed; the runtime class is left to _never_started", exc_info=True)
            return None

    def _backends_to_start(self) -> bool:
        """Whether the runtime probe has a backend to start; True when discovery fails."""
        try:
            return bool(self._probeable_backends())
        except Exception:
            return True

    def _never_started_reason(self, messages: list[str]) -> str:
        """Why the backend was never started, as a fixed phrase."""
        facts = getattr(self, "_runtime_probe_facts", None)
        boots = [f"{backend.get('boot')} {backend.get('error') or ''}" for backend in (facts[1] if facts else [])]
        notes = [m for m in messages if m.startswith(RUNTIME_CHECK_UNVERIFIED) and "(api scenario " not in m]
        text = " ".join(boots + notes).lower()
        if "missing_dependency" in text or "no module named" in text or "missing dependency" in text:
            return self._requirements_not_installed or "a dependency it needs is missing"
        if "timed out" in text or "timeout" in text:
            return "its startup timed out"
        if "sandbox" in text:
            return "no sandbox was available to start it"
        if "crash" in text or "import_error" in text or "probe_error" in text:
            return "the startup check failed before the app answered"
        return "the delivered version was not started"

    def _business_rules_stated(self) -> bool | None:
        """False only when the ledger ran and found nothing to check: no requirement in the
        request and no rule in the model. None when the ledger did not run, or when nothing
        could be extracted from a request that says something. Kind labels are not read:
        they differ between runs of one request."""
        if not self.enable_requirements_ledger or self._requirements is None:
            return None
        stated = bool(getattr(self.domain_model, "constraints", None) or self._requirements_for_validation())
        return None if not stated and self._requirements_source == _requirements_ledger.EXTRACTION_RETURNED_NOTHING \
            else stated

    def _class_operations(self) -> dict | None:
        """Create, list, change and delete per class (``model_operations.class_operations``) of a run
        whose request gave no requirement; a request with its own is held to those alone."""
        if self._requirements_source not in (_requirements_ledger.REQUEST_STATES_NOTHING,
                                             _requirements_ledger.EXTRACTION_RETURNED_NOTHING):
            return None
        try:
            from besser.spec_driven_agent.validation.model_operations import class_operations
            return class_operations(self.output_dir, self.domain_model, *self._runtime_evidence())
        except Exception:
            logger.warning("Could not read what the app does with each class", exc_info=True)
            return None

    # Paths of runtime files the recipe names; it travels in the done event.
    _MAX_RECIPE_RUNTIME_FILES = 50

    def _written_paths(self) -> set[str]:
        """Workspace-relative paths whose content a generator or a write tool
        produced; a later ``delete_file`` takes a path out again."""
        written = set(self.executor._generator_files)
        for call in self.tool_calls_log:
            arguments = call.get("input")
            path = arguments.get("path") if isinstance(arguments, dict) else None
            if call.get("success") is False or not isinstance(path, str) or not path.strip():
                continue
            rel = posixpath.normpath(path.strip().replace("\\", "/"))
            if call.get("tool") == "delete_file":
                written.discard(rel)
            elif call.get("tool") in _WRITE_TOOLS_ON_RECORD:
                written.add(rel)
        return written

    def _record_project_files(self, tool_name: str, arguments: object) -> None:
        """Record what a write tool or a command's heredoc wrote in a build's output folder. Best-effort."""
        if not isinstance(arguments, dict):
            return
        if tool_name in _SHELL_TOOLS:
            paths = shell_written_paths(str(arguments.get("command") or ""), str(arguments.get("working_dir") or ""))
        else:
            paths = {posixpath.normpath(str(arguments.get("path") or "").strip().replace("\\", "/"))}
        try:
            record_project_files(self.output_dir, paths)
        except OSError:
            logger.warning("Could not record %s; a build folder's source there may be left out of the delivery",
                           ", ".join(sorted(paths)), exc_info=True)

    def _find_inherited_folders(self) -> tuple[str, ...]:
        """The large folders of the seed that an earlier run's commands filled, by its line attribution
        (``split_installed``). None in a seed without one, such as a repository BESSER did not write."""
        installed, app, certain = split_installed(load_start_state(self.output_dir))
        if not installed:
            return ()
        app |= written_by_earlier_runs(self.output_dir)  # the app's own, when the seed's recipe still says so
        # Uncertain, only their number tells: the write tools do not write that many files, and a
        # folder can be large by a person's images or the app's media beside a few files of the agent.
        enough = 1 if certain else LARGE_FOLDER_FILES + 1
        return tuple(folder for folder in large_folders_from_commands(self.output_dir, app)
                     if sum(rel.startswith(f"{folder}/") for rel in installed) >= enough)

    def _set_inherited_folders(self, folders: tuple[str, ...]) -> None:
        self._inherited_folders = self.executor.shell_edits.inherited_folders = folders
        # With this run's own, the folders whose lines no model wrote (line attribution at packaging).
        self.installed_folders = folders
        # The files a write tool wrote, the model's own there; set with the recipe's account.
        self.written_files: frozenset[str] = frozenset()

    def _large_folders(self) -> tuple[dict[str, str], dict[str, str]]:
        """The large delivered folders an earlier run's commands filled, and those this run's did."""
        prefixes = tuple(f"{folder}/" for folder in self._inherited_folders)
        app = self._written_paths() | {rel for rel in self._files_at_start if not rel.startswith(prefixes)}
        large = large_folders_from_commands(self.output_dir, app)
        inherited = {path: text for path, text in large.items() if f"{path}/".startswith(prefixes)}
        return inherited, {path: text for path, text in large.items() if path not in inherited}

    def remove_app_runtime_files(self) -> dict:
        """Delete what the app wrote while the agent test-ran it in the workspace.

        Runs before the recipe lists the output, and again from packaging, so
        a run that ended without a recipe is covered too. Returns the recipe's
        account of every call so far.
        """
        self.executor.stop_shell_processes()
        result = remove_app_runtime_files(self.output_dir, self._written_paths() | self._files_at_start,
                                          self.executor.command_app_files)
        if result.removed:
            logger.warning("Removed %d file(s) the app wrote while it was test-run; they are not "
                           "part of the output: %s", len(result.removed), ", ".join(result.removed[:20]))
        earlier = self._runtime_files
        self._runtime_files = RuntimeFileRemoval(
            earlier.removed + result.removed,
            tuple(dict.fromkeys(earlier.not_removed + result.not_removed)),
            result.note or earlier.note)
        outcome = self._runtime_files
        written = self._written_paths() - self._files_at_start
        # Any file can name the folder, one a command wrote too: only this run can have written that path.
        # Only what a write tool wrote is ever deleted.
        scratch, bound = remove_run_folder_bound_files(
            self.output_dir, self._workspace_file_list(), written - self.executor._generator_files,
            self.executor.probe_inputs)
        if scratch:
            logger.warning("Removed %d helper file(s) the agent wrote that name the run folder's path or "
                           "run .besser_probe.py, or bodies only those sent it; they work only inside this "
                           "run: %s",
                           len(scratch), ", ".join(scratch[:20]))
        self._scratch_files_removed += scratch
        temporary_paths = bound[:self._MAX_RECIPE_RUNTIME_FILES]
        inherited_folders, large_folders = self._large_folders()
        self.installed_folders = (*self._inherited_folders, *large_folders)
        self.written_files = frozenset(self._written_paths())
        return {
            # Written by the app while the agent test-ran it, and deleted: not output.
            "runtime_files_removed": list(outcome.removed[:self._MAX_RECIPE_RUNTIME_FILES]),
            "runtime_files_removed_count": len(outcome.removed),
            # Still in the output: the delete failed.
            "runtime_files_not_removed": list(outcome.not_removed[:self._MAX_RECIPE_RUNTIME_FILES]),
            "runtime_files_not_removed_count": len(outcome.not_removed),
            "runtime_files_note": outcome.note,
            # Written by the agent with the run folder's own path in it, or for .besser_probe.py
            # (which is not delivered): works only in this run.
            "scratch_files_removed": list(self._scratch_files_removed[:self._MAX_RECIPE_RUNTIME_FILES]),
            "scratch_files_removed_count": len(self._scratch_files_removed),
            # Kept: part of the app or used by it, but they name that temporary folder.
            "temporary_path_files": list(temporary_paths),
            "temporary_path_files_count": len(bound),
            # Advisory: delivered, and perhaps tools the run installed for itself.
            "large_folders_from_commands": list(large_folders.values())[:self._MAX_RECIPE_RUNTIME_FILES],
            **({"large_folders_inherited": list(inherited_folders.values())[:self._MAX_RECIPE_RUNTIME_FILES]}
               if inherited_folders else {}),
            # Advisory: changed by a shell command, not by a write tool.
            "shell_edited_files": self.executor.shell_edits.edited()[:self._MAX_RECIPE_RUNTIME_FILES],
            # Created, renamed or deleted by a shell command.
            "shell_added_or_removed_files": (
                self.executor.shell_edits.added_or_removed()[:self._MAX_RECIPE_RUNTIME_FILES]),
            # Advisory: new in a modify run, used by no other file and named by no task.
            "unreferenced_new_files": (
                self._scratch_files()[:self._MAX_RECIPE_RUNTIME_FILES] if self._modify_mode else []),
        }

    def _model_drift(self) -> dict:
        """The recipe's ``model_drift``: what the delivered ORM code has that the run's class model
        (after model sync) lacks, by element, and under ``not_in_code`` what the model has that the
        code no longer has. ``status``: ``found``, ``none``, ``not_checked`` or ``not_applicable``."""
        if self.domain_model is None:
            return {"status": "not_applicable", "reason": "no_class_diagram"}
        try:
            drift = model_drift(self.output_dir, self.domain_model)
            not_in_code = model_elements_not_in_code(self.output_dir, self.domain_model)
        except Exception:
            logger.warning("Model drift not compared: the comparison failed", exc_info=True)
            return {"status": "not_checked", "reason": "failed"}
        if drift is None or not_in_code is None:
            return {"status": "not_checked", "reason": "no_sqlalchemy_models"}
        if any(drift.values()):
            logger.warning("Model drift: the code has %s, which the class model lacks",
                           ", ".join(name for names in drift.values() for name in names))
        if any(not_in_code.values()):
            logger.warning("Model drift: the class model has %s, which the code no longer has",
                           ", ".join(name for names in not_in_code.values() for name in names))
        found = any(drift.values()) or any(not_in_code.values())
        return {"status": "found" if found else "none", **drift, "not_in_code": not_in_code}

    def _save_recipe(self, instructions: str, elapsed: float) -> None:
        runtime_files = self.remove_app_runtime_files()
        # Build file manifest. Dependency / build directories are pruned:
        # an LLM-run ``npm install`` would otherwise put thousands of
        # node_modules entries in the manifest, ballooning the recipe
        # past the SSE embed cap (which drops the whole recipe from the
        # done event).
        output_files = []
        generator_files = self.executor._generator_files if hasattr(self.executor, '_generator_files') else set()
        # ``source`` records who CREATED the file, and resume re-seeds the
        # scaffold guardrail from it, so it must keep its two values. It
        # therefore cannot answer "did the LLM change this?" for edits to
        # generator files. That is the number that says which work
        # regeneration would overwrite, so record it separately.
        llm_edited = self._llm_edited_paths()
        # In the workspace at the start (seed, imported repo) and not written by this run.
        seeded = self._files_at_start - self._written_paths()
        try:
            built = find_built_results(self.output_dir)
            delivered = [os.path.join(self.output_dir, *rel.split("/")) for rel in built.delivered]
            for root, dirs, fnames in walk_plain(self.output_dir):
                dirs[:] = [d for d in dirs if d not in _RECIPE_EXCLUDED_DIRS]  # ``built.delivered`` has the rest
                delivered += [os.path.join(root, f) for f in fnames
                              if not f.startswith(".besser_") and not is_excluded_output_file(f)]
            for full in delivered:
                rel = os.path.relpath(full, self.output_dir).replace("\\", "/")
                if rel in built.withheld:
                    continue
                entry = {
                    "path": rel,
                    "size": os.path.getsize(full),
                    "source": "generator" if rel in generator_files else "llm",
                }
                if os.path.normcase(os.path.normpath(full)) in llm_edited or rel in self._seed_llm_modified:
                    entry["llm_modified"] = True
                if rel in seeded:
                    entry["seeded"] = True
                output_files.append(entry)
        except Exception:
            pass

        # Build model summary. Every field is populated best-effort —
        # a state-machine-only or agent-only run still gets a recipe,
        # it just doesn't claim there were classes/enums/associations
        # that weren't actually part of the project.
        recipe_model: dict[str, Any] = {"primary_kind": self.primary_kind}
        if self.domain_model is not None:
            try:
                recipe_model.update({
                    "name": getattr(self.domain_model, "name", None),
                    "classes": [c.name for c in self.domain_model.get_classes()],
                    "enumerations": [e.name for e in self.domain_model.get_enumerations()],
                    "associations": len(self.domain_model.associations),
                    # The next modify run compares the user's model with this one.
                    "user_model": self._user_model,
                    # ... and tells a rule its model change broke from a new one.
                    "converted_rules": converted_rule_fingerprints(self.domain_model),
                })
            except Exception:
                # Domain model is present but malformed — don't fail
                # the whole recipe write over it.
                logger.debug("Skipping domain model summary in recipe (malformed)")
        if self.state_machines:
            recipe_model["state_machines"] = [
                getattr(sm, "name", "unnamed") for sm in self.state_machines
            ]
        if self.agent_model is not None:
            recipe_model["agent_present"] = True
        if self.gui_model is not None:
            recipe_model["gui_present"] = True
        if self.quantum_circuit is not None:
            recipe_model["quantum_present"] = True
        if self.bpmn_model is not None:
            recipe_model["bpmn"] = {
                "name": getattr(self.bpmn_model, "name", None),
                "processes": len(getattr(self.bpmn_model, "processes", []) or []),
            }
        if self.nn_model is not None:
            recipe_model["neural_network"] = {
                "name": getattr(self.nn_model, "name", None),
                "modules": len(getattr(self.nn_model, "modules", []) or []),
            }

        # Session history (pi's branch-summary mechanic): each run appends
        # a compact entry — request, mode, files it touched — on top of
        # whatever the seed recipe already carried. The next modify run
        # opens with this history in its inventory, so the agent knows
        # what was asked and changed before, instead of starting amnesiac.
        recipe_path = os.path.join(self.output_dir, ".besser_recipe.json")
        history = self._load_recipe_history(recipe_path)
        touched = sorted({
            (tc.get("input") or {}).get("path")
            for tc in self.tool_calls_log
            if tc.get("tool") in ("write_file", "modify_file", "replace_file_lines")
            and isinstance((tc.get("input") or {}).get("path"), str)
        } | set(self.executor.shell_edits.edited()) | set(self.executor.shell_edits.added_or_removed()))
        entry = {
            "instructions": request_text(instructions)[:_MAX_HISTORY_REQUEST_CHARS],  # bounded: one history line
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "modify" if self._modify_mode else "create",
            "files_touched": touched[:_MAX_HISTORY_FILES],
        }
        change = getattr(self, "_model_change", None)
        if self._modify_mode and change is not None and (gone := gone_elements(change)):
            # Later runs see what this one's model change removed or renamed (``_render_seed_history``).
            entry["model_removed"] = [element.label for element in gone][:_MAX_HISTORY_FILES]
        if self.run_id:
            entry["run_id"] = self.run_id
        # A resumed run keeps the run id and the tool log of the attempt it
        # continues: it replaces that attempt's entry instead of adding one.
        if self.run_id and history and history[-1].get("run_id") == self.run_id:
            history[-1] = entry
        else:
            history.append(entry)
        history = history[-_MAX_HISTORY_ENTRIES:]

        from besser.spec_driven_agent.state.checkpoint import api_scenario_snapshot
        recipe = {
            "instructions": instructions,
            # What this run's ledger answers, whole: the next run's judge extends it when sent a message alone.
            _requirements_ledger.SCOPE_AUTHORITY: _requirements_ledger.original_request(self._judge_scope_authority()),
            "history": history,
            # The run that wrote these fields; a run that fails before writing its own ships this file.
            "record_run_id": self.run_id,
            "model": recipe_model,
            "llm_model": self.client.model,
            **({"simple_llm": self.simple_llm.record()} if self.simple_llm is not None else {}),
            "generator_used": self._generator_used,
            **({"generator_options": self._generator_options} if self._generator_options else {}),
            "target": self.target.to_dict() if self.target else None,
            "routed_stack": self._unsupported_stack if self._routed else None,
            "turns": self.total_turns,
            "tool_calls_count": len(self.tool_calls_log),
            "compactions": self._compaction_count,
            "elapsed_seconds": round(elapsed, 1),
            "max_cost_usd": self.max_cost_usd,
            "max_runtime_seconds": self.max_runtime_seconds,
            # Legacy field name: true when the per-call response-token
            # ceiling was raised (from-scratch or modify/fix run).
            # Cost/runtime caps remain caller-authorised.
            "adaptive_budget_applied": self._adaptive_budget_applied,
            # Items the model declined as not requested (task_list drop) with
            # its stated reasons: the reviewer sees what was NOT built and why.
            # Kept for the next edit, which does not seed them either.
            "settled_checklist_items": self._settled_seed_items,
            "dropped_tasks": [
                {"id": t["id"], "text": t["text"], "reason": t["dropped"]}
                for t in getattr(self.executor, "_tasks", []) if t.get("dropped")
            ],
            "tasks": self.executor.task_snapshot(),
            # The user's requirements with the last Phase 3 verdict on each:
            # what was NOT built is read here, not inferred from the code.
            # The file hashes stay out: only this run's kept-verdict check reads them.
            "requirements": _requirements_ledger.with_life_cycle(_requirements_ledger.with_verification_levels(
                _requirements_ledger.without_fingerprints(self._recorded_verdicts()), self.output_dir,
                **self._checks_that_ran()), self._previous_verdicts, self.run_id or None, self._replaced_ids),
            # False: the request and the model state no business rule, so none was checked.
            "business_rules_stated": self._business_rules_stated(),
            # "editor" when the ledger is the modeling assistant's extraction
            # (verdicts carry its trace id as "ref"), "extracted" when the run
            # extracted it, None when no ledger was built.
            "requirements_source": self._requirements_source,
            # What the class diagram asks for and the delivered app does, when the request itself
            # gave no requirement to check; None otherwise.
            "class_operations": self._class_operations(),
            "api_scenarios": api_scenario_snapshot(self._api_scenarios.values(), include_reports=True),
            "api_scenarios_retired": list(self._retired_api_scenarios),
            # What the web app generator wrote for the screens: the next modify run compares with it.
            **({"screen_output": self._screen_output} if self._screen_output else {}),
            "model_conversion_issues": getattr(self.domain_model, "conversion_issues", []) or [],
            "model_assembly_issues": self._assembly_issues,
            "usage": self.client.usage.summary(),
            "validation_issues": [
                {"severity": i.severity, "message": i.message}
                for i in self._validation_issues
            ],
            # Per-entity route/page/create facts (None when no domain
            # model or Phase 3 didn't run). The UI/recipe reader can
            # render this as the model-derived definition of done.
            "acceptance_matrix": self._acceptance_matrix,
            # The Phase 3 edits in tool_calls are on disk only when this is
            # False; a rollback discarded them and kept the Phase 2 output.
            "phase3_rolled_back": self._phase3_rolled_back,
            **runtime_files,
            "output_files": sorted(output_files, key=lambda f: f["path"]),
            "output_summary": {
                "total_files": len(output_files),
                "from_generator": sum(1 for f in output_files if f["source"] == "generator"),
                "from_llm": sum(1 for f in output_files if f["source"] == "llm"),
                # Generator files the LLM changed: the work a regeneration
                # would overwrite. from_llm alone counts only new files.
                "generator_files_edited_by_llm": sum(
                    1 for f in output_files
                    if f.get("llm_modified") and f["source"] == "generator"),
                "total_bytes": sum(f["size"] for f in output_files),
            },
            "tool_calls": self.tool_calls_log,
            # Pointer to the structured trace file alongside this recipe.
            # Clients that want per-turn detail (tool calls, cost ticks,
            # phase transitions) can read it instead of re-parsing the
            # recipe's flattened summaries.
            "trace_file": TRACE_FILENAME if self._trace.path else None,
        }
        if self._architecture is not None:
            # A failed plan is recorded without one; the next edit starts from a recorded plan.
            recipe["architecture"] = {"status": self._architecture["status"], **(self._architecture["plan"] or {})}
        recipe["model_sync"] = self._model_sync
        recipe["model_drift"] = self._model_drift()
        if self._model_sync_error:
            code = self._model_sync_error if self._model_sync_error in MODEL_SYNC_ERRORS else "failed"
            recipe["model_sync_error"] = MODEL_SYNC_ERRORS[code]
            recipe["model_sync_error_code"] = code
        # Modify runs only: how the model differs from the one the base app was
        # built from, so the run card can say what changed in the model.
        model_change = getattr(self, "_model_change", None) if self._modify_mode else None
        if model_change is not None:
            recipe["model_change"] = model_change.to_dict()
        if self._modify_mode and self._regenerated_files:
            recipe["regenerated_files"] = list(self._regenerated_files)
        if deleted := self._deleted_files():
            recipe["deleted_files"] = deleted
        if self._modify_mode and self._left_to_agent:
            recipe["left_to_agent"] = list(self._left_to_agent)
        if self._modify_mode and self._seed_regressions:
            recipe["seed_regressions"] = list(self._seed_regressions)
        # Fix/modify success-gate outcome. Present ONLY on a fix run so the
        # from-scratch recipe stays byte-identical; records the reported
        # target and whether it was confirmed fixed, so a later "what did
        # the fix run actually do" is answerable from the recipe alone.
        if self._is_fix_run and self._fix_target is not None:
            recipe["fix_run"] = {
                "detected": True,
                "target": self._fix_target.descriptor,
                "kind": self._fix_target.kind,
                "entities": list(self._fix_target.entities),
                "target_resolved": self._fix_target_resolved,
                "target_message": self._fix_target_message,
                "target_evidence": self._fix_target_evidence,
            }
        try:
            save_api_workflows(self.output_dir, self._api_workflows_to_keep())
        except ValueError:
            logger.warning("API workflows not kept for later runs", exc_info=True)
        recipe_path = os.path.join(self.output_dir, ".besser_recipe.json")
        try:
            self.saved_recipe, text = bounded_recipe(recipe, full_record=(
                f"full record kept server-side under run {self.run_id}" if self._keeps_run_evidence else ""))
            with open_plain_write(recipe_path, "w", root=self.output_dir, encoding="utf-8") as f:
                f.write(text)
        except Exception as e:
            logger.warning("Failed to save recipe: %s", e)


# ======================================================================
# Helpers
# ======================================================================


# Appended to a retired requirement's text in the planner, Phase 2 and repair prompts.
_RETIRED_MARK = (" (changed since by a newer request or model change, which win: do not bring back "
                 "what they removed)")
# The recipe's session history: runs kept, request characters and files per run.
_MAX_HISTORY_ENTRIES = 10
_MAX_HISTORY_REQUEST_CHARS = 300
_MAX_HISTORY_FILES = 20


def _bounded_history_entry(entry: dict) -> dict:
    """A history entry read back from a recipe, with the bounds a new entry has.

    The recipe can come from any repository, so an entry may hold anything.
    """
    bounded = {key: entry[key] for key in ("saved_at", "mode", "run_id")
               if isinstance(entry.get(key), str) and len(entry[key]) <= _MAX_HISTORY_REQUEST_CHARS}
    if isinstance(entry.get("instructions"), str):
        bounded["instructions"] = entry["instructions"][:_MAX_HISTORY_REQUEST_CHARS]
    files = entry.get("files_touched")
    if isinstance(files, list):
        bounded["files_touched"] = [f[:_MAX_HISTORY_REQUEST_CHARS] for f in files
                                    if isinstance(f, str)][:_MAX_HISTORY_FILES]
    removed = entry.get("model_removed")
    if isinstance(removed, list):
        bounded["model_removed"] = [name[:_MAX_HISTORY_REQUEST_CHARS] for name in removed
                                    if isinstance(name, str)][:_MAX_HISTORY_FILES]
    return {key: bounded[key] for key in entry if key in bounded}


# Frontend source larger than this is a bundle, not a screen (frontend_contract's cap).
_FRONTEND_SOURCE_MAX_BYTES = 1_000_000
# Sources of a single-page app; a server's page templates are not among them.
_SCRIPT_FRONTEND_EXTS = (".js", ".jsx", ".ts", ".tsx", ".vue", ".svelte", ".razor")

# validate_app's marker for a static frontend warning: reported, never refused.
_ADVISORY_PREFIX = "advisory, not a blocker: "


# Focused re-judge rounds per judged source: the first, and one more for files it left out.
_REJUDGE_ROUNDS = 2
# Calls per round when its requirements' files do not fit one focused digest (focus_batches): at most
# 2 more calls per round, so 4 more per re-judge (the check's, and a no-edit fix attempt's: at most two
# per source revision), each a focused digest, not the whole app.
_REJUDGE_CALLS_PER_ROUND = 3


def _named_file_edits(task: dict, workspace: str) -> str:
    """Whether the run edited the files a checklist item names, as a sentence ('' when it names none).

    A named path that is not a workspace file (``routers/x.py`` for ``backend/routers/x.py``)
    is said to be absent, not untouched.
    """
    written = task.get("written") or ()
    named = task.get("files") or []
    absent = [path for path in named
              if path not in written and not os.path.isfile(os.path.join(workspace, path))]
    files = [path for path in named if path not in absent]
    note = f"No workspace file is at {', '.join(absent)}. " if absent else ""
    if not files:
        return note
    edited = [path for path in files if path in written]
    if len(edited) == len(files):
        said = f"Every file it names was edited ({', '.join(files)}); that alone does not show it is done. "
    elif edited:
        rest = [path for path in files if path not in edited]
        said = (f"Some of the files it names were edited. Edited: {', '.join(edited)}; "
                f"not touched: {', '.join(rest)}. ")
    else:
        said = f"The files it names were not touched ({', '.join(files)}). "
    return said + note


def _action_already_reported(action, reported) -> bool:
    """An ``action contract:`` finding already names the stub handler of this item."""
    if not action:
        return False
    path, _function, method, route = action
    head, served = f"action contract: {path} line ", f": {method} {route} ("
    return any(str(message).startswith(head) and served in str(message) for message in reported)


def _check_reason(note: str) -> str:
    """The ``[reason]`` verify_evidence appended to a verdict's note ("" when none); the
    reason may itself hold brackets (``LEVEL_ORDER["medium"]``)."""
    if not note.endswith("]"):
        return ""
    at = note.rfind(" [citation ")
    at = at if at >= 0 else note.rfind(" [")
    return note[at + 1:] if at >= 0 else ""


def _citation_outcome(verdicts: list[dict], checked: list[dict]) -> dict:
    """For a judge's trace event: how many "implemented" citations the check verified,
    and per requirement id why one failed (the unlocated label, or the check's reason)."""
    claimed = [item for item in verdicts if item.get("status") == "implemented"]
    failures = {}
    for raw, item in zip(verdicts, checked):
        if raw.get("status") == "implemented" and item.get("status") != "implemented":
            reason = _check_reason(str(item.get("note") or ""))[1:-1]
            failures[str(item.get("id"))] = item.get(_requirements_ledger.EVIDENCE_UNLOCATED) or reason[:120]
    return {"citations": {"claimed": len(claimed), "verified": len(claimed) - len(failures)}, "failures": failures}


# The value a generated column of a derived attribute without a model default starts with
# (sql_alchemy helpers.py.j2); other types start as null.
_TYPE_ZERO = {"int": 0, "float": 0, "str": "", "string": "", "bool": False}


def _evidence_holds(evidence) -> bool:
    try:
        return bool(evidence())
    except Exception:
        return False  # The evidence could not be read: not shown.


def _computed_value_read(record: dict, class_name: str, attribute: str, default) -> bool:
    """A 2xx response of ``record`` on ``class_name``'s routes holds ``attribute`` with a value
    other than null and ``default``, and no request of the workflow sent that attribute."""
    def values(node):
        if isinstance(node, dict):
            if attribute in node:
                yield node[attribute]
            for value in node.values():
                yield from values(value)
        elif isinstance(node, list):
            for value in node:
                yield from values(value)

    requests = (record.get("scenario") or {}).get("requests") or []
    if any(attribute in json.dumps(request.get("json") or request.get("form") or {}, default=str)
           for request in requests if isinstance(request, dict)):
        return False
    owner = class_name.lower()
    for response in record["report"].get("responses") or []:
        status = response.get("status") if isinstance(response, dict) else None
        segments = [part.replace("-", "").replace("_", "").lower()
                    for part in str(response.get("path", "") if isinstance(response, dict) else "").split("?")[0].split("/")
                    if part]
        if (isinstance(status, int) and 200 <= status < 300 and owner in segments[:2]
                and not response.get("truncated")
                and any(value is not None and value != default for value in values(response.get("json")))):
            return True
    return False


def _asserted(scenario: dict, response: dict) -> bool:
    """The workflow step behind ``response`` checked its result: an expected status or value."""
    requests = scenario.get("requests") if isinstance(scenario, dict) else None
    index = response.get("index")
    request = requests[index] if isinstance(requests, list) and type(index) is int and 0 <= index < len(requests) else None
    return isinstance(request, dict) and ("expected_status" in request or bool(request.get("expected_fields")))


def _judge_outcome(requirements: list[dict], verdicts: list[dict] | None) -> dict:
    """A judge call's trace outcome: failed, or the verdict count per status."""
    if verdicts is None:
        return {"outcome": "failed", "requirements": len(requirements)}
    statuses: dict[str, int] = {}
    for item in verdicts:
        statuses[item.get("status", "?")] = statuses.get(item.get("status", "?"), 0) + 1
    return {"outcome": "ok", "requirements": len(requirements), "verdicts": statuses}


def _scenario_request_label(request: dict) -> str:
    """``METHOD path -> expected status`` for one test_api request."""
    expected = request.get("expected_status")
    shown = ("2xx" if expected is None else "|".join(map(str, expected)) if isinstance(expected, list)
             else str(expected))
    return f"{request.get('method')} {request.get('path')} -> {shown}"


def _failed_requests(report: dict) -> set[int]:
    """Indices of a test_api report's requests that errored, answered no status or failed an assertion."""
    failed = {item.get("index") for item in report.get("responses") or [] if isinstance(item, dict)
              and (not isinstance(item.get("status"), int) or item.get("failures") or "error" in item)}
    failed |= {item.get("index") for item in report.get("assertion_failures") or [] if isinstance(item, dict)}
    return failed


def _with_requests_appended(new: list, old: list, indices: list[int]) -> list | None:
    """``new`` with ``old[i]`` for each of ``indices`` appended, references renumbered: onto
    the appended copy, or onto the request ``new`` keeps with the same method and route
    and body (at the same index, or the only one; r13-web1). None when one reads a response that
    neither gives."""
    from besser.spec_driven_agent.validation.api_probe import _REFERENCE

    position = {index: len(new) + offset for offset, index in enumerate(indices)}
    for index, request in enumerate(old):
        # The same request: method, route and body. Another body is another record (review 11).
        same = [kept for kept, candidate in enumerate(new)
                if isinstance(candidate, dict) and isinstance(request, dict)
                and _request_route(candidate) == _request_route(request)
                and candidate.get("json") == request.get("json")]
        if index not in position and same:
            if index in same:
                position[index] = index
            elif len(same) == 1:
                position[index] = same[0]
    appended = []
    for index in indices:
        text = json.dumps(old[index])
        if not {int(ref) for ref, _ in _REFERENCE.findall(text)} <= position.keys():
            return None
        appended.append(json.loads(_REFERENCE.sub(
            lambda match: "{{" + str(position[int(match.group(1))])
            + (f".{match.group(2)}" if match.group(2) else "") + "}}", text)))
    return [*new, *appended]


def _dropped_passing_requests(old: list, report: dict, new: list) -> list[int]:
    """Indices of ``old`` requests that passed in ``report`` and whose route ``new`` no longer calls.

    A request that failed, or reads (``{{N...}}``) a response that failed, may be
    dropped. Requests match on method and normalised path only (references and
    numeric ids are one placeholder; query string and trailing slash ignored), so
    fixing an id, a status, a slash or a query value is a correction, not a drop.
    """
    from besser.spec_driven_agent.validation.api_probe import _REFERENCE

    responses = {item.get("index"): item for item in report.get("responses") or [] if isinstance(item, dict)}
    failed: set[int] = set()
    for index, request in enumerate(old):
        response = responses.get(index) or {}
        if (not isinstance(response.get("status"), int) or response.get("failures") or "error" in response
                or {int(ref) for ref, _ in _REFERENCE.findall(json.dumps(request))} & failed):
            failed.add(index)
    kept = {_request_route(request) for request in new if isinstance(request, dict)}
    return [index for index, request in enumerate(old)
            if index not in failed and isinstance(request, dict) and _request_route(request) not in kept]


def _request_route(request: dict) -> tuple[str, str]:
    """A test_api request's method and normalised path: references and numeric ids are one
    placeholder; query string and trailing slash ignored."""
    from besser.spec_driven_agent.validation.api_probe import _REFERENCE

    path = _REFERENCE.sub("{id}", str(request.get("path", ""))).split("?", 1)[0].rstrip("/")
    return (str(request.get("method", "")).upper(),
            "/".join("{id}" if segment.isdigit() else segment for segment in path.split("/")))


def _redact_for_trace(value: Any) -> Any:
    """``value`` with credential-shaped strings replaced, recursively."""
    if isinstance(value, str):
        return redact_trace_text(value)
    if isinstance(value, list):
        return [_redact_for_trace(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_for_trace(item) for key, item in value.items()}
    return value


def _without_header_values(tool_name: str, data: Any) -> Any:
    """A tool input with test_api's header values hidden."""
    if tool_name == "test_api" and isinstance(data, dict) and "requests" in data:
        from besser.spec_driven_agent.validation.api_probe import redact_scenario_headers

        data = {**data, "requests": redact_scenario_headers(data["requests"])}
    return data


def _trace_safe_input(tool_name: str, data: Any) -> Any:
    """A tool input as the trace and checkpoint record it: redacted, bounded."""
    return _sanitize_for_log(_redact_for_trace(_without_header_values(tool_name, data)))


def _trace_result_excerpt(result: Any) -> dict:
    """The start of a tool result for the trace, redacted before it is cut."""
    text = result if isinstance(result, str) else json.dumps(result, default=str)
    return {"chars": len(text), **_sanitize_for_log({"excerpt": redact_trace_text(text)})}


def _sanitize_for_log(data: Any) -> Any:
    """Bound string values for the logs with a marker that cannot be read as
    code. A plain ``"..."`` suffix is easily mistaken for a model-written
    elision. The marker names the
    cut, its size and a fingerprint, so two different over-budget inputs
    never render identically."""
    if isinstance(data, dict):
        out: dict = {}
        for k, v in data.items():
            if isinstance(v, str) and len(v) > _LOG_VALUE_BUDGET:
                digest = hashlib.sha256(v.encode("utf-8", "replace")).hexdigest()[:12]
                v = (
                    v[:_LOG_VALUE_BUDGET]
                    + f"\n<<truncated {len(v) - _LOG_VALUE_BUDGET} of {len(v)} chars, "
                    f"sha256 {digest}>>"
                )
            out[k] = v
        return out
    return data
