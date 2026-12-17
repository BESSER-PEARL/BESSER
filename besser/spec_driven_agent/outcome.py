"""How a Spec-Driven run ended, as one typed record the engine builds and its callers read.

``LLMOrchestrator.run_outcome()`` builds a :class:`RunOutcome` once ``run``, ``resume`` or
``modify`` has returned (or raised). The backend runner and the Shelf benchmark read the run's
end from it alone, never from the orchestrator's private state, so renaming that state fails
loudly instead of reporting every run ``completed``.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Mapping, Optional


class StopReason(StrEnum):
    """Why the Phase 2 customization loop stopped (``_phase2_stop_reason``)."""

    COMPLETED = "completed"
    CANCELLED = "cancelled"
    CONTEXT_WINDOW = "context_window"
    API_ERROR = "api_error"
    VALIDATION_REQUIRED = "validation_required"
    OUTPUT_LIMIT = "output_limit"
    MAX_TURNS = "max_turns"
    TIMEOUT = "timeout"
    COST_CAP = "cost_cap"
    STUCK_EDIT_LOOP = "stuck_edit_loop"
    #: Consecutive tool calls the server could not run (no sandbox, a toolchain missing).
    HARNESS_UNAVAILABLE = "harness_unavailable"


@dataclass(frozen=True)
class RunOutcome:
    """The end of one run: today's facts, no new vocabulary."""

    #: Why Phase 2 stopped; None when it never ended (the run raised before or in it).
    stop: Optional[StopReason]
    #: The branch behind ``stop`` when the reason alone is ambiguous (traced, and the context-window sentence).
    detail: str
    #: The provider's short error text when ``stop`` is ``api_error`` or ``output_limit``.
    api_error: str
    #: Phase 2 ended by the model saying it was done (``validation_required`` is judged by the caller).
    phase2_clean: bool
    #: Why Phase 3 ended ("not reached" when it never ran).
    phase3_exit: str
    #: None when Phase 3 was not interrupted; else what interrupted it ("" when nothing was recorded).
    interrupted_cause: Optional[str]
    #: The validation findings the run ends with (``ValidationIssue``).
    findings: tuple[Any, ...]
    #: Each class of checks with no evidence: ``(class, reason, configured_off)``.
    gaps: tuple[tuple[str, str, bool], ...]
    #: The deterministic generator Phase 1 ran, if any.
    generator: Optional[str]
    #: A modify run's hard blockers its previous version did not have.
    seed_regressions: tuple[str, ...]
    #: The API workflows the run recorded, by name.
    api_scenarios: Mapping[str, Any]
    #: A fix run's reported failure not confirmed fixed, in the user's words; else None.
    fix_target_message: Optional[str]
    #: A modify run's updated project (model sync), for the push and the stored model; else None.
    updated_project_export: Optional[dict]
    #: The app name of the run a modify run was seeded from ("" otherwise).
    seed_app_name: str
    #: Context compactions over the run.
    compactions: int
    #: Tool calls the model's turns executed (Phase 1's generator run is not one).
    tool_calls: int
    #: Seconds from Phase 3's start to the end of its last validation; None when it never ran.
    phase3_seconds: Optional[float] = None
    #: What the gap analysis returned: "failed" (None), "empty" ([]) or "tasks" (a list); None when it did not run.
    gap_analysis: Optional[str] = None
    #: Items in the Phase 2 checklist when the loop started (planner tasks and the harness's own).
    checklist_size: int = 0
    #: The architecture this run planned: ``{"status", "plan"}`` (``planning/architecture.py``); None when not asked to.
    architecture: Optional[dict] = None
