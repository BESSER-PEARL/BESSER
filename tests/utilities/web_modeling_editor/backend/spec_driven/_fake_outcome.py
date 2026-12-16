"""The ``RunOutcome`` of a fake orchestrator, for the runner tests' stand-ins.

The real ``LLMOrchestrator.run_outcome`` reads its state directly and fails loudly. The fakes
set only the state a test is about, so this reads it with the defaults a fake has always had
(Phase 2 ``completed`` and clean, Phase 3 interrupted, nothing else), and passes a test's stop
reason through as given.
"""
from __future__ import annotations

from besser.spec_driven_agent.outcome import RunOutcome


def fake_run_outcome(orchestrator) -> RunOutcome:
    gaps: tuple = ()
    verification_gaps = getattr(orchestrator, "verification_gaps", None)
    if callable(verification_gaps):
        try:
            found = verification_gaps()
            gaps = tuple(found) if isinstance(found, list) else ()
        except Exception:
            gaps = (("checks", "the check summary could not be computed", False),)
    interrupted = bool(getattr(orchestrator, "_phase3_interrupted", True))
    return RunOutcome(
        stop=getattr(orchestrator, "_phase2_stop_reason", "completed") or None,
        detail=getattr(orchestrator, "_phase2_stop_detail", "") or "",
        api_error=getattr(orchestrator, "_phase2_api_error", "") or "",
        phase2_clean=bool(getattr(orchestrator, "_phase2_exited_cleanly", True)),
        phase3_exit=getattr(orchestrator, "_phase3_exit_reason", "not reached"),
        interrupted_cause=(getattr(orchestrator, "_phase3_interrupt_detail", "") or "") if interrupted else None,
        findings=tuple(getattr(orchestrator, "_validation_issues", None) or ()),
        gaps=gaps,
        generator=getattr(orchestrator, "_generator_used", None),
        seed_regressions=tuple(getattr(orchestrator, "_seed_regressions", None) or ()),
        api_scenarios=dict(getattr(orchestrator, "_api_scenarios", None) or {}),
        fix_target_message=getattr(orchestrator, "_fix_target_message", None),
        updated_project_export=getattr(orchestrator, "_updated_project_export", None),
        seed_app_name=getattr(orchestrator, "_seed_app_name", "") or "",
        compactions=int(getattr(orchestrator, "_compaction_count", 0) or 0),
        tool_calls=len(getattr(orchestrator, "tool_calls_log", None) or ()),
    )
