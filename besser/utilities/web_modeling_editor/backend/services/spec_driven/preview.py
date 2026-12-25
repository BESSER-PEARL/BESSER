"""Pre-flight plan preview for spec-driven generation.

Builds a ``PreviewPlan`` showing what spec-driven generate would do, before
spending any LLM tokens:

    1. Which primary model it detected (class, gui, agent, …).
    2. Which auxiliary models are present (counts only — no payloads).
    3. A rough cost / turns / duration estimate so the user can decide
       whether to commit.

There is no LLM call: no API key is needed and it responds instantly.

Cost estimation is a heuristic based on the primary model, instruction
length, and which auxiliaries the LLM would need to weave in. Better to
under-promise than over-promise — we round up.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_record
from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
    AssembledModels,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings


@dataclass(frozen=True)
class PreviewPlan:
    """Structured response for ``POST /besser_api/spec-driven/preview``.

    All numeric fields are integers or floats suitable for a JSON UI.
    It does not say which generator the run starts from: the run's planning decides that.
    """

    execution_mode: str
    primary_kind: str
    auxiliary_kinds: list[str]
    summary: str                          # one-line human-friendly description
    estimated_turns: int
    estimated_cost_usd: float
    estimated_duration_seconds: int
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_mode": self.execution_mode,
            "primary_kind": self.primary_kind,
            "auxiliary_kinds": self.auxiliary_kinds,
            "summary": self.summary,
            "estimated_turns": self.estimated_turns,
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
            "estimated_duration_seconds": self.estimated_duration_seconds,
            "notes": list(self.notes),
        }


def build_preview(
    assembled: AssembledModels,
    instructions: str,
    max_cost_usd: float,
    max_runtime_seconds: int,
    mode: str = "generate",
) -> PreviewPlan:
    """Build a ``PreviewPlan`` from assembled models + user instructions.

    Does NOT call any LLM. Returns instantly with a deterministic plan
    so the frontend can render a confirmation screen before the user
    commits to a real spec-driven generate run.

    Parameters
    ----------
    assembled
        Result of ``assemble_models_from_project``.
    instructions
        The user's natural-language request, same string that will be
        sent to ``POST /spec-driven/generate`` if the preview is approved.
    max_cost_usd, max_runtime_seconds
        Server-clamped caps from the request. The cost estimate is
        clipped to ``max_cost_usd`` so the UI never shows a number above
        what the user allowed.
    """
    auxiliary_kinds = [
        entry["kind"] for entry in assembled.summary()["present"]
        if entry["kind"] != assembled.primary_kind
    ]

    estimated_turns = _estimate_turns(
        assembled,
        instructions,
        modify_mode=mode == "modify",
    )
    uncapped_cost_usd = _estimate_cost_usd(estimated_turns, instructions)
    uncapped_duration_seconds = _estimate_duration_seconds(estimated_turns)
    estimated_cost_usd = min(uncapped_cost_usd, max_cost_usd)
    estimated_duration_seconds = min(
        uncapped_duration_seconds,
        max_runtime_seconds,
    )

    summary = _build_summary(assembled, auxiliary_kinds, modify_mode=mode == "modify")

    notes = _build_notes(assembled, instructions, modify_mode=mode == "modify")
    if mode == "modify":
        notes.insert(
            0,
            "Incremental mode reuses the previous generated workspace and "
            "skips the deterministic scaffold phase.",
        )
    if uncapped_cost_usd > max_cost_usd:
        notes.append(
            f"The estimated scope may reach the ${max_cost_usd:.2f} cost limit. "
            "Narrow the request or raise the limit before running if partial "
            "output would not be useful."
        )
    if uncapped_duration_seconds > max_runtime_seconds:
        notes.append(
            "The estimated scope may reach the runtime limit. Narrow the "
            "request or raise the limit before running if partial output "
            "would not be useful."
        )

    return PreviewPlan(
        execution_mode=mode,
        primary_kind=assembled.primary_kind,
        auxiliary_kinds=auxiliary_kinds,
        summary=summary,
        estimated_turns=estimated_turns,
        estimated_cost_usd=estimated_cost_usd,
        estimated_duration_seconds=estimated_duration_seconds,
        notes=notes,
    )


# ----------------------------------------------------------------------
# Budget estimation
# ----------------------------------------------------------------------


def _estimate_turns(
    assembled: AssembledModels,
    instructions: str,
    modify_mode: bool = False,
) -> int:
    """Rough turn count based on scope signals.

    Heuristic, not scientific: starts from a baseline and adds turns for
    each non-trivial concern (auth, docker, tests, auxiliary models,
    long instructions). Capped at the orchestrator's MAX_TURNS so we
    never promise more than the engine delivers.
    """
    lower = instructions.lower()
    turns = 6 if modify_mode else 12

    # Scope keywords each add a few turns
    scope_hints = {
        "auth": 3, "jwt": 3, "login": 2, "oauth": 3,
        "docker": 2, "compose": 2, "deploy": 2,
        "test": 3, "pytest": 3,
        "dark mode": 1, "theme": 1,
        "postgres": 1, "postgresql": 1, "mysql": 1, "mongodb": 1,
        "email": 2, "smtp": 2,
        "payment": 3, "stripe": 3,
        "cors": 1,
    }
    for hint, bump in scope_hints.items():
        if hint in lower:
            turns += bump

    # Each auxiliary model likely needs a file or two
    if assembled.gui_model is not None:
        turns += 3
    if assembled.agent_model is not None:
        turns += 3
    if assembled.state_machines:
        turns += 2 * len(assembled.state_machines)

    # Longer instructions → more scope; rough linear-ish bump
    extra_words = max(0, len(instructions.split()) - 20) // 15
    turns += extra_words

    # Read the real budget instead of repeating it: this line used to be a
    # hardcoded 80 whose comment claimed to match the orchestrator, so raising
    # the budget would have silently made the estimate a lie.
    return min(int(turns), get_settings().llm_default_max_turns)


def _estimate_cost_usd(turns: int, instructions: str) -> float:
    """USD estimate assuming Sonnet-class pricing.

    Assumptions: each turn averages ~4k cached input + ~2k output tokens.
    With prompt caching, cached reads are ~10% the cost of fresh input.
    Sonnet pricing: ~$3/Mtok input, $15/Mtok output, $0.30/Mtok cache
    read. Back-of-envelope per-turn cost ≈ $0.033.
    """
    per_turn_usd = 0.033
    return max(0.01, turns * per_turn_usd)


def _estimate_duration_seconds(turns: int) -> int:
    """Each LLM turn ~10s average (API call + tool execution).

    Bumps to 15s/turn for the first few turns to account for cold-cache
    overhead. Floor at 30s so the UI doesn't show "instant" on trivial
    runs that still have to boot the orchestrator.
    """
    if turns <= 3:
        return max(30, turns * 15)
    return max(30, 45 + (turns - 3) * 10)


# ----------------------------------------------------------------------
# Prose helpers
# ----------------------------------------------------------------------


def _build_summary(
    assembled: AssembledModels,
    auxiliary_kinds: list[str],
    modify_mode: bool = False,
) -> str:
    primary_labels = {
        "class": "Class Diagram",
        "gui": "GUI Model",
        "agent": "Agent Model",
        "state_machine": "State Machine",
        "object": "Object Diagram",
        "bpmn": "BPMN Model",
        "nn": "Neural Network",
        "quantum": "Quantum Circuit",
    }
    aux_labels = [primary_labels.get(k, k) for k in auxiliary_kinds]
    primary = primary_labels.get(assembled.primary_kind, assembled.primary_kind)

    if modify_mode:
        base = f"Modify the previous generated app using {primary}"
    else:
        base = f"Generate code from {primary}"

    if aux_labels:
        base += f"; also using {', '.join(aux_labels)}"
    return base


def _build_notes(
    assembled: AssembledModels,
    instructions: str,
    modify_mode: bool = False,
) -> list[str]:
    notes: list[str] = []
    if assembled.types_not_read:
        notes.append(run_record.not_read_message(assembled.types_not_read))
    if assembled.state_machines:
        notes.append(
            f"{len(assembled.state_machines)} state machine(s) detected — "
            "transition guards / event handlers will be wired in Phase 2."
        )
    # Rough budget realism check
    word_count = len(instructions.split())
    if word_count > 120:
        notes.append(
            "Your instructions are long — the LLM may need more turns than "
            "estimated. Consider splitting into a core request + follow-up."
        )
    # Ceiling warnings
    turns = _estimate_turns(assembled, instructions, modify_mode=modify_mode)
    if turns >= 60:
        notes.append(
            "Estimated turn count is high (>60). You may hit the runtime "
            "timeout before finishing — consider reducing scope."
        )
    return notes
