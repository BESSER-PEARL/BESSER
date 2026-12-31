"""Per-turn checkpoint persistence for crash-recovery.

After each completed customization/repair turn, the orchestrator calls
:func:`save_checkpoint` to write a snapshot of its mutable conversation
state to ``.besser_checkpoint.json`` in the output directory. If the
backend process crashes (OOM, container restart, Ctrl-C), the caller
can re-issue the generation against the same output dir and the
orchestrator picks up from the saved turn via :func:`load_checkpoint`.

What we save
------------

* The original request (``instructions``, ``primary_kind``, ``run_id``).
* The message list that's been accumulating in Phase 2. This is the
  heaviest payload — full conversation history including tool results.
  Assistant content arrives as provider SDK block objects, which are
  converted to their JSON wire shape by :func:`_to_wire` before the
  dump. That conversion is load-bearing: stringifying a ``tool_use``
  block loses its ``id``, so a resume would send a ``tool_result`` with
  no matching ``tool_use`` and the provider rejects it with a 400.
* Running costs, turn counter, compaction counter, tool-call log,
  validation issues, selected generator, inventory.
* Loop control (``loop_state``, ``repair_progress``): stall, nudge and
  truncation counters and the blocker sets a repair reached, so a resume
  continues the run's allowances instead of starting fresh ones.
* A project fingerprint (hash of primary-model names + instruction
  prefix). The resume endpoint refuses to load a checkpoint if the
  fingerprint doesn't match — it's cheap protection against
  accidentally resuming a run against a completely different project.

What we don't save
------------------

* The LLM client — you need a valid API key to resume, so the resume
  endpoint rebuilds the client from the new request.
* The domain / gui / agent models themselves — those come from the
  request's ``ProjectInput`` on resume. We save only a fingerprint and
  let the caller re-assemble.

The file is designed to be durable: we write to a ``.tmp`` sidecar and
then ``os.replace`` so partial writes don't corrupt the checkpoint.
"""

from __future__ import annotations

import hashlib
import copy
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any
from besser.utilities.workspace_fs import open_plain, write_atomic_plain

logger = logging.getLogger(__name__)

CHECKPOINT_FILENAME = ".besser_checkpoint.json"
# Version 2 distinguishes a state-only repair checkpoint from a Phase 2
# conversation. Older runners must reject it, not replay repairs as Phase 2.
# Version 3 adds ``loop_state``; a version 2 checkpoint loads without it.
CHECKPOINT_SCHEMA_VERSION = 3
# ``loop_state`` keys: counters, flags, and lists of what the model has already seen.
_LOOP_COUNTERS = ("truncation_retries", "end_turn_task_nudges", "no_source_progress", "no_information_progress")
_LOOP_FLAGS = ("inspection_nudged", "quiet_reminded")
_LOOP_SEEN = ("inspected", "observed_results", "observed_plans", "quiet_read")
# Shared by snapshot persistence and source scans that must exclude old output.
_SNAPSHOT_DIR = ".besser_snapshot"


@dataclass
class Checkpoint:
    """In-memory representation of a saved run."""

    schema_version: int
    run_id: str
    instructions: str
    primary_kind: str
    turn: int                          # last completed turn in the saved phase
    total_turns: int
    messages: list[dict]               # Phase 2 conversation only; empty for repair
    tool_calls_log: list[dict]
    validation_issues: list[dict]
    inventory: str
    generator_used: str | None
    estimated_cost_usd: float
    compaction_count: int
    project_fingerprint: str           # see ``compute_fingerprint``
    saved_at: float                    # unix ts
    # Serialized executor checklist. Added compatibly to schema v1 so older
    # checkpoints load with an empty list and newer resumes retain their gate.
    tasks: list[dict] = field(default_factory=list)
    # Scenario definitions survive crashes; reports are deliberately not trusted
    # on resume and are re-established against a fresh runtime copy.
    api_scenarios: list[dict] = field(default_factory=list)
    phase: str = "phase2"
    source_revision: str = ""
    phase2_stop_reason: str = ""
    phase2_exited_cleanly: bool = False
    # Phase 2 was cut at its share of a budget (``_hand_off_phase2_share``).
    phase2_cut_at_share: bool = False
    # Scheduling/progress only, never cached validation or API success:
    # ``attempts_run`` and ``seen_states`` (digests of the blocker sets reached).
    repair_progress: dict = field(default_factory=dict)
    # Phase 2 loop control (``LLMOrchestrator._run_phase2``), so a resume continues the
    # run's stall, nudge and truncation allowances instead of starting fresh ones.
    loop_state: dict = field(default_factory=dict)
    # Whole-application generators the run refuses (#666); a resume keeps them.
    locked_generators: list[str] = field(default_factory=list)
    # What the run builds (planning/target.py), so a resume keeps its gates.
    target: dict | None = None
    # A modify run's own state (``ModifyRunMixin._modify_checkpoint_state``);
    # ``None`` for a create run, so a resume knows which kind it continues.
    modify: dict | None = None
    # Files a generator wrote (``ToolExecutor._generator_files``): the scaffold
    # guardrail and the recipe's ``source`` tags.
    generator_files: list[str] = field(default_factory=list)
    # What the workspace held when the run started (``None``: an older
    # checkpoint). The run never deletes these as files the app wrote.
    files_at_start: list[str] | None = None
    # The READMEs BESSER wrote (``scaffold_repair.besser_readmes``): another one is the agent's.
    own_readmes: list[str] = field(default_factory=list)
    # The paths the model has seen, in part or whole (``ToolExecutor.evidence_snapshot``).
    write_evidence: dict = field(default_factory=dict)
    # The requirements ledger (``None``: not extracted). Phase 2 and Phase 3
    # hold the run to one list; a resume must not extract a second one.
    requirements: list[dict] | None = None
    # The routing answer's ``unsupported_stack`` (``None``: no routing answer);
    # it picks the prompt's stack idioms.
    routed_stack: str | None = None
    # The part of ``estimated_cost_usd`` a second model with another payer spent.
    other_payer_cost_usd: float = 0.0
    # The architecture the run planned (``planning/architecture.py``): an LLM call, not asked again.
    architecture: dict | None = None
    # Set once the packaged run's installed and built folders were removed
    # (``mark_dependencies_removed``): a resume must install them again.
    dependencies_removed: bool = False
    # The generator's options the app was made with (``pipeline/generator_options.py``).
    generator_options: dict = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "instructions": self.instructions,
            "primary_kind": self.primary_kind,
            "turn": self.turn,
            "total_turns": self.total_turns,
            "messages": self.messages,
            "tool_calls_log": self.tool_calls_log,
            "validation_issues": self.validation_issues,
            "inventory": self.inventory,
            "generator_used": self.generator_used,
            "estimated_cost_usd": self.estimated_cost_usd,
            "other_payer_cost_usd": self.other_payer_cost_usd,
            "compaction_count": self.compaction_count,
            "project_fingerprint": self.project_fingerprint,
            "saved_at": self.saved_at,
            "tasks": self.tasks,
            "api_scenarios": self.api_scenarios,
            "phase": self.phase,
            "source_revision": self.source_revision,
            "phase2_stop_reason": self.phase2_stop_reason,
            "phase2_exited_cleanly": self.phase2_exited_cleanly,
            "phase2_cut_at_share": self.phase2_cut_at_share,
            "repair_progress": self.repair_progress,
            "loop_state": self.loop_state,
            "locked_generators": self.locked_generators,
            "target": self.target,
            "modify": self.modify,
            "generator_files": self.generator_files,
            "files_at_start": self.files_at_start,
            "own_readmes": self.own_readmes,
            "write_evidence": self.write_evidence,
            "requirements": self.requirements,
            "routed_stack": self.routed_stack,
            "architecture": self.architecture,
            "dependencies_removed": self.dependencies_removed,
            "generator_options": self.generator_options,
        }


def api_scenario_snapshot(records, *, include_reports: bool = False) -> list[dict]:
    """Bounded, detached workflow definitions for checkpoints and recipes."""
    from besser.spec_driven_agent.validation.api_probe import _validate_requests

    records = list(records)
    if len(records) > 10:
        raise ValueError("At most ten retained API scenarios may be saved/restored")
    output, identifiers = [], set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Invalid saved API scenario record")
        identifier, scenario = record.get("scenario_id"), record.get("scenario")
        if (not isinstance(identifier, str) or not identifier.strip() or len(identifier) > 80
                or identifier in identifiers or not isinstance(scenario, dict)):
            raise ValueError("Saved API scenarios need distinct nonempty IDs and declarative definitions")
        _validate_requests(scenario.get("requests"))
        backend = scenario.get("backend")
        if backend is not None and (
            not isinstance(backend, str) or backend.startswith(("/", "\\"))
            or ":" in backend or ".." in backend.replace("\\", "/").split("/")
        ):
            raise ValueError("Saved API scenario backend must be an in-workspace relative path")
        identifiers.add(identifier)
        saved = {"scenario_id": identifier,
                 "scenario": copy.deepcopy({"requests": scenario["requests"], "backend": backend})}
        history = record.get("correction_history", [])
        if not isinstance(history, list):
            raise ValueError("Saved API correction_history must be a list")
        history = list(history)
        correction = (record.get("report") or {}).get("correction")
        if correction and (not history or history[-1] != correction):
            history.append(correction)
        saved["correction_history"] = [
            {"reason": str(item.get("reason", ""))[:1000],
             "previous_status": str(item.get("previous_status", ""))[:40]}
            for item in history[-10:] if isinstance(item, dict)
        ]
        submitted = record.get("submitted_requests")
        if submitted is not None:
            # The model's own list of a correction the harness added passing checks to: a
            # convenience, so an invalid one is dropped, never a reason to lose the checkpoint.
            try:
                _validate_requests(submitted)
                saved["submitted_requests"] = copy.deepcopy(submitted)
            except ValueError as exc:
                logger.warning("Saved API scenario %r: its submitted_requests are dropped: %s", identifier, exc)
        if include_reports:
            saved["report"] = copy.deepcopy(record.get("report") or {"status": "unverified"})
        output.append(saved)
    return output


def restore_api_scenarios(entries: list[dict]) -> dict[str, dict]:
    """Validate definitions, never restore a cached success as fresh evidence."""
    if not isinstance(entries, list):
        raise ValueError("Saved api_scenarios must be a list")
    restored = {}
    for saved in api_scenario_snapshot(entries):
        restored["named:" + saved["scenario_id"]] = {
            **saved, "revision": None,
            "report": {"status": "unverified", "boot": "not_checked",
                       "error": "Restored API workflow must be rerun against the current source."},
        }
    return restored


def compute_fingerprint(
    instructions: str,
    primary_kind: str,
    domain_model: Any | None = None,
    state_machines: list[Any] | None = None,
    gui_model: Any | None = None,
    agent_model: Any | None = None,
    object_model: Any | None = None,
    quantum_circuit: Any | None = None,
    bpmn_model: Any | None = None,
    nn_model: Any | None = None,
) -> str:
    """Build a stable fingerprint for checkpoint validation.

    The fingerprint covers the things that, if they changed between the
    original run and the resume, would make resumption semantically
    wrong: the instructions, the primary kind, and the set of model
    "identities" (class names, state machine names, etc.). It does NOT
    include full model content — a user who edits an attribute should
    still be able to resume; we're guarding against *whole project
    swaps*, not every possible model edit.
    """
    parts: list[str] = [
        # bounded: fingerprint; guards against whole-project swaps, not edits
        instructions.strip()[:500],
        primary_kind,
    ]

    if domain_model is not None:
        try:
            class_names = sorted(
                c.name for c in domain_model.get_classes() if getattr(c, "name", None)
            )
            parts.append("classes=" + ",".join(class_names))
        except Exception:
            parts.append("classes=<unreadable>")
    if state_machines:
        parts.append(
            "sms=" + ",".join(sorted(
                getattr(sm, "name", "?") or "?" for sm in state_machines
            ))
        )
    if gui_model is not None:
        parts.append("gui=present")
    if agent_model is not None:
        parts.append("agent=present")
    if object_model is not None:
        parts.append("object=present")
    if quantum_circuit is not None:
        parts.append("quantum=present")
    if bpmn_model is not None:
        parts.append(f"bpmn={getattr(bpmn_model, 'name', None) or 'present'}")
    if nn_model is not None:
        parts.append(f"nn={getattr(nn_model, 'name', None) or 'present'}")

    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return digest[:32]



def _to_wire(obj: Any) -> Any:
    """Convert provider SDK content blocks into their JSON wire shape.

    The orchestrator stores ``response["content"]`` verbatim, so a checkpoint
    holds whatever objects the provider SDK returned. Those are not
    JSON-serializable, and stringifying them loses the ``id`` that ties a
    ``tool_use`` to the ``tool_result`` that follows it.

    Falls back to ``str`` only for genuinely opaque values, which keeps
    :func:`save_checkpoint` from ever raising.
    """
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _to_wire(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_wire(v) for v in obj]

    # Anthropic/OpenAI SDK blocks are pydantic models.
    dump = getattr(obj, "model_dump", None) or getattr(obj, "dict", None)
    if callable(dump):
        try:
            return {k: _to_wire(v) for k, v in dump().items() if v is not None}
        except Exception:
            pass
    if callable(getattr(obj, "to_dict", None)):
        try:
            return {k: _to_wire(v) for k, v in obj.to_dict().items() if v is not None}
        except Exception:
            pass
    # Plain objects that still look like a block (our test doubles, and
    # any provider shim that isn't pydantic).
    attrs = getattr(obj, "__dict__", None)
    if attrs and "type" in attrs:
        return {k: _to_wire(v) for k, v in attrs.items()
                if not k.startswith("_") and v is not None}
    # Our provider-agnostic blocks use __slots__, not __dict__; stringifying
    # them would drop every assistant tool call from the checkpoint.
    block_fields = {
        "text": ("type", "text"),
        "tool_use": ("type", "id", "name", "input"),
    }.get(getattr(obj, "type", None))
    if block_fields and all(hasattr(obj, key) for key in block_fields):
        return {key: _to_wire(getattr(obj, key)) for key in block_fields}
    return str(obj)

def save_checkpoint(
    output_dir: str,
    checkpoint: Checkpoint,
) -> str | None:
    """Write ``checkpoint`` to ``output_dir`` atomically.

    Returns the absolute path on success, ``None`` on failure.
    Failures are logged at debug level and never raised — a checkpoint
    write failing shouldn't take down an otherwise-healthy run.
    """
    final_path = os.path.join(output_dir, CHECKPOINT_FILENAME)
    try:
        os.makedirs(output_dir, exist_ok=True)
        # A fresh O_EXCL temp file, renamed over the target: a planted
        # link at either name is replaced, never written through.
        # default=str is only a last resort, so a write never raises.
        write_atomic_plain(final_path, json.dumps(
            _to_wire(checkpoint.to_dict()), default=str, indent=2), root=output_dir)
        return final_path
    except Exception as exc:
        logger.debug("Failed to save checkpoint to %s: %s", final_path, exc)
        return None


def _phase2_stop_reason(data: dict, phase: str) -> str:
    """The saved Phase 2 stop reason. A Phase 3 checkpoint with a clean Phase 2 exit and "max_turns"
    loads as "completed": older runs whose Phase 2 was skipped saved that then-default."""
    reason = str(data.get("phase2_stop_reason", ""))
    if phase == "phase3" and data.get("phase2_exited_cleanly") is True and reason == "max_turns":
        return "completed"
    return reason


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_list_of(value: Any, kind: type) -> bool:
    return isinstance(value, list) and all(isinstance(item, kind) for item in value)


def _check_loop_state(state: Any) -> None:
    """Raise ``ValueError`` unless ``state`` has the shape ``Checkpoint.loop_state`` documents."""
    if not isinstance(state, dict):
        raise ValueError("Invalid loop state")
    if (not all(_is_count(state.get(key, 0)) for key in _LOOP_COUNTERS)
            or state.get("quiet_calls") is not None and not _is_count(state["quiet_calls"])
            or not all(isinstance(state.get(key, False), bool) for key in _LOOP_FLAGS)
            or not isinstance(state.get("progress_revision", ""), str)):
        raise ValueError("Invalid loop state counter")
    for key in _LOOP_SEEN:
        seen = state.get(key, [])
        # ``inspected`` holds (path, content digest) pairs; the others hold strings.
        if not (_is_list_of(seen, list) and all(len(item) == 2 and _is_list_of(item, str) for item in seen)
                if key == "inspected" else _is_list_of(seen, str)):
            raise ValueError("Invalid loop state history")


def load_checkpoint(output_dir: str) -> Checkpoint | None:
    """Read and parse a checkpoint file. Returns ``None`` if missing
    or unreadable or from an incompatible schema version.
    """
    path = os.path.join(output_dir, CHECKPOINT_FILENAME)
    if not os.path.isfile(path):
        return None
    try:
        with open_plain(path, "r", root=output_dir, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:
        logger.warning("Failed to read checkpoint at %s: %s", path, exc)
        return None

    if data.get("schema_version") not in {1, 2, CHECKPOINT_SCHEMA_VERSION}:
        logger.warning(
            "Checkpoint at %s has schema version %s, expected %s — "
            "refusing to load to avoid silent corruption",
            path, data.get("schema_version"), CHECKPOINT_SCHEMA_VERSION,
        )
        return None

    try:
        phase = data.get("phase", "phase2")
        if phase not in {"phase2", "phase3"}:
            raise ValueError("Unknown checkpoint phase")
        if data["schema_version"] == 1 and phase != "phase2":
            raise ValueError("Legacy checkpoints cannot contain repair-phase state")
        progress = data.get("repair_progress", {})
        revision = data.get("source_revision", "")
        if not isinstance(progress, dict) or not isinstance(revision, str):
            raise ValueError("Invalid repair progress or source revision")
        if data["schema_version"] < 3 and progress:
            # Older runs kept other keys here (``no_progress_streak``, ``seen_states`` of another
            # shape) that nothing reads any more; their attempt count still counts.
            progress = {"attempts_run": progress.get("attempts_run", 0)}
        if not _is_count(progress.get("attempts_run", 0)):
            raise ValueError("Invalid repair progress counter")
        if not _is_list_of(progress.get("seen_states", []), str):
            raise ValueError("Invalid repair progress states")
        loop_state = data.get("loop_state", {})
        _check_loop_state(loop_state)
        modify = data.get("modify") if isinstance(data.get("modify"), dict) else None
        # Older checkpoints kept them in a modify run's state only.
        generator_files = data.get("generator_files", (modify or {}).get("generator_files"))
        if not isinstance(generator_files, list):
            generator_files = []
        return Checkpoint(
            schema_version=data["schema_version"],
            run_id=data.get("run_id", ""),
            instructions=data["instructions"],
            primary_kind=data.get("primary_kind", "class"),
            turn=int(data.get("turn", 0)),
            total_turns=int(data.get("total_turns", 0)),
            messages=data.get("messages") or [],
            tool_calls_log=data.get("tool_calls_log") or [],
            validation_issues=data.get("validation_issues") or [],
            inventory=data.get("inventory", ""),
            generator_used=data.get("generator_used"),
            estimated_cost_usd=float(data.get("estimated_cost_usd", 0.0)),
            other_payer_cost_usd=float(data.get("other_payer_cost_usd") or 0.0),
            compaction_count=int(data.get("compaction_count", 0)),
            project_fingerprint=data.get("project_fingerprint", ""),
            saved_at=float(data.get("saved_at", 0.0)),
            tasks=data.get("tasks") or [],
            api_scenarios=data.get("api_scenarios", []),
            phase=phase,
            source_revision=revision,
            phase2_stop_reason=_phase2_stop_reason(data, phase),
            phase2_exited_cleanly=data.get("phase2_exited_cleanly") is True,
            phase2_cut_at_share=data.get("phase2_cut_at_share") is True,
            repair_progress=progress,
            loop_state=loop_state,
            locked_generators=[t for t in data.get("locked_generators") or [] if isinstance(t, str)],
            target=data.get("target"),
            modify=modify,
            generator_files=[p for p in generator_files if isinstance(p, str)],
            files_at_start=(
                [p for p in data["files_at_start"] if isinstance(p, str)]
                if isinstance(data.get("files_at_start"), list) else None),
            own_readmes=[r for r in data.get("own_readmes") or [] if isinstance(r, str)],
            write_evidence=data.get("write_evidence") if isinstance(data.get("write_evidence"), dict) else {},
            requirements=(
                [r for r in data["requirements"] if isinstance(r, dict)]
                if isinstance(data.get("requirements"), list) else None),
            routed_stack=data.get("routed_stack") if isinstance(data.get("routed_stack"), str) else None,
            architecture=_planned_architecture(data.get("architecture")),
            dependencies_removed=data.get("dependencies_removed") is True,
            generator_options=data.get("generator_options") if isinstance(data.get("generator_options"), dict) else {},
        )
    except (KeyError, ValueError, TypeError) as exc:
        logger.warning("Checkpoint at %s has unexpected shape: %s", path, exc)
        return None


def _planned_architecture(value: Any) -> dict | None:
    """The saved architecture record, or None when a field its readers index is missing."""
    return value if isinstance(value, dict) and {"status", "plan", "to_build"} <= value.keys() else None


def mark_dependencies_removed(output_dir: str) -> bool:
    """Record in the checkpoint that the run's installed dependencies were removed; False when it has none."""
    checkpoint = load_checkpoint(output_dir)
    if checkpoint is None:
        return False
    checkpoint.dependencies_removed = True
    return save_checkpoint(output_dir, checkpoint) is not None


def delete_checkpoint(output_dir: str) -> None:
    """Remove the checkpoint file after a successful run.

    Called on the happy path so a future re-invocation against the same
    output dir doesn't accidentally resume a completed run. Never
    raises.
    """
    path = os.path.join(output_dir, CHECKPOINT_FILENAME)
    try:
        if os.path.isfile(path):
            os.remove(path)
    except Exception as exc:
        logger.debug("Failed to delete checkpoint at %s: %s", path, exc)
