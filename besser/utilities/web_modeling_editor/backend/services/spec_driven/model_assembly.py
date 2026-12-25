"""Assemble BUML models from a ``ProjectInput`` for spec-driven generation.

Picks the active ``ClassDiagram`` (preferring the one referenced by the
active ``GUINoCodeDiagram`` when present) as the required domain model,
then best-effort processes every other editor diagram type the LLM can
benefit from: GUI, agent, object (instance data), state machines,
quantum circuits.

Processor failures preserve successful models and record structured input
losses. A surviving model is not proof that the entire project was converted.
"""

from __future__ import annotations

import logging
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, List, Optional

from besser.utilities.secret_redaction import redact_credentials
from besser.utilities.web_modeling_editor.backend.constants.constants import DEPLOYMENT_DIAGRAM_TYPE, KG_DIAGRAM_TYPE
from besser.utilities.web_modeling_editor.backend.models.diagram import DiagramInput
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.agent_diagram_processor import (
    process_agent_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
    process_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_diagram_processor import (
    process_gui_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.bpmn_diagram_processor import (
    process_bpmn_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.nn_diagram_processor import (
    process_nn_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.object_diagram_processor import (
    process_object_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.quantum_diagram_processor import (
    process_quantum_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.state_machine_processor import (
    process_state_machine,
)
from besser.utilities.web_modeling_editor.backend.services.generation.agents import has_agent_components

logger = logging.getLogger(__name__)


# Mapping from BESSER diagram type names to the short ``primary_kind``
# identifiers the orchestrator uses internally. Ordered — earlier entries
# win ties during auto-detection, reflecting "how complete is a
# generation driven by just this diagram?" Class diagrams drive the most
# mature deterministic generators so they rank first; quantum circuits
# are standalone specs with a single valid target generator, so they
# rank last despite being fully sufficient.
_PRIMARY_KIND_PREFERENCE: tuple[tuple[str, str], ...] = (
    ("ClassDiagram", "class"),
    ("GUINoCodeDiagram", "gui"),
    ("AgentDiagram", "agent"),
    ("StateMachineDiagram", "state_machine"),
    ("ObjectDiagram", "object"),
    ("BPMN", "bpmn"),
    ("NNDiagram", "nn"),
    ("QuantumCircuitDiagram", "quantum"),
)


# The kind of model each diagram type gives, as a run's trace names it
# (``besser.spec_driven_agent.state.trace_model.MODEL_KINDS``).
_DIAGRAM_KINDS = {
    "ClassDiagram": "domain", "GUINoCodeDiagram": "gui", "AgentDiagram": "agent", "ObjectDiagram": "object",
    "BPMN": "bpmn", "NNDiagram": "nn", "QuantumCircuitDiagram": "quantum", "StateMachineDiagram": "state_machine",
}

# The editor's diagram types no run reads, as the user is told their names.
_TYPES_NOT_READ = {
    "ComponentDiagram": "Component", DEPLOYMENT_DIAGRAM_TYPE: "Deployment", KG_DIAGRAM_TYPE: "Knowledge Graph",
    "UserDiagram": "User",
}


@dataclass(frozen=True)
class AssembledDiagram:
    """A diagram a run reads: the kind of model, the diagram's editor id and title, and the model;
    its editor type and ``sha256:<hex>`` of its JSON (see :func:`diagram_sha256`)."""

    kind: str
    diagram_id: Optional[str]
    title: str
    model: Any
    diagram_type: Optional[str] = None
    sha256: Optional[str] = None


def diagram_sha256(diagram_json: Any) -> str:
    """``sha256:<hex>`` of a diagram's ``model`` JSON: keys sorted, no whitespace, UTF-8.

    Hashed with its credentials redacted, as the repo stores it, so a run's hash matches the repo's copy.
    """
    diagram_json, _ = redact_credentials(diagram_json)
    text = json.dumps(diagram_json, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AssembledModels:
    """BUML models ready to be passed to ``LLMOrchestrator``.

    Every field is optional. The constraint — enforced by the assembler
    below — is that *at least one* of the model fields must be populated,
    because there is nothing to generate from an empty project. Which
    model the orchestrator treats as the primary anchor is carried in
    ``primary_kind``; auto-detection prefers class → gui → agent →
    state_machine → object → BPMN → neural network → quantum.
    """

    primary_kind: str                                   # class|gui|agent|state_machine|object|bpmn|nn|quantum
    domain_model: Optional[Any] = None                  # DomainModel or None
    gui_model: Optional[Any] = None                     # GUIModel or None
    agent_model: Optional[Any] = None                   # AgentModel or None
    agent_config: Optional[dict] = None                 # per-diagram or project-level agent config
    object_model: Optional[Any] = None                  # ObjectModel — instance data / fixtures
    state_machines: List[Any] = field(default_factory=list)  # list of StateMachine
    quantum_circuit: Optional[Any] = None               # QuantumCircuit or None
    bpmn_model: Optional[Any] = None                    # BPMNModel or None
    nn_model: Optional[Any] = None                      # NN model or None
    assembly_issues: List[dict[str, str]] = field(default_factory=list)
    diagrams: List[AssembledDiagram] = field(default_factory=list)  # what each model was converted from
    gui_left_out: Optional[str] = None                  # id of a GUI bound to another class diagram
    types_not_read: List[str] = field(default_factory=list)  # names of the project's diagram types no run reads

    def summary(self) -> dict[str, Any]:
        """Shape suitable for the preview endpoint response.

        Lists which diagram types are present and lightweight shape data
        (counts only — never full content) so the UI can render
        confirmation without leaking prompt-sized context.
        """
        present: list[dict[str, Any]] = []
        if self.domain_model is not None:
            present.append({
                "kind": "class",
                "classes": _safe_count(lambda: len(list(self.domain_model.get_classes()))),
                "enumerations": _safe_count(lambda: len(list(self.domain_model.get_enumerations()))),
                "associations": _safe_count(lambda: len(list(getattr(self.domain_model, "associations", []) or []))),
            })
        if self.gui_model is not None:
            present.append({
                "kind": "gui",
                "modules": _safe_count(lambda: len(self.gui_model.modules or [])),
                "screens": _safe_count(lambda: sum(
                    len(m.screens or []) for m in (self.gui_model.modules or [])
                )),
            })
        if self.agent_model is not None:
            present.append({"kind": "agent"})
        if self.state_machines:
            present.append({
                "kind": "state_machine",
                "count": len(self.state_machines),
            })
        if self.object_model is not None:
            present.append({"kind": "object"})
        if self.quantum_circuit is not None:
            present.append({"kind": "quantum"})
        if self.bpmn_model is not None:
            present.append({"kind": "bpmn"})
        if self.nn_model is not None:
            present.append({"kind": "nn"})
        return {"primary": self.primary_kind, "present": present,
                "assembly_issues": [dict(issue) for issue in self.assembly_issues]}


def _safe_count(fn) -> int:
    """Best-effort integer count; returns 0 if the model shape is unexpected."""
    try:
        return int(fn())
    except Exception:
        return 0


def _assembly_issue(diagram: DiagramInput, diagram_type: str, diagnostic: str) -> dict[str, str]:
    """Public provenance without model bodies, titles or exception messages. A GUI that failed
    also gets the names of its unreadable ``pages``, which its user needs to find them."""
    identifier = getattr(diagram, "id", None)
    if not identifier:
        # Legacy diagrams may lack IDs. A digest is stable across retries and
        # distinguishes them without publishing potentially sensitive content.
        source = json.dumps(diagram.model, sort_keys=True, default=str)
        identifier = "anonymous-" + hashlib.sha256(source.encode()).hexdigest()[:16]
    identifier = "".join(c for c in str(identifier) if c.isprintable())
    if len(identifier) > 120:
        identifier = identifier[:103] + "-" + hashlib.sha256(identifier.encode()).hexdigest()[:16]
    return {"diagram_id": identifier,
            "diagram_type": diagram_type, "diagnostic": diagnostic[:160]}


def _convert_diagram(diagram, diagram_type, issues, reads, convert):
    """Keep conversion failures explicit; never expose arbitrary exception text.

    A model converted from the diagram is added to ``reads`` (when given) with the diagram it
    came from, so the run's trace can name the diagram by its id."""
    diagnostic = "no_model_returned"
    try:
        result = convert()
    except Exception as exc:
        category = type(exc).__name__
        safe_categories = {"ValueError", "TypeError", "KeyError", "AttributeError",
                           "ValidationError", "ConversionError", "RuntimeError",
                           "NotImplementedError", "IndexError"}
        diagnostic = "processor_failed: " + (category if category in safe_categories else "ConversionError")
        result = None
    issue = _assembly_issue(diagram, diagram_type, diagnostic)
    if issues is not None:
        # The GUI-associated agent may be retried as a standalone agent. Clear
        # a loss only when that exact diagram actually converts successfully.
        issues[:] = [item for item in issues if
                     (item["diagram_type"], item["diagram_id"]) !=
                     (issue["diagram_type"], issue["diagram_id"])]
        if result is None:
            issues.append(issue)
    if result is None:
        logger.warning("Model assembly failed: %s [%s]: %s", diagram_type,
                       issue["diagram_id"], diagnostic)
    elif reads is not None:
        reads.append(AssembledDiagram(_DIAGRAM_KINDS[diagram_type], getattr(diagram, "id", None),
                                      (getattr(diagram, "title", None) or "").strip(), result,
                                      diagram_type, diagram_sha256(getattr(diagram, "model", None))))
    return result


def _types_not_read(project: ProjectInput) -> List[str]:
    """The names of the types in ``_TYPES_NOT_READ`` the project holds a drawn diagram of. The
    Component diagram a run planned (``plannedBy``) is that run's output, not an input it ignored."""
    return [name for diagram_type, name in _TYPES_NOT_READ.items()
            if any(diagram.model.get("nodes") and not diagram.plannedBy
                   for diagram in _collect_diagrams_of_type(project, diagram_type))]


def assemble_models_from_project(
    project: ProjectInput,
    primary_kind_override: Optional[str] = None,
) -> AssembledModels:
    """Build BUML models from a ``ProjectInput``.

    Every diagram type is processed best-effort: a processor failure
    records a structured assembly issue and continues with usable models.
    The assembler
    does NOT require any particular diagram — it accepts any combination
    so users can drive spec-driven generation from a state machine alone, a
    GUI alone, an agent alone, etc. It raises only when no usable model
    was found at all.

    Supported diagram types:
      * ``ClassDiagram``            — produces ``DomainModel``.
      * ``GUINoCodeDiagram``        — produces ``GUIModel``.
      * ``AgentDiagram``            — produces ``AgentModel``
        (wired when the GUI contains agent components, or stand-alone
        when no GUI is present).
      * ``ObjectDiagram``           — produces ``ObjectModel``
        (instance data — great for seeders / test fixtures).
      * ``StateMachineDiagram``     — collected into a list of
        ``StateMachine`` objects (all SM diagrams, not just the active).
      * ``QuantumCircuitDiagram``   — produces ``QuantumCircuit``.

    Parameters
    ----------
    project
        The user's project payload.
    primary_kind_override
        If provided, forces the returned ``primary_kind`` instead of
        auto-detection. Must be the short identifier form ("class",
        "gui", "agent", "state_machine", "object", "quantum"). A value
        that points at a missing model silently falls back to
        auto-detection rather than failing the run.

    Raises
    ------
    ValueError
        If the project contains no usable modeling artifacts at all.
    """
    assembly_issues: List[dict[str, str]] = []
    reads: List[AssembledDiagram] = []
    class_diagram = _pick_class_diagram(project)
    domain_model = None
    if class_diagram is not None:
        domain_model = _convert_diagram(class_diagram, "ClassDiagram", assembly_issues, reads,
                                       lambda: process_class_diagram(class_diagram.model_dump()))

    gui_model, agent_model, agent_config, gui_left_out = _assemble_gui_and_agent(
        project, class_diagram, domain_model, assembly_issues, reads
    )
    if agent_model is None:
        agent_model, agent_config = _assemble_standalone_agent(
            project, agent_config, assembly_issues, reads
        )

    object_model = _assemble_object_model(project, domain_model, assembly_issues, reads)
    state_machines = _assemble_state_machines(project, assembly_issues, reads)
    quantum_circuit = _assemble_quantum_circuit(project, assembly_issues, reads)
    bpmn_model = _assemble_bpmn_model(project, assembly_issues, reads)
    nn_model = _assemble_nn_model(project, assembly_issues, reads)

    primary_kind = _resolve_primary_kind(
        override=primary_kind_override,
        domain_model=domain_model,
        gui_model=gui_model,
        agent_model=agent_model,
        state_machines=state_machines,
        object_model=object_model,
        bpmn_model=bpmn_model,
        nn_model=nn_model,
        quantum_circuit=quantum_circuit,
    )
    types_not_read = _types_not_read(project)
    if primary_kind is None:
        loss_details = "; ".join(
            f"{item['diagram_type']} [{item['diagram_id']}]: {item['diagnostic']}"
            for item in assembly_issues[:5])
        raise ValueError(
            "Spec-driven generation requires at least one modeling artifact "
            "(ClassDiagram, GUINoCodeDiagram, AgentDiagram, "
            "StateMachineDiagram, ObjectDiagram, BPMN, NNDiagram, "
            "or QuantumCircuitDiagram)"
            + (f". Not read by a run: {', '.join(types_not_read)} diagrams" if types_not_read else "")
            + (f". Model assembly failed: {loss_details}" if loss_details else "")
        )

    # A model converted and then dropped (a GUI's agent replaced by the stand-alone one) was not read.
    used = [domain_model, gui_model, agent_model, object_model, quantum_circuit, bpmn_model, nn_model,
            *state_machines]
    return AssembledModels(
        primary_kind=primary_kind,
        domain_model=domain_model,
        gui_model=gui_model,
        agent_model=agent_model,
        agent_config=agent_config,
        object_model=object_model,
        state_machines=state_machines,
        quantum_circuit=quantum_circuit,
        bpmn_model=bpmn_model,
        nn_model=nn_model,
        assembly_issues=assembly_issues,
        gui_left_out=gui_left_out,
        types_not_read=types_not_read,
        diagrams=[read for read in reads if any(read.model is model for model in used)],
    )


def _resolve_primary_kind(
    override: Optional[str],
    domain_model: Any,
    gui_model: Any,
    agent_model: Any,
    state_machines: list[Any],
    object_model: Any,
    bpmn_model: Any,
    nn_model: Any,
    quantum_circuit: Any,
) -> Optional[str]:
    """Pick the primary model kind based on what was assembled.

    Honours ``override`` when the requested model is actually present;
    otherwise walks ``_PRIMARY_KIND_PREFERENCE`` in order and returns
    the first kind whose model exists. Returns ``None`` iff nothing
    is present at all.
    """
    presence = {
        "class": domain_model is not None,
        "gui": gui_model is not None,
        "agent": agent_model is not None,
        "state_machine": bool(state_machines),
        "object": object_model is not None,
        "bpmn": bpmn_model is not None,
        "nn": nn_model is not None,
        "quantum": quantum_circuit is not None,
    }
    if override:
        kind = override.strip().lower()
        if presence.get(kind, False):
            return kind
        logger.warning(
            "primary_kind_override=%r ignored: no matching model in project",
            override,
        )
    for _, kind in _PRIMARY_KIND_PREFERENCE:
        if presence[kind]:
            return kind
    return None


def _assemble_standalone_agent(
    project: ProjectInput,
    agent_config: Optional[dict],
    issues: Optional[list[dict[str, str]]] = None,
    reads: Optional[list] = None,
) -> tuple[Optional[Any], Optional[dict]]:
    """Process an AgentDiagram even when no GUI is present.

    The GUI-and-agent path above only wires agents when the GUI
    contains AgentComponents. For projects that are agent-only (no
    ClassDiagram, no GUI), we still want the agent model available.
    """
    agent_diagram = project.get_active_diagram("AgentDiagram")
    if agent_diagram is None or not getattr(agent_diagram, "model", None):
        return None, agent_config
    agent_diagram_dict = agent_diagram.model_dump()
    agent_model = _convert_diagram(agent_diagram, "AgentDiagram", issues, reads,
                                   lambda: process_agent_diagram(agent_diagram_dict))
    if agent_model is None:
        return None, agent_config

    # Reuse the same config-resolution logic as the GUI-paired path so
    # downstream code doesn't care which way we got here.
    project_settings = project.settings if isinstance(project.settings, dict) else {}
    project_config = project_settings.get("config") if isinstance(project_settings, dict) else None
    project_agent_config = (
        project_config.get("agentConfig") if isinstance(project_config, dict) else None
    )
    resolved_config = (
        agent_diagram_dict.get("config")
        or agent_diagram.config
        or project_agent_config
        or project_config
        or agent_config
    )
    return agent_model, resolved_config


def _unreadable_pages(gui: Any, class_model: Any, domain_model: Any) -> List[str]:
    """The names of the pages of a GUI that failed to convert which also fail alone; empty
    when the GUI fails without its pages, so none of them is at fault."""
    def _reads(pages: list) -> bool:
        try:
            return process_gui_diagram({**gui, "pages": pages}, class_model, domain_model) is not None
        except Exception:
            return False

    pages = gui.get("pages") if isinstance(gui, dict) else None
    if not isinstance(pages, list) or not _reads([]):
        return []
    return [str(page.get("name") or page.get("id") or f"page {number}")[:60] if isinstance(page, dict)
            else f"page {number}" for number, page in enumerate(pages, 1) if not _reads([page])]


def _assemble_gui_and_agent(
    project: ProjectInput,
    class_diagram: DiagramInput,
    domain_model: Any,
    issues: Optional[list[dict[str, str]]] = None,
    reads: Optional[list] = None,
) -> tuple[Optional[Any], Optional[Any], Optional[dict], Optional[str]]:
    """Process GUI and (conditionally) agent diagrams.

    Agent processing is only attempted when the GUI contains at least one
    AgentComponent, as in ``/generate-output``. The last value is the id of a
    GUI left out because it belongs to another class diagram.
    """
    gui_diagram = project.get_active_diagram("GUINoCodeDiagram")
    gui_model: Optional[Any] = None
    agent_model: Optional[Any] = None
    agent_config: Optional[dict] = None

    if gui_diagram is None:
        return gui_model, agent_model, agent_config, None

    if class_diagram is None or domain_model is None:
        if issues is not None:
            issues.append(_assembly_issue(gui_diagram, "GUINoCodeDiagram", "missing_domain_model"))
    elif _bound_to_another_class_diagram(project, gui_diagram, class_diagram):
        logger.warning("GUINoCodeDiagram %s left out: its screens are bound to another class diagram than %s",
                       gui_diagram.id, class_diagram.id)
        return None, None, None, gui_diagram.id
    else:
        gui_model = _convert_diagram(gui_diagram, "GUINoCodeDiagram", issues, reads,
                                     lambda: process_gui_diagram(gui_diagram.model, class_diagram.model, domain_model))
        if gui_model is None and issues:
            pages = _unreadable_pages(gui_diagram.model, class_diagram.model, domain_model)
            if pages:
                issues[-1]["pages"] = ", ".join(pages)

    if gui_model is not None and has_agent_components(gui_model):
        agent_diagram = project.get_referenced_diagram(gui_diagram, "AgentDiagram")
        if agent_diagram is None:
            # Fall back to the active AgentDiagram if the GUI doesn't
            # explicitly reference one.
            agent_diagram = project.get_active_diagram("AgentDiagram")
        if agent_diagram is not None and agent_diagram.model:
            agent_diagram_dict = agent_diagram.model_dump()
            agent_model = _convert_diagram(agent_diagram, "AgentDiagram", issues, reads,
                                           lambda: process_agent_diagram(agent_diagram_dict))
            if agent_model is not None:
                project_settings = project.settings if isinstance(project.settings, dict) else {}
                project_config = project_settings.get("config") if isinstance(project_settings, dict) else None
                project_agent_config = (
                    project_config.get("agentConfig")
                    if isinstance(project_config, dict) else None
                )
                agent_config = (
                    agent_diagram_dict.get("config")
                    or agent_diagram.config
                    or project_agent_config
                    or project_config
                )

    return gui_model, agent_model, agent_config, None


def _assemble_object_model(
    project: ProjectInput, domain_model: Any, issues: Optional[list[dict[str, str]]] = None,
    reads: Optional[list] = None,
) -> Optional[Any]:
    """Process the active ObjectDiagram into an ObjectModel.

    Object instances need the DomainModel to resolve their classifiers,
    so this is called after the class diagram is built.
    """
    object_diagram = project.get_active_diagram("ObjectDiagram")
    if object_diagram is None or not getattr(object_diagram, "model", None):
        return None
    return _convert_diagram(object_diagram, "ObjectDiagram", issues, reads,
                            lambda: process_object_diagram(object_diagram.model_dump(), domain_model))


def _assemble_bpmn_model(project: ProjectInput, issues: Optional[list[dict[str, str]]] = None,
                         reads: Optional[list] = None) -> Optional[Any]:
    """Process the active BPMN diagram into a ``BPMNModel`` (best-effort)."""
    diagram = project.get_active_diagram("BPMN")
    if diagram is None or not getattr(diagram, "model", None):
        return None
    return _convert_diagram(diagram, "BPMN", issues, reads, lambda: process_bpmn_diagram(diagram.model_dump()))


def _assemble_nn_model(project: ProjectInput, issues: Optional[list[dict[str, str]]] = None,
                         reads: Optional[list] = None) -> Optional[Any]:
    """Process the active NNDiagram into a BUML NN model (best-effort)."""
    diagram = project.get_active_diagram("NNDiagram")
    if diagram is None or not getattr(diagram, "model", None):
        return None
    return _convert_diagram(diagram, "NNDiagram", issues, reads, lambda: process_nn_diagram(diagram.model_dump()))


def _assemble_state_machines(project: ProjectInput, issues: Optional[list[dict[str, str]]] = None,
                         reads: Optional[list] = None) -> List[Any]:
    """Process every StateMachineDiagram in the project.

    Unlike the other single-active-diagram types, state machines are
    collected as a list because a project can legitimately declare
    several independent behavioural specs (one per entity).
    """
    diagrams = _collect_diagrams_of_type(project, "StateMachineDiagram")
    results: List[Any] = []
    for diagram in diagrams:
        if not getattr(diagram, "model", None):
            continue
        sm = _convert_diagram(diagram, "StateMachineDiagram", issues, reads,
                              lambda: process_state_machine(diagram.model_dump()))
        if sm is not None:
            results.append(sm)
    return results


def _assemble_quantum_circuit(project: ProjectInput, issues: Optional[list[dict[str, str]]] = None,
                         reads: Optional[list] = None) -> Optional[Any]:
    """Process the active QuantumCircuitDiagram into a QuantumCircuit."""
    diagram = project.get_active_diagram("QuantumCircuitDiagram")
    if diagram is None or not getattr(diagram, "model", None):
        return None
    return _convert_diagram(diagram, "QuantumCircuitDiagram", issues, reads,
                            lambda: process_quantum_diagram(diagram.model_dump()))


def _collect_diagrams_of_type(
    project: ProjectInput, diagram_type: str
) -> List[DiagramInput]:
    """Return every DiagramInput of a given type in the project, preferring
    the active-first ordering so the primary diagram dominates the prompt.

    ``ProjectInput.diagrams`` is a ``Dict[str, List[DiagramInput]]`` after
    the backward-compatibility model validator runs, so we can iterate it
    directly. Falls back to the active-only diagram when the dict shape
    isn't what we expect (defensive — shouldn't happen in practice).
    """
    diagrams_by_type = getattr(project, "diagrams", None)
    if not isinstance(diagrams_by_type, dict):
        active = project.get_active_diagram(diagram_type)
        return [active] if active is not None else []

    entries = diagrams_by_type.get(diagram_type) or []
    if not entries:
        return []

    active_idx = 0
    indices = getattr(project, "currentDiagramIndices", None)
    if isinstance(indices, dict):
        maybe_idx = indices.get(diagram_type)
        if isinstance(maybe_idx, int) and 0 <= maybe_idx < len(entries):
            active_idx = maybe_idx

    ordered = [entries[active_idx]] + [
        d for i, d in enumerate(entries) if i != active_idx
    ]
    return ordered


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _element_ids(diagram: DiagramInput) -> set:
    """The ids of a class diagram's classes and their attribute and method rows."""
    nodes = (diagram.model or {}).get("nodes") if isinstance(diagram.model, dict) else None
    ids = set()
    for node in nodes if isinstance(nodes, list) else ():
        if not isinstance(node, dict):
            continue
        data = node.get("data") if isinstance(node.get("data"), dict) else {}
        rows = [*(data.get("attributes") or []), *(data.get("methods") or [])]
        ids.update(item.get("id") for item in (node, *rows) if isinstance(item, dict) and item.get("id"))
    return ids


def _strings(value) -> set:
    """Every string value in a JSON document."""
    found, pending = set(), [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            found.add(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return found


def _bound_to_another_class_diagram(project: ProjectInput, gui: DiagramInput, class_diagram: DiagramInput) -> bool:
    """Whether a GUI that names no class diagram binds its screens, by element id, only to class
    diagrams other than ``class_diagram``: the editor binds a GUI to the diagram it was drawn on."""
    if (gui.references or {}).get("ClassDiagram"):
        return False
    others = set().union(*(_element_ids(d) for d in project.diagrams.get("ClassDiagram", [])
                           if d is not class_diagram))
    bound = _strings(gui.model)
    return bool(bound & others) and not bound & _element_ids(class_diagram)


def _pick_class_diagram(project: ProjectInput) -> Optional[DiagramInput]:
    """Resolve the ClassDiagram to use as the domain input.

    Preference order:
      1. The ClassDiagram referenced by the active GUINoCodeDiagram (if any).
      2. The active ClassDiagram.
    """
    gui = project.get_active_diagram("GUINoCodeDiagram")
    if gui is not None:
        referenced = project.get_referenced_diagram(gui, "ClassDiagram")
        if referenced is not None:
            return referenced
    return project.get_active_diagram("ClassDiagram")


def generation_class_diagram(project: ProjectInput, updated_export: Optional[dict] = None) -> Optional[dict]:
    """The class diagram (JSON) a run generated from: the model-synced export when the
    run added classes, else the request's own diagram, exactly as sent."""
    if updated_export:
        project = ProjectInput.model_validate(updated_export)
    diagram = _pick_class_diagram(project)
    return diagram.model_dump(mode="json") if diagram is not None else None


def class_diagram_model(diagram: dict) -> Any:
    """The domain model of a diagram from :func:`generation_class_diagram`, converted as a run converts it."""
    return process_class_diagram(DiagramInput.model_validate(diagram).model_dump())
