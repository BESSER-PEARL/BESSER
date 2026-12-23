"""
Project conversion from JSON to BUML format.

Processes ALL diagrams of each type (up to 5 per type) in a project,
not just the active one.
"""

import logging
import re
from typing import Optional

from . import (
    process_class_diagram,
    process_bpmn_diagram,
    process_object_diagram,
    process_agent_diagram,
    process_state_machine,
    process_component_diagram,
    process_deployment_diagram,
)
from .a2a_tags import annotate_agent_with_a2a
from .kg_diagram_processor import process_kg_diagram
from .method_nn_linker import link_method_neural_networks
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.structural.structural import Metadata
from besser.BUML.metamodel.uml_component import ComponentModel
from besser.BUML.metamodel.uml_deployment import DeploymentModel
from besser.BUML.metamodel.bpmn import AgenticTask, BPMNModel
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)

logger = logging.getLogger(__name__)


def _validate_cross_diagram_references(
    *,
    component_models: Optional[list] = None,
    deployment_models: Optional[list] = None,
    class_models: Optional[list] = None,
    bpmn_models: Optional[list] = None,
    diagram_index: Optional[dict] = None,
) -> dict:
    """Validate cross-diagram references at the project level.

    Promotes the in-diagram ``validate()`` warnings to errors when the
    referenced peer diagram is loaded in the same project. The per-diagram ``validate()`` itself
    is unchanged — cross-diagram refs still surface there as warnings.
    This helper *adds* errors when peers are present and refs dangle.

    Args:
        component_models: Component diagrams in this project (any
            number; the union of their Component IDs resolves
            Artifact.manifests).
        deployment_models: Deployment diagrams in this project.
        class_models: Structural class diagrams built by
            ``process_class_diagram`` (they carry ``_wme_class_index``).
        bpmn_models: BPMN diagrams in this project. Their agentic tasks'
            ``agent_diagram_ref`` resolves against ``diagram_index``.
        diagram_index: ``{WME ProjectDiagram UUID -> built model}`` for the
            whole project (BPMN + Agent diagrams). Used to resolve the
            diagram-grained refs ``Component.process_model_refs``
            (-> BPMNModel) and ``AgenticTask.agent_diagram_ref`` (-> Agent).

    Returns:
        ``{"errors": list[str], "warnings": list[str]}``.
    """
    errors: list = []
    warnings: list = []
    component_models = component_models or []
    deployment_models = deployment_models or []
    class_models = class_models or []
    bpmn_models = bpmn_models or []
    diagram_index = diagram_index or {}

    # Artifact.manifests -> Component.id (via Component.layout["id"]).
    if component_models and deployment_models:
        component_ids = {
            (c.layout or {}).get("id")
            for cm in component_models
            for c in cm.all_components()
            if (c.layout or {}).get("id") is not None
        }
        for dm in deployment_models:
            for artifact in dm.all_artifacts():
                for cid in artifact.manifests:
                    if cid not in component_ids:
                        errors.append(
                            f"Artifact '{artifact.name}' manifests "
                            f"unknown Component id '{cid}'."
                        )

    # Component.realizes -> Class WME id. Resolve against the
    # WME element-id side-map the class processor stashes on each DomainModel
    # (structural Class has no `layout`). Id-keyed, so duplicate Class names
    # in different diagrams never alias.
    if component_models and class_models:
        class_ids = {wid for cm in class_models for wid in cm._wme_class_index}
        for cm in component_models:
            for component in cm.all_components():
                for class_id in component.realizes:
                    if class_id not in class_ids:
                        errors.append(
                            f"Component '{component.name}' realizes "
                            f"unknown Class id '{class_id}'."
                        )

    # Component.process_model_refs -> BPMN diagram id(s). The ref is a
    # whole-diagram id (not an element id), resolved via diagram_index to the
    # BPMNModel built from that diagram. Only checked when the project carries
    # diagrams (diagram_index non-empty).
    if component_models and diagram_index:
        for cm in component_models:
            for component in cm.all_components():
                for ref in component.process_model_refs:
                    if not isinstance(diagram_index.get(ref), BPMNModel):
                        errors.append(
                            f"Component '{component.name}' processModelRefs "
                            f"unknown BPMN diagram id '{ref}'."
                        )

    # AgenticTask.agent_diagram_ref -> Agent diagram id, resolved via
    # diagram_index to the Agent built from that diagram (sub-processes included).
    if bpmn_models and diagram_index:
        for bm in bpmn_models:
            for node in bm.all_flow_nodes():
                if not isinstance(node, AgenticTask) or not node.agent_diagram_ref:
                    continue
                if not isinstance(diagram_index.get(node.agent_diagram_ref), Agent):
                    errors.append(
                        f"Agentic task '{node.name}' agentDiagramRef "
                        f"unknown Agent diagram id '{node.agent_diagram_ref}'."
                    )

    return {"errors": errors, "warnings": warnings}


def _is_valid_diagram(diag, diagram_type):
    """Check whether a single diagram has meaningful content worth processing.

    Returns True if the diagram contains elements/pages/cols depending on its type.
    """
    if diag is None or not hasattr(diag, "model") or not diag.model:
        return False

    model = diag.model
    data = model if isinstance(model, dict) else vars(model) if hasattr(model, "__dict__") else {}

    if diagram_type == "GUINoCodeDiagram":
        pages = data.get("pages") if isinstance(data, dict) else getattr(model, "pages", None)
        return bool(pages)

    if diagram_type == "QuantumCircuitDiagram":
        cols = data.get("cols") if isinstance(data, dict) else getattr(model, "cols", None)
        return cols is not None  # Empty list is valid

    if diagram_type == "KnowledgeGraphDiagram":
        # An empty graph is skipped like any other empty diagram. ``empty_model``
        # gives every project a ``nodes: []`` KG slot, so accepting the empty
        # list turned each class-only project into [DomainModel, KnowledgeGraph]
        # on its way back in, and its export gained a KNOWLEDGE_GRAPH section.
        nodes = data.get("nodes") if isinstance(data, dict) else getattr(model, "nodes", None)
        return bool(nodes)

    # Standard element-based diagrams accept the v4 ``nodes`` shape. The
    # editor migrator at ``packages/library/lib/utils/versionConverter.ts``
    # is the only place v3 is converted to v4 in the system; the backend
    # never sees v3.
    if isinstance(data, dict):
        nodes = data.get("nodes")
    else:
        nodes = getattr(model, "nodes", None)
    if nodes:
        return True

    # An agent diagram may hold only off-canvas ``components`` (intents,
    # LLMs, RAG databases, ...) and no canvas nodes yet; it is still a model.
    if diagram_type == "AgentDiagram":
        components = data.get("components") if isinstance(data, dict) else getattr(model, "components", None)
        return bool(components)
    return False


def _collect_valid_diagrams(project):
    """Return a dict mapping each diagram type to a list of valid DiagramInput objects.

    Iterates through ALL diagrams in the project's arrays, filtering out empty ones.
    """
    diagram_types = [
        "ClassDiagram",
        "ObjectDiagram",
        "StateMachineDiagram",
        "AgentDiagram",
        "GUINoCodeDiagram",
        "QuantumCircuitDiagram",
        "KnowledgeGraphDiagram",
        "UserDiagram",
        "NNDiagram",
        "BPMN",
        "ComponentDiagram",
        "DeploymentDiagram",
    ]

    result = {}
    for dtype in diagram_types:
        all_diags = project.diagrams.get(dtype, [])
        valid = [d for d in all_diags if _is_valid_diagram(d, dtype)]
        result[dtype] = valid

    return result


def json_to_buml_project(project):
    """
    Generates a B-UML Project instance from a Pydantic Project object.

    Processes ALL diagrams of each type (not just the active one), so that
    every model is included in the resulting Project.
    """
    # The editor allows any project name; the B-UML name must be an identifier.
    name = re.sub(r"\W", "_", project.name) if project.name else project.name
    description = project.description or ""

    # Collect all valid diagrams, grouped by type
    diagrams = _collect_valid_diagrams(project)

    model_list = []
    # Diagram-grained reference index: WME ProjectDiagram UUID ->
    # built model. Populated for BPMN + Agent diagrams as they are processed;
    # consumed by the cross-diagram resolver for process_model_refs / agent_diagram_ref.
    diagram_index: dict = {}
    # id(model) -> (diagram model type, WME diagram id, title); project_to_code
    # writes them so a .py import keeps the ids cross-diagram refs point at.
    diagram_ids: dict = {}
    # id(object model) -> the editor ``references`` it was resolved with.
    diagram_references: dict = {}

    def _remember(model, diagram_type: str, diag) -> None:
        if getattr(diag, "id", None):
            diagram_ids[id(model)] = (diagram_type, diag.id, getattr(diag, "title", None))
    # ── ClassDiagram caching ──────────────────────────────────────────
    # Cache processed ClassDiagrams by ID so we never process the same one twice
    # (e.g. when an ObjectDiagram and a GUINoCodeDiagram both reference it).
    processed_class_diagrams = {}  # diagram ID → BUML DomainModel

    def _get_or_process_class_diagram(class_diag):
        """Process a ClassDiagram to BUML, caching by diagram ID."""
        diag_id = class_diag.id if class_diag.id else id(class_diag)
        if diag_id not in processed_class_diagrams:
            processed_class_diagrams[diag_id] = process_class_diagram(class_diag.model_dump())
            _remember(processed_class_diagrams[diag_id], "ClassDiagram", class_diag)
        return processed_class_diagrams[diag_id]

    # ── Process ALL ClassDiagrams first ───────────────────────────────
    for class_diag in diagrams.get("ClassDiagram", []):
        domain_model = _get_or_process_class_diagram(class_diag)
        model_list.append(domain_model)

    # ── Process ALL ObjectDiagrams ────────────────────────────────────
    # Each ObjectDiagram can reference its own ClassDiagram via per-diagram references.
    for obj_diag in diagrams.get("ObjectDiagram", []):
        obj_class_diag = None
        if hasattr(project, "get_referenced_diagram"):
            obj_class_diag = project.get_referenced_diagram(obj_diag, "ClassDiagram")
        # Fallback: use the first valid ClassDiagram in the project
        if not obj_class_diag and diagrams.get("ClassDiagram"):
            obj_class_diag = diagrams["ClassDiagram"][0]
        if obj_class_diag:
            obj_domain_model = _get_or_process_class_diagram(obj_class_diag)
            obj_json = obj_diag.model_dump()
            # Stored object diagrams carry no reference data (the migration
            # drops develop's embedded copy): resolve ``classId`` against the
            # referenced class diagram so it wins over a missing/stale className.
            if not obj_json["model"].get("referenceDiagramData"):
                obj_json["model"]["referenceDiagramData"] = obj_class_diag.model_dump()["model"]
            object_model = process_object_diagram(obj_json, obj_domain_model)
            model_list.append(object_model)
            _remember(object_model, "ObjectDiagram", obj_diag)
            if obj_class_diag.id:
                diagram_references[id(object_model)] = {"ClassDiagram": obj_class_diag.id}
        else:
            logger.warning(
                "ObjectDiagram '%s' skipped: no ClassDiagram reference found.",
                getattr(obj_diag, "title", "unknown"),
            )

    # ── Process ALL UserDiagrams ──────────────────────────────────────
    # User diagrams behave like object diagrams but always use the dedicated
    # user reference domain model so they resolve classes even when the
    # project does not include the corresponding class diagram.
    # Imported here: that module imports the converters.
    from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import (
        reinject_hidden_containers,
    )

    for user_diag in diagrams.get("UserDiagram", []):
        user_model = process_object_diagram(
            reinject_hidden_containers(user_diag.model_dump()), user_reference_domain_model
        )
        model_list.append(user_model)
        _remember(user_model, "UserDiagram", user_diag)

    # ── Process ALL AgentDiagrams ─────────────────────────────────────
    for agent_diag in diagrams.get("AgentDiagram", []):
        agent_json = agent_diag.model_dump()
        # An export keeps a transition the agent could not run, with a logged warning.
        agent_model = process_agent_diagram(agent_json, warnings=[])
        annotate_agent_with_a2a(agent_model, agent_json)
        model_list.append(agent_model)
        _remember(agent_model, "AgentDiagram", agent_diag)
        # Index by diagram UUID so an agentic task's agent_diagram_ref resolves.
        if getattr(agent_diag, "id", None):
            diagram_index[agent_diag.id] = agent_model

    # ── Process ALL GUINoCodeDiagrams ─────────────────────────────────
    # Each GUINoCodeDiagram can reference its own ClassDiagram.
    from .gui_diagram_processor import process_gui_diagram

    for gui_diag in diagrams.get("GUINoCodeDiagram", []):
        gui_ref_class = None
        if hasattr(project, "get_referenced_diagram"):
            gui_ref_class = project.get_referenced_diagram(gui_diag, "ClassDiagram")
        if not gui_ref_class and diagrams.get("ClassDiagram"):
            gui_ref_class = diagrams["ClassDiagram"][0]

        if gui_ref_class:
            gui_domain_model = _get_or_process_class_diagram(gui_ref_class)

            class_diagram_json = gui_ref_class.model_dump()
            gui_diagram_data = gui_diag.model_dump()

            # Extract the actual model data (not the whole diagram wrapper)
            if isinstance(gui_diagram_data, dict) and "model" in gui_diagram_data:
                gui_json = gui_diagram_data["model"]
            else:
                gui_json = gui_diagram_data

            # Extract class diagram model data
            if isinstance(class_diagram_json, dict) and "model" in class_diagram_json:
                class_json = class_diagram_json["model"]
            else:
                class_json = class_diagram_json

            # The diagram's title names the model, as it does for every other kind.
            gui_model = process_gui_diagram(gui_json, class_json, gui_domain_model, title=gui_diag.title)
            model_list.append(gui_model)
            _remember(gui_model, "GUINoCodeDiagram", gui_diag)
        else:
            logger.warning(
                "GUINoCodeDiagram '%s' skipped: no ClassDiagram reference found.",
                getattr(gui_diag, "title", "unknown"),
            )

    # ── Process ALL QuantumCircuitDiagrams ────────────────────────────
    from .quantum_diagram_processor import process_quantum_diagram

    for quantum_diag in diagrams.get("QuantumCircuitDiagram", []):
        quantum_model = process_quantum_diagram(quantum_diag.model_dump())
        model_list.append(quantum_model)
        _remember(quantum_model, "QuantumCircuitDiagram", quantum_diag)

    # The user-facing title of each NN and KG diagram, by id(model): those
    # metamodels store only a sanitized name, so project_to_code writes this
    # title into the section banner for project_to_json to read back.
    diagram_titles: dict = {}

    # ── Process ALL KnowledgeGraphDiagrams ────────────────────────────
    for kg_diag in diagrams.get("KnowledgeGraphDiagram", []):
        # Errors propagate, as they do for every other diagram type above and
        # below. Logging a warning and carrying on produced an export that was
        # silently missing the user's knowledge graph, and the only sign of it
        # was a line in the server log the user never sees.
        kg_model = process_kg_diagram(kg_diag.model_dump())
        model_list.append(kg_model)
        _remember(kg_model, "KnowledgeGraphDiagram", kg_diag)
        if kg_diag.title:
            diagram_titles[id(kg_model)] = kg_diag.title

    # ── Process ALL StateMachineDiagrams ──────────────────────────────
    for sm_diag in diagrams.get("StateMachineDiagram", []):
        sm_model = process_state_machine(sm_diag.model_dump())
        model_list.append(sm_model)
        _remember(sm_model, "StateMachineDiagram", sm_diag)


    # ── Process ALL NNDiagrams ────────────────────────────────────────
    from .nn_diagram_processor import process_nn_diagram

    processed_nn_models = {}  # diagram ID -> NN, reused to link methods
    for nn_diag in diagrams.get("NNDiagram", []):
        nn_model = process_nn_diagram(nn_diag.model_dump())
        model_list.append(nn_model)
        _remember(nn_model, "NNDiagram", nn_diag)
        processed_nn_models[nn_diag.id or id(nn_diag)] = nn_model
        if nn_diag.title:
            diagram_titles[id(nn_model)] = nn_diag.title

    # Methods implemented by a neural network point at the NN models above.
    for cd_model in processed_class_diagrams.values():
        link_method_neural_networks(cd_model, diagrams.get("NNDiagram", []), processed_nn_models)

    # ── Process ALL BPMNDiagrams ──────────────────────────────────────
    for bpmn_diag in diagrams.get("BPMN", []):
        bpmn_model = process_bpmn_diagram(bpmn_diag.model_dump())
        model_list.append(bpmn_model)
        _remember(bpmn_model, "BPMNDiagram", bpmn_diag)
        if bpmn_diag.id:
            diagram_index[bpmn_diag.id] = bpmn_model

    # ── Process ALL ComponentDiagrams ────────────────────────────────
    for comp_diag in diagrams.get("ComponentDiagram", []):
        comp_model = process_component_diagram(comp_diag.model_dump())
        model_list.append(comp_model)
        _remember(comp_model, "ComponentDiagram", comp_diag)

    # ── Process ALL DeploymentDiagrams ───────────────────────────────
    for dep_diag in diagrams.get("DeploymentDiagram", []):
        dep_model = process_deployment_diagram(dep_diag.model_dump())
        model_list.append(dep_model)
        _remember(dep_model, "DeploymentDiagram", dep_diag)

    # Ensure ALL processed ClassDiagrams are in model_list.
    # Object/GUI diagrams may reference ClassDiagrams that were not in the
    # project's own ClassDiagram array (edge case with per-diagram references).
    for cd_model in processed_class_diagrams.values():
        if cd_model not in model_list:
            model_list.append(cd_model)

    metadata = Metadata(description=description)

    project_instance = Project(
        name=name,
        models=model_list,
        owner=project.owner or "",
        metadata=metadata
    )

    # Attach the titles as an attribute on the project so project_to_code
    # can read them without changing this function's return type (the
    # public API stays a single Project instance).
    project_instance._diagram_titles = diagram_titles
    if name != project.name:
        project_instance._display_name = project.name
    project_instance._diagram_ids = diagram_ids
    project_instance._diagram_references = diagram_references

    # Project-level cross-diagram-reference promotion.
    # Classify the already-built models and promote dangling cross-refs
    # from per-diagram warnings to project-level errors. Result is
    # stashed on the project so a future /validate-project endpoint can
    # aggregate it with per-diagram validate() output.
    cross_component_models = [m for m in model_list if isinstance(m, ComponentModel)]
    cross_deployment_models = [m for m in model_list if isinstance(m, DeploymentModel)]
    cross_bpmn_models = [m for m in model_list if isinstance(m, BPMNModel)]
    project_instance._cross_diagram_errors = _validate_cross_diagram_references(
        component_models=cross_component_models,
        deployment_models=cross_deployment_models,
        class_models=list(processed_class_diagrams.values()),
        bpmn_models=cross_bpmn_models,
        diagram_index=diagram_index,
    )
    # Expose the diagram index so a future generator / validate-project consumer
    # can dereference process_model_refs / agent_diagram_ref.
    project_instance._diagram_index = diagram_index

    return project_instance
