"""Tests for the Component diagram converters (v4 ``{nodes, edges}`` wire shape).

Covers:
  * JSON -> ``ComponentModel`` (``process_component_diagram``).
  * ``ComponentModel`` -> JSON (``component_object_to_json``).
  * Round-trip identity for the load-bearing fields (ids, types, parents,
    stereotypes-after-token-resolution, agentic-edge dispatch).
  * Stereotype helpers: empty-stereotype guard, consumed-default tokens,
    typed-slot resolution, agentic dependency stereotypes.
  * Multiplicity is exercised in the Deployment tests.
"""

import pathlib

import pytest

from besser.BUML.metamodel.uml_component import (
    AgentCategory,
    AgenticComponent,
    AgenticComponentModel,
    AgenticEdge,
    AgenticEdgeKind,
    Component,
    ComponentDependency,
    ComponentModel,
    Database,
    Interface,
    InterfaceProvided,
    InterfaceRequired,
    LLM,
    Locality,
    RAG,
    Skill,
    Subsystem,
    Tool,
)
from besser.utilities.buml_code_builder.component_model_builder import (
    component_model_to_code,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.component_diagram_converter import (
    component_buml_to_json,
    component_object_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
    project_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.component_diagram_processor import (
    process_component_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.stereotype_tokens import (
    apply_component_stereotype_tokens,
    format_component_stereotype,
    tokenise,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)


# ---------------------------------------------------------------------------
# v4 fixture builders
# ---------------------------------------------------------------------------

def _node(node_id, node_type, x, y, width, height, data, parent=None):
    node = {
        "id": node_id, "type": node_type,
        "position": {"x": x, "y": y},
        "width": width, "height": height,
        "measured": {"width": width, "height": height},
        "data": data,
    }
    if parent is not None:
        node["parentId"] = parent
    return node


def _edge(edge_id, edge_type, source, target, points, stereotype=None,
          source_handle="right", target_handle="left"):
    data = {"name": "", "label": "", "points": points, "isManuallyLayouted": False}
    if stereotype is not None:
        data["stereotype"] = stereotype
    return {
        "id": edge_id, "source": source, "target": target, "type": edge_type,
        "sourceHandle": source_handle, "targetHandle": target_handle, "data": data,
    }


def _diagram(title, nodes, edges):
    return {
        "title": title,
        "model": {
            "version": "4.0.0", "type": "ComponentDiagram", "title": title,
            "nodes": nodes, "edges": edges,
            "interactive": {"elements": {}, "relationships": {}},
            "assessments": {},
        },
    }


def _nodes_by_id(payload):
    return {n["id"]: n for n in payload["nodes"]}


def _edges_by_id(payload):
    return {e["id"]: e for e in payload["edges"]}


def _data_of(payload, item_id):
    """The ``data`` of the node or edge ``item_id`` of a v4 payload."""
    return {**_nodes_by_id(payload), **_edges_by_id(payload)}[item_id]["data"]


# ---------------------------------------------------------------------------
# Fixtures (mirror the editor's real Component-diagram export and a
# hand-built agentic diagram)
# ---------------------------------------------------------------------------

@pytest.fixture
def real_component_diagram():
    """A plain UML Component diagram (bare Components carry an empty stereotype)."""
    return _diagram(
        "Component Diagram",
        [
            _node("c1", "component", -440, -240, 160, 100,
                  {"name": "Frontend", "stereotype": "", "isComponentHeaderShown": True}),
            _node("c2", "component", 90, -260, 160, 100,
                  {"name": "Backend", "stereotype": "", "isComponentHeaderShown": True}),
            _node("s1", "componentSubsystem", -350, -40, 160, 100,
                  {"name": "ServiceLayer", "stereotype": "subsystem",
                   "isComponentSubsystemHeaderShown": True}),
            _node("i1", "componentInterface", 0, -50, 20, 20, {"name": "Api"}),
        ],
        [
            _edge("r1", "ComponentDependency", "c1", "c2",
                  [{"x": -280, "y": -200}, {"x": 90, "y": -200}]),
            _edge("r2", "ComponentProvidedInterface", "c2", "i1",
                  [{"x": 170, "y": -160}, {"x": 15, "y": -30}],
                  source_handle="bottom", target_handle="right-bottom"),
        ],
    )


@pytest.fixture
def agentic_component_diagram():
    """Hand-built style: Subsystem holding two Components with a solution agent
    submitting to its supervision agent."""
    return _diagram(
        "Component Diagram",
        [
            _node("elem-consensus-group", "componentSubsystem", 100, 100, 520, 280,
                  {"name": "ConsensusGroup", "stereotype": "subsystem",
                   "isComponentSubsystemHeaderShown": True}),
            _node("elem-orchestrator-agent", "component", 40, 80, 160, 80,
                  {"name": "OrchestratorAgent", "stereotype": "solution",
                   "isComponentHeaderShown": True},
                  parent="elem-consensus-group"),
            _node("elem-worker-agent", "component", 320, 80, 160, 80,
                  {"name": "WorkerAgent", "stereotype": "supervision",
                   "isComponentHeaderShown": True},
                  parent="elem-consensus-group"),
        ],
        [
            _edge("rel-submits", "ComponentDependency",
                  "elem-orchestrator-agent", "elem-worker-agent",
                  [{"x": 300, "y": 220}, {"x": 420, "y": 220}],
                  stereotype="submits"),
        ],
    )


@pytest.fixture
def skill_component_diagram():
    """Component with `stereotype: "skill"` should promote to Skill subclass."""
    return _diagram(
        "Skill Diagram",
        [
            _node("c-skill", "component", 0, 0, 160, 80,
                  {"name": "WebSearch", "stereotype": "skill external",
                   "isComponentHeaderShown": True}),
            _node("c-tool", "component", 200, 0, 160, 80,
                  {"name": "Calculator", "stereotype": "tool",
                   "isComponentHeaderShown": True}),
        ],
        [],
    )


# ---------------------------------------------------------------------------
# JSON -> BUML
# ---------------------------------------------------------------------------

class TestProcessComponentDiagram:
    def test_base_apollon_round_trip(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        assert isinstance(model, ComponentModel)
        assert model.name == "Component Diagram"
        # 4 nodes: 3 components (Frontend, Backend, ServiceLayer-subsystem) + 1 interface
        assert len(model.components) == 3
        assert len(model.interfaces) == 1
        # Subsystem is in components since Subsystem extends Component
        subsystems = [c for c in model.components if isinstance(c, Subsystem)]
        assert len(subsystems) == 1
        assert subsystems[0].name == "ServiceLayer"
        # 2 relationships: ComponentDependency, InterfaceProvided
        assert len(model.relationships) == 2

    def test_layout_preserved(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        for component in model.components:
            assert component.layout is not None
            assert "id" in component.layout
            assert "bounds" in component.layout

    def test_layout_bounds_are_absolute(self, agentic_component_diagram):
        """A child's parent-relative v4 position is stashed as absolute bounds."""
        model = process_component_diagram(agentic_component_diagram)
        orchestrator = next(c for c in model.components if c.name == "OrchestratorAgent")
        assert orchestrator.layout["parentId"] == "elem-consensus-group"
        assert orchestrator.layout["bounds"] == {"x": 140, "y": 180, "width": 160, "height": 80}

    def test_agentic_edge_role_and_kind(self, agentic_component_diagram):
        model = process_component_diagram(agentic_component_diagram)
        # An agentic diagram yields an AgenticComponentModel.
        assert isinstance(model, AgenticComponentModel)
        # OrchestratorAgent has agent_category=SOLUTION
        agents = [c for c in model.components
                  if isinstance(c, AgenticComponent)
                  and c.agent_category is AgentCategory.SOLUTION]
        assert len(agents) == 1
        assert agents[0].name == "OrchestratorAgent"
        # One typed SUBMITS edge
        edges = [r for r in model.relationships if isinstance(r, AgenticEdge)]
        assert len(edges) == 1
        edge = edges[0]
        assert edge.kind is AgenticEdgeKind.SUBMITS

    def test_subsystem_children(self, agentic_component_diagram):
        model = process_component_diagram(agentic_component_diagram)
        subsystems = [c for c in model.components if isinstance(c, Subsystem)]
        assert len(subsystems) == 1
        assert len(subsystems[0].children) == 2
        for child in subsystems[0].children:
            assert child.parent is subsystems[0]

    def test_subtype_promotion(self, skill_component_diagram):
        model = process_component_diagram(skill_component_diagram)
        skills = [c for c in model.components if isinstance(c, Skill)]
        tools = [c for c in model.components if isinstance(c, Tool)]
        assert len(skills) == 1
        assert skills[0].name == "WebSearch"
        # The Skill should also have locality=EXTERNAL from the "skill external" stereotype.
        assert skills[0].locality is Locality.EXTERNAL
        assert len(tools) == 1
        assert tools[0].name == "Calculator"

    def test_missing_model_raises(self):
        with pytest.raises(ConversionError):
            process_component_diagram({"title": "x"})


# ---------------------------------------------------------------------------
# BUML -> JSON
# ---------------------------------------------------------------------------

class TestComponentObjectToJson:
    def test_envelope_shape(self):
        model = ComponentModel(name="Empty")
        out = component_object_to_json(model)
        assert out["type"] == "ComponentDiagram"
        assert out["version"] == "4.0.0"
        assert out["title"] == "Empty"
        assert "size" in out
        assert out["nodes"] == []
        assert out["edges"] == []
        assert out["interactive"] == {"elements": {}, "relationships": {}}
        assert out["assessments"] == {}

    def test_emits_component_with_typed_stereotype(self):
        component = AgenticComponent(
            name="Agent",
            agent_category=AgentCategory.SOLUTION,
            locality=Locality.EXTERNAL,
        )
        model = AgenticComponentModel(name="m", components={component})
        out = component_object_to_json(model)
        # Find the emitted component node.
        entries = [n for n in out["nodes"] if n["type"] == "component"]
        assert len(entries) == 1
        stereotype = entries[0]["data"].get("stereotype", "")
        # "solution external" — agent_category first, locality second.
        assert "solution" in stereotype.split()
        assert "external" in stereotype.split()

    def test_collaboration_emits_one_dependency_with_its_stereotypes(self):
        a = AgenticComponent("A")
        b = AgenticComponent("B")
        edge = AgenticEdge(a, b, AgenticEdgeKind.COLLABORATES, stereotypes=["review"])
        model = AgenticComponentModel("m", components={a, b}, relationships={edge})
        entry, = component_object_to_json(model)["edges"]
        assert entry["type"] == "ComponentDependency"
        assert entry["data"]["stereotype"] == "collaborates review"
        assert "interfaceBinding" not in entry["data"]

    def test_model_without_layout_gets_non_overlapping_positions(self):
        """A model built in Python has no editor layout: children are placed
        inside their Subsystem and no two siblings overlap."""
        child_a = Component(name="A")
        child_b = Component(name="B")
        group = Subsystem(name="Group")
        group.add_child(child_a)
        group.add_child(child_b)
        loose = Component(name="Loose")
        model = ComponentModel(name="m", components={group, child_a, child_b, loose})
        out = component_object_to_json(model)
        nodes = {n["data"]["name"]: n for n in out["nodes"]}
        group_node = nodes["Group"]

        # Parents precede their children (React Flow requirement).
        order = [n["data"]["name"] for n in out["nodes"]]
        assert order.index("Group") < order.index("A")
        assert order.index("Group") < order.index("B")

        for name in ("A", "B"):
            child = nodes[name]
            assert child["parentId"] == group_node["id"]
            # Parent-relative position fully inside the parent.
            assert child["position"]["x"] >= 0 and child["position"]["y"] >= 0
            assert child["position"]["x"] + child["width"] <= group_node["width"]
            assert child["position"]["y"] + child["height"] <= group_node["height"]

        def overlaps(n1, n2):
            (x1, y1), (x2, y2) = (n1["position"]["x"], n1["position"]["y"]), (n2["position"]["x"], n2["position"]["y"])
            return x1 < x2 + n2["width"] and x2 < x1 + n1["width"] and y1 < y2 + n2["height"] and y2 < y1 + n1["height"]

        assert not overlaps(nodes["A"], nodes["B"])
        assert not overlaps(group_node, nodes["Loose"])


# ---------------------------------------------------------------------------
# Round-trip identity
# ---------------------------------------------------------------------------

class TestRoundTrip:
    @pytest.mark.parametrize(("kind", "provider_type"), [
        (AgenticEdgeKind.KNOWS, Skill),
        (AgenticEdgeKind.USES, Component),
    ])
    def test_explicit_binding_survives_json_and_python_round_trip(self, kind, provider_type):
        agent, provider = AgenticComponent("Agent"), provider_type("Provider")
        required, provided, other = Interface("Required"), Interface("Provided"), Interface("Other")
        edge = AgenticEdge(agent, provider, kind, interface_binding=(required, provided))
        model = AgenticComponentModel(
            "m", components={agent, provider}, interfaces={required, provided, other},
            relationships={
                InterfaceRequired(agent, required), InterfaceProvided(provider, provided),
                InterfaceProvided(provider, other), edge,
            },
        )

        wire = component_object_to_json(model)
        interfaces = {node["data"]["name"]: node["id"] for node in wire["nodes"]}
        dependency, = (edge for edge in wire["edges"] if edge["type"] == "ComponentDependency")
        assert dependency["data"]["stereotype"] == kind.value
        assert dependency["data"]["interfaceBinding"] == {
            "required": interfaces["Required"], "provided": interfaces["Provided"],
        }

        rebuilt = process_component_diagram({"title": "m", "model": wire})
        rebuilt_edge, = rebuilt.agentic_edges()
        assert rebuilt_edge.kind is kind
        assert rebuilt_edge.source.agent_category is AgentCategory.NONE
        assert tuple(interface.name for interface in rebuilt_edge.interface_binding) == ("Required", "Provided")
        assert rebuilt.validate()["success"]
        assert component_buml_to_json(component_model_to_code(rebuilt)) == wire

    def test_second_same_named_interface_keeps_original_binding_through_export(self):
        agent = AgenticComponent("Consumer")
        provider = Subsystem("Service")
        old, new = Interface("API", layout={"id": "old"}), Interface("API", layout={"id": "new"})
        edge = AgenticEdge(agent, provider, AgenticEdgeKind.USES, layout={"id": "uses-service"})
        model = AgenticComponentModel("m", components={agent, provider}, interfaces={old},
                                      relationships={edge, InterfaceProvided(provider, old)})
        model.add_provided_interface(provider, new)

        wire = component_buml_to_json(component_model_to_code(model))
        assert _data_of(wire, "uses-service")["interfaceBinding"] == {"required": "old", "provided": "old"}
        rebuilt = process_component_diagram({"model": wire})
        assert rebuilt.validate()["success"]
        binding, = rebuilt.agentic_edges()
        required, provided = rebuilt.resolve_interface_binding(binding)
        assert required is provided
        assert provided.layout["id"] == "old"

    @pytest.mark.parametrize("model_type", [ComponentModel, AgenticComponentModel])
    def test_validation_and_exports_reject_ambiguous_capability(self, model_type):
        agent, tool = AgenticComponent("Caller"), Tool("Service")
        first, second = Interface("Lookup"), Interface("Update")
        model = model_type(
            "Service model", components={agent, tool}, interfaces={first, second},
            relationships={AgenticEdge(agent, tool, AgenticEdgeKind.USES),
                           InterfaceProvided(tool, first), InterfaceProvided(tool, second)},
        )
        with pytest.raises(ValueError, match="explicit interface binding"):
            model.validate()
        with pytest.raises(ConversionError, match="explicit interface binding"):
            component_object_to_json(model)
        with pytest.raises(ValueError, match="explicit interface binding"):
            component_model_to_code(model)

    @pytest.mark.parametrize("model_type", [ComponentModel, AgenticComponentModel])
    def test_dangling_agentic_endpoint_cannot_be_exported(self, model_type):
        agent = AgenticComponent("Caller")
        edge = AgenticEdge(agent, Tool("Missing"), AgenticEdgeKind.USES)
        model = model_type("m", components={agent}, relationships={edge})
        with pytest.raises(ConversionError, match="Missing.*not present"):
            component_object_to_json(model)
        with pytest.raises(ValueError, match="Missing.*not present"):
            component_model_to_code(model)

    def test_dangling_typed_json_dependency_reports_its_id(self, agentic_component_diagram):
        edge = _edges_by_id(agentic_component_diagram["model"])["rel-submits"]
        edge["target"] = "missing-agent"
        with pytest.raises(ConversionError, match="rel-submits.*missing-agent"):
            process_component_diagram(agentic_component_diagram)

        edge["data"]["stereotype"] = "import"
        assert not process_component_diagram(agentic_component_diagram).relationships

    def test_missing_provision_cannot_turn_a_dependency_into_shorthand(self, real_component_diagram):
        wire = real_component_diagram["model"]
        _data_of(wire, "c1")["stereotype"] = "solution"
        _data_of(wire, "r1")["stereotype"] = "uses"
        incomplete = _edge("incomplete", "ComponentProvidedInterface", "c2", "missing", [])
        wire["edges"].append(incomplete)
        with pytest.raises(ConversionError, match="incomplete.*missing"):
            process_component_diagram(real_component_diagram)
        incomplete["source"] = "s1"
        assert process_component_diagram(real_component_diagram).validate()["success"]

    def test_plain_dependency_preserves_free_form_stereotype(self, real_component_diagram):
        data = _data_of(real_component_diagram["model"], "r1")
        data["stereotype"] = "import {permission: public}"
        model = process_component_diagram(real_component_diagram)
        assert _data_of(component_object_to_json(model), "r1")["stereotype"] == data["stereotype"]

    def test_plain_dependency_exports_its_uses_stereotype(self):
        agent = AgenticComponent("Client", agent_category=AgentCategory.SOLUTION)
        tool = Tool("Server")
        dependency = ComponentDependency(agent, tool, stereotypes=["«USES»"])
        model = ComponentModel("m", components={agent, tool}, relationships={dependency})

        wire = component_object_to_json(model)
        edge, = wire["edges"]
        assert edge["data"]["stereotype"] == "«USES»"
        rebuilt = process_component_diagram({"model": wire})
        agentic, = rebuilt.agentic_edges()
        assert agentic.kind is AgenticEdgeKind.USES
        assert rebuilt.validate()["success"]

    def test_skill_round_trips_with_an_extra_role_stereotype(self, skill_component_diagram):
        _data_of(skill_component_diagram["model"], "c-skill")["stereotype"] = "skill solution"
        model = process_component_diagram(skill_component_diagram)
        skill, = (component for component in model.components if isinstance(component, Skill))
        assert skill.stereotypes == ["solution"]
        assert _data_of(component_object_to_json(model), "c-skill")["stereotype"] == "skill solution"

    def test_json_rejects_conflicting_agent_roles(self, agentic_component_diagram):
        model = process_component_diagram(agentic_component_diagram)
        agent = next(c for c in model.components if c.name == "OrchestratorAgent")
        agent.stereotypes.append("none")
        with pytest.raises(ConversionError, match="OrchestratorAgent.*agent role"):
            component_object_to_json(model)
        _data_of(agentic_component_diagram["model"], "elem-orchestrator-agent")["stereotype"] = "none solution"
        with pytest.raises(ConversionError, match="elem-orchestrator-agent.*agent role"):
            process_component_diagram(agentic_component_diagram)

    def test_json_export_rejects_a_capability_stereotype_on_a_typed_agent(self, agentic_component_diagram):
        model = process_component_diagram(agentic_component_diagram)
        agent = next(c for c in model.components if c.name == "OrchestratorAgent")
        agent.stereotypes.append("tool")
        with pytest.raises(ConversionError, match="OrchestratorAgent.*capability subtype"):
            component_object_to_json(model)

    @pytest.mark.parametrize(("extra", "diagnostic"), [
        ("«SUPERVISES»,audited", "kind"), ("{permission: approve}", "permission"),
    ])
    def test_ambiguous_or_retired_agentic_edge_stereotypes(self, agentic_component_diagram, extra, diagnostic):
        model = process_component_diagram(agentic_component_diagram)
        edge, = model.agentic_edges()
        edge.stereotypes.append(extra)
        with pytest.raises(ConversionError, match=diagnostic):
            component_object_to_json(model)
        with pytest.raises(ValueError, match=diagnostic):
            component_model_to_code(model)

    def test_json_rejects_an_ambiguous_agentic_edge_stereotype(self, agentic_component_diagram):
        _data_of(agentic_component_diagram["model"], "rel-submits")["stereotype"] = "submits «SUPERVISES»,audited"
        with pytest.raises(ConversionError, match="rel-submits.*kind"):
            process_component_diagram(agentic_component_diagram)

    @pytest.mark.parametrize("kind", ["has", "delegates", "revises", "granted", "implements"])
    def test_retired_token_has_no_agentic_semantics(self, real_component_diagram, kind):
        _data_of(real_component_diagram["model"], "r1")["stereotype"] = kind
        model = process_component_diagram(real_component_diagram)
        dependency, = (edge for edge in model.relationships if edge.layout["id"] == "r1")
        assert type(dependency) is ComponentDependency
        assert dependency.stereotypes == [kind]

    def test_legacy_has_and_revises_load_as_their_successor_kinds(self, agentic_component_diagram):
        # The released bug_fixing template linked agents to skills with «has» and coder to reviewer with «revises».
        wire = agentic_component_diagram["model"]
        wire["nodes"].append(_node("elem-skill", "component", 700, 100, 160, 80,
                                   {"name": "Search", "stereotype": "skill", "isComponentHeaderShown": True}))
        _data_of(wire, "rel-submits")["stereotype"] = "revises"
        wire["edges"].append(_edge("rel-has", "ComponentDependency", "elem-orchestrator-agent", "elem-skill",
                                   [], stereotype="«has»"))

        model = process_component_diagram(agentic_component_diagram)
        kinds = {edge.layout["id"]: edge.kind for edge in model.agentic_edges()}
        assert kinds == {"rel-submits": AgenticEdgeKind.SUBMITS, "rel-has": AgenticEdgeKind.KNOWS}
        assert model.validate()["success"]
        out = component_object_to_json(model)
        assert _data_of(out, "rel-submits")["stereotype"] == "submits"
        assert _data_of(out, "rel-has")["stereotype"] == "knows"

    def test_legacy_revises_outside_its_successor_roles_stays_plain(self, agentic_component_diagram):
        wire = agentic_component_diagram["model"]
        _data_of(wire, "elem-worker-agent")["stereotype"] = "solution"
        _data_of(wire, "rel-submits")["stereotype"] = "revises"

        model = process_component_diagram(agentic_component_diagram)
        dependency, = model.relationships
        assert type(dependency) is ComponentDependency
        assert dependency.stereotypes == ["revises"]

    @pytest.mark.parametrize(("stereotype", "source_role", "target_role"), [
        ("submits", "solution", "supervision"),
        ("supervises", "supervision", "solution"),
        ("collaborates", "solution", "solution"),
    ])
    def test_json_drops_a_legacy_permission_suffix_like_the_editor(
        self, agentic_component_diagram, stereotype, source_role, target_role,
    ):
        # Stored diagrams from before the permission API still carry the suffix; the editor strips it.
        wire = agentic_component_diagram["model"]
        _data_of(wire, "elem-orchestrator-agent")["stereotype"] = source_role
        _data_of(wire, "elem-worker-agent")["stereotype"] = target_role
        _data_of(wire, "rel-submits")["stereotype"] = f"{stereotype} {{permission: repo:merge}}"

        model = process_component_diagram(agentic_component_diagram)
        edge, = model.agentic_edges()
        assert edge.kind is AgenticEdgeKind(stereotype)
        assert edge.stereotypes == []
        assert model.validate()["success"]
        assert "permission" not in component_model_to_code(model).lower()

    @pytest.mark.parametrize("direction", ["directed", "reciprocal"])
    def test_explicit_collaboration_direction_round_trips_in_json(self, agentic_component_diagram, direction):
        wire = agentic_component_diagram["model"]
        _data_of(wire, "elem-worker-agent")["stereotype"] = "solution"
        _data_of(wire, "rel-submits").update(stereotype="collaborates review", collaborationDirection=direction)

        model = process_component_diagram(agentic_component_diagram)
        assert model.validate()["success"]
        assert _edges_by_id(component_object_to_json(model)) == _edges_by_id(wire)

    @pytest.mark.parametrize("direction", [None, "", "DIRECTED", "bidirectional", False, []])
    def test_invalid_collaboration_direction_is_rejected(self, agentic_component_diagram, direction):
        wire = agentic_component_diagram["model"]
        _data_of(wire, "elem-worker-agent")["stereotype"] = "solution"
        _data_of(wire, "rel-submits").update(stereotype="collaborates", collaborationDirection=direction)

        with pytest.raises(ConversionError, match="rel-submits.*collaborationDirection"):
            process_component_diagram(agentic_component_diagram)

    @pytest.mark.parametrize(("edge_type", "stereotype"), [
        ("ComponentDependency", "submits"),
        ("ComponentDependency", "«use»"),
        ("ComponentProvidedInterface", "collaborates"),
    ])
    def test_collaboration_direction_is_rejected_on_other_relationships(
        self, agentic_component_diagram, edge_type, stereotype,
    ):
        edge = _edges_by_id(agentic_component_diagram["model"])["rel-submits"]
        edge["type"] = edge_type
        edge["data"].update(stereotype=stereotype, collaborationDirection="directed")

        with pytest.raises(ConversionError, match="rel-submits.*collaborationDirection.*COLLABORATES"):
            process_component_diagram(agentic_component_diagram)

    def test_legacy_reverse_collaboration_pair_loads_as_one_collaboration(self, agentic_component_diagram):
        # The pre-direction editor derived a two-way BPMN hand-off as two direction-less edges.
        wire = agentic_component_diagram["model"]
        _data_of(wire, "elem-worker-agent")["stereotype"] = "solution"
        edge = _edges_by_id(wire)["rel-submits"]
        edge["data"]["stereotype"] = "collaborates"
        wire["edges"].append({**edge, "id": "rel-reverse", "source": edge["target"], "target": edge["source"],
                              "data": dict(edge["data"])})

        model = process_component_diagram(agentic_component_diagram)
        collaboration, = model.agentic_edges()
        assert collaboration.layout["id"] == "rel-submits"
        assert collaboration.collaboration_direction is None
        assert model.validate()["success"]
        assert "AgenticEdgeKind.COLLABORATES" in component_model_to_code(model)

    def test_directed_reverse_collaboration_pair_is_still_a_duplicate(self, agentic_component_diagram):
        wire = agentic_component_diagram["model"]
        _data_of(wire, "elem-worker-agent")["stereotype"] = "solution"
        edge = _edges_by_id(wire)["rel-submits"]
        edge["data"].update(stereotype="collaborates", collaborationDirection="directed")
        wire["edges"].append({**edge, "id": "rel-reverse", "source": edge["target"], "target": edge["source"],
                              "data": dict(edge["data"])})

        model = process_component_diagram(agentic_component_diagram)
        assert len(model.agentic_edges()) == 2
        with pytest.raises(ValueError, match="Duplicate COLLABORATES"):
            component_model_to_code(model)

    @pytest.mark.parametrize("binding", [
        {"required": "i1", "provided": "missing"}, {"required": "i1", "provided": "c2"},
        {"provided": "i1"}, {"required": "i1"}, [], None,
    ])
    def test_invalid_binding_reference_is_reported(self, real_component_diagram, binding):
        wire = real_component_diagram["model"]
        _data_of(wire, "c1")["stereotype"] = "solution"
        _data_of(wire, "r1").update(stereotype="uses", interfaceBinding=binding)
        with pytest.raises(ConversionError, match="r1.*interfaceBinding"):
            process_component_diagram(real_component_diagram)

    @pytest.mark.parametrize(("stereotype", "source_role", "target_stereotype"), [
        ("knows", "solution", "skill"),
        ("uses", "solution", "tool"),
        ("submits", "solution", "supervision"),
        ("collaborates", "none", "none"),
        ("collaborates", "solution", "solution"),
        ("collaborates", "supervision", "supervision"),
    ])
    def test_dependency_stereotype_round_trips(self, agentic_component_diagram, stereotype, source_role, target_stereotype):
        wire = agentic_component_diagram["model"]
        _data_of(wire, "elem-orchestrator-agent")["stereotype"] = source_role
        _data_of(wire, "elem-worker-agent")["stereotype"] = target_stereotype
        _data_of(wire, "rel-submits")["stereotype"] = stereotype
        model = process_component_diagram(agentic_component_diagram)
        edge, = model.agentic_edges()
        assert edge.kind is AgenticEdgeKind(stereotype)
        assert model.validate()["success"]
        assert _edges_by_id(component_object_to_json(model)) == _edges_by_id(wire)
    def test_real_diagram_ids_survive(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        out = component_object_to_json(model)
        assert sorted(_nodes_by_id(out)) == sorted(_nodes_by_id(real_component_diagram["model"]))
        assert sorted(_edges_by_id(out)) == sorted(_edges_by_id(real_component_diagram["model"]))

    def test_real_diagram_types_survive(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        out = component_object_to_json(model)
        out_nodes, out_edges = _nodes_by_id(out), _edges_by_id(out)
        for node_id, original in _nodes_by_id(real_component_diagram["model"]).items():
            assert out_nodes[node_id]["type"] == original["type"]
        for edge_id, original in _edges_by_id(real_component_diagram["model"]).items():
            assert out_edges[edge_id]["type"] == original["type"]

    def test_real_diagram_parent_chains_survive(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        out_nodes = _nodes_by_id(component_object_to_json(model))
        for node_id, original in _nodes_by_id(real_component_diagram["model"]).items():
            assert out_nodes[node_id].get("parentId") == original.get("parentId")

    def test_agentic_diagram_stereotype_resolves_and_re_emits(
        self, agentic_component_diagram,
    ):
        model = process_component_diagram(agentic_component_diagram)
        out = component_object_to_json(model)
        rel = _edges_by_id(out)["rel-submits"]
        assert rel["type"] == "ComponentDependency"
        assert rel["data"]["stereotype"] == "submits"
        # The OrchestratorAgent emits with `solution`.
        orchestrator = _nodes_by_id(out)["elem-orchestrator-agent"]
        assert "solution" in orchestrator["data"]["stereotype"].split()

    def test_agentic_subsystem_children_survive(self, agentic_component_diagram):
        model = process_component_diagram(agentic_component_diagram)
        out_nodes = _nodes_by_id(component_object_to_json(model))
        # The two child components keep `parentId: "elem-consensus-group"` and
        # their parent-relative positions.
        for child_id in ("elem-orchestrator-agent", "elem-worker-agent"):
            assert out_nodes[child_id]["parentId"] == "elem-consensus-group"
        assert out_nodes["elem-orchestrator-agent"]["position"] == {"x": 40, "y": 80}

    def test_editor_default_stereotypes_survive_the_buml_file(self):
        """The editor writes «component» / «subsystem» on new elements; they must
        come back as written, not as "" (direct and through the exported .py)."""
        payload = _diagram("Defaults", [
            _node("s", "componentSubsystem", 0, 0, 400, 300,
                  {"name": "Core", "stereotype": "subsystem", "isComponentSubsystemHeaderShown": True}),
            _node("c", "component", 40, 60, 160, 100,
                  {"name": "Api", "stereotype": "component", "isComponentHeaderShown": True}, parent="s"),
        ], [])
        model = process_component_diagram(payload)
        for out in (component_object_to_json(model), component_buml_to_json(component_model_to_code(model))):
            nodes = _nodes_by_id(out)
            assert nodes["s"]["data"]["stereotype"] == "subsystem"
            assert nodes["c"]["data"]["stereotype"] == "component"

    def test_required_interface_socket_variant_survives(self):
        """A ComponentRequiredQuarterInterface edge reads as InterfaceRequired and
        comes back with its drawn socket variant, also through a BUML file."""
        payload = _diagram(
            "Sockets",
            [
                _node("c", "component", 0, 0, 160, 100,
                      {"name": "Client", "stereotype": "", "isComponentHeaderShown": True}),
                _node("i", "componentInterface", 300, 40, 20, 20, {"name": "Port"}),
            ],
            [_edge("req", "ComponentRequiredQuarterInterface", "c", "i",
                   [{"x": 160, "y": 50}, {"x": 300, "y": 50}])],
        )
        model = process_component_diagram(payload)
        (rel,) = model.relationships
        assert isinstance(rel, InterfaceRequired)

        direct = _edges_by_id(component_object_to_json(model))["req"]
        assert direct["type"] == "ComponentRequiredQuarterInterface"
        via_file = _edges_by_id(component_buml_to_json(component_model_to_code(model)))["req"]
        assert via_file["type"] == "ComponentRequiredQuarterInterface"
        assert via_file["data"]["points"] == [{"x": 160, "y": 50}, {"x": 300, "y": 50}]


# ---------------------------------------------------------------------------
# Stereotype-helper unit tests
# ---------------------------------------------------------------------------

class TestStereotypeHelpers:
    def test_empty_stereotype_guard_short_circuits(self):
        c = Component(name="X")
        # Both empty-string and None should leave the component untouched.
        apply_component_stereotype_tokens(c, "")
        assert c.stereotypes == []
        apply_component_stereotype_tokens(c, None)
        assert c.stereotypes == []

    def test_editor_defaults_are_kept_so_they_round_trip(self):
        c = Component(name="X")
        apply_component_stereotype_tokens(c, "component")
        assert c.stereotypes == ["component"]
        assert format_component_stereotype(c) == "component"
        s = Subsystem(name="Y")
        apply_component_stereotype_tokens(s, "subsystem")
        assert s.stereotypes == ["subsystem"]
        assert format_component_stereotype(s) == "subsystem"

    def test_unknown_token_lands_in_stereotypes_list(self):
        c = Component(name="X")
        apply_component_stereotype_tokens(c, "weirdo")
        assert c.stereotypes == ["weirdo"]

    def test_case_insensitive_and_guillemets_stripped(self):
        c = AgenticComponent(name="X")
        apply_component_stereotype_tokens(c, "«SOLUTION»")
        assert c.agent_category is AgentCategory.SOLUTION

    def test_locality_token_sets_typed_slot(self):
        c = Component(name="X")
        apply_component_stereotype_tokens(c, "external")
        assert c.locality is Locality.EXTERNAL

    def test_tokenise_skips_empty_and_strips(self):
        assert tokenise("  submits  ") == ["submits"]
        assert tokenise("submits, solution") == ["submits", "solution"]
        assert tokenise("") == []
        assert tokenise(None) == []


# ---------------------------------------------------------------------------
# component_buml_to_json exec wrapper
# ---------------------------------------------------------------------------

# B-UML written by the 8.10 exporter with the retired profile: «has», «revises»,
# «delegates», «implements», a permission and a two-way collaboration.
DATA = pathlib.Path(__file__).parent / "data"
LEGACY_COMPONENT_FILE = (DATA / "legacy_component_profile.py").read_text(encoding="utf-8")
LEGACY_PROJECT_FILE = (DATA / "legacy_component_project.py").read_text(encoding="utf-8")
LEGACY_READ_AS = {
    "has": "knows", "revises": "submits", "revises-peer": "revises", "delegates": "delegates",
    "implements": "implements", "collab": "collaborates", "uses": "uses", "supervises": "supervises",
}


def _legacy_component_wire() -> dict:
    """The JSON diagram the legacy fixtures were exported from."""
    def component(name, stereotype):
        return _node(name.lower(), "component", 0, 0, 100, 80,
                     {"name": name, "stereotype": stereotype, "isComponentHeaderShown": True})

    def dependency(edge_id, source, target, stereotype):
        return _edge(edge_id, "ComponentDependency", source, target, [], stereotype=stereotype)

    nodes = [component("Coder", "solution"), component("Tester", "solution"), component("Lead", "supervision"),
             component("Search", "skill"), component("Git", "tool")]
    edges = [
        dependency("has", "coder", "search", "has"), dependency("revises", "coder", "lead", "revises"),
        dependency("revises-peer", "coder", "tester", "revises"), dependency("delegates", "lead", "coder", "delegates"),
        dependency("implements", "git", "search", "implements"),
        dependency("collab", "coder", "tester", "collaborates"),
        dependency("collab-back", "tester", "coder", "collaborates"),
        dependency("uses", "coder", "git", "uses {permission: repo:write}"),
        dependency("supervises", "lead", "coder", "supervises"),
    ]
    return _diagram("Legacy", nodes, edges)


def _stereotypes_by_id(diagram: dict) -> dict:
    return {edge["id"]: edge["data"].get("stereotype") for edge in diagram["edges"]}


class TestComponentBumlToJson:
    def test_round_trips_via_builder(self, real_component_diagram):
        """Full pipeline: JSON -> ComponentModel -> .py source -> JSON."""
        model = process_component_diagram(real_component_diagram)
        source = component_model_to_code(model)
        result = component_buml_to_json(source)
        assert result["type"] == "ComponentDiagram"
        assert result["version"] == "4.0.0"
        # ids survive because component_object_to_json reuses layout["id"]
        # (which the builder emits in .layout = {...} round-trip).
        assert sorted(_nodes_by_id(result)) == sorted(_nodes_by_id(real_component_diagram["model"]))

    def test_exec_failure_raises_conversion_error(self):
        with pytest.raises(ConversionError):
            component_buml_to_json("raise NameError('boom')")

    def test_removed_kind_in_python_is_read_like_the_json_importer(self):
        # HAS becomes KNOWS only towards a Skill; elsewhere it stays a plain «has» dependency.
        source = (
            "coder = AgenticComponent(name='Coder', agent_category=AgentCategory.SOLUTION)\n"
            "search = Skill(name='Search')\n"
            "git = Tool(name='Git')\n"
            "component_model = AgenticComponentModel(name='M')\n"
            "component_model.add_component(coder)\n"
            "component_model.add_component(search)\n"
            "component_model.add_component(git)\n"
            "component_model.add_relationship(AgenticEdge("
            "source=coder, target=search, kind=AgenticEdgeKind.HAS, name='to_skill'))\n"
            "component_model.add_relationship(AgenticEdge("
            "source=coder, target=git, kind=AgenticEdgeKind.HAS, name='to_tool'))\n"
        )
        warnings = []
        edges = component_buml_to_json(source, warnings)["edges"]
        assert {e["data"]["name"]: e["data"]["stereotype"] for e in edges} == {"to_skill": "knows", "to_tool": "has"}
        assert len(warnings) == 2

    def test_legacy_file_reads_like_the_json_importer(self):
        # Every construct the 8.10 exporter writes for the retired profile, read by both importers.
        warnings = []
        result = component_buml_to_json(LEGACY_COMPONENT_FILE, warnings)
        assert _stereotypes_by_id(result) == LEGACY_READ_AS
        json_result = component_object_to_json(process_component_diagram(_legacy_component_wire()))
        assert _stereotypes_by_id(json_result) == LEGACY_READ_AS
        assert "permission" not in str(result).lower()
        assert len(warnings) == 8
        assert all(w.endswith("(saved with an older Component profile)") for w in warnings)
        assert any("HAS of 'Coder' -> 'Search' as KNOWS" in w for w in warnings)
        assert any("REVISES of 'Coder' -> 'Tester' as a plain dependency" in w for w in warnings)
        assert any("collaborations between 'Coder' and 'Tester'" in w for w in warnings)

    def test_legacy_granted_permission_and_model_permissions_are_dropped(self):
        source = (
            "lead = AgenticComponent(name='Lead', agent_category=AgentCategory.SUPERVISION)\n"
            "merge = Permission(name='merge', scope='repo:merge')\n"
            "component_model = AgenticComponentModel(name='M', permissions=[merge])\n"
            "component_model.add_component(lead)\n"
            "component_model.add_permission(merge)\n"
            "grant = AgenticEdge(source=lead, target=merge, kind=AgenticEdgeKind.GRANTED)\n"
            "grant.layout = {'id': 'grant'}\n"
            "component_model.add_relationship(grant)\n"
        )
        warnings = []
        result = component_buml_to_json(source, warnings)
        assert result["nodes"] and result["edges"] == []
        assert ["merge" in w for w in warnings] == [True, True]
        assert "GRANTED dependency 'Lead' -> 'merge'" in warnings[1]

    def test_legacy_project_imports_every_diagram(self):
        warnings = []
        project = project_to_json(LEGACY_PROJECT_FILE, warnings)
        component, = project["diagrams"]["ComponentDiagram"]
        assert _stereotypes_by_id(component["model"]) == LEGACY_READ_AS
        classes = project["diagrams"]["ClassDiagram"][0]["model"]["nodes"]
        assert "Book" in {node["data"]["name"] for node in classes}
        assert len(warnings) == 8

    def test_a_component_section_that_does_not_load_is_skipped(self):
        broken = LEGACY_PROJECT_FILE.replace("AgenticEdgeKind.SUPERVISES", "AgenticEdgeKind.OVERSEES")
        warnings = []
        project = project_to_json(broken, warnings)
        classes = project["diagrams"]["ClassDiagram"][0]["model"]["nodes"]
        assert "Book" in {node["data"]["name"] for node in classes}
        component, = project["diagrams"]["ComponentDiagram"]
        assert component["model"]["nodes"] == []
        skipped, = warnings  # not what the section read before it failed
        assert skipped.startswith("Skipped the Component diagram")
        assert "'AgenticEdgeKind' has no attribute 'OVERSEES'" in skipped

    def test_legacy_file_warnings_reach_the_import_response(self, client):
        response = client.post("/besser_api/get-json-model", files={
            "buml_file": ("legacy.py", LEGACY_COMPONENT_FILE.encode(), "text/plain"),
        })
        assert response.status_code == 200, response.text
        warnings = response.json()["warnings"]
        assert len(warnings) == 8
        assert {w["code"] for w in warnings} == {"buml-import-repaired"}

    def test_missing_model_raises_conversion_error(self):
        with pytest.raises(ConversionError) as exc_info:
            component_buml_to_json("x = 1")
        assert "no ComponentModel" in str(exc_info.value)

    def test_finds_model_under_any_var_name(self):
        # The wrapper prefers `component_model` but falls back to any
        # ComponentModel instance in the namespace.
        source = (
            "from besser.BUML.metamodel.uml_component import ComponentModel\n"
            "xyz = ComponentModel(name='Found')\n"
        )
        result = component_buml_to_json(source)
        assert result["type"] == "ComponentDiagram"

    def test_executable_statement_is_rejected(self):
        with pytest.raises(ConversionError, match="Top-level statement not allowed: Raise"):
            component_buml_to_json("raise RuntimeError('boom')")

    def test_v3_layout_stash_from_older_exports_still_loads(self):
        """`.py` files exported before the v4 migration carry the v3 layout stash
        (``owner``, ``path`` relative to ``bounds``); they still convert, with the
        edge points made absolute."""
        source = (
            "c1 = Component(name='A')\n"
            "c1.layout = {'id': 'a', 'owner': None, 'bounds': {'x': 0, 'y': 0, 'width': 160, 'height': 100},"
            " 'displayStereotype': True, 'wme_type': 'Component'}\n"
            "c2 = Component(name='B')\n"
            "c2.layout = {'id': 'b', 'owner': None, 'bounds': {'x': 300, 'y': 0, 'width': 160, 'height': 100},"
            " 'displayStereotype': True, 'wme_type': 'Component'}\n"
            "component_model = ComponentModel(name='M', components={c1, c2})\n"
            "r = ComponentDependency(source=c1, target=c2)\n"
            "r.layout = {'id': 'r', 'bounds': {'x': 160, 'y': 50, 'width': 140, 'height': 1},"
            " 'path': [{'x': 0, 'y': 0}, {'x': 140, 'y': 0}], 'source_direction': 'Right',"
            " 'target_direction': 'Left', 'isManuallyLayouted': False,"
            " 'wme_type': 'ComponentDependency'}\n"
            "component_model.add_relationship(r)\n"
        )
        result = component_buml_to_json(source)
        edge = _edges_by_id(result)["r"]
        assert edge["sourceHandle"] == "right" and edge["targetHandle"] == "left"
        assert edge["data"]["points"] == [{"x": 160, "y": 50}, {"x": 300, "y": 50}]
        assert sorted(_nodes_by_id(result)) == ["a", "b"]


# ---------------------------------------------------------------------------
# LLM / Database / RAG round-trip
# ---------------------------------------------------------------------------

@pytest.fixture
def llm_db_rag_component_diagram():
    """Diagram with llm/db/rag Components + uses edges from an agent.

    Mirrors the editor's BPMN→Component derivation output for an agent that
    calls an LLM, queries a DB, and reads a RAG store.
    """
    def uses(edge_id, target, y):
        return _edge(edge_id, "ComponentDependency", "agent-1", target,
                     [{"x": 260, "y": y}, {"x": 400, "y": y}], stereotype="uses")

    return _diagram(
        "LLM DB RAG Diagram",
        [
            _node("agent-1", "component", 100, 200, 160, 80,
                  {"name": "ResearchAgent", "stereotype": "solution",
                   "isComponentHeaderShown": True}),
            _node("llm-1", "component", 400, 80, 160, 80,
                  {"name": "GPT4", "stereotype": "llm", "isComponentHeaderShown": True}),
            _node("db-1", "component", 400, 200, 160, 80,
                  {"name": "OrdersDB", "stereotype": "db", "isComponentHeaderShown": True}),
            _node("rag-1", "component", 400, 320, 160, 80,
                  {"name": "KnowledgeBase", "stereotype": "rag",
                   "isComponentHeaderShown": True}),
        ],
        [uses("uses-llm", "llm-1", 120), uses("uses-db", "db-1", 240),
         uses("uses-rag", "rag-1", 360)],
    )


class TestLLMDBRAGRoundTrip:
    def test_import_promotes_to_correct_subtypes(self, llm_db_rag_component_diagram):
        model = process_component_diagram(llm_db_rag_component_diagram)
        components_by_id = {c.layout["id"]: c for c in model.components
                            if c.layout and "id" in c.layout}
        # llm-1 must be LLM, not bare Component and not plain Tool.
        assert isinstance(components_by_id["llm-1"], LLM)
        assert type(components_by_id["llm-1"]) is LLM
        # db-1 must be Database.
        assert isinstance(components_by_id["db-1"], Database)
        assert type(components_by_id["db-1"]) is Database
        # rag-1 must be RAG.
        assert isinstance(components_by_id["rag-1"], RAG)
        assert type(components_by_id["rag-1"]) is RAG

    def test_uses_edges_survive_not_silently_dropped(self, llm_db_rag_component_diagram):
        """Regression guard: the uses edges were once silently dropped."""
        model = process_component_diagram(llm_db_rag_component_diagram)
        agentic_edges = [r for r in model.relationships
                         if isinstance(r, AgenticEdge)]
        assert len(agentic_edges) == 3
        for edge in agentic_edges:
            assert edge.kind is AgenticEdgeKind.USES

    def test_export_emits_correct_subtype_tokens(self, llm_db_rag_component_diagram):
        """Round-trip: import then export must emit llm/db/rag, never 'tool'."""
        model = process_component_diagram(llm_db_rag_component_diagram)
        out_nodes = _nodes_by_id(component_object_to_json(model))
        llm_tokens = out_nodes["llm-1"]["data"]["stereotype"].split()
        db_tokens = out_nodes["db-1"]["data"]["stereotype"].split()
        rag_tokens = out_nodes["rag-1"]["data"]["stereotype"].split()
        assert "llm" in llm_tokens
        assert "db" in db_tokens
        assert "rag" in rag_tokens
        # Most-derived-first: none of these should emit as plain 'tool'.
        assert "tool" not in llm_tokens
        assert "tool" not in db_tokens
        assert "tool" not in rag_tokens


def test_tagged_values_survive_the_editor_json_and_the_python_code_of_the_model():
    database = Subsystem("db", children=set())
    interface = Interface("schema")
    database.tags = {"source": "sql_file", "tables": ["a", "b"]}
    interface.tags = {"entities": ["a"]}
    model = ComponentModel("tagged", components={database, Component("plain")}, interfaces={interface},
                           relationships={InterfaceProvided(database, interface, name="provides")})

    def tags_by_name(rebuilt):
        return {e.name: e.tags for e in [*rebuilt.components, *rebuilt.interfaces]}

    expected = {"db": database.tags, "plain": {}, "schema": interface.tags}
    assert tags_by_name(model) == expected
    payload = component_object_to_json(model)
    assert tags_by_name(process_component_diagram({"title": "t", "model": payload})) == expected
    namespace: dict = {}
    exec(component_model_to_code(model), namespace)
    assert tags_by_name(namespace["component_model"]) == expected
