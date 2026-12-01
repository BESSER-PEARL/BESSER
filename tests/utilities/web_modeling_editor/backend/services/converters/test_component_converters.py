"""Tests for the Component diagram converters.

Covers:
  * JSON -> ``ComponentModel`` (``process_component_diagram``).
  * ``ComponentModel`` -> JSON (``component_object_to_json``).
  * Round-trip identity for the load-bearing fields (ids, types, ownership,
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
# Fixtures (mirror the editor's real Component-diagram export and a
# hand-built agentic diagram)
# ---------------------------------------------------------------------------

@pytest.fixture
def real_component_diagram():
    """A base-Apollon Component diagram (real-export style: compact field
    omission, no `stereotype` key on bare Component)."""
    return {
        "title": "Component Diagram",
        "model": {
            "version": "3.0.0",
            "type": "ComponentDiagram",
            "size": {"width": 920, "height": 560},
            "elements": {
                "c1": {
                    "id": "c1", "name": "Frontend", "type": "Component",
                    "owner": None,
                    "bounds": {"x": -440, "y": -240, "width": 160, "height": 100},
                    "displayStereotype": True,
                },
                "c2": {
                    "id": "c2", "name": "Backend", "type": "Component",
                    "owner": None,
                    "bounds": {"x": 90, "y": -260, "width": 160, "height": 100},
                    "displayStereotype": True,
                },
                "s1": {
                    "id": "s1", "name": "ServiceLayer", "type": "Subsystem",
                    "owner": None,
                    "bounds": {"x": -350, "y": -40, "width": 160, "height": 100},
                    "stereotype": "subsystem", "displayStereotype": True,
                },
                "i1": {
                    "id": "i1", "name": "Api", "type": "ComponentInterface",
                    "owner": None,
                    "bounds": {"x": 0, "y": -50, "width": 20, "height": 20},
                },
            },
            "relationships": {
                "r1": {
                    "id": "r1", "name": "", "type": "ComponentDependency",
                    "owner": None,
                    "bounds": {"x": -280, "y": -200, "width": 370, "height": 1},
                    "path": [{"x": 0, "y": 0}, {"x": 370, "y": 0}],
                    "source": {"direction": "Right", "element": "c1"},
                    "target": {"direction": "Left", "element": "c2"},
                    "isManuallyLayouted": False,
                },
                "r2": {
                    "id": "r2", "name": "", "type": "ComponentInterfaceProvided",
                    "owner": None,
                    "bounds": {"x": 15, "y": -160, "width": 155, "height": 170},
                    "path": [{"x": 155, "y": 0}, {"x": 0, "y": 130}],
                    "source": {"direction": "Down", "element": "c2"},
                    "target": {"direction": "Bottomright", "element": "i1"},
                    "isManuallyLayouted": False,
                },
            },
            "interactive": {"elements": {}, "relationships": {}},
            "assessments": {},
        },
    }


@pytest.fixture
def agentic_component_diagram():
    """Hand-built style: Subsystem holding two Components with a solution agent
    submitting to its supervision agent."""
    return {
        "title": "Component Diagram",
        "model": {
            "version": "3.0.0",
            "type": "ComponentDiagram",
            "size": {"width": 1400, "height": 740},
            "elements": {
                "elem-consensus-group": {
                    "id": "elem-consensus-group",
                    "name": "ConsensusGroup", "type": "Subsystem",
                    "owner": None,
                    "bounds": {"x": 100, "y": 100, "width": 520, "height": 280},
                    "stereotype": "subsystem", "displayStereotype": True,
                },
                "elem-orchestrator-agent": {
                    "id": "elem-orchestrator-agent",
                    "name": "OrchestratorAgent", "type": "Component",
                    "owner": "elem-consensus-group",
                    "bounds": {"x": 140, "y": 180, "width": 160, "height": 80},
                    "stereotype": "solution", "displayStereotype": True,
                },
                "elem-worker-agent": {
                    "id": "elem-worker-agent",
                    "name": "WorkerAgent", "type": "Component",
                    "owner": "elem-consensus-group",
                    "bounds": {"x": 420, "y": 180, "width": 160, "height": 80},
                    "stereotype": "supervision", "displayStereotype": True,
                },
            },
            "relationships": {
                "rel-submits": {
                    "id": "rel-submits",
                    "name": "", "type": "ComponentDependency",
                    "owner": None,
                    "bounds": {"x": 300, "y": 220, "width": 120, "height": 1},
                    "path": [{"x": 0, "y": 0}, {"x": 120, "y": 0}],
                    "source": {
                        "element": "elem-orchestrator-agent", "direction": "Right",
                    },
                    "target": {
                        "element": "elem-worker-agent", "direction": "Left",
                    },
                    "isManuallyLayouted": False,
                    "stereotype": "submits",
                },
            },
            "interactive": {"elements": {}, "relationships": {}},
            "assessments": {},
        },
    }


@pytest.fixture
def skill_component_diagram():
    """Component with `stereotype: "skill"` should promote to Skill subclass."""
    return {
        "title": "Skill Diagram",
        "model": {
            "version": "3.0.0",
            "type": "ComponentDiagram",
            "size": {"width": 800, "height": 600},
            "elements": {
                "c-skill": {
                    "id": "c-skill", "name": "WebSearch", "type": "Component",
                    "owner": None,
                    "bounds": {"x": 0, "y": 0, "width": 160, "height": 80},
                    "stereotype": "skill external",
                    "displayStereotype": True,
                },
                "c-tool": {
                    "id": "c-tool", "name": "Calculator", "type": "Component",
                    "owner": None,
                    "bounds": {"x": 200, "y": 0, "width": 160, "height": 80},
                    "stereotype": "tool",
                    "displayStereotype": True,
                },
            },
            "relationships": {},
            "interactive": {"elements": {}, "relationships": {}},
            "assessments": {},
        },
    }


# ---------------------------------------------------------------------------
# JSON -> BUML
# ---------------------------------------------------------------------------

class TestProcessComponentDiagram:
    def test_base_apollon_round_trip(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        assert isinstance(model, ComponentModel)
        assert model.name == "Component Diagram"
        # 4 elements: 3 components (Frontend, Backend, ServiceLayer-subsystem) + 1 interface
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
        assert out["version"] == "3.0.0"
        assert "size" in out
        assert out["elements"] == {}
        assert out["relationships"] == {}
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
        # Find the emitted Component entry.
        entries = [e for e in out["elements"].values()
                   if e["type"] == "Component"]
        assert len(entries) == 1
        stereotype = entries[0].get("stereotype", "")
        # "solution external" — agent_category first, locality second.
        assert "solution" in stereotype.split()
        assert "external" in stereotype.split()

    def test_collaboration_emits_one_dependency_with_its_stereotypes(self):
        a = AgenticComponent("A")
        b = AgenticComponent("B")
        edge = AgenticEdge(a, b, AgenticEdgeKind.COLLABORATES, stereotypes=["review"])
        model = AgenticComponentModel("m", components={a, b}, relationships={edge})
        entry, = component_object_to_json(model)["relationships"].values()
        assert entry["type"] == "ComponentDependency"
        assert entry["stereotype"] == "collaborates review"
        assert "interfaceBinding" not in entry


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
        interfaces = {element["name"]: element_id for element_id, element in wire["elements"].items()}
        dependency, = (rel for rel in wire["relationships"].values() if rel["type"] == "ComponentDependency")
        assert dependency["stereotype"] == kind.value
        assert dependency["interfaceBinding"] == {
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
        assert wire["relationships"]["uses-service"]["interfaceBinding"] == {"required": "old", "provided": "old"}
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
        rel = agentic_component_diagram["model"]["relationships"]["rel-submits"]
        rel["target"]["element"] = "missing-agent"
        with pytest.raises(ConversionError, match="rel-submits.*missing-agent"):
            process_component_diagram(agentic_component_diagram)

        rel["stereotype"] = "import"
        assert not process_component_diagram(agentic_component_diagram).relationships

    def test_missing_provision_cannot_turn_a_dependency_into_shorthand(self, real_component_diagram):
        wire = real_component_diagram["model"]
        wire["elements"]["c1"]["stereotype"] = "solution"
        wire["relationships"]["r1"]["stereotype"] = "uses"
        wire["relationships"]["incomplete"] = {
            "type": "ComponentInterfaceProvided", "source": {"element": "c2"}, "target": {"element": "missing"},
        }
        with pytest.raises(ConversionError, match="incomplete.*missing"):
            process_component_diagram(real_component_diagram)
        wire["relationships"]["incomplete"]["source"]["element"] = "s1"
        assert process_component_diagram(real_component_diagram).validate()["success"]

    def test_plain_dependency_preserves_free_form_stereotype(self, real_component_diagram):
        rel = real_component_diagram["model"]["relationships"]["r1"]
        rel["stereotype"] = "import {permission: public}"
        model = process_component_diagram(real_component_diagram)
        assert component_object_to_json(model)["relationships"]["r1"]["stereotype"] == rel["stereotype"]

    def test_plain_dependency_exports_its_uses_stereotype(self):
        agent = AgenticComponent("Client", agent_category=AgentCategory.SOLUTION)
        tool = Tool("Server")
        dependency = ComponentDependency(agent, tool, stereotypes=["«USES»"])
        model = ComponentModel("m", components={agent, tool}, relationships={dependency})

        wire = component_object_to_json(model)
        relationship, = wire["relationships"].values()
        assert relationship["stereotype"] == "«USES»"
        rebuilt = process_component_diagram({"model": wire})
        edge, = rebuilt.agentic_edges()
        assert edge.kind is AgenticEdgeKind.USES
        assert rebuilt.validate()["success"]

    def test_skill_round_trips_with_an_extra_role_stereotype(self, skill_component_diagram):
        skill_component_diagram["model"]["elements"]["c-skill"]["stereotype"] = "skill solution"
        model = process_component_diagram(skill_component_diagram)
        skill, = (component for component in model.components if isinstance(component, Skill))
        assert skill.stereotypes == ["solution"]
        assert component_object_to_json(model)["elements"]["c-skill"]["stereotype"] == "skill solution"

    def test_json_rejects_conflicting_agent_roles(self, agentic_component_diagram):
        model = process_component_diagram(agentic_component_diagram)
        agent = next(c for c in model.components if c.name == "OrchestratorAgent")
        agent.stereotypes.append("none")
        with pytest.raises(ConversionError, match="OrchestratorAgent.*agent role"):
            component_object_to_json(model)
        elem = agentic_component_diagram["model"]["elements"]["elem-orchestrator-agent"]
        elem["stereotype"] = "none solution"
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
        rel = agentic_component_diagram["model"]["relationships"]["rel-submits"]
        rel["stereotype"] = "submits «SUPERVISES»,audited"
        with pytest.raises(ConversionError, match="rel-submits.*kind"):
            process_component_diagram(agentic_component_diagram)

    @pytest.mark.parametrize("kind", ["has", "delegates", "revises", "granted", "implements"])
    def test_retired_token_has_no_agentic_semantics(self, real_component_diagram, kind):
        rel = real_component_diagram["model"]["relationships"]["r1"]
        rel["stereotype"] = kind
        model = process_component_diagram(real_component_diagram)
        dependency, = (edge for edge in model.relationships if edge.layout["id"] == "r1")
        assert type(dependency) is ComponentDependency
        assert dependency.stereotypes == [kind]

    def test_legacy_has_and_revises_load_as_their_successor_kinds(self, agentic_component_diagram):
        # The released bug_fixing template linked agents to skills with «has» and coder to reviewer with «revises».
        wire = agentic_component_diagram["model"]
        wire["elements"]["elem-skill"] = {"id": "elem-skill", "name": "Search", "type": "Component", "stereotype": "skill"}
        wire["relationships"]["rel-submits"]["stereotype"] = "revises"
        wire["relationships"]["rel-has"] = {
            "id": "rel-has", "type": "ComponentDependency", "stereotype": "«has»",
            "source": {"element": "elem-orchestrator-agent"}, "target": {"element": "elem-skill"},
        }

        model = process_component_diagram(agentic_component_diagram)
        kinds = {edge.layout["id"]: edge.kind for edge in model.agentic_edges()}
        assert kinds == {"rel-submits": AgenticEdgeKind.SUBMITS, "rel-has": AgenticEdgeKind.KNOWS}
        assert model.validate()["success"]
        relationships = component_object_to_json(model)["relationships"]
        assert relationships["rel-submits"]["stereotype"] == "submits"
        assert relationships["rel-has"]["stereotype"] == "knows"

    def test_legacy_revises_outside_its_successor_roles_stays_plain(self, agentic_component_diagram):
        wire = agentic_component_diagram["model"]
        wire["elements"]["elem-worker-agent"]["stereotype"] = "solution"
        wire["relationships"]["rel-submits"]["stereotype"] = "revises"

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
        wire["elements"]["elem-orchestrator-agent"]["stereotype"] = source_role
        wire["elements"]["elem-worker-agent"]["stereotype"] = target_role
        wire["relationships"]["rel-submits"]["stereotype"] = f"{stereotype} {{permission: repo:merge}}"

        model = process_component_diagram(agentic_component_diagram)
        edge, = model.agentic_edges()
        assert edge.kind is AgenticEdgeKind(stereotype)
        assert edge.stereotypes == []
        assert model.validate()["success"]
        assert "permission" not in component_model_to_code(model).lower()

    @pytest.mark.parametrize("direction", ["directed", "reciprocal"])
    def test_explicit_collaboration_direction_round_trips_in_json(self, agentic_component_diagram, direction):
        wire = agentic_component_diagram["model"]
        wire["elements"]["elem-worker-agent"]["stereotype"] = "solution"
        wire["relationships"]["rel-submits"].update(
            stereotype="collaborates review", collaborationDirection=direction,
        )

        model = process_component_diagram(agentic_component_diagram)
        assert model.validate()["success"]
        assert component_object_to_json(model)["relationships"] == wire["relationships"]

    @pytest.mark.parametrize("direction", [None, "", "DIRECTED", "bidirectional", False, []])
    def test_invalid_collaboration_direction_is_rejected(self, agentic_component_diagram, direction):
        wire = agentic_component_diagram["model"]
        wire["elements"]["elem-worker-agent"]["stereotype"] = "solution"
        wire["relationships"]["rel-submits"].update(
            stereotype="collaborates", collaborationDirection=direction,
        )

        with pytest.raises(ConversionError, match="rel-submits.*collaborationDirection"):
            process_component_diagram(agentic_component_diagram)

    @pytest.mark.parametrize(("relationship_type", "stereotype"), [
        ("ComponentDependency", "submits"),
        ("ComponentDependency", "«use»"),
        ("ComponentInterfaceProvided", "collaborates"),
    ])
    def test_collaboration_direction_is_rejected_on_other_relationships(
        self, agentic_component_diagram, relationship_type, stereotype,
    ):
        rel = agentic_component_diagram["model"]["relationships"]["rel-submits"]
        rel.update(type=relationship_type, stereotype=stereotype, collaborationDirection="directed")

        with pytest.raises(ConversionError, match="rel-submits.*collaborationDirection.*COLLABORATES"):
            process_component_diagram(agentic_component_diagram)

    def test_legacy_reverse_collaboration_pair_loads_as_one_collaboration(self, agentic_component_diagram):
        # The pre-direction editor derived a two-way BPMN hand-off as two direction-less edges.
        wire = agentic_component_diagram["model"]
        wire["elements"]["elem-worker-agent"]["stereotype"] = "solution"
        edge = wire["relationships"]["rel-submits"]
        edge["stereotype"] = "collaborates"
        wire["relationships"]["rel-reverse"] = {
            **edge, "id": "rel-reverse", "source": edge["target"], "target": edge["source"],
        }

        model = process_component_diagram(agentic_component_diagram)
        collaboration, = model.agentic_edges()
        assert collaboration.layout["id"] == "rel-submits"
        assert collaboration.collaboration_direction is None
        assert model.validate()["success"]
        assert "AgenticEdgeKind.COLLABORATES" in component_model_to_code(model)

    def test_directed_reverse_collaboration_pair_is_still_a_duplicate(self, agentic_component_diagram):
        wire = agentic_component_diagram["model"]
        wire["elements"]["elem-worker-agent"]["stereotype"] = "solution"
        edge = wire["relationships"]["rel-submits"]
        edge.update(stereotype="collaborates", collaborationDirection="directed")
        wire["relationships"]["rel-reverse"] = {
            **edge, "id": "rel-reverse", "source": edge["target"], "target": edge["source"],
        }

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
        wire["elements"]["c1"]["stereotype"] = "solution"
        wire["relationships"]["r1"]["stereotype"] = "uses"
        wire["relationships"]["r1"]["interfaceBinding"] = binding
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
        wire["elements"]["elem-orchestrator-agent"]["stereotype"] = source_role
        wire["elements"]["elem-worker-agent"]["stereotype"] = target_stereotype
        dependency = wire["relationships"]["rel-submits"]
        dependency["stereotype"] = stereotype
        model = process_component_diagram(agentic_component_diagram)
        edge, = model.agentic_edges()
        assert edge.kind is AgenticEdgeKind(stereotype)
        assert model.validate()["success"]
        assert component_object_to_json(model)["relationships"] == wire["relationships"]

    def _ids(self, json_dict, key):
        """Return the sorted set of element ids from elements or relationships."""
        return sorted((json_dict.get(key) or {}).keys())

    def test_real_diagram_ids_survive(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        out = component_object_to_json(model)
        in_elements = self._ids(real_component_diagram["model"], "elements")
        out_elements = self._ids(out, "elements")
        assert in_elements == out_elements
        in_rels = self._ids(real_component_diagram["model"], "relationships")
        out_rels = self._ids(out, "relationships")
        assert in_rels == out_rels

    def test_real_diagram_types_survive(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        out = component_object_to_json(model)
        for elem_id, original in (
            real_component_diagram["model"]["elements"].items()
        ):
            assert out["elements"][elem_id]["type"] == original["type"]
        for rel_id, original in (
            real_component_diagram["model"]["relationships"].items()
        ):
            assert out["relationships"][rel_id]["type"] == original["type"]

    def test_real_diagram_owner_chains_survive(self, real_component_diagram):
        model = process_component_diagram(real_component_diagram)
        out = component_object_to_json(model)
        for elem_id, original in (
            real_component_diagram["model"]["elements"].items()
        ):
            assert out["elements"][elem_id].get("owner") == original.get("owner")

    def test_agentic_diagram_stereotype_resolves_and_re_emits(
        self, agentic_component_diagram,
    ):
        model = process_component_diagram(agentic_component_diagram)
        out = component_object_to_json(model)
        rel = out["relationships"]["rel-submits"]
        assert rel["type"] == "ComponentDependency"
        assert rel["stereotype"] == "submits"
        # The OrchestratorAgent emits with `solution`.
        orchestrator = out["elements"]["elem-orchestrator-agent"]
        assert "solution" in orchestrator["stereotype"].split()

    def test_agentic_subsystem_children_survive(self, agentic_component_diagram):
        model = process_component_diagram(agentic_component_diagram)
        out = component_object_to_json(model)
        # The two child components must keep `owner: "elem-consensus-group"`.
        for child_id in ("elem-orchestrator-agent", "elem-worker-agent"):
            assert out["elements"][child_id]["owner"] == "elem-consensus-group"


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
    def element(name, stereotype):
        return {"id": name.lower(), "name": name, "type": "Component", "owner": None, "stereotype": stereotype,
                "bounds": {"x": 0, "y": 0, "width": 100, "height": 80}}

    def dependency(rel_id, source, target, stereotype):
        return {"id": rel_id, "name": "", "type": "ComponentDependency", "owner": None, "stereotype": stereotype,
                "source": {"element": source}, "target": {"element": target}}

    elements = [element("Coder", "solution"), element("Tester", "solution"), element("Lead", "supervision"),
                element("Search", "skill"), element("Git", "tool")]
    relationships = [
        dependency("has", "coder", "search", "has"), dependency("revises", "coder", "lead", "revises"),
        dependency("revises-peer", "coder", "tester", "revises"), dependency("delegates", "lead", "coder", "delegates"),
        dependency("implements", "git", "search", "implements"),
        dependency("collab", "coder", "tester", "collaborates"),
        dependency("collab-back", "tester", "coder", "collaborates"),
        dependency("uses", "coder", "git", "uses {permission: repo:write}"),
        dependency("supervises", "lead", "coder", "supervises"),
    ]
    return {"title": "Legacy", "model": {"type": "ComponentDiagram", "elements": {e["id"]: e for e in elements},
                                         "relationships": {r["id"]: r for r in relationships}}}


def _stereotypes_by_id(diagram: dict) -> dict:
    return {rel_id: rel.get("stereotype") for rel_id, rel in diagram["relationships"].items()}


class TestComponentBumlToJson:
    def test_round_trips_via_builder(self, real_component_diagram):
        """Full pipeline: JSON -> ComponentModel -> .py source -> JSON."""
        model = process_component_diagram(real_component_diagram)
        source = component_model_to_code(model)
        result = component_buml_to_json(source)
        assert result["type"] == "ComponentDiagram"
        # ids survive because component_object_to_json reuses layout["id"]
        # (which the builder emits in .layout = {...} round-trip).
        in_ids = sorted(real_component_diagram["model"]["elements"].keys())
        out_ids = sorted(result["elements"].keys())
        assert in_ids == out_ids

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
        relationships = component_buml_to_json(source, warnings)["relationships"].values()
        assert {rel["name"]: rel["stereotype"] for rel in relationships} == {"to_skill": "knows", "to_tool": "has"}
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
        assert list(result["elements"]) and result["relationships"] == {}
        assert ["merge" in w for w in warnings] == [True, True]
        assert "GRANTED dependency 'Lead' -> 'merge'" in warnings[1]

    def test_legacy_project_imports_every_diagram(self):
        warnings = []
        project = project_to_json(LEGACY_PROJECT_FILE, warnings)
        component, = project["diagrams"]["ComponentDiagram"]
        assert _stereotypes_by_id(component["model"]) == LEGACY_READ_AS
        classes = project["diagrams"]["ClassDiagram"][0]["model"]["elements"].values()
        assert "Book" in {element["name"] for element in classes}
        assert len(warnings) == 8

    def test_a_component_section_that_does_not_load_is_skipped(self):
        broken = LEGACY_PROJECT_FILE.replace("AgenticEdgeKind.SUPERVISES", "AgenticEdgeKind.OVERSEES")
        warnings = []
        project = project_to_json(broken, warnings)
        classes = project["diagrams"]["ClassDiagram"][0]["model"]["elements"].values()
        assert "Book" in {element["name"] for element in classes}
        component, = project["diagrams"]["ComponentDiagram"]
        assert component["model"]["elements"] == {}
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


# ---------------------------------------------------------------------------
# LLM / Database / RAG round-trip
# ---------------------------------------------------------------------------

@pytest.fixture
def llm_db_rag_component_diagram():
    """WME diagram with llm/db/rag Components + uses edges from an agent.

    Mirrors the WME BPMN→Component derivation output for an agent that calls
    an LLM, queries a DB, and reads a RAG store.
    """
    return {
        "title": "LLM DB RAG Diagram",
        "model": {
            "version": "3.0.0",
            "type": "ComponentDiagram",
            "size": {"width": 1200, "height": 600},
            "elements": {
                "agent-1": {
                    "id": "agent-1", "name": "ResearchAgent", "type": "Component",
                    "owner": None,
                    "bounds": {"x": 100, "y": 200, "width": 160, "height": 80},
                    "stereotype": "solution", "displayStereotype": True,
                },
                "llm-1": {
                    "id": "llm-1", "name": "GPT4", "type": "Component",
                    "owner": None,
                    "bounds": {"x": 400, "y": 80, "width": 160, "height": 80},
                    "stereotype": "llm", "displayStereotype": True,
                },
                "db-1": {
                    "id": "db-1", "name": "OrdersDB", "type": "Component",
                    "owner": None,
                    "bounds": {"x": 400, "y": 200, "width": 160, "height": 80},
                    "stereotype": "db", "displayStereotype": True,
                },
                "rag-1": {
                    "id": "rag-1", "name": "KnowledgeBase", "type": "Component",
                    "owner": None,
                    "bounds": {"x": 400, "y": 320, "width": 160, "height": 80},
                    "stereotype": "rag", "displayStereotype": True,
                },
            },
            "relationships": {
                "uses-llm": {
                    "id": "uses-llm", "name": "", "type": "ComponentDependency",
                    "owner": None,
                    "bounds": {"x": 260, "y": 120, "width": 140, "height": 1},
                    "path": [{"x": 0, "y": 0}, {"x": 140, "y": 0}],
                    "source": {"element": "agent-1", "direction": "Right"},
                    "target": {"element": "llm-1", "direction": "Left"},
                    "isManuallyLayouted": False,
                    "stereotype": "uses",
                },
                "uses-db": {
                    "id": "uses-db", "name": "", "type": "ComponentDependency",
                    "owner": None,
                    "bounds": {"x": 260, "y": 240, "width": 140, "height": 1},
                    "path": [{"x": 0, "y": 0}, {"x": 140, "y": 0}],
                    "source": {"element": "agent-1", "direction": "Right"},
                    "target": {"element": "db-1", "direction": "Left"},
                    "isManuallyLayouted": False,
                    "stereotype": "uses",
                },
                "uses-rag": {
                    "id": "uses-rag", "name": "", "type": "ComponentDependency",
                    "owner": None,
                    "bounds": {"x": 260, "y": 360, "width": 140, "height": 1},
                    "path": [{"x": 0, "y": 0}, {"x": 140, "y": 0}],
                    "source": {"element": "agent-1", "direction": "Right"},
                    "target": {"element": "rag-1", "direction": "Left"},
                    "isManuallyLayouted": False,
                    "stereotype": "uses",
                },
            },
            "interactive": {"elements": {}, "relationships": {}},
            "assessments": {},
        },
    }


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
        """Regression guard: before 04a the uses edges were silently dropped."""
        model = process_component_diagram(llm_db_rag_component_diagram)
        agentic_edges = [r for r in model.relationships
                         if isinstance(r, AgenticEdge)]
        assert len(agentic_edges) == 3
        for edge in agentic_edges:
            assert edge.kind is AgenticEdgeKind.USES

    def test_export_emits_correct_subtype_tokens(self, llm_db_rag_component_diagram):
        """Round-trip: import then export must emit llm/db/rag, never 'tool'."""
        model = process_component_diagram(llm_db_rag_component_diagram)
        out = component_object_to_json(model)
        llm_elem = out["elements"]["llm-1"]
        db_elem = out["elements"]["db-1"]
        rag_elem = out["elements"]["rag-1"]
        assert "llm" in llm_elem["stereotype"].split()
        assert "db" in db_elem["stereotype"].split()
        assert "rag" in rag_elem["stereotype"].split()
        # Most-derived-first: none of these should emit as plain 'tool'.
        assert "tool" not in llm_elem["stereotype"].split()
        assert "tool" not in db_elem["stereotype"].split()
        assert "tool" not in rag_elem["stereotype"].split()
