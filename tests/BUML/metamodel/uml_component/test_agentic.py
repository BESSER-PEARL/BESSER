"""Construction, validation and navigation of agentic Component models."""

import pytest

from besser.BUML.metamodel.uml_component import (
    AgentCategory, AgenticComponent, AgenticComponentModel, AgenticEdge,
    AgenticEdgeKind, CollaborationDirection, Component, ComponentDependency, ComponentModel, Interface,
    InterfaceProvided, InterfaceRequired, Locality, Skill, Tool,
)


# ---------------------------------------------------------------------------
# Group 1 -- construction validation
# ---------------------------------------------------------------------------

def test_agentic_subtypes_instantiate():
    assert isinstance(AgenticComponent(), Component)
    assert isinstance(Skill(), Component)
    assert isinstance(Tool(), Component)
    assert isinstance(
        AgenticEdge(AgenticComponent(), Skill(), kind=AgenticEdgeKind.KNOWS),
        ComponentDependency,
    )
    assert isinstance(AgenticComponentModel("m"), ComponentModel)


def test_agentic_component_carries_agent_profile():
    a = AgenticComponent(
        "agent", agent_category=AgentCategory.SOLUTION,
        process_model_refs=["proc_a"],
    )
    assert a.agent_category is AgentCategory.SOLUTION
    assert a.process_model_refs == ["proc_a"]


def test_agentic_component_default_category_is_none():
    """NONE = agent whose role is not yet specified."""
    assert AgenticComponent("a").agent_category is AgentCategory.NONE


def test_agentic_component_inherits_base_fields():
    a = AgenticComponent("a", locality=Locality.EXTERNAL, realizes=["ClassA"])
    assert a.locality is Locality.EXTERNAL
    assert a.realizes == ["ClassA"]


def test_agent_category_is_type_checked():
    with pytest.raises(TypeError):
        AgenticComponent("c", agent_category="solution")


def test_process_model_refs_must_be_list_of_str():
    a = AgenticComponent("c", process_model_refs=["proc_b"])
    assert a.process_model_refs == ["proc_b"]
    with pytest.raises(TypeError):
        AgenticComponent("c", process_model_refs=[None])


def test_complete_profile_vocabulary():
    assert {kind.value for kind in AgenticEdgeKind} == {
        "knows", "uses", "supervises", "submits", "collaborates",
    }


def test_agentic_edge_knows_requires_agent_source_skill_target():
    kind = AgenticEdgeKind.KNOWS
    agent = AgenticComponent("a", agent_category=AgentCategory.SOLUTION)
    AgenticEdge(agent, Skill("s"), kind=kind)
    with pytest.raises(TypeError):
        AgenticEdge(agent, Tool("t"), kind=kind)
    with pytest.raises(TypeError):
        AgenticEdge(Component("plain"), Skill("s"), kind=kind)


def test_agentic_edge_uses_requires_agent_source_resource_target():
    agent = AgenticComponent("a", agent_category=AgentCategory.SOLUTION)
    AgenticEdge(agent, Tool("t"), kind=AgenticEdgeKind.USES)
    AgenticEdge(agent, Component("service"), kind=AgenticEdgeKind.USES)
    with pytest.raises(TypeError):
        AgenticEdge(agent, Skill("s"), kind=AgenticEdgeKind.USES)
    with pytest.raises(TypeError):
        AgenticEdge(agent, AgenticComponent("peer"), kind=AgenticEdgeKind.USES)


def test_agentic_edge_agent_to_agent_requires_agentic_components():
    a = AgenticComponent("a", agent_category=AgentCategory.SOLUTION)
    b = AgenticComponent("b", agent_category=AgentCategory.SUPERVISION)
    AgenticEdge(a, b, kind=AgenticEdgeKind.SUPERVISES)
    AgenticEdge(a, b, kind=AgenticEdgeKind.SUBMITS)
    AgenticEdge(a, b, kind=AgenticEdgeKind.COLLABORATES)
    with pytest.raises(TypeError):
        AgenticEdge(Component("plain"), b, kind=AgenticEdgeKind.SUBMITS)
    with pytest.raises(TypeError):
        AgenticEdge(a, Interface("i"), kind=AgenticEdgeKind.SUBMITS)


def test_agentic_edge_kind_must_be_enum():
    a = AgenticComponent("a")
    b = AgenticComponent("b")
    with pytest.raises(TypeError):
        AgenticEdge(a, b, kind="submits")


def test_agentic_edge_kind_setter_rechecks_endpoints():
    agent = AgenticComponent("a", agent_category=AgentCategory.SOLUTION)
    skill = Skill("s")
    edge = AgenticEdge(agent, skill, kind=AgenticEdgeKind.KNOWS)
    # A skill is a KNOWS target.
    with pytest.raises(TypeError):
        edge.kind = AgenticEdgeKind.USES
    # Kind unchanged after the failed setter.
    assert edge.kind == AgenticEdgeKind.KNOWS


# ---------------------------------------------------------------------------
# Group 3 -- AgenticComponentModel.validate()
# ---------------------------------------------------------------------------

def test_validate_passes_for_well_formed_swarm(agent_swarm_model):
    result = agent_swarm_model.validate(raise_exception=False)
    assert result["success"] is True
    assert result["errors"] == []


@pytest.mark.parametrize(("kind", "source_role", "target_role", "valid"), [
    ("SUPERVISES", AgentCategory.SUPERVISION, AgentCategory.SOLUTION, True),
    ("SUPERVISES", AgentCategory.SOLUTION, AgentCategory.SUPERVISION, False),
    ("SUBMITS", AgentCategory.SOLUTION, AgentCategory.SUPERVISION, True),
    ("SUBMITS", AgentCategory.SUPERVISION, AgentCategory.SOLUTION, False),
    ("SUPERVISES", AgentCategory.NONE, AgentCategory.SOLUTION, False),
    ("SUPERVISES", AgentCategory.SUPERVISION, AgentCategory.NONE, False),
    ("SUBMITS", AgentCategory.NONE, AgentCategory.SUPERVISION, False),
    ("SUBMITS", AgentCategory.SOLUTION, AgentCategory.NONE, False),
])
def test_agentic_edge_roles(kind, source_role, target_role, valid):
    source = AgenticComponent("Source", agent_category=source_role)
    target = AgenticComponent("Target", agent_category=target_role)
    edge = AgenticEdge(source, target, AgenticEdgeKind[kind])
    model = AgenticComponentModel("m", components={source, target}, relationships={edge})
    result = model.validate(raise_exception=False)
    assert result["success"] is valid
    if not valid:
        assert f"AgenticEdge[{kind}]" in result["errors"][0]


@pytest.mark.parametrize("source_role", list(AgentCategory))
@pytest.mark.parametrize("target_role", list(AgentCategory))
def test_collaboration_requires_equal_roles(source_role, target_role):
    source = AgenticComponent("Source", agent_category=source_role)
    target = AgenticComponent("Target", agent_category=target_role)
    edge = AgenticEdge(source, target, AgenticEdgeKind.COLLABORATES, name="peers")
    model = AgenticComponentModel("m", components={source, target}, relationships={edge})

    if source_role is target_role:
        assert model.validate()["success"]
    else:
        with pytest.raises(ValueError, match=r"AgenticEdge\[COLLABORATES\] 'peers'.*same role"):
            model.validate()


@pytest.mark.parametrize("role", list(AgentCategory))
def test_collaboration_rejects_self_links(role):
    agent = AgenticComponent("Agent", agent_category=role)
    edge = AgenticEdge(agent, agent, AgenticEdgeKind.COLLABORATES)
    model = AgenticComponentModel("m", components={agent}, relationships={edge})

    with pytest.raises(ValueError, match="two distinct agents"):
        model.validate()


@pytest.mark.parametrize("direction", [None, *CollaborationDirection])
def test_collaboration_lookup_respects_direction(direction):
    a = AgenticComponent("A", agent_category=AgentCategory.SOLUTION)
    b = AgenticComponent("B", agent_category=AgentCategory.SOLUTION)
    collaboration = AgenticEdge(a, b, AgenticEdgeKind.COLLABORATES, collaboration_direction=direction)
    provider = Tool("T")
    uses = AgenticEdge(a, provider, AgenticEdgeKind.USES)
    model = AgenticComponentModel("m", components={a, b, provider}, relationships={collaboration, uses})
    reverse_matches = set() if direction is CollaborationDirection.DIRECTED else {collaboration}
    assert model.agentic_edges(source=a, target=b) == {collaboration}
    assert model.agentic_edges(source=a) == {collaboration, uses}
    assert model.agentic_edges(target=b) == {collaboration}
    assert model.agentic_edges(source=b, target=a) == reverse_matches
    assert model.agentic_edges(source=b) == reverse_matches
    assert model.agentic_edges(target=a) == reverse_matches
    assert model.agentic_edges(source=provider) == set()
    assert model.validate()["success"]


@pytest.mark.parametrize("direction", [None, *CollaborationDirection])
def test_collaboration_is_unique_per_unordered_pair(direction):
    a, b = AgenticComponent("A"), AgenticComponent("B")
    model = AgenticComponentModel("m", components={a, b}, relationships={
        AgenticEdge(a, b, AgenticEdgeKind.COLLABORATES, collaboration_direction=direction),
        AgenticEdge(b, a, AgenticEdgeKind.COLLABORATES, collaboration_direction=CollaborationDirection.DIRECTED),
    })
    with pytest.raises(ValueError, match="Duplicate COLLABORATES"):
        model.validate()


def test_collaboration_direction_requires_enum_and_collaboration_kind():
    a, b = AgenticComponent("A"), AgenticComponent("B")
    edge = AgenticEdge(a, b, AgenticEdgeKind.COLLABORATES, collaboration_direction=CollaborationDirection.DIRECTED)
    with pytest.raises(TypeError, match="CollaborationDirection"):
        edge.collaboration_direction = "reciprocal"
    with pytest.raises(ValueError, match="collaboration_direction.*COLLABORATES"):
        edge.kind = AgenticEdgeKind.SUBMITS
    assert edge.kind is AgenticEdgeKind.COLLABORATES
    assert edge.collaboration_direction is CollaborationDirection.DIRECTED

    edge.collaboration_direction = None
    edge.kind = AgenticEdgeKind.SUBMITS
    with pytest.raises(ValueError, match="collaboration_direction.*COLLABORATES"):
        edge.collaboration_direction = CollaborationDirection.RECIPROCAL
    assert edge.collaboration_direction is None


@pytest.mark.parametrize(("kind", "provider_type"), [("KNOWS", Skill), ("USES", Tool)])
def test_capability_interface_binding(kind, provider_type):
    agent = AgenticComponent("Agent")
    provider = provider_type("Provider")
    required, provided, other = Interface("Required"), Interface("Provided"), Interface("Other")
    edge = AgenticEdge(agent, provider, AgenticEdgeKind[kind])
    model = AgenticComponentModel(
        "m", components={agent, provider}, interfaces={required, provided, other}, relationships={edge},
    )
    assert model.resolve_interface_binding(edge) is None
    assert model.validate()["success"]
    model.add_relationship(InterfaceProvided(provider, provided))
    assert model.resolve_interface_binding(edge) == (provided, provided)
    result = model.validate()
    assert result["success"]
    assert not any("no outgoing" in warning for warning in result["warnings"])

    assert edge.interface_binding is None
    assert not any(isinstance(rel, InterfaceRequired) for rel in model.relationships)
    model.add_relationship(InterfaceProvided(provider, other))
    result = model.validate(raise_exception=False)
    assert "explicit interface binding" in result["errors"][0]

    requires = InterfaceRequired(agent, required)
    model.add_relationship(requires)
    edge.interface_binding = (required, provided)
    assert model.resolve_interface_binding(edge) == (required, provided)
    assert model.validate()["success"]

    edge.interface_binding = (provided, required)
    result = model.validate(raise_exception=False)
    assert "required by 'Agent'" in result["errors"][0]
    assert "provided by 'Provider'" in result["errors"][0]

    edge.interface_binding = (required, provided)
    model.remove_interface(required)
    with pytest.raises(ValueError, match="required interface.*model"):
        model.resolve_interface_binding(edge)


@pytest.mark.parametrize(("kind", "provider_type"), [(AgenticEdgeKind.USES, Tool), (AgenticEdgeKind.KNOWS, Skill)])
def test_adding_second_provision_preserves_each_consumers_binding(kind, provider_type):
    provider = provider_type("Repository")
    a, b = AgenticComponent("A"), AgenticComponent("B")
    read, write, client = Interface("Read"), Interface("Write"), Interface("Client")
    first, second = AgenticEdge(a, provider, kind), AgenticEdge(b, provider, kind)
    explicit = AgenticEdge(b, provider, kind, interface_binding=(client, read))
    existing = InterfaceRequired(a, read)
    model = AgenticComponentModel("Team", components={a, b, provider}, interfaces={read, client},
                                  relationships={first, second, explicit, existing, InterfaceRequired(b, client)})

    model.add_provided_interface(provider, read)
    model.add_provided_interface(provider, read)
    assert first.interface_binding is second.interface_binding is None
    model.add_provided_interface(provider, write)
    model.add_provided_interface(provider, write)

    assert first.interface_binding == second.interface_binding == (read, read)
    assert explicit.interface_binding == (client, read)
    assert model.agentic_edges() == {first, second, explicit}
    assert model.interfaces == {client, read, write}
    required = [r for r in model.relationships if isinstance(r, InterfaceRequired) and r.target is read]
    assert existing in required
    assert len(required) == 2
    assert {r.source for r in required} == {a, b}
    assert len([r for r in model.relationships if isinstance(r, InterfaceProvided)]) == 2
    assert model.validate()["success"]


def test_edit_does_not_guess_for_an_already_ambiguous_snapshot():
    agent, tool = AgenticComponent("A"), Tool("T")
    read, write = Interface("Read"), Interface("Write")
    edge = AgenticEdge(agent, tool, AgenticEdgeKind.USES)
    model = AgenticComponentModel("Team", components={agent, tool}, interfaces={read, write},
                                  relationships={edge, InterfaceProvided(tool, read), InterfaceProvided(tool, write)})
    model.add_provided_interface(tool, Interface("Search"))
    assert edge.interface_binding is None
    with pytest.raises(ValueError, match="explicit interface binding"):
        model.validate()


def test_validate_agentic_endpoint_types_second_line():
    """The model re-checks AgenticEdge endpoint types as a second line of
    defence against a model wired through the private slots."""
    a = AgenticComponent("a", agent_category=AgentCategory.SOLUTION)
    b = AgenticComponent("b", agent_category=AgentCategory.SUPERVISION)
    edge = AgenticEdge(a, b, kind=AgenticEdgeKind.SUBMITS, name="d")
    plain = Component("plain")
    # Bypass the setter (which would reject) by writing the private slot.
    edge._ComponentRelationship__source = plain
    model = AgenticComponentModel(
        "m", components={plain, b}, relationships={edge},
    )
    result = model.validate(raise_exception=False)
    assert any("source must have type AgenticComponent" in e for e in result["errors"])


def test_agent_with_no_capabilities_has_no_warning():
    agent = AgenticComponent("agent", agent_category=AgentCategory.SOLUTION,
                             process_model_refs=["p"])
    model = AgenticComponentModel("m", components={agent})
    result = model.validate(raise_exception=False)
    assert result["warnings"] == []


def test_w2_agent_with_no_process_refs():
    skill = Skill("s")
    agent = AgenticComponent("agent", agent_category=AgentCategory.SOLUTION)
    knows_skill = AgenticEdge(agent, skill, kind=AgenticEdgeKind.KNOWS, name="h")
    model = AgenticComponentModel(
        "m", components={agent, skill}, relationships={knows_skill},
    )
    result = model.validate(raise_exception=False)
    assert any("process_model_refs is empty" in w for w in result["warnings"])


def test_agentic_component_model_runs_base_checks_too(minimal_component_model):
    """AgenticComponentModel.validate() also runs the base structural checks."""
    a = AgenticComponent("a")
    b = AgenticComponent("b")  # not in the model
    rel = ComponentDependency(a, b, name="dangle")
    model = AgenticComponentModel("m", components={a}, relationships={rel})
    result = model.validate(raise_exception=False)
    assert any("not present in the model" in e for e in result["errors"])


# ---------------------------------------------------------------------------
# Extra -- helpers and re-export
# ---------------------------------------------------------------------------

def test_agentic_edges_helper(agent_swarm_model):
    edges = agent_swarm_model.agentic_edges()
    assert all(isinstance(e, AgenticEdge) for e in edges)
    # 5 AgenticEdge instances in the fixture + 1 ComponentDependency.
    assert len(edges) == 5


def test_profile_has_no_permission_model():
    from besser.BUML.metamodel import uml_component

    assert not hasattr(uml_component, "Permission")
    assert not hasattr(AgenticComponentModel("m"), "permissions")
    assert not hasattr(AgenticEdge(AgenticComponent("a"), Skill("s"), AgenticEdgeKind.KNOWS), "permissions")


def test_extension_names_are_re_exported():
    """The package __init__ re-exports both base and extension names."""
    from besser.BUML.metamodel import uml_component as pkg
    for name in ("AgenticComponent", "Skill", "Tool",
                 "AgenticEdge", "AgenticComponentModel", "AgentCategory",
                 "AgenticEdgeKind", "Component", "ComponentModel", "Locality"):
        assert hasattr(pkg, name), f"{name} not re-exported"


# ---------------------------------------------------------------------------
# LLM / Database / RAG — Tool subclasses
# ---------------------------------------------------------------------------

def test_llm_db_rag_are_tool_subclasses_and_valid_uses_targets():
    from besser.BUML.metamodel.uml_component import (
        AgenticComponent, AgenticEdge, AgenticEdgeKind, Database, LLM, RAG, Tool,
    )
    agent = AgenticComponent(name="Researcher")
    for resource_cls, label in ((LLM, "GPT"), (Database, "orders"), (RAG, "kb")):
        resource = resource_cls(name=label)
        assert isinstance(resource, Tool)
        # USES → Tool rule accepts the subclass with no validator change.
        edge = AgenticEdge(source=agent, target=resource, kind=AgenticEdgeKind.USES)
        assert edge.kind is AgenticEdgeKind.USES


def test_llm_db_rag_re_exported():
    from besser.BUML.metamodel import uml_component as pkg
    for name in ("LLM", "Database", "RAG"):
        assert hasattr(pkg, name), f"{name} not re-exported"
