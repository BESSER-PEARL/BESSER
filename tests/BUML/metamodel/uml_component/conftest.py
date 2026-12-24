"""Shared fixtures for the UML Component metamodel tests.

Three reusable, well-formed models. ``minimal_component_model`` and
``subsystem_model`` are pure-UML ``ComponentModel``s; ``agent_swarm_model`` is
an ``AgenticComponentModel`` -- complete enough to cover a realistic agent
swarm (agents in agent categories, skills, tools and agentic edges).
"""

import pytest

from besser.BUML.metamodel.uml_component import (
    AgentCategory, AgenticComponent, AgenticComponentModel, AgenticEdge,
    AgenticEdgeKind, Component, ComponentDependency, ComponentModel, Interface,
    InterfaceProvided, InterfaceRequired, Locality, Skill,
    Subsystem, Tool,
)


@pytest.fixture
def minimal_component_model() -> ComponentModel:
    """Two plain Components dependent on one another via an Interface."""
    a = Component("ComponentA")
    b = Component("ComponentB")
    iface = Interface("Iface")
    provided = InterfaceProvided(a, iface, name="a_provides")
    required = InterfaceRequired(b, iface, name="b_requires")
    return ComponentModel(
        "minimal_component_model",
        components={a, b},
        interfaces={iface},
        relationships={provided, required},
    )


@pytest.fixture
def agent_swarm_model() -> AgenticComponentModel:
    """A swarm with capabilities and a supervisor."""
    advisor = AgenticComponent(
        "code_advisor",
        agent_category=AgentCategory.SOLUTION,
        process_model_refs=["proc_unp"],
    )
    supervisor = AgenticComponent(
        "reviewer_supervisor",
        agent_category=AgentCategory.SUPERVISION,
        process_model_refs=["proc_unp"],
    )
    developer = AgenticComponent(
        "developer_agent", agent_category=AgentCategory.SOLUTION, process_model_refs=["proc_unp"]
    )
    llm = Component(
        "llm_endpoint",
        locality=Locality.EXTERNAL,
    )

    skill_search = Skill("code_search")
    tool_git = Tool("git_client")
    knows_skill = AgenticEdge(advisor, skill_search, kind=AgenticEdgeKind.KNOWS,
                             name="advisor_knows_search")
    uses_tool = AgenticEdge(advisor, tool_git, kind=AgenticEdgeKind.USES,
                            name="advisor_uses_git")
    sup_knows = AgenticEdge(supervisor, skill_search, kind=AgenticEdgeKind.KNOWS,
                            name="supervisor_knows_search")
    sup_uses = AgenticEdge(supervisor, tool_git, kind=AgenticEdgeKind.USES,
                           name="supervisor_uses_git")
    supervises = AgenticEdge(supervisor, developer, kind=AgenticEdgeKind.SUPERVISES)
    llm_dep = ComponentDependency(advisor, llm, name="advisor_uses_llm")

    return AgenticComponentModel(
        "agent_swarm_model",
        components={advisor, supervisor, developer, llm, skill_search, tool_git},
        relationships={
            knows_skill, uses_tool, sup_knows, sup_uses, supervises, llm_dep,
        },
    )


@pytest.fixture
def subsystem_model() -> ComponentModel:
    """A Subsystem containing two child Components."""
    a = Component("ChildA")
    b = Component("ChildB")
    sub = Subsystem("Cluster", children={a, b})
    return ComponentModel(
        "subsystem_model",
        components={sub, a, b},
    )
