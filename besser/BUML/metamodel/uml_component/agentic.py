"""Agent roles, capabilities and typed dependencies for UML Component models."""

from collections import defaultdict
from enum import Enum
from typing import List

from ._stereotypes import tokenise_component_stereotype as _tokenise_component_stereotype
from besser.BUML.metamodel.uml_component.uml_component import (
    Component,
    ComponentDependency,
    ComponentModel,
    Interface,
    InterfaceProvided,
    InterfaceRequired,
)


# ---------------------------------------------------------------------------
# Enumerations (plain enum.Enum; .value strings match the WME stereotype
# strings so converters can map by value)
# ---------------------------------------------------------------------------

class AgentCategory(Enum):
    """The agent's role in a multi-agent governance pattern.

    ``NONE`` marks an ``AgenticComponent`` whose role has not yet been
    specified (it is still an agent -- being an ``AgenticComponent`` is what
    makes it one). The other four values describe agent roles common to
    multi-agent governance patterns (Solution does domain work, Supervision
    evaluates / approves, Consensus mediates merge / decision, Collaboration
    orchestrates dispatch). Not tied to any specific agent framework or
    taxonomy -- worked examples (e.g. MOSAICO UNP) are use-case-level
    illustrations only.
    """
    NONE = "none"
    SOLUTION = "solution"
    SUPERVISION = "supervision"
    CONSENSUS = "consensus"
    COLLABORATION = "collaboration"


class AgenticEdgeKind(Enum):
    """The five agentic dependency stereotypes in the Component profile."""
    KNOWS = "knows"
    USES = "uses"
    SUPERVISES = "supervises"
    SUBMITS = "submits"
    COLLABORATES = "collaborates"


class CollaborationDirection(Enum):
    """Whether a Component collaboration applies in one or both directions."""

    DIRECTED = "directed"
    RECIPROCAL = "reciprocal"


_EDGE_KIND_VALUES = {kind.value for kind in AgenticEdgeKind}
_BINDABLE_EDGE_KINDS = {AgenticEdgeKind.KNOWS, AgenticEdgeKind.USES}
_DIRECTED_EDGE_ROLES = {
    AgenticEdgeKind.SUPERVISES: (AgentCategory.SUPERVISION, AgentCategory.SOLUTION),
    AgenticEdgeKind.SUBMITS: (AgentCategory.SOLUTION, AgentCategory.SUPERVISION),
}


# ---------------------------------------------------------------------------
# Agentic components (the agent profile is an AgenticComponent subclass
# rather than fields on the base Component)
# ---------------------------------------------------------------------------

class AgenticComponent(Component):
    """An agent in a collaborative-agent swarm.

    A ``Component`` carrying the agentic profile as typed slots. The base
    ``Component`` is pure UML 2.5; ``AgenticComponent`` adds the swarm intent:
    an agent role. The cross-diagram links (``process_model_refs``,
    ``agent_model_ref``) are inherited from ``Component``.

    Args:
        name (str): The component label.
        agent_category (AgentCategory): The agent's role. ``NONE`` (default)
            means "agent, role not yet specified".
        process_model_refs (List[str]): Cross-diagram IDs of the BPMN diagrams
            this agent participates in. Default ``[]``.
        locality, realizes, agent_model_ref, stereotypes, layout, metadata,
            timestamp: Inherited from ``Component``.

    Attributes:
        agent_category (AgentCategory): The agent role.
    """

    def __init__(self, name: str = "", agent_category: AgentCategory = None,
                 process_model_refs: List[str] = None,
                 locality=None, realizes: List[str] = None,
                 stereotypes: List[str] = None, layout: dict = None,
                 metadata=None, timestamp=None, agent_model_ref: str = None):
        super().__init__(name=name, locality=locality, realizes=realizes,
                         stereotypes=stereotypes, layout=layout,
                         metadata=metadata, timestamp=timestamp,
                         process_model_refs=process_model_refs,
                         agent_model_ref=agent_model_ref)
        self.agent_category = (agent_category
                               if agent_category is not None
                               else AgentCategory.NONE)

    @property
    def agent_category(self) -> AgentCategory:
        """AgentCategory: Get the agent role."""
        return self.__agent_category

    @agent_category.setter
    def agent_category(self, agent_category: AgentCategory):
        """AgentCategory: Set the agent role.

        Raises:
            TypeError: if not an AgentCategory.
        """
        if not isinstance(agent_category, AgentCategory):
            raise TypeError(
                f"agent_category must be an AgentCategory, "
                f"got {type(agent_category).__name__}"
            )
        self.__agent_category = agent_category


class Skill(Component):
    """A capability an agent can exercise.

    A plain ``Component`` (not an agent -- it carries no agentic profile);
    subclassed for typed ``isinstance`` checks and generator targeting. It is
    part of the agentic-notation vocabulary, hence its home in ``agentic.py``.
    """


class Tool(Component):
    """A concrete external integration an agent can call.

    Like ``Skill``, a plain ``Component`` -- a capability, not an agent.
    """


class LLM(Tool):
    """A large-language-model capability an agent calls.

    A ``Tool`` subclass: an LLM is tool-like, so an agent reaches it by an
    ``AgenticEdge[USES]`` exactly like any Tool. Derived by the web editor's
    BPMN-to-Component transform from an agent-state body whose
    ``replyType == 'llm'``. It carries no model id; provider selection is not
    modelled on the Component view.
    """


class Database(Tool):
    """A database an agent queries (agent-state body ``replyType == 'db_reply'``).

    A ``Tool`` subclass (reached by a «uses» edge). The Component name carries
    the DB's custom name (WME ``dbCustomName``); query mode / operation are not
    modelled on the Component view.
    """


class RAG(Tool):
    """A retrieval-augmented-generation store an agent reads (agent-state body
    ``replyType == 'rag'``).

    A ``Tool`` subclass. The Component name carries the RAG database name
    (WME ``ragDatabaseName``).
    """


# ---------------------------------------------------------------------------
# Agentic relationships
# ---------------------------------------------------------------------------

class AgenticEdge(ComponentDependency):
    """A typed dependency between an agent and another agent or capability.

    KNOWS and USES may carry an explicit (required, provided) interface pair.
    Role and interface ownership checks run against the assembled model.
    COLLABORATES stores one relationship per unordered pair. An omitted
    collaboration_direction represents a legacy reciprocal relationship.
    """

    def __init__(self, source: AgenticComponent, target: Component, kind: AgenticEdgeKind,
                 name: str = "", stereotypes: List[str] = None,
                 layout: dict = None, metadata=None, timestamp=None, *,
                 interface_binding: tuple[Interface, Interface] | None = None,
                 collaboration_direction: CollaborationDirection | None = None):
        if not isinstance(kind, AgenticEdgeKind):
            raise TypeError(
                f"kind must be an AgenticEdgeKind, got {type(kind).__name__}"
            )
        # Set kind BEFORE source/target so _check_endpoint can read it.
        self.__kind = kind
        super().__init__(source=source, target=target, name=name,
                         stereotypes=stereotypes, layout=layout,
                         metadata=metadata, timestamp=timestamp)
        self.interface_binding = interface_binding
        self.collaboration_direction = collaboration_direction
        self._check_stereotypes()

    @property
    def kind(self) -> AgenticEdgeKind:
        """AgenticEdgeKind: Get the edge kind."""
        return self.__kind

    @kind.setter
    def kind(self, kind: AgenticEdgeKind):
        """AgenticEdgeKind: Set the edge kind. Re-validates the current
        (source, target) against the new kind.

        Raises:
            TypeError: if not an AgenticEdgeKind, or if the current source/target
                are not consistent with the new kind.
            ValueError: if a stereotype or explicit collaboration direction
                conflicts with the new kind.
        """
        if not isinstance(kind, AgenticEdgeKind):
            raise TypeError(
                f"kind must be an AgenticEdgeKind, got {type(kind).__name__}"
            )
        previous, self.__kind = self.__kind, kind
        try:
            self._check_endpoint(self.source, "source")
            self._check_endpoint(self.target, "target")
            self._check_collaboration_direction(self.collaboration_direction)
            self._check_stereotypes()
        except (TypeError, ValueError):
            self.__kind = previous
            raise

    @property
    def interface_binding(self) -> tuple[Interface, Interface] | None:
        """The explicitly declared (required, provided) pair, if present."""
        return self.__interface_binding

    @interface_binding.setter
    def interface_binding(self, binding: tuple[Interface, Interface] | None):
        if binding is not None:
            if self.kind not in _BINDABLE_EDGE_KINDS:
                raise TypeError(f"AgenticEdge[{self.kind.name}] does not support an interface binding.")
            if not isinstance(binding, tuple) or len(binding) != 2 or not all(
                isinstance(interface, Interface) for interface in binding
            ):
                raise TypeError("interface_binding must be a (required, provided) pair of Interface instances.")
        self.__interface_binding = binding

    @property
    def collaboration_direction(self) -> CollaborationDirection | None:
        """Return the declared direction. None on COLLABORATES means reciprocal."""
        return self.__collaboration_direction

    @collaboration_direction.setter
    def collaboration_direction(self, direction: CollaborationDirection | None):
        self._check_collaboration_direction(direction)
        self.__collaboration_direction = direction

    def _check_collaboration_direction(self, direction: CollaborationDirection | None):
        if direction is None:
            return
        if not isinstance(direction, CollaborationDirection):
            raise TypeError("collaboration_direction must be a CollaborationDirection.")
        if self.kind is not AgenticEdgeKind.COLLABORATES:
            raise ValueError("collaboration_direction can only be set on COLLABORATES.")

    def _check_endpoint(self, endpoint, role: str):
        """Per-kind construction-time endpoint type rule."""
        kind = self.__kind
        if role == "source":
            expected = AgenticComponent
        elif kind is AgenticEdgeKind.KNOWS:
            expected = Skill
        elif kind is AgenticEdgeKind.USES:
            if isinstance(endpoint, Component) and not isinstance(endpoint, (AgenticComponent, Skill)):
                return
            raise TypeError(f"AgenticEdge[USES] target must be a Tool or other resource Component, "
                            f"got {type(endpoint).__name__}")
        else:
            expected = AgenticComponent
        if not isinstance(endpoint, expected):
            raise TypeError(f"AgenticEdge[{kind.name}] {role} must have type {expected.__name__}, "
                            f"got {type(endpoint).__name__}")

    def _check_stereotypes(self):
        """Free-form stereotypes must preserve the edge's declared kind."""
        raw = " ".join(self.stereotypes)
        if "{permission:" in raw.lower():
            raise ValueError(f"AgenticEdge[{self.kind.name}] '{self.name}' cannot carry a permission suffix.")
        for token in _tokenise_component_stereotype(raw):
            if token in _EDGE_KIND_VALUES and token != self.kind.value:
                raise ValueError(f"AgenticEdge[{self.kind.name}] '{self.name}' also declares the kind '{token}'.")

    @staticmethod
    def _validate_profile(model, edges, errors):
        collaborations = set()
        required, provided = _interface_indices(model.relationships)
        for edge in edges:
            try:
                edge._check_endpoint(edge.source, "source")
                edge._check_endpoint(edge.target, "target")
            except TypeError as exc:
                errors.append(f"{exc} (relationship '{edge.name}').")
                continue
            try:
                edge._check_stereotypes()
                edge._check_collaboration_direction(edge.collaboration_direction)
            except (TypeError, ValueError) as exc:
                errors.append(str(exc))
            if edge.kind in _BINDABLE_EDGE_KINDS:
                try:
                    edge._resolve_binding(model.interfaces, required[edge.source], provided[edge.target])
                except ValueError as exc:
                    errors.append(str(exc))
            else:
                edge._validate_roles(errors)
                if edge.kind is AgenticEdgeKind.COLLABORATES:
                    pair = frozenset((edge.source, edge.target))
                    if pair in collaborations:
                        errors.append(f"Duplicate COLLABORATES between '{edge.source.name}' and "
                                      f"'{edge.target.name}'. Only one collaboration is allowed per unordered pair.")
                    collaborations.add(pair)

    def _validate_roles(self, errors: list):
        """Check relationship direction and collaboration between peers."""
        source_role = self.source.agent_category
        target_role = self.target.agent_category
        label = f"AgenticEdge[{self.kind.name}] '{self.name}' ('{self.source.name}' -> '{self.target.name}')"
        expected_roles = _DIRECTED_EDGE_ROLES.get(self.kind)
        if expected_roles is not None and (source_role, target_role) != expected_roles:
            source, target = expected_roles
            errors.append(f"{label} must go from a {source.value} agent to a {target.value} agent.")
        if self.kind is AgenticEdgeKind.COLLABORATES and (
            self.source is self.target or source_role is not target_role
        ):
            errors.append(f"{label} must connect two distinct agents with the same role.")

    def _resolve_binding(self, interfaces: set, required_interfaces: set,
                         provided_interfaces: set) -> tuple[Interface, Interface] | None:
        label = f"AgenticEdge[{self.kind.name}] '{self.name}' ('{self.source.name}' -> '{self.target.name}')"
        if self.interface_binding is None:
            if len(provided_interfaces) > 1:
                raise ValueError(f"{label} needs an explicit interface binding because "
                                 f"'{self.target.name}' provides multiple interfaces.")
            if not provided_interfaces:
                return None
            provided, = provided_interfaces
            if provided not in interfaces:
                raise ValueError(f"{label} provided interface is not in the model.")
            return provided, provided

        required, provided = self.interface_binding
        problems = []
        if required not in interfaces:
            problems.append(f"required interface '{required.name}' is not in the model")
        elif required not in required_interfaces:
            problems.append(f"interface '{required.name}' must be required by '{self.source.name}'")
        if provided not in interfaces:
            problems.append(f"provided interface '{provided.name}' is not in the model")
        elif provided not in provided_interfaces:
            problems.append(f"interface '{provided.name}' must be provided by '{self.target.name}'")
        if problems:
            raise ValueError(f"{label} has an invalid interface binding. " + ". ".join(problems) + ".")
        return required, provided


def _interface_indices(relationships: set) -> tuple[dict, dict]:
    """Index ownership once when validating several capability dependencies."""
    required, provided = defaultdict(set), defaultdict(set)
    for rel in relationships:
        if isinstance(rel, InterfaceRequired):
            required[rel.source].add(rel.target)
        elif isinstance(rel, InterfaceProvided):
            provided[rel.source].add(rel.target)
    return required, provided


def validate_agentic_edges(model: ComponentModel, raise_exception: bool = True) -> list[str]:
    """Check the relationships that must be valid to export the agentic profile."""
    edges = [rel for rel in model.relationships if isinstance(rel, AgenticEdge)]
    if not edges:
        return []
    capabilities = [edge for edge in edges if edge.kind in _BINDABLE_EDGE_KINDS]
    consumers = {edge.source for edge in capabilities}
    providers = {edge.target for edge in capabilities}
    ownership = [rel for rel in model.relationships
                 if (isinstance(rel, InterfaceRequired) and rel.source in consumers)
                 or (isinstance(rel, InterfaceProvided) and rel.source in providers)]
    errors = []
    model._validate_endpoint_references(errors, relationships=edges + ownership)
    model._validate_relationship_endpoint_types(errors, relationships=ownership)
    AgenticEdge._validate_profile(model, edges, errors)
    if errors and raise_exception:
        raise ValueError("\n".join(errors))
    return errors


# ---------------------------------------------------------------------------
# Root model
# ---------------------------------------------------------------------------

class AgenticComponentModel(ComponentModel):
    """A UML Component model with capability binding and agent role validation."""

    def add_provided_interface(self, provider: Component, interface: Interface) -> None:
        """Edit a provider, preserving shorthand bindings when it gains a second interface.

        Register the interface in this model and add the provision. Repeating
        an existing provision is a no-op. Use ordinary relationship construction
        to load a snapshot, whose insertion order has no semantic meaning.
        """
        provision = InterfaceProvided(provider, interface)
        components = self.all_components()
        if provider not in components:
            raise ValueError("The provider must belong to the model.")
        required, provided = _interface_indices(self.relationships)
        previous = provided[provider]
        if interface in previous:
            self.add_interface(interface)
            return
        if len(previous) == 1:
            original, = previous
            shorthand = [edge for edge in self.agentic_edges(target=provider)
                         if edge.kind in _BINDABLE_EDGE_KINDS and edge.interface_binding is None]
            agents = {edge.source for edge in shorthand}
            if shorthand and (original not in self.interfaces or not agents <= components):
                raise ValueError("The original interface and its consuming agents must belong to the model.")
            requirements = [InterfaceRequired(agent, original) for agent in agents if original not in required[agent]]
            for requirement in requirements:
                self.add_relationship(requirement)
            for edge in shorthand:
                edge.interface_binding = (original, original)
        self.add_interface(interface)
        self.add_relationship(provision)

    def agentic_edges(self, *, source: Component | None = None,
                      target: Component | None = None) -> set[AgenticEdge]:
        """Return agentic edges matching the supplied endpoints.

        Reciprocal collaborations, including legacy edges, match in either direction.
        """
        edges = set()
        for edge in self.relationships:
            if not isinstance(edge, AgenticEdge):
                continue
            if (source is None or edge.source is source) and (target is None or edge.target is target):
                edges.add(edge)
            elif (edge.kind is AgenticEdgeKind.COLLABORATES
                  and edge.collaboration_direction in (None, CollaborationDirection.RECIPROCAL)
                  and (source is None or edge.target is source)
                  and (target is None or edge.source is target)):
                edges.add(edge)
        return edges

    def resolve_interface_binding(self, edge: AgenticEdge) -> tuple[Interface, Interface] | None:
        """Return an edge's effective (required, provided) interface pair.

        With a single provided interface the edge itself implies a requirement
        for that same interface. A provider with no declared interfaces can
        still be referenced by a capability dependency.

        Raises:
            ValueError: if the binding is ambiguous or the interfaces are
                missing from the model or wired to the wrong components.
        """
        if edge.kind not in _BINDABLE_EDGE_KINDS:
            return None
        required, provided = _interface_indices(self.relationships)
        return edge._resolve_binding(self.interfaces, required[edge.source], provided[edge.target])

    def _warn_structural_smells(self, warnings: list):
        """Include agents without process references in model warnings."""
        super()._warn_structural_smells(warnings)
        for component in self.all_components():
            if not isinstance(component, AgenticComponent):
                continue
            # W2 -- agent with no process_model_refs.
            if not component.process_model_refs:
                warnings.append(
                    f"AgenticComponent '{component.name}' appears in no BPMN "
                    f"process (process_model_refs is empty)."
                )

    def __repr__(self):
        return (f"AgenticComponentModel(name='{self.name}', "
                f"components={len(self.components)}, interfaces={len(self.interfaces)}, "
                f"relationships={len(self.relationships)})")
