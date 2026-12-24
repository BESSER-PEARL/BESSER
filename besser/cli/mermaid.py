"""A B-UML model as the text of a Mermaid diagram, which ``besser view`` writes and draws.

:func:`draw` writes a class diagram for a domain and an object model, a state diagram for a state
machine and an agent, and a flowchart for the other kinds. Two rules keep any name drawable: an
element's id is built here (``n_`` and the ASCII letters of its name, so never a word of Mermaid's
own such as ``end``), and its name is only ever a label, escaped by :func:`escape`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable

from besser.BUML.metamodel.bpmn import (
    AgenticGateway,
    AgenticTask,
    BPMNModel,
    CallActivity,
    EndEvent,
    Event,
    Gateway,
    IntermediateEvent,
    LoopCharacteristics,
    Process,
    SubProcess,
    Task,
    TaskType,
)
from besser.BUML.metamodel.bpmn import EventDefinitionType as EventKind
from besser.BUML.metamodel.deployment import DeploymentModel, OnPremises, PublicCluster
from besser.BUML.metamodel.feature_model import Feature, FeatureModel
from besser.BUML.metamodel.kg import KGClass, KGIndividual, KGLiteral, KGProperty, KnowledgeGraph
from besser.BUML.metamodel.nn import NN, TensorOp
from besser.BUML.metamodel.object import ObjectModel
from besser.BUML.metamodel.quantum import Measurement, QuantumCircuit
from besser.BUML.metamodel.state_machine import StateMachine
from besser.BUML.metamodel.state_machine.agent import Agent, ReasoningState
from besser.BUML.metamodel.structural import AssociationClass, DomainModel
from besser.BUML.metamodel.uml_component import ComponentModel
from besser.BUML.metamodel.uml_component import InterfaceProvided as ComponentProvides
from besser.BUML.metamodel.uml_component import InterfaceRequired as ComponentRequires
from besser.BUML.metamodel.uml_deployment import CommunicationPath, DeploymentRelation
from besser.BUML.metamodel.uml_deployment import DeploymentModel as UMLDeploymentModel
from besser.BUML.metamodel.uml_deployment import InterfaceProvided as DeploymentProvides
from besser.BUML.metamodel.uml_deployment import InterfaceRequired as DeploymentRequires
from besser.cli.agent_text import action_text, trigger_text
from besser.cli.summary import _multiplicity, _name, invariant_body
from besser.utilities import sort_by_timestamp

# What a name may hold as it is: letters and digits of any alphabet, spaces, this punctuation, and a "_"
# or "-" between two letters (elsewhere they are Markdown). The rest is written as #code;.
_TO_ESCAPE = re.compile(r"[^\w .,?!/'-]|(?<![^\W_])[_-]|[_-](?![^\W_])")
# A free text (a reply, a constraint) is cut to this many characters: a diagram shows what it is about.
_MAX_TEXT = 80
_VISIBILITY = {"public": "+", "private": "-", "protected": "#", "package": "~"}


@dataclass(frozen=True)
class Drawing:
    """The Mermaid text of one model."""

    text: str
    # How many lines join two elements: Mermaid draws a limited number of them unless configured.
    links: int


def escape(text: Any) -> str:
    """``text`` as a Mermaid label shows it unchanged, on one line, whatever it holds."""
    line = " ".join(str(text).encode("utf-8", "replace").decode("utf-8").split())
    return _TO_ESCAPE.sub(lambda match: f"#{ord(match[0])};", line)


def _cut(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_TEXT else f"{text[:_MAX_TEXT - 3]}..."


def _guillemets(words: Iterable[str]) -> str:
    """``«service, loop»``, escaped; empty without words."""
    inner = ", ".join(escape(word) for word in words if word)
    return f"«{inner}»" if inner else ""


class _Ids:
    """The id of each element: readable, unique in the diagram, and the same from one run to the next."""

    def __init__(self) -> None:
        self._ids: dict[int, str] = {}
        self._used: set[str] = set()

    def __call__(self, element: Any, name: str | None = None) -> str:
        """``element``'s id, made from ``name`` (default: its own) the first time it is asked for."""
        if id(element) not in self._ids:
            base = "n_" + re.sub(r"[^A-Za-z0-9]+", "_", _name(element) if name is None else name).strip("_")
            unique, number = base, 1
            while unique in self._used:
                number += 1
                unique = f"{base}_{number}"
            self._used.add(unique)
            self._ids[id(element)] = unique
        return self._ids[id(element)]

    def __contains__(self, element: Any) -> bool:
        return id(element) in self._ids


# ── class diagrams: domain and object models ────────────────────────────────


class _ClassDiagram:
    """The lines of a classDiagram."""

    def __init__(self) -> None:
        self.ids = _Ids()
        self._lines = ["classDiagram"]
        self._links = 0

    def box(self, element: Any, label: str, members: Iterable[str] = (), stereotype: str = "") -> None:
        """A class box; ``label`` is plain text, ``members`` are lines already escaped."""
        rows = ([f"<<{stereotype}>>"] if stereotype else []) + list(members)
        head = f'  class {self.ids(element, label)}["{escape(label)}"]'
        self._lines += [f"{head} {{", *(f"    {row}" for row in rows), "  }"] if rows else [head]

    def link(self, first: Any, arrow: str, second: Any, label: str = "", ends: tuple[str, str] = ("", "")) -> None:
        near, far = (f'"{end}" ' if end else "" for end in ends)
        for element in (first, second):
            if element not in self.ids:  # a parent the model does not list: Mermaid would show its id
                self.box(element, element.name)
        self._lines.append(f"  {self.ids(first)} {near}{arrow} {far}{self.ids(second)}"
                           + (f" : {escape(label)}" if label else ""))
        self._links += 1

    def note(self, element: Any, lines: Iterable[str]) -> None:
        text = r"\n".join(map(escape, lines))
        self._lines.append(f'  note for {self.ids(element)} "{text}"')

    def drawing(self) -> Drawing:
        if len(self._lines) == 1:  # Mermaid refuses a class diagram without a statement
            self._lines.append("  direction TB")
        return Drawing("\n".join(self._lines) + "\n", self._links)


def _attribute(attribute: Any) -> str:
    """``+pages: int [0..1] = 0 {id}``: an attribute as UML writes it."""
    text = (f"{_VISIBILITY.get(attribute.visibility, '+')}{'/' if attribute.is_derived else ''}"
            f"{escape(attribute.name)}: {escape(_name(attribute.type))}")
    many = attribute.multiplicity
    if (many.min, many.max) != (1, 1):
        text += f" [{_ends(attribute)}]"
    elif attribute.is_optional:
        text += " [0..1]"
    if attribute.default_value is not None:
        text += f" = {escape(getattr(attribute.default_value, 'name', None) or attribute.default_value)}"
    return text + (" " + escape("{id}") if attribute.is_id else "")


def _ends(end: Any) -> str:
    """The multiplicity of ``end``; its star is escaped, since Mermaid reads a pair of them as emphasis."""
    return _multiplicity(end).replace("*", "#42;")


def _method(method: Any) -> str:
    parameters = ", ".join(f"{escape(parameter.name)}: {escape(_name(parameter.type))}"
                           for parameter in method.parameters)
    returns = f" {escape(_name(method.type))}" if method.type is not None else ""
    return f"{_VISIBILITY.get(method.visibility, '+')}{escape(method.name)}({parameters}){returns}"


def _role(end: Any) -> str:
    """What an association line says at ``end``: its role name and multiplicity."""
    return f"{escape(end.name)} {_ends(end)}".strip()


def _domain(model: DomainModel) -> Drawing:
    diagram = _ClassDiagram()
    classes = sort_by_timestamp(model.get_classes())
    for cls in classes:
        diagram.box(cls, cls.name, [*map(_attribute, sort_by_timestamp(cls.attributes)),
                                    *map(_method, sort_by_timestamp(cls.methods))],
                    stereotype="abstract" if cls.is_abstract else "")
    for enumeration in sort_by_timestamp(model.get_enumerations()):
        diagram.box(enumeration, enumeration.name,
                    [escape(literal.name) for literal in sort_by_timestamp(enumeration.literals)], "enumeration")
    for cls in classes:
        for parent in sorted(cls.parents(), key=_name):
            diagram.link(parent, "<|--", cls)
    for association in sort_by_timestamp(model.associations):
        ends = sort_by_timestamp(association.ends)
        if len(ends) != 2:  # Mermaid joins two classes: one of more is a box joined to each
            diagram.box(association, association.name, stereotype="association")
            for end in ends:
                diagram.link(association, "--", end.type, ends=("", _role(end)))
            continue
        first, second = ends
        arrow = (("*" if first.is_composite else "<" if first.is_navigable and not second.is_navigable else "") + "--"
                 + ("*" if second.is_composite else ">" if second.is_navigable and not first.is_navigable else ""))
        diagram.link(first.type, arrow, second.type, association.name, (_role(first), _role(second)))
    for cls in classes:
        if isinstance(cls, AssociationClass):
            for end in sort_by_timestamp(cls.association.ends):
                diagram.link(cls, "..", end.type)
        constraints = sorted((constraint for constraint in model.constraints if constraint.context is cls),
                             key=_name)
        if constraints:
            diagram.note(cls, [_cut(f"{constraint.name}: {invariant_body(constraint.expression)}")
                               for constraint in constraints])
    return diagram.drawing()


def _object(model: ObjectModel) -> Drawing:
    diagram = _ClassDiagram()
    for instance in sort_by_timestamp(model.objects):
        diagram.box(instance, f"{instance.name or ''} : {_name(instance.classifier)}", [
            f"{escape(slot.attribute.name)} = {escape(_cut(_value(slot.value.value)))}" for slot in instance.slots
        ])
    # By name: a script often makes the links from a set, in an order that changes from run to run.
    for link in sorted(model.links, key=lambda link: sorted(end.object.name or "" for end in link.connections)):
        ends = sort_by_timestamp(link.connections)
        if len(ends) != 2:  # as for an association of more than two classes
            diagram.box(link, link.association.name, stereotype="link")
            for end in ends:
                diagram.link(link, "--", end.object, ends=("", escape(end.name)))
            continue
        first, second = ends
        diagram.link(first.object, "--", second.object, link.association.name,
                     (escape(first.name), escape(second.name)))
    return diagram.drawing()


def _value(value: Any) -> str:
    """A slot's value: a text between quotes, an enumeration literal by its name."""
    return f'"{value}"' if isinstance(value, str) else str(getattr(value, "name", value))


# ── state diagrams: state machines and agents ───────────────────────────────


def _states(model: StateMachine) -> Drawing:
    ids, lines, links = _Ids(), ["stateDiagram-v2"], 0
    for state in model.states:
        lines.append(f'  state "{escape(state.name)}" as {ids(state)}')
        does = [action_text(action) for action in (state.body.actions if state.body else [])]
        if isinstance(state, ReasoningState):
            does.append(f"reasoning ({state.llm or model.default_llm_name})")
        if state.fallback_body and state.fallback_body.actions:
            does.append("else " + " + ".join(map(action_text, state.fallback_body.actions)))
        lines += [f"  {ids(state)} : {escape(_cut(text))}" for text in does]
    for state in model.states:
        if state.initial:
            lines.append(f"  [*] --> {ids(state)}")
        for transition in state.transitions:
            trigger = _trigger(transition, isinstance(model, Agent))
            lines.append(f"  {ids(state)} --> {ids(transition.dest)}" + (f" : {escape(trigger)}" if trigger else ""))
            links += 1
        if state.final:
            lines.append(f"  {ids(state)} --> [*]")
    return Drawing("\n".join(lines) + "\n", links)


def _trigger(transition: Any, of_agent: bool) -> str:
    """What makes the machine take ``transition``: ``event [condition]`` as UML writes it, an agent's in
    the words of ``besser info``; empty when nothing has to happen."""
    if transition.is_auto():
        return ""
    if of_agent:
        return trigger_text(transition)
    guard = " and ".join(condition.name for condition in transition.conditions or [])
    return " ".join(filter(None, [transition.event.name if transition.event else "", f"[{guard}]" if guard else ""]))


# ── flowcharts: every other kind ────────────────────────────────────────────

# Shape -> what stands around a node's label.
_BOX, _ROUND, _STADIUM, _CIRCLE, _DOUBLE_CIRCLE = ("[", "]"), ("(", ")"), ("([", "])"), ("((", "))"), ("(((", ")))")
_DIAMOND, _HEXAGON, _CYLINDER, _CALL, _FLAG = ("{", "}"), ("{{", "}}"), ("[(", ")]"), ("[[", "]]"), (">", "]")
_SOLID, _DASHED, _LINE, _DASHED_LINE = "-->", "-.->", "---", "-.-"


class _Flowchart:
    """The lines of a flowchart: nodes, groups that hold nodes, and links."""

    def __init__(self, direction: str) -> None:
        self.ids = _Ids()
        self._lines = [f"flowchart {direction}"]
        self._links: list[str] = []
        self._depth = 1

    def _add(self, line: str) -> None:
        self._lines.append("  " * self._depth + line)

    def node(self, element: Any, *rows: str, shape: tuple[str, str] = _BOX, name: str | None = None) -> None:
        """A node whose label is ``rows``, already escaped, one per line; ``name`` is what its id is made of."""
        # Not <br/>: with it, Mermaid 11 and 12 read the escaped text a second time.
        label = r"\n".join(filter(None, rows)) or " "
        self._add(f'{self.ids(element, name)}{shape[0]}"{label}"{shape[1]}')

    def group(self, element: Any, *rows: str, fill: Callable[[], None]) -> None:
        """A box around the nodes ``fill`` adds, its label on one line: Mermaid 11 draws nodes over a second."""
        self._add(f'subgraph {self.ids(element)}["{" ".join(filter(None, rows)) or " "}"]')
        self._depth += 1
        fill()
        self._depth -= 1
        self._add("end")

    def link(self, source: Any, target: Any, label: str = "", arrow: str = _SOLID) -> None:
        """A line between two elements; ``label`` is plain text."""
        text = f'|"{escape(label)}"|' if label.strip() else ""
        self._links.append(f"  {self.ids(source)} {arrow}{text} {self.ids(target)}")

    def drawing(self) -> Drawing:
        return Drawing("\n".join(self._lines + self._links) + "\n", len(self._links))


def _bpmn(model: BPMNModel) -> Drawing:
    chart = _Flowchart("LR")
    participants = sort_by_timestamp(model.collaboration.participants) if model.collaboration else []
    pooled = {id(participant.process) for participant in participants}
    for participant in participants:
        if participant.process is None:  # a pool whose process is not shown
            chart.node(participant, escape(participant.name))
        else:
            chart.group(participant, escape(participant.name),
                        fill=lambda process=participant.process: _bpmn_process(chart, process))
    for process in sort_by_timestamp(model.processes):
        if id(process) not in pooled:
            _bpmn_process(chart, process)
    for store in sort_by_timestamp(model.data_stores):
        chart.node(store, escape(store.name), shape=_CYLINDER)
    processes = sort_by_timestamp(model.processes)
    for scope in [*processes, *(node for process in processes for node in _sub_processes(process))]:
        for flow in sort_by_timestamp(scope.sequence_flows):
            chart.link(flow.source, flow.target, " ".join(filter(None, [flow.name, flow.is_default and "(default)"])))
    for process in processes:
        for association in sort_by_timestamp(process.associations):
            chart.link(association.source, association.target, association.name, _DASHED_LINE)
        for association in sort_by_timestamp(process.data_associations):
            chart.link(association.source, association.target, association.name, _DASHED)
    for flow in sort_by_timestamp(model.collaboration.message_flows) if model.collaboration else []:
        chart.link(flow.source, flow.target, flow.name, _DASHED)
    return chart.drawing()


def _sub_processes(scope: Process | SubProcess) -> list[SubProcess]:
    """The sub-processes of ``scope``, at any depth."""
    found = []
    for node in sort_by_timestamp(scope.flow_nodes):
        if isinstance(node, SubProcess):
            found += [node, *_sub_processes(node)]
    return found


def _bpmn_process(chart: _Flowchart, process: Process) -> None:
    in_lanes: set[int] = set()
    for lane in sort_by_timestamp(process.lanes):
        nodes = sort_by_timestamp(lane.flow_nodes)
        in_lanes |= {id(node) for node in nodes}
        chart.group(lane, escape(lane.name), fill=lambda nodes=nodes: _bpmn_nodes(chart, nodes))
    _bpmn_nodes(chart, [node for node in sort_by_timestamp(process.flow_nodes) if id(node) not in in_lanes])
    for data in sort_by_timestamp(process.data_objects):
        chart.node(data, "«data»", escape(data.name))
    for artifact in sort_by_timestamp(process.artifacts):
        chart.node(artifact, escape(_cut(getattr(artifact, "text", "") or artifact.name)), shape=_FLAG,
                   name=artifact.name)


def _bpmn_nodes(chart: _Flowchart, nodes: Iterable[Any]) -> None:
    for node in nodes:
        name = escape(node.name)
        if isinstance(node, Event):
            kind = "" if node.event_definition is EventKind.NONE else node.event_definition.value
            shape = _DOUBLE_CIRCLE if isinstance(node, IntermediateEvent) else _CIRCLE
            chart.node(node, _guillemets(["end" if isinstance(node, EndEvent) else "", kind]), name, shape=shape)
        elif isinstance(node, Gateway):
            agentic = "agentic" if isinstance(node, AgenticGateway) else ""
            chart.node(node, _guillemets([agentic, node.gateway_type.value]), name, shape=_DIAMOND)
        else:
            loop = node.loop_characteristics
            words = ["agentic" if isinstance(node, AgenticTask) else "",
                     node.task_type.value if isinstance(node, Task) and node.task_type is not TaskType.DEFAULT else "",
                     "" if loop is LoopCharacteristics.NONE else loop.value]
            if isinstance(node, SubProcess) and node.flow_nodes:
                chart.group(node, _guillemets(words), name,
                            fill=lambda inner=node: _bpmn_nodes(chart, sort_by_timestamp(inner.flow_nodes)))
            else:
                chart.node(node, _guillemets(words), name,
                           shape=_CALL if isinstance(node, (SubProcess, CallActivity)) else _ROUND)


def _component(model: ComponentModel) -> Drawing:
    chart = _Flowchart("LR")

    def place(component: Any) -> None:
        _nested(chart, component, component.stereotypes or ["component"], getattr(component, "children", ()), place)

    for component in sort_by_timestamp(model.components):
        if component.parent is None:
            place(component)
    _relationships(chart, model)
    return chart.drawing()


def _uml_deployment(model: UMLDeploymentModel) -> Drawing:
    chart = _Flowchart("LR")

    def place(element: Any) -> None:
        kind = getattr(element, "kind", None)
        _nested(chart, element, element.stereotypes or [kind.value if kind else "artifact"],
                {*getattr(element, "nested_nodes", ()), *getattr(element, "nested_artifacts", ())}, place)

    for element in [*sort_by_timestamp(model.nodes), *sort_by_timestamp(model.artifacts)]:
        if element.parent is None:
            place(element)
    _relationships(chart, model)
    return chart.drawing()


def _nested(chart: _Flowchart, element: Any, stereotypes: list[str], children: Iterable[Any],
            place: Callable[[Any], None]) -> None:
    """A component, node or artifact: a box, around what it holds."""
    rows = (_guillemets([*stereotypes, *([element.locality.value] if element.locality.value != "local" else [])]),
            escape(element.name))
    children = sort_by_timestamp(children)
    if children:
        chart.group(element, *rows, fill=lambda: [place(child) for child in children])
    else:
        chart.node(element, *rows)


def _relationships(chart: _Flowchart, model: ComponentModel | UMLDeploymentModel) -> None:
    """The interfaces of a component or UML deployment model, and its relationships."""
    for interface in sort_by_timestamp(model.interfaces):
        chart.node(interface, escape(interface.name), shape=_CIRCLE)
    for relationship in sort_by_timestamp(model.relationships):
        label, arrow = relationship.name, _DASHED
        if isinstance(relationship, (ComponentProvides, DeploymentProvides)):
            label, arrow = "provides", _LINE
        elif isinstance(relationship, (ComponentRequires, DeploymentRequires)):
            label = "requires"
        elif isinstance(relationship, DeploymentRelation):
            label = f"deployed on [{_multiplicity(relationship)}]"
        elif isinstance(relationship, CommunicationPath):
            arrow = _LINE
        chart.link(relationship.source, relationship.target, label, arrow)


def _deployment(model: DeploymentModel) -> Drawing:
    chart = _Flowchart("LR")
    for cluster in sort_by_timestamp(model.clusters):
        about = []
        if isinstance(cluster, PublicCluster):
            about = [cluster.provider.value, f"{cluster.num_nodes} nodes"]
        elif isinstance(cluster, OnPremises):
            about = [getattr(cluster.hypervisor, "value", cluster.hypervisor)]
        chart.group(cluster, _guillemets(["cluster", *map(str, about)]), escape(cluster.name),
                    fill=lambda cluster=cluster: _cluster(chart, cluster))
    return chart.drawing()


def _cluster(chart: _Flowchart, cluster: Any) -> None:
    for service in sort_by_timestamp(cluster.services):
        chart.node(service, _guillemets(["service", service.type.value]), escape(service.name),
                   f"{escape(service.protocol.value)} {escape(service.port)} → {escape(service.target_port)}",
                   shape=_STADIUM)
    for deployment in sort_by_timestamp(cluster.deployments):
        containers = sort_by_timestamp(deployment.containers)

        def fill(containers: list[Any] = containers) -> None:
            for container in containers:
                chart.node(container, "«container»", escape(container.name), escape(container.application.image_repo))

        chart.group(deployment, _guillemets(["deployment", f"{deployment.replicas} replicas"]),
                    escape(deployment.name), fill=fill)
        for service in sort_by_timestamp(cluster.services):
            for container in containers:
                if service.application is container.application:
                    chart.link(service, container)
    for region in sort_by_timestamp(cluster.regions or ()):
        chart.node(region, "«region»", escape(region.name),
                   escape(", ".join(zone.name for zone in sort_by_timestamp(region.zones))))
    for kind, elements in (("node", cluster.nodes), ("network", cluster.networks), ("subnetwork", cluster.subnets)):
        for element in sort_by_timestamp(elements or ()):
            chart.node(element, f"«{kind}»", escape(element.name))
    for subnet in sort_by_timestamp(cluster.subnets or ()):
        if subnet.network in chart.ids:
            chart.link(subnet.network, subnet, arrow=_LINE)


# Group of a feature model -> what it asks for.
_GROUPS = {"or": "or: at least one", "alternative": "alternative: exactly one"}


def _feature(model: FeatureModel) -> Drawing:
    chart = _Flowchart("TD")

    def place(feature: Feature) -> None:
        times = "" if (feature.min, feature.max) == (1, 1) else f"[{feature.min}..{feature.max}]"
        value = ""
        if feature.value is not None:
            allowed = " | ".join(map(str, feature.value.values or []))
            if feature.value.min is not None or feature.value.max is not None:
                allowed = f"{feature.value.min} to {feature.value.max}"
            value = f"{feature.value.type} {allowed}".strip()
        chart.node(feature, escape(f"{feature.name} {times}"), escape(value))
        for group in feature.children_groups:
            for child in group.features:
                place(child)
            if group.kind in _GROUPS:
                chart.node(group, escape(_GROUPS[group.kind]), shape=_DIAMOND, name=group.kind)
                chart.link(feature, group)
                for child in group.features:
                    chart.link(group, child)
            else:
                chart.link(feature, group.features[0], group.kind,
                           _DASHED if group.kind == "optional" else _SOLID)

    if model.root_feature is not None:
        place(model.root_feature)
    return chart.drawing()


_KG_SHAPES = {KGClass: _BOX, KGIndividual: _STADIUM, KGProperty: _HEXAGON, KGLiteral: _FLAG}


def _kg(model: KnowledgeGraph) -> Drawing:
    chart = _Flowchart("LR")
    for node in sorted(model.nodes, key=lambda node: node.id):
        chart.node(node, escape(_cut(node.label or node.iri or node.id)), name=node.id,
                   shape=next((shape for kind, shape in _KG_SHAPES.items() if isinstance(node, kind)), _ROUND))
    for edge in sorted(model.edges, key=lambda edge: edge.id):
        chart.link(edge.source, edge.target, edge.label or edge.iri or "")
    return chart.drawing()


# The parameters of a layer worth a line, and how it says them.
_LAYER_PARAMETERS = (("in_channels", "in"), ("out_channels", "out"), ("in_features", "in"), ("out_features", "out"),
                     ("input_size", "in"), ("hidden_size", "hidden"), ("kernel_dim", "kernel"), ("rate", "rate"),
                     ("actv_func", "activation"))


def _nn(model: NN) -> Drawing:
    chart = _Flowchart("TD")

    def place(network: NN) -> None:
        for module in network.modules:
            if isinstance(module, NN):
                chart.group(module, _guillemets(["network"]), escape(module.name),
                            fill=lambda module=module: place(module))
            elif isinstance(module, TensorOp):
                chart.node(module, _guillemets([module.tns_type]), escape(module.name), shape=_HEXAGON)
            else:
                values = ((word, getattr(module, name, None)) for name, word in _LAYER_PARAMETERS)
                chart.node(module, _guillemets([type(module).__name__]), escape(module.name),
                           escape(", ".join(f"{word} {_size(value)}" for word, value in values if value is not None)))
        named = {module.name: module for module in network.modules}
        previous = None
        for module in network.modules:
            sources = [named[source] for source in _inputs(module) if source in named and named[source] is not module]
            for source in sources or ([previous] if previous is not None else []):
                chart.link(source, module)
            previous = module

    place(model)
    return chart.drawing()


def _inputs(module: Any) -> list[str]:
    """The names of the modules ``module`` says it reads; empty when it reads the one before it."""
    if isinstance(module, TensorOp):
        return [source for source in module.layers_of_tensors or [] if isinstance(source, str)]
    return [source for source in [getattr(module, "name_module_input", None)] if source]


def _size(value: Any) -> str:
    return "x".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


def _quantum(model: QuantumCircuit) -> Drawing:
    """A circuit as the graph of its operations: a chain of them per qubit, in the order they run."""
    chart = _Flowchart("LR")
    qubits = [(f"{register.name}[{index}]", qubit) for register in model.qregs
              for index, qubit in enumerate(register.qubits)]
    bits = [f"{register.name}[{index}]" for register in model.cregs for index in range(register.size)]
    last: dict[int, Any] = {}
    for index, (name, qubit) in enumerate(qubits):
        chart.node(qubit, escape(name), shape=_STADIUM, name=name)
        last[index] = qubit
    for operation in model.operations:
        label = operation.name
        if isinstance(operation, Measurement) and operation.output_bit is not None:
            bit = operation.output_bit
            label = f"{label} → {bits[bit] if bit < len(bits) else bit}"
        chart.node(operation, escape(label), name=operation.name)
        inputs = getattr(operation, "input_qubits", [])
        for qubit, word in [*((q, "control") for q in operation.control_qubits), *((q, "input") for q in inputs),
                            *((q, "") for q in operation.target_qubits)]:
            if qubit in last:  # one past the registers is an error validate reports
                chart.link(last[qubit], operation, word)
                last[qubit] = operation
    return chart.drawing()


# Kind of model -> what draws it. A GUI model has no Mermaid diagram: it is a page, not a graph.
_WRITERS: dict[str, Callable[[Any], Drawing]] = {
    "domain": _domain,
    "object": _object,
    "state_machine": _states,
    "agent": _states,
    "bpmn": _bpmn,
    "component": _component,
    "uml_deployment": _uml_deployment,
    "deployment": _deployment,
    "feature": _feature,
    "kg": _kg,
    "nn": _nn,
    "quantum": _quantum,
}
DRAWN_KINDS = tuple(_WRITERS)


def draw(kind: str, model: Any) -> Drawing:
    """The Mermaid diagram of ``model``, a model of ``kind`` (one of ``DRAWN_KINDS``)."""
    return _WRITERS[kind](model)
