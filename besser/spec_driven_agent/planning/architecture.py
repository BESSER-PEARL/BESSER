"""The architecture a run plans before it writes code, recorded as a Component diagram (opt-in).

The plan is a plain dict, so the checkpoint and the recipe hold it as it is::

    {"components": [{"name", "kind"}], "connections": [{"source", "target", "interface"}]}

``source`` uses ``target`` through ``interface`` ("" for a plain dependency). What is known is
not asked for: an edit starts from the plan the project holds, a new app from the components
its generator writes (``scaffold_plan``), and the model answers only with the changes
(``changed_plan``). ``component_model`` turns a plan into the diagram, or applies it to the
diagram the user has, whose other elements, ids and positions stay.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

from besser.BUML.metamodel.uml_component import (
    LLM,
    AgentCategory,
    AgenticComponent,
    AgenticEdge,
    AgenticEdgeKind,
    Component,
    ComponentDependency,
    ComponentModel,
    Database,
    Interface,
    InterfaceProvided,
    InterfaceRequired,
    Locality,
    Subsystem,
)
from besser.spec_driven_agent.planning.requirements_ledger import _call_with_tool
from besser.utilities.utils import sort_by_timestamp

logger = logging.getLogger(__name__)

FRONTEND, BACKEND, DATABASE = "frontend", "backend", "database"
EXTERNAL_SERVICE, AGENT, MODEL, OTHER = "external_service", "agent", "llm", "other"
KINDS = (FRONTEND, BACKEND, DATABASE, EXTERNAL_SERVICE, AGENT, MODEL, OTHER)

DIAGRAM_TITLE = "Planned architecture"
# The run card's step while the call runs.
PLANNING_STEP = "Planning the architecture"
# The checklist item for what the app does not have yet.
BUILD_TASK = "Build or connect the planned components the app does not have yet: {components} (see Planned architecture)."

_MAX_NAME_CHARS = 60
_MAX_ADDED = 20
_MAX_INVENTORY_CHARS = 4_000

# The parts each whole-application generator writes: (frontend, backend).
_SCAFFOLDS = {
    "generate_web_app": ("React frontend", "FastAPI backend"),
    "generate_fastapi_backend": ("", "FastAPI backend"),
    "generate_django": ("", "Django application"),
}

_NAME = {"type": "string"}
_SUBMIT_TOOL = {
    "name": "submit_architecture",
    "description": "Submit what changes in the recorded architecture. Empty lists leave it as it is.",
    "input_schema": {
        "type": "object",
        "properties": {
            "add_components": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {**_NAME, "description": "With its technology when known, e.g. 'PostgreSQL database'."},
                        "kind": {"type": "string", "enum": list(KINDS)},
                    },
                    "required": ["name", "kind"],
                },
            },
            "add_connections": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "source": {**_NAME, "description": "The component that uses the other one."},
                        "target": _NAME,
                        "interface": {"type": "string",
                                      "description": "What it goes through, e.g. 'REST API'; '' when nothing is named."},
                    },
                    "required": ["source", "target", "interface"],
                },
            },
            "remove_components": {"type": "array", "items": _NAME},
        },
        "required": ["add_components", "add_connections", "remove_components"],
    },
}

_SYSTEM_PROMPT = (
    "You plan the architecture of an application before its code is written: the parts it is made "
    "of and which part uses which. Another agent then writes the code to your plan.\n\n"
    "Rules:\n"
    "- A component is a part that runs on its own or a system the app calls: a frontend, a backend, "
    "a database, a cache, a queue, a worker, an external service, an agent, a language model. "
    "Never a class, a page, an endpoint, a module or a library.\n"
    "- Plan only what the request needs. Do not add a part because such apps often have one.\n"
    "- The recorded architecture is already settled. Submit only what changes in it: new components, "
    "connections between components (recorded or new, by their exact names), and the components the "
    "request drops or replaces. To name the database engine the request asks for, remove the recorded "
    "database and add the new one with its connections.\n"
    "- When the recorded architecture already covers the request, submit empty lists. When nothing "
    "is recorded, submit every component.\n\n"
    "Call submit_architecture with your answer."
)


def _clean(value) -> str:
    return " ".join(value.split())[:_MAX_NAME_CHARS].strip() if isinstance(value, str) else ""


def scaffold_plan(generator: str | None, agent_name: str = "") -> dict:
    """The plan of what ``generator`` writes, with the project's agent; empty for any other generator."""
    frontend, backend = _SCAFFOLDS.get(generator or "", ("", ""))
    parts = [(frontend, FRONTEND), (backend, BACKEND), ("Database" if backend else "", DATABASE),
             (_clean(agent_name), AGENT)]
    uses = [(frontend, backend, "REST API"), (backend, "Database" if backend else "", ""),
            (frontend, _clean(agent_name), "Chat")]
    return {
        "components": [{"name": name, "kind": kind} for name, kind in parts if name],
        "connections": [{"source": source, "target": target, "interface": interface}
                        for source, target, interface in uses if source and target],
    }


def changed_plan(plan: dict, answer: dict) -> dict:
    """``plan`` with a ``submit_architecture`` answer applied.

    A connection that names no component of the plan, joins a component to itself or repeats a pair
    is dropped. Raises ``ValueError`` when the result has no component.
    """
    def items(key: str) -> list:
        value = answer.get(key)
        return value[:_MAX_ADDED] if isinstance(value, list) else []

    removed = {_clean(name).casefold() for name in items("remove_components")}
    components = [c for c in plan["components"] if c["name"].casefold() not in removed]
    names = {c["name"].casefold(): c["name"] for c in components}
    for item in items("add_components"):
        name = _clean(item.get("name")) if isinstance(item, dict) else ""
        if not name or name.casefold() in names:
            continue
        names[name.casefold()] = name
        components.append({"name": name, "kind": item["kind"] if item.get("kind") in KINDS else OTHER})
    if not components:
        raise ValueError("the plan has no component")

    connections = [c for c in plan["connections"]
                   if c["source"].casefold() in names and c["target"].casefold() in names]
    pairs = {(c["source"].casefold(), c["target"].casefold()) for c in connections}
    for item in items("add_connections"):
        if not isinstance(item, dict):
            continue
        source, target = _clean(item.get("source")).casefold(), _clean(item.get("target")).casefold()
        if source == target or source not in names or target not in names:
            logger.info("Architecture plan: dropped the connection %r -> %r", item.get("source"), item.get("target"))
            continue
        if (source, target) not in pairs:
            pairs.add((source, target))
            connections.append({"source": names[source], "target": names[target],
                                "interface": _clean(item.get("interface"))})
    return {"components": components, "connections": connections}


def recorded_plan(recipe_entry) -> dict | None:
    """The plan a previous run's recipe holds, checked; None without one."""
    if not isinstance(recipe_entry, dict):
        return None
    try:
        return changed_plan({"components": [], "connections": []}, {
            "add_components": recipe_entry.get("components"), "add_connections": recipe_entry.get("connections")})
    except ValueError:
        return None


def plan_architecture(llm_client, *, request: str, target: str, generator: str | None, inventory: str,
                      plan: dict, edit: str = "", can_call: Callable[[], bool] | None = None) -> dict | None:
    """Ask for the changes to ``plan``: one forced call. None when it gave no usable answer.

    ``edit`` is the newest message of a run that edits an existing app.
    """
    prompt = (
        f"USER REQUEST:\n{request}\n\n"
        + (f"THE APP EXISTS ALREADY. This run only makes this change, and most changes leave the "
           f"architecture as it is:\n{edit}\n\n" if edit else "")
        + (f"WHAT IS BUILT: {target}\n\n" if target else "")
        + f"GENERATOR THAT WROTE THE SCAFFOLD: {generator or 'none, the code is written by hand'}\n\n"
        + (f"FILES:\n{inventory[:_MAX_INVENTORY_CHARS]}\n\n" if inventory else "")
        + f"RECORDED ARCHITECTURE:\n{plan_text(plan) or 'nothing recorded yet'}"
    )
    answer = _call_with_tool(llm_client, _SYSTEM_PROMPT, prompt, _SUBMIT_TOOL, can_call=can_call)
    if answer is None or not any(isinstance(answer.get(key), list) for key in _SUBMIT_TOOL["input_schema"]["required"]):
        return None
    return answer


def plan_text(plan: dict) -> str:
    """``plan`` as the prompts list it, one component or connection per line."""
    return "\n".join(
        [f"- {c['name']} ({c['kind'].replace('_', ' ')})" for c in plan["components"]]
        + [f"- {c['source']} uses {c['target']}" + (f" through {c['interface']}" if c["interface"] else "")
           for c in plan["connections"]])


def plan_section(plan: dict) -> str:
    """The plan as the coding agent's prompt states it."""
    return (
        "## Planned architecture\n"
        "Planned for this run and recorded as the project's Component diagram. Write the code to it: give "
        "each component its own place and connect the components as listed. Where it and the user's "
        f"request disagree, the request wins.\n{plan_text(plan)}"
    )


# ----------------------------------------------------------------------
# The Component diagram
# ----------------------------------------------------------------------

# The diagram's columns, left to right: screens, what serves them, what that uses. Three, so that
# a link between two of them crosses no component.
_COLUMN = {FRONTEND: 0, BACKEND: 1, AGENT: 1, OTHER: 1, DATABASE: 2, MODEL: 2, EXTERNAL_SERVICE: 2}
_COLUMN_STEP, _ROW_STEP, _HEIGHT = 420, 180, 100


def _new_component(name: str, kind: str) -> Component:
    if kind == DATABASE:
        return Database(name=name)
    if kind == MODEL:
        return LLM(name=name)
    if kind == AGENT:
        return AgenticComponent(name=name, agent_category=AgentCategory.SOLUTION)
    if kind == EXTERNAL_SERVICE:
        return Component(name=name, locality=Locality.EXTERNAL)
    return Component(name=name, stereotypes=[kind] if kind != OTHER else None)


def _kind(component: Component) -> str:
    for cls, kind in ((Database, DATABASE), (LLM, MODEL), (AgenticComponent, AGENT)):
        if isinstance(component, cls):
            return kind
    if component.locality is Locality.EXTERNAL:
        return EXTERNAL_SERVICE
    return next((kind for kind in (FRONTEND, BACKEND) if kind in component.stereotypes), OTHER)


def plan_of(model: ComponentModel) -> dict:
    """The plan a Component diagram shows, the user's edits included."""
    providers: dict = {}
    relationships = sort_by_timestamp(model.relationships)
    for rel in relationships:
        if isinstance(rel, InterfaceProvided):
            providers.setdefault(rel.target, []).append(rel.source)
    uses = []
    for rel in relationships:
        if isinstance(rel, InterfaceRequired):
            uses += [(rel.source, provider, rel.target.name) for provider in providers.get(rel.target, [])]
        elif isinstance(rel, ComponentDependency):
            uses.append((rel.source, rel.target, rel.name))
    return {
        "components": [{"name": c.name, "kind": _kind(c)}
                       for c in sort_by_timestamp(model.all_components()) if c.name],
        "connections": [{"source": source.name, "target": target.name, "interface": interface}
                        for source, target, interface in uses if source.name and target.name],
    }


def component_model(plan: dict, current: ComponentModel | None = None) -> ComponentModel:
    """``plan`` as a new Component model, or ``current`` brought up to it.

    Only what the plan lacks is removed from ``current`` (a component, its relationships and the
    interfaces nothing uses any more) and only what it adds is added. Raises ``ValueError`` or
    ``TypeError`` when the metamodel refuses the result.
    """
    model = current if current is not None else ComponentModel(name=DIAGRAM_TITLE)
    planned = {c["name"].casefold() for c in plan["components"]}
    for component in model.all_components():
        # A subsystem that still holds components stays: they are the user's grouping.
        if component.name and component.name.casefold() not in planned and not (
                isinstance(component, Subsystem) and component.children):
            _remove_component(model, component)

    top = max((b["y"] + b["height"] for e in (*model.all_components(), *model.interfaces)
               if (b := (e.layout or {}).get("bounds"))), default=-_ROW_STEP + _HEIGHT) + _ROW_STEP - _HEIGHT
    components = {c.name.casefold(): c for c in model.all_components() if c.name}
    rows: dict[int, int] = {}
    for item in plan["components"]:
        if item["name"].casefold() in components:
            continue
        component = _new_component(item["name"], item["kind"])
        column = _COLUMN[item["kind"]]
        component.layout = {"bounds": {
            "x": column * _COLUMN_STEP, "y": top + rows.get(column, 0) * _ROW_STEP,
            "width": min(240, max(160, 40 + 8 * len(item["name"]))), "height": _HEIGHT}}
        rows[column] = rows.get(column, 0) + 1
        components[item["name"].casefold()] = component
        model.add_component(component)

    held = {(c["source"].casefold(), c["target"].casefold()) for c in plan_of(model)["connections"]}
    for connection in plan["connections"]:
        pair = (connection["source"].casefold(), connection["target"].casefold())
        if pair not in held:
            _connect(model, components[pair[0]], components[pair[1]], connection["interface"])
    model.validate()
    return model


def _remove_component(model: ComponentModel, component: Component) -> None:
    if component.parent is not None:
        component.parent.remove_child(component)
    model.remove_component(component)
    touched = {rel.target for rel in model.relationships if rel.source is component}
    for rel in [r for r in model.relationships if component in (r.source, r.target)]:
        model.remove_relationship(rel)
    # An interface it provided goes with it, and so do the links of who required it.
    for interface in touched & model.interfaces:
        links = [r for r in model.relationships if r.target is interface]
        if not any(isinstance(r, InterfaceProvided) for r in links):
            for rel in links:
                model.remove_relationship(rel)
            model.remove_interface(interface)


def _connect(model: ComponentModel, source: Component, target: Component, interface: str) -> None:
    """``source`` uses ``target``: through its provided interface when one is named, else a dependency.

    A database and a language model are used directly, which the agentic profile calls «uses» when an
    agent does it."""
    if isinstance(target, (Database, LLM)) or not interface:
        link = {"name": interface, "layout": _sides(source, target)}
        agentic = isinstance(source, AgenticComponent) and isinstance(target, (Database, LLM))
        model.add_relationship(AgenticEdge(source, target, AgenticEdgeKind.USES, **link) if agentic
                               else ComponentDependency(source, target, **link))
        return
    provided = sort_by_timestamp(
        {r.target for r in model.relationships if isinstance(r, InterfaceProvided) and r.source is target})
    port = next((i for i in provided if i.name.casefold() == interface.casefold()), None)
    if port is None:
        bounds = (target.layout or {}).get("bounds") or {"x": 0, "y": 0}
        # Left of its provider, with room for its name between them.
        port = Interface(name=interface, layout={"bounds": {
            "x": bounds["x"] - 130, "y": bounds["y"] + 40 + 50 * len(provided), "width": 20, "height": 20}})
        model.add_interface(port)
        model.add_relationship(InterfaceProvided(
            target, port, layout={"source_direction": "left", "target_direction": "right"}))
    model.add_relationship(InterfaceRequired(source, port, layout=_sides(source, port)))


def _sides(source, target) -> dict:
    """The sides a link from ``source`` leaves and enters by, so that it does not cross its own ends."""
    start, end = ((e.layout or {}).get("bounds") or {"x": 0, "y": 0} for e in (source, target))
    down, across = start["y"] < end["y"], end["x"] - start["x"]
    if -_COLUMN_STEP < across <= 0:  # in the source's own column, its interfaces included
        out, into = ("bottom", "top") if down else ("top", "bottom")
    else:
        out, into = ("right", "left") if across > 0 else ("left", "right")
    return {"source_direction": out, "target_direction": into}
