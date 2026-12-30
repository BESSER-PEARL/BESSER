"""
State machine processing for converting v4 JSON to a BUML StateMachine.

Reads the v4 wire shape (``{nodes, edges}``) natively. See
``docs/source/migrations/uml-v4-shape.md`` for the spec.
"""

import logging
import re

from besser.BUML.metamodel.state_machine.state_machine import (
    StateMachine, Body, Event, Condition, CustomCodeAction,
)
from besser.utilities.buml_code_builder.common import _sanitize_identifier
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import EditorIds
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml._node_helpers import (
    apply_comments, node_data, reject_unreadable_model,
)

logger = logging.getLogger(__name__)


def process_state_machine(json_data):
    """Process a v4 State Machine Diagram and return a ``StateMachine``.

    Args:
        json_data: Dictionary containing the state machine diagram JSON
            in the v4 wire shape (``model.nodes`` / ``model.edges``).
    """
    reject_unreadable_model(json_data, "StateMachineDiagram")
    sm = StateMachine(name=re.sub(r"[ -]", "_", json_data.get("title", "Generated_State_Machine")))
    # States, transitions and code-block bodies take the id of the editor element they are built
    # from: the id a trace refers to them by.
    editor_ids = EditorIds()

    model_data = json_data.get('model')
    if not model_data:
        raise ConversionError("State machine JSON is missing the 'model' key.")
    nodes = model_data.get('nodes') or []
    edges = model_data.get('edges') or []
    if not isinstance(nodes, list):
        nodes = []
    if not isinstance(edges, list):
        edges = []

    nodes_by_id = {n.get("id"): n for n in nodes if n.get("id")}

    states_by_id = {}  # node_id -> State
    body_names = set()
    event_names = set()

    # First pass: collect body / fallback body names from State data.
    for node in nodes:
        node_type = node.get("type")
        data = node_data(node)
        if node_type == "State":
            for body in data.get("bodies") or []:
                if body.get("name"):
                    body_names.add(body["name"])
            for body in data.get("fallbackBodies") or []:
                if body.get("name"):
                    body_names.add(body["name"])

    guard_names = set()

    # Collect event names + guards from the edges between states, which become transitions.
    for edge in edges:
        ends = {(nodes_by_id.get(edge.get(end)) or {}).get("type") for end in ("source", "target")}
        edge_data = edge.get("data") or {}
        if edge.get("type") == "StateTransition" and not ends & {"StateInitialNode", "StateFinalNode"}:
            if edge_data.get("name"):
                event_names.add(edge_data["name"])
            if edge_data.get("guard"):
                guard_names.add(edge_data["guard"])

    # Build Body / Event / Condition objects from StateCodeBlock nodes.
    body_objects = {}
    event_objects = {}
    condition_objects = {}
    unused_blocks = []
    for node in nodes:
        if node.get("type") != "StateCodeBlock":
            continue
        data = node_data(node)
        name = data.get("name") or ""
        code_content = data.get("code", "") or ""
        if not name:
            function_match = re.search(r'def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', code_content)
            if function_match:
                name = function_match.group(1)
        if not name and not code_content.strip():
            continue
        cleaned_code = "\n".join(line for line in code_content.splitlines() if line.strip())
        if name in body_names:
            body = Body(name=name, actions=[CustomCodeAction(source=cleaned_code)])
            editor_ids.assign(body, node.get("id"))
            body_objects[name] = body
        if name in event_names:
            event_objects[name] = Event(name=name, source=cleaned_code)
        if name in guard_names:
            condition = Condition(name=name, source=cleaned_code)
            condition_objects[name] = condition
        if name not in body_names | event_names | guard_names:
            body = Body(name=name, actions=[CustomCodeAction(source=cleaned_code)])
            editor_ids.assign(body, node.get("id"))
            unused_blocks.append(body)
    # The metamodel has no place for a block nothing uses: the code builder writes it like the others.
    if unused_blocks:
        sm._unused_code_blocks = unused_blocks

    # Determine initial / final state ids from edges.
    initial_state_ids = set()
    final_edges = {}  # id of a final state -> what is written on its transitions into a final node
    for edge in edges:
        if edge.get("type") != "StateTransition":
            continue
        source_id = edge.get("source")
        target_id = edge.get("target")
        if (nodes_by_id.get(source_id) or {}).get("type") == "StateInitialNode":
            initial_state_ids.add(target_id)
        if (nodes_by_id.get(target_id) or {}).get("type") == "StateFinalNode":
            edge_data = edge.get("data") or {}
            final_edges.setdefault(source_id, []).append(
                {key: edge_data[key] for key in ("name", "guard", "params") if edge_data.get(key)})

    # Create states; initial state(s) first to satisfy ordering constraint.
    state_nodes = [n for n in nodes if n.get("type") == "State"]
    state_nodes.sort(key=lambda n: n.get("id") not in initial_state_ids)

    for node in state_nodes:
        node_id = node.get("id")
        data = node_data(node)
        raw_name = data.get("name", "") or ""
        if not raw_name.strip():
            logger.warning("State node '%s' has an empty name, using 'unnamed'.", node_id)
            raw_name = "unnamed"
        is_initial = node_id in initial_state_ids
        is_final = node_id in final_edges
        try:
            state = sm.new_state(name=raw_name, initial=is_initial, final=is_final)
        except ValueError as e:
            same_name = next((s.id for s in sm.states if s.name == raw_name), None)
            raise ConversionError(str(e), element_ids=(node_id, same_name)) from e
        editor_ids.assign(state, node_id)
        states_by_id[node_id] = state
        # A final state is a flag in the metamodel, which has no transition for these.
        if any(final_edges.get(node_id, ())):
            state._final_transitions = final_edges[node_id]

    # Assign bodies / fallback bodies.
    for node in state_nodes:
        node_id = node.get("id")
        state = states_by_id.get(node_id)
        if not state:
            continue
        data = node_data(node)
        for body in data.get("bodies") or []:
            body_name = body.get("name")
            if body_name in body_objects:
                state.set_body(body=body_objects[body_name])
        for body in data.get("fallbackBodies") or []:
            body_name = body.get("name")
            if body_name in body_objects:
                state.set_fallback_body(body=body_objects[body_name])

    # Create transitions. One without event or guard comes last: a state takes no transition after it.
    transition_edges = [edge for edge in edges if edge.get("type") == "StateTransition"]
    transition_edges.sort(key=lambda edge: not any((edge.get("data") or {}).get(key) for key in ("name", "guard")))
    for edge in transition_edges:
        source_id = edge.get("source")
        target_id = edge.get("target")

        if (nodes_by_id.get(source_id) or {}).get("type") == "StateInitialNode":
            continue
        if (nodes_by_id.get(target_id) or {}).get("type") == "StateFinalNode":
            continue

        source_state = states_by_id.get(source_id)
        target_state = states_by_id.get(target_id)
        if not source_state or not target_state:
            logger.warning(
                "Skipping transition: source '%s' or target '%s' state not found.",
                source_id, target_id,
            )
            continue

        transitions_before = len(source_state.transitions)
        edge_data = edge.get("data") or {}
        event_name = edge_data.get("name", "")
        params = edge_data.get("params")
        guard_expr = edge_data.get("guard", "")

        guard_condition = None
        if guard_expr:
            guard_condition = condition_objects.get(guard_expr)
            if not guard_condition:
                guard_condition = Condition(
                    name=_sanitize_identifier(guard_expr),
                    source=guard_expr,
                )
                condition_objects[guard_expr] = guard_condition

        if event_name:
            event = event_objects.get(event_name)
            if not event:
                event = Event(name=event_name)
                event_objects[event_name] = event
            try:
                builder = source_state.when_event(event)
                if guard_condition:
                    builder = builder.with_condition(guard_condition)
                builder.go_to(target_state)
            except ValueError as e:
                raise ConversionError(str(e)) from e
        elif guard_condition:
            try:
                source_state.when_condition(guard_condition).go_to(target_state)
            except ValueError as e:
                raise ConversionError(str(e)) from e
        else:
            source_state.go_to(target_state)

        if params:
            source_state.transitions[-1]._event_params = params
        if len(source_state.transitions) == transitions_before + 1:
            editor_ids.assign(source_state.transitions[-1], edge.get("id"))

    apply_comments(nodes, edges, sm, states_by_id)

    return sm
