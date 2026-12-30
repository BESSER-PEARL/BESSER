"""
State machine conversion from BUML to v4 JSON.

Provides two entry points:
- ``state_machine_object_to_json(sm)`` — converts a StateMachine metamodel
  object directly.
- ``state_machine_to_json(content)`` — legacy AST-parses a Python code
  string (for file import).

Both emit the v4 wire shape directly (``{nodes, edges}``).
"""

import ast
from besser.utilities.web_modeling_editor.backend.services.converters.minted_values import new_id
from besser.BUML.metamodel.state_machine.state_machine import (
    StateMachine, CustomCodeAction,
)
from besser.utilities.buml_code_builder.common import _sanitize_identifier
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import element_id_taker
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._node_builders import (
    make_node, make_edge,
)



def _literal_kwarg(call: ast.Call, name: str):
    """The literal given to ``call`` as ``name=``, or ``None``."""
    value = next((kw.value for kw in call.keywords if kw.arg == name), None)
    return value.value if isinstance(value, ast.Constant) else None


def _read_element(call: ast.expr, functions: dict):
    """The body, event or condition that ``call`` builds, else ``None``.

    ``{"kind", "name", "source", "function"}``: the code is either the ``source``
    text or the ``function`` (a ``FunctionDef`` of ``functions``) given as ``callable=``.
    """
    source = None
    if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "add_custom_code":
        source = _literal_kwarg(call, "source")
        call = call.func.value
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id in ("Body", "Event", "Condition")):
        return None
    name = _literal_kwarg(call, "name")
    if name is None and call.args and isinstance(call.args[0], ast.Constant):
        name = call.args[0].value
    given = [kw.value for kw in call.keywords if kw.arg == "callable"] + call.args[1:2]
    function = functions.get(given[0].id) if given and isinstance(given[0], ast.Name) else None
    return {"kind": call.func.id, "name": name, "source": source or _literal_kwarg(call, "source"),
            "function": function}


def _call_arg_name(call: ast.Call, elements: dict):
    """Name of the event passed as the first argument: the one its variable was built with,
    else the variable itself (``f(x)`` -> ``x``, ``f(g())`` -> ``g``)."""
    if not call.args:
        return None
    arg = call.args[0]
    element = elements.get(arg.id) if isinstance(arg, ast.Name) else _read_element(arg, {})
    if element and element["name"]:
        return element["name"]
    if isinstance(arg, ast.Name):
        return arg.id
    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name):
        return arg.func.id
    return None


def _is_guard_expression(element: dict) -> bool:
    """Whether a condition was typed on the transition (its name is then its sanitised
    expression) rather than written in a code block of its own name."""
    return (element["kind"] == "Condition" and bool(element["source"])
            and _sanitize_identifier(element["source"]) == element["name"])


def _guard_text(call: ast.Call, elements: dict):
    """The guard passed as the first argument: its expression, else its name."""
    arg = call.args[0] if call.args else None
    element = elements.get(arg.id) if isinstance(arg, ast.Name) else _read_element(arg, {})
    if element and _is_guard_expression(element):
        return element["source"]
    return _call_arg_name(call, elements)


def _parse_transition_chain(go_to: ast.Call, elements: dict):
    """``(source variable, event name, guards, target variable)`` of a transition
    statement as the B-UML builder writes it -- ``s.when_event(e).go_to(t)``,
    ``s.when_event(e).with_condition(c)...go_to(t)``,
    ``s.when_condition(c)...go_to(t)`` or ``s.go_to(t)`` -- else ``None``."""
    target = go_to.args[0].id if go_to.args and isinstance(go_to.args[0], ast.Name) else None
    guards = []
    link = go_to.func.value
    while (
        isinstance(link, ast.Call)
        and isinstance(link.func, ast.Attribute)
        and link.func.attr == "with_condition"
    ):
        guards.insert(0, _guard_text(link, elements))
        link = link.func.value
    if isinstance(link, ast.Name) and not guards:
        return link.id, None, [], target
    if not (
        isinstance(link, ast.Call)
        and isinstance(link.func, ast.Attribute)
        and link.func.attr in ("when_event", "when_condition")
        and isinstance(link.func.value, ast.Name)
    ):
        return None
    event = None
    if link.func.attr == "when_event":
        event = _call_arg_name(link, elements)
    else:
        guards.insert(0, _guard_text(link, elements))
    return link.func.value.id, event, [g for g in guards if g], target

def state_machine_object_to_json(sm: StateMachine) -> dict:
    """Convert a StateMachine metamodel instance to the v4 wire shape."""
    nodes: list = []
    edges: list = []

    # States, transitions and code-block bodies keep their ids (the editor's, when the machine came from it).
    take_id = element_id_taker()
    states_x = -550
    states_y = -300
    code_blocks_x = -970
    code_blocks_y = 80

    initial_node_id = new_id()
    nodes.append(make_node(
        node_id=initial_node_id,
        type_="StateInitialNode",
        data={"name": ""},
        position={"x": states_x - 300, "y": states_y + 20},
        width=45,
        height=45,
    ))

    all_bodies = {}
    all_events = {}
    all_conditions = {}
    state_id_map: dict = {}

    for state in sm.states:
        if state.body and state.body.name not in all_bodies:
            all_bodies[state.body.name] = state.body
        if state.fallback_body and state.fallback_body.name not in all_bodies:
            all_bodies[state.fallback_body.name] = state.fallback_body
        for transition in state.transitions:
            if transition.event and transition.event.name not in all_events:
                all_events[transition.event.name] = transition.event
            for condition in transition.conditions:
                if condition.name not in all_conditions:
                    all_conditions[condition.name] = condition

    created_code_blocks: dict = {}

    def _emit_code_block(name: str, source: str, code_block_id: str = None) -> None:
        nonlocal code_blocks_x
        code_block_id = code_block_id or new_id()
        cleaned = "\n".join(line.rstrip() for line in source.splitlines() if line.strip())
        nodes.append(make_node(
            node_id=code_block_id,
            type_="StateCodeBlock",
            data={"name": name, "code": cleaned, "language": "python"},
            position={"x": code_blocks_x, "y": code_blocks_y},
            width=580,
            height=200,
        ))
        created_code_blocks[name] = code_block_id
        code_blocks_x += 610

    for name, body in all_bodies.items():
        if name in created_code_blocks:
            continue
        source_code = ""
        for action in body.actions:
            if isinstance(action, CustomCodeAction):
                source_code = action.code
                break
        if not source_code and getattr(body, "code", None):
            source_code = body.code
        if source_code:
            _emit_code_block(name, source_code, take_id(body))

    for name, event in all_events.items():
        if name in created_code_blocks:
            continue
        source_code = event.code or ""
        if source_code:
            _emit_code_block(name, source_code)

    for name, condition in all_conditions.items():
        if name in created_code_blocks:
            continue
        source_code = getattr(condition, 'code', "") or ""
        if source_code and source_code.lstrip().startswith("def "):
            _emit_code_block(name, source_code)

    for state in sm.states:
        state_id = take_id(state)
        state_id_map[state] = state_id
        bodies_data: list = []
        fallbacks_data: list = []
        if state.body and state.body.name in created_code_blocks:
            bodies_data.append({"id": new_id(), "name": state.body.name})
        if state.fallback_body and state.fallback_body.name in created_code_blocks:
            fallbacks_data.append({"id": new_id(), "name": state.fallback_body.name})

        nodes.append(make_node(
            node_id=state_id,
            type_="State",
            data={
                "name": state.name,
                "bodies": bodies_data,
                "fallbackBodies": fallbacks_data,
            },
            position={"x": states_x, "y": states_y},
            width=160,
            height=100,
        ))

        if states_x < 200:
            states_x += 490
        else:
            states_x = -280
            states_y += 220

    # Initial transition.
    for state in sm.states:
        if state.initial:
            edges.append(make_edge(
                edge_id=new_id(),
                source=initial_node_id,
                target=state_id_map[state],
                type_="StateTransition",
                data={"name": "", "points": []},
            ))
            break

    # State transitions.
    for state in sm.states:
        source_id = state_id_map[state]
        for transition in state.transitions:
            dest_id = state_id_map.get(transition.dest)
            if not dest_id:
                continue

            edge_data: dict = {"name": transition.event.name if transition.event else "", "points": []}
            event_params = getattr(transition, '_event_params', None)
            if event_params:
                edge_data["params"] = event_params
            if transition.conditions:
                cond = transition.conditions[0]
                if cond.name in created_code_blocks:
                    guard_value = cond.name
                elif getattr(cond, "code", None):
                    guard_value = cond.code
                else:
                    guard_value = cond.name
                edge_data["guard"] = guard_value

            edges.append(make_edge(
                edge_id=take_id(transition),
                source=source_id,
                target=dest_id,
                type_="StateTransition",
                data=edge_data,
            ))

    # Comments (``comment`` nodes + ``CommentLink`` edges — the types the
    # React Flow frontend registers).
    comment_x = -970
    comment_y = -300
    if sm.metadata and sm.metadata.description:
        nodes.append(make_node(
            node_id=new_id(),
            type_="comment",
            data={"name": sm.metadata.description},
            position={"x": comment_x, "y": comment_y},
            width=200,
            height=100,
        ))
        comment_y += 130

    for state in sm.states:
        if state.metadata and state.metadata.description:
            comment_id = new_id()
            nodes.append(make_node(
                node_id=comment_id,
                type_="comment",
                data={"name": state.metadata.description},
                position={"x": comment_x, "y": comment_y},
                width=200,
                height=100,
            ))
            edges.append(make_edge(
                edge_id=new_id(),
                source=comment_id,
                target=state_id_map[state],
                type_="CommentLink",
                data={"points": []},
            ))
            comment_y += 130

    return {
        "version": "4.0.0",
        "type": "StateMachineDiagram",
        "title": getattr(sm, "name", "") or "",
        "size": {"width": 1980, "height": 640},
        "nodes": nodes,
        "edges": edges,
        "interactive": {"elements": {}, "relationships": {}},
        "assessments": {},
    }


def state_machine_to_json(content: str):
    """Convert a state machine Python file to the v4 wire shape (legacy)."""
    nodes: list = []
    edges: list = []

    states_x = -550
    states_y = -300
    code_blocks_x = -970
    code_blocks_y = 80

    tree = ast.parse(content)
    states: dict = {}
    functions: dict = {}
    state_comments: dict = {}
    sm_comment = None
    sm_vars: set = set()

    unused_blocks: list = []  # the {"name", "code"} of each code block nothing refers to
    elements: dict = {}  # variable -> the body, event or condition bound to it (_read_element)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            functions[node.name] = node
        elif isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Call):
                element = _read_element(node.value, functions)
                if element and isinstance(node.targets[0], ast.Name):
                    elements[node.targets[0].id] = element
                if (
                    isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "StateMachine"
                ):
                    sm_vars.update(target.id for target in node.targets if isinstance(target, ast.Name))
                    for kw in node.value.keywords:
                        if kw.arg == "metadata":
                            if isinstance(kw.value, ast.Call):
                                for meta_kw in kw.value.keywords:
                                    if meta_kw.arg == "description":
                                        sm_comment = ast.literal_eval(meta_kw.value)

    initial_node_id = new_id()
    nodes.append(make_node(
        node_id=initial_node_id,
        type_="StateInitialNode",
        data={"name": ""},
        position={"x": states_x - 300, "y": states_y + 20},
        width=45,
        height=45,
    ))

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Call):
                if (
                    isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr == "new_state"
                ):
                    state_id = new_id()
                    state_name = None
                    is_initial = False
                    is_final = False

                    for kw in node.value.keywords:
                        if kw.arg == "name":
                            state_name = ast.literal_eval(kw.value)
                        elif kw.arg == "initial":
                            is_initial = ast.literal_eval(kw.value)
                        elif kw.arg == "final":
                            is_final = ast.literal_eval(kw.value)

                    if state_name:
                        states[node.targets[0].id] = {
                            "id": state_id,
                            "name": state_name,
                            "is_initial": is_initial,
                            "is_final": is_final,
                            "bodies_data": [],
                            "fallback_data": [],
                            "final_transitions": [{}],
                        }
                        nodes.append(make_node(
                            node_id=state_id,
                            type_="State",
                            data={
                                "name": state_name,
                                "bodies": [],
                                "fallbackBodies": [],
                            },
                            position={"x": states_x, "y": states_y},
                            width=160,
                            height=100,
                        ))
                        if states_x < 200:
                            states_x += 490
                        else:
                            states_x = -280
                            states_y += 220

        # ``s._final_transitions = [...]`` follows the state it is about.
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr == "_final_transitions" and isinstance(node.targets[0].value, ast.Name)
                and node.targets[0].value.id in states):
            states[node.targets[0].value.id]["final_transitions"] = ast.literal_eval(node.value)

        elif (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr == "_unused_code_blocks"):
            unused_blocks = ast.literal_eval(node.value)

    nodes_by_id = {n["id"]: n for n in nodes}

    # Initial transition (only one initial state).
    for state_info in states.values():
        if state_info["is_initial"]:
            edges.append(make_edge(
                edge_id=new_id(),
                source=initial_node_id,
                target=state_info["id"],
                type_="StateTransition",
                data={"name": "", "points": []},
            ))
            break

    for state_info in states.values():
        if state_info["is_final"]:
            final_node_id = new_id()
            state_id = state_info["id"]
            state_node = nodes_by_id.get(state_id)
            if not state_node:
                continue
            sx = state_node["position"]["x"]
            sy = state_node["position"]["y"]
            sw = state_node["width"]
            sh = state_node["height"]
            nodes.append(make_node(
                node_id=final_node_id,
                type_="StateFinalNode",
                data={"name": ""},
                position={"x": sx + sw + 100, "y": sy + (sh / 2) - 22.5},
                width=45,
                height=45,
            ))
            for written in state_info["final_transitions"]:
                edges.append(make_edge(
                    edge_id=new_id(),
                    source=state_id,
                    target=final_node_id,
                    type_="StateTransition",
                    data={"name": "", "points": [], **written},
                ))

    # (name, code) of every code block: a function takes the name of the element it belongs to.
    block_names = {id(element["function"]): element["name"] for element in elements.values() if element["function"]}
    code_blocks = [
        (block_names.get(id(node)) or node.name, ast.get_source_segment(content, node) or "")
        for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    ]
    code_blocks += [(element["name"], element["source"]) for element in elements.values()
                    if element["source"] and not _is_guard_expression(element)]

    created_code_blocks: dict = {}
    for block_name, block_source in code_blocks:
        if block_name in created_code_blocks:
            continue
        code_block_id = new_id()
        cleaned_source = "\n".join(
            line.rstrip()
            for line in block_source.splitlines()
            if line.strip()
        )
        nodes.append(make_node(
            node_id=code_block_id,
            type_="StateCodeBlock",
            data={"name": block_name, "code": cleaned_source, "language": "python"},
            position={"x": code_blocks_x, "y": code_blocks_y},
            width=580,
            height=200,
        ))
        created_code_blocks[block_name] = code_block_id
        code_blocks_x += 610

    for block in unused_blocks:
        nodes.append(make_node(
            node_id=new_id(),
            type_="StateCodeBlock",
            data={**block, "language": "python"},
            position={"x": code_blocks_x, "y": code_blocks_y},
            width=580,
            height=200,
        ))
        code_blocks_x += 610

    def _body_name(variable: str) -> str:
        element = elements.get(variable)
        return (element and element["name"]) or variable

    # Process state bodies + transitions.
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Attribute):
                    if node.value.func.attr == "set_body":
                        state_var = node.value.func.value.id
                        body_func = _body_name(node.value.keywords[0].value.id)
                        if state_var in states and body_func in created_code_blocks:
                            state = states[state_var]
                            state_node = nodes_by_id.get(state["id"])
                            if state_node:
                                state_node["data"]["bodies"].append({
                                    "id": new_id(),
                                    "name": body_func,
                                })

                    elif node.value.func.attr == "go_to":
                        transition = _parse_transition_chain(node.value, elements)
                        if transition:
                            source_state, event_name, guards, target_state = transition
                            if source_state in states and target_state in states:
                                data = {"name": event_name or "", "points": []}
                                if guards:
                                    # The editor keeps one guard per transition.
                                    data["guard"] = guards[0]
                                edges.append(make_edge(
                                    edge_id=new_id(),
                                    source=states[source_state]["id"],
                                    target=states[target_state]["id"],
                                    type_="StateTransition",
                                    data=data,
                                ))

                    elif node.value.func.attr == "set_fallback_body":
                        state_var = node.value.func.value.id
                        fallback_func = _body_name(node.value.args[0].id)
                        if state_var in states and fallback_func in created_code_blocks:
                            state = states[state_var]
                            state_node = nodes_by_id.get(state["id"])
                            if state_node:
                                state_node["data"]["fallbackBodies"].append({
                                    "id": new_id(),
                                    "name": fallback_func,
                                })

        elif isinstance(node, ast.Assign):
            if len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Attribute) and target.attr == "metadata":
                    state_var = target.value.id if isinstance(target.value, ast.Name) else None
                    if state_var and isinstance(node.value, ast.Call):
                        for kw in node.value.keywords:
                            if kw.arg == "description" and state_var in sm_vars:
                                sm_comment = ast.literal_eval(kw.value)
                            elif kw.arg == "description":
                                state_comments[state_var] = ast.literal_eval(kw.value)
                elif isinstance(target, ast.Attribute) and target.attr == "_event_params":
                    # ``s.transitions[-1]._event_params = ...`` follows the transition it is about.
                    edges[-1]["data"]["params"] = ast.literal_eval(node.value)

    comment_x = -970
    comment_y = -300

    if sm_comment:
        nodes.append(make_node(
            node_id=new_id(),
            type_="comment",
            data={"name": sm_comment},
            position={"x": comment_x, "y": comment_y},
            width=200,
            height=100,
        ))
        comment_y += 130

    for state_var, comment_text in state_comments.items():
        if state_var in states:
            comment_id = new_id()
            nodes.append(make_node(
                node_id=comment_id,
                type_="comment",
                data={"name": comment_text},
                position={"x": comment_x, "y": comment_y},
                width=200,
                height=100,
            ))
            edges.append(make_edge(
                edge_id=new_id(),
                source=comment_id,
                target=states[state_var]["id"],
                type_="CommentLink",
                data={"points": []},
            ))
            comment_y += 130

    return {
        "version": "4.0.0",
        "type": "StateMachineDiagram",
        "title": "",
        "size": {"width": 1980, "height": 640},
        "nodes": nodes,
        "edges": edges,
        "interactive": {"elements": {}, "relationships": {}},
        "assessments": {},
    }
