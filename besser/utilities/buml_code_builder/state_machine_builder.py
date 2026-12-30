"""
State Machine Builder

Generates Python code from a StateMachine metamodel instance.
The generated code can be exec()'d to recreate the StateMachine.
"""

import keyword
from collections import Counter
from typing import Optional

from besser.BUML.metamodel.state_machine.state_machine import (
    Body, Condition, Event, StateMachine, CustomCodeAction,
)
from besser.utilities.buml_code_builder.common import (
    NameDispenser, _escape_python_string, _sanitize_identifier, buml_header, sole_function_name,
)

# The names the generated script imports.
_SCRIPT_NAMES = frozenset({
    "datetime", "StateMachine", "Session", "Body", "Event", "Condition", "Metadata",
})


def _element_code(element: Body | Event | Condition) -> Optional[str]:
    """The Python source of a body, event or condition, or ``None``."""
    for action in getattr(element, "actions", ()):
        if isinstance(action, CustomCodeAction):
            return action.code
    return element.code


def _element_key(element: Body | Event | Condition) -> tuple:
    """What makes two bodies, events or conditions the same one in the generated code."""
    return type(element), element.name, _element_code(element)


def state_machine_to_code(model: StateMachine, file_path: str = None,
                          model_var_name: str = "sm") -> str:
    """
    Generate Python code from a StateMachine metamodel instance.

    Args:
        model: The StateMachine instance to convert.
        file_path: Optional path to write the generated code to.
        model_var_name: Variable name to use for the state machine (default: "sm").

    Returns:
        The generated Python code as a string.
    """
    code_lines = [buml_header().rstrip("\n")]
    code_lines.append("#######################")
    code_lines.append("# STATE MACHINE MODEL #")
    code_lines.append("#######################")
    code_lines.append("")
    code_lines.append("import datetime")
    code_lines.append("from besser.BUML.metamodel.state_machine.state_machine import StateMachine, Session, Body, Event, Condition")
    code_lines.append("from besser.BUML.metamodel.structural import Metadata\n")

    sm_name_safe = _escape_python_string(model.name)
    code_lines.append(f"{model_var_name} = StateMachine(name='{sm_name_safe}')\n")

    # Every Body, Event and Condition once; two that share a name but not their code stay apart.
    transitions = [transition for state in model.states for transition in state.transitions]
    bodies = [body for state in model.states for body in (state.body, state.fallback_body) if body]
    events = [transition.event for transition in transitions if transition.event]
    conditions = [condition for transition in transitions for condition in transition.conditions]
    elements = {_element_key(element): element for element in [*bodies, *events, *conditions]}

    # A ``def`` that would rebind a name the script needs is written as a string instead.
    functions = {}  # element key -> name of the function its code defines
    for key, element in elements.items():
        function = sole_function_name(_element_code(element))
        if function and function not in _SCRIPT_NAMES and function != model_var_name:
            functions[key] = function
    function_uses = Counter(functions.values())
    names = NameDispenser(_SCRIPT_NAMES | {model_var_name} | set(function_uses))

    variables = {}  # element key -> variable
    for key, element in elements.items():
        variable = _sanitize_identifier(element.name)
        if keyword.iskeyword(variable):
            variable += "_"
        if functions.get(key) == variable and function_uses[variable] == 1:
            variables[key] = variable  # assigned right after its function, which it replaces
        else:
            variables[key] = names.unique(variable)
    state_vars = {state: names.unique(f"{_sanitize_identifier(state.name)}_state") for state in model.states}

    for key, element in elements.items():
        code = _element_code(element)
        arguments = f"name='{_escape_python_string(element.name)}'"
        kind = next(cls.__name__ for cls in (Body, Event, Condition) if isinstance(element, cls))
        if key in functions:
            code_lines.append("\n".join(line for line in code.splitlines() if line.strip()))
            code_lines.append("")
            expression = f"{kind}({arguments}, callable={functions[key]})"
        elif not code:
            expression = f"{kind}({arguments})"
        elif kind == "Body":
            expression = f"Body({arguments}).add_custom_code(source='{_escape_python_string(code)}')"
        else:
            expression = f"{kind}({arguments}, source='{_escape_python_string(code)}')"
        code_lines.append(f"{variables[key]} = {expression}")
        code_lines.append("")

    # Create states with initial and final flags
    for state in model.states:
        state_name_safe = _escape_python_string(state.name)
        code_lines.append(
            f"{state_vars[state]} = {model_var_name}.new_state("
            f"name='{state_name_safe}', initial={state.initial}, final={state.final})"
        )
        # What the editor shows on the transitions into the final node, which the metamodel has no field for.
        final_transitions = getattr(state, "_final_transitions", None)
        if final_transitions:
            code_lines.append(f"{state_vars[state]}._final_transitions = {final_transitions!r}")
    code_lines.append("")

    # Assign bodies to states
    for state in model.states:
        if state.body:
            code_lines.append(f"{state_vars[state]}.set_body(body={variables[_element_key(state.body)]})")
        if state.fallback_body:
            code_lines.append(
                f"{state_vars[state]}.set_fallback_body({variables[_element_key(state.fallback_body)]})"
            )
    code_lines.append("")

    # Write transitions
    for state in model.states:
        for transition in state.transitions:
            chain = state_vars[state]
            guards = [variables[_element_key(condition)] for condition in transition.conditions]
            if transition.event:
                chain += f".when_event({variables[_element_key(transition.event)]})"
            elif guards:
                chain += f".when_condition({guards.pop(0)})"
            chain += "".join(f".with_condition({guard})" for guard in guards)
            code_lines.append(f"{chain}.go_to({state_vars[transition.dest]})")
            # The parameters typed in the editor, which the metamodel has no field for.
            params = getattr(transition, "_event_params", None)
            if params:
                code_lines.append(f"{state_vars[state]}.transitions[-1]._event_params = {params!r}")

    # The code blocks of the editor nothing refers to, which the metamodel has no field for.
    unused_blocks = getattr(model, "_unused_code_blocks", None)
    if unused_blocks:
        code_lines.append(f"{model_var_name}._unused_code_blocks = {unused_blocks!r}")

    # Process metadata/comments
    for state in model.states:
        if state.metadata and state.metadata.description:
            escaped_comment = _escape_python_string(state.metadata.description)
            code_lines.append(f"{state_vars[state]}.metadata = Metadata(description='{escaped_comment}')")

    if model.metadata and model.metadata.description:
        escaped_comment = _escape_python_string(model.metadata.description)
        code_lines.append(f"{model_var_name}.metadata = Metadata(description='{escaped_comment}')")

    code_lines.append("")

    result = "\n".join(code_lines)

    if file_path:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(result)

    return result
