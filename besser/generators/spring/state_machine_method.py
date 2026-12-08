"""The Java implementation of an entity method whose behaviour is a state machine (internal helper).

The entity keeps the method's current state in a persisted field of a nested enum, initialised to the initial
state. Each call fires one transition out of the current state: the first one whose event matches the call. A
method with a parameter named ``event`` matches a transition when the argument equals the transition's event
name (a transition without an event matches any argument); a method without one matches every transition, so
it fires the state's first. Guards and state bodies are Python code, which is not translated: a guarded
transition throws ``UnsupportedOperationException`` and a body is left as a ``// TODO``.
"""

from collections.abc import Callable

from besser.BUML.metamodel.state_machine import State, StateMachine, Transition
from besser.BUML.metamodel.structural import Method
from besser.generators.spring.java_types import (
    java_string_literal,
    to_java_accessor_suffix,
    to_java_field_name,
    to_java_identifier,
    to_snake_case,
)

#: The parameter a state-machine method reads the event of the call from.
EVENT_PARAMETER: str = "event"


def state_constants(machine: StateMachine) -> dict[State, str]:
    """dict[State, str]: The enum constant of each state, made distinct when two names sanitize alike."""
    constants: dict[State, str] = {}
    for state in machine.states:
        base = to_java_identifier(to_snake_case(state.name).upper())
        constant, count = base, 1
        while constant in constants.values():
            count += 1
            constant = f"{base}_{count}"
        constants[state] = constant
    return constants


def prepare_state_machine(method: Method, owner: str, warn: Callable[[str], None]) -> dict:
    """The template context of a state-machine method; ``warn`` gets what the Java leaves out of the model.

    Args:
        method: A method whose ``state_machine`` has at least one state.
        owner: The name of the class that owns the method, for the warnings.
        warn: Called with each warning message.
    """
    machine: StateMachine = method.state_machine
    name = to_java_field_name(method.name)
    prefix = f"{owner}.{method.name}()"
    constants = state_constants(machine)
    has_event = any(parameter.name == EVENT_PARAMETER for parameter in method.parameters)

    cases = []
    for state in machine.states:
        branches = []
        for transition in state.transitions:
            test = java_string_literal(transition.event.name) + f".equals({EVENT_PARAMETER})" \
                if has_event and transition.event else None
            branches.append(_branch(transition, test, constants, prefix, warn))
            if test is None:
                left_out = len(state.transitions) - len(branches)
                if left_out:
                    warn(_left_out_message(prefix, state, transition, method.name, has_event))
                break
        cases.append({
            "constant": constants[state],
            "branches": branches,
            "exhausted": not branches or branches[-1]["test"] is not None,
        })

    for state in machine.states:
        if state.body:
            warn(f"{prefix}: the body of state {state.name} is Python code, which is not translated to Java; "
                 "it is left as a TODO")
        if state.fallback_body:
            warn(f"{prefix}: the fallback body of state {state.name} is Python code, which is not translated "
                 "to Java; it is left out")

    accessor = to_java_accessor_suffix(method.name)
    return {
        "element": method,
        "enum_name": f"{accessor}State",
        "field": f"{name}State",
        "column": to_snake_case(f"{name}State"),
        "accessor": f"{accessor}State",
        "constants": list(constants.values()),
        "initial": constants[machine.initial_state()],
        "cases": cases,
        "event_parameter": EVENT_PARAMETER if has_event else None,
    }


def _branch(transition: Transition, test: str | None, constants: dict[State, str], prefix: str,
            warn: Callable[[str], None]) -> dict:
    guards = [condition.name for condition in transition.conditions]
    if guards:
        warn(f"{prefix}: the guard {', '.join(guards)} of the transition from {transition.source.name} to "
             f"{transition.dest.name} is Python code, which is not translated to Java; that transition throws "
             "UnsupportedOperationException")
    return {
        "test": test,
        "source": constants[transition.source],
        "dest": constants[transition.dest],
        # Identifiers only: a model name could otherwise end the Java comment it is written in.
        "guard": ", ".join(to_java_identifier(guard) for guard in guards) or None,
        "body_todo": transition.dest.body is not None,
    }


def _left_out_message(prefix: str, state: State, fired: Transition, method_name: str, has_event: bool) -> str:
    if not has_event:
        return (f"{prefix}: state {state.name} has {len(state.transitions)} transitions, but a call fires the first "
                f"one that matches it and {method_name}() has no '{EVENT_PARAMETER}' parameter to choose; the other "
                "transitions are left out")
    return (f"{prefix}: in state {state.name} the transition to {fired.dest.name} needs no event, so the "
            "transitions after it can never fire; they are left out")
