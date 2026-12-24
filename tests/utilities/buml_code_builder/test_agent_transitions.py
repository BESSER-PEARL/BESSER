"""An exported agent keeps the conditions of its transitions.

A transition that combines a predefined condition (an intent, a session variable, a file type,
a form) with another one was written with the predefined condition's name, which the file never
defines: ``name 'intent_matched' is not defined``. A variable's target was always written as
text, so ``18`` came back as ``'18'``.
"""
import operator
import runpy
from decimal import Decimal

import pytest

from besser.BUML.metamodel.state_machine.agent import (
    Agent, Auto, FileTypeMatcher, FormSubmitMatcher, GUIEvent, Intent, IntentMatcher, ReceiveFileEvent,
    ReceiveTextEvent, VariableOperationMatcher,
)
from besser.BUML.metamodel.state_machine.state_machine import Condition, TransitionBuilder
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import agent_buml_to_json, process_agent_diagram


def _guard():
    return Condition("is_ready", source="def is_ready(session, params):\n    return True\n")


def _age(target=18):
    return VariableOperationMatcher("age", operator.ge, target)


SHAPES = {
    "intent-and-guard": lambda go: (ReceiveTextEvent(), [IntentMatcher(go), _guard()]),
    "guard-and-intent": lambda go: (ReceiveTextEvent(), [_guard(), IntentMatcher(go)]),
    "no-intent-and-guard": lambda go: (ReceiveTextEvent(), [IntentMatcher(Intent("fallback_intent")), _guard()]),
    "guard-and-no-intent": lambda go: (ReceiveTextEvent(), [_guard(), IntentMatcher(Intent("fallback_intent"))]),
    "variable-and-guard": lambda go: (None, [_age(), _guard()]),
    "guard-and-variable": lambda go: (None, [_guard(), _age(-2.5)]),
    "intent-and-variable": lambda go: (ReceiveTextEvent(), [IntentMatcher(go), _age()]),
    "variable-on-an-event": lambda go: (ReceiveTextEvent(), [_age("a'b")]),
    "file-and-guard": lambda go: (ReceiveFileEvent(), [FileTypeMatcher(["text/csv", "text/plain"]), _guard()]),
    "guard-and-file": lambda go: (ReceiveFileEvent(), [_guard(), FileTypeMatcher("text/csv")]),
    "form-and-guard": lambda go: (GUIEvent(message_id="f1"), [FormSubmitMatcher("f1"), _guard()]),
    "guard-and-form": lambda go: (GUIEvent(), [_guard(), FormSubmitMatcher()]),
    "auto-and-guard": lambda go: (None, [Auto(), _guard()]),
    "intent": lambda go: (ReceiveTextEvent(), [IntentMatcher(go)]),
    "guard": lambda go: (None, [_guard()]),
}


def _agent(event, conditions, go=None):
    agent = Agent("bot")
    if go:
        agent.intents.append(go)
    start = agent.new_state("start", initial=True)
    TransitionBuilder(source=start, event=event, conditions=conditions).go_to(agent.new_state("end"))
    return agent


def _described(agent):
    [transition] = agent.states[0].transitions
    details = ("var_name", "operation", "target", "allowed_types", "form_id", "code")
    return (type(transition.event).__name__, getattr(transition.event, "message_id", None), transition.dest.name, [
        (type(condition).__name__, condition.name, condition.intent.name if hasattr(condition, "intent") else None,
         *(getattr(condition, detail, None) for detail in details))
        for condition in transition.conditions
    ])


@pytest.mark.parametrize("name", SHAPES)
def test_every_condition_of_a_transition_is_written(name, tmp_path):
    go = Intent("go", ["please"])
    agent = _agent(*SHAPES[name](go), go)
    path = str(tmp_path / "agent.py")
    agent_model_to_code(agent, path)

    assert _described(runpy.run_path(path)["agent"]) == _described(agent)


def test_the_import_reports_conditions_the_diagram_cannot_show(tmp_path):
    """They were left out without a word."""
    go = Intent("go", ["please"])
    for name, expected in [("intent-and-guard", 1), ("guard-and-intent", 1), ("intent", 0), ("guard", 0)]:
        path = tmp_path / f"{name}.py"
        agent_model_to_code(_agent(*SHAPES[name](go), go), str(path))
        warnings = []
        agent_buml_to_json(path.read_text(encoding="utf-8"), warnings)
        assert len(warnings) == expected, name


@pytest.mark.parametrize("target", [18, -5, 1.5, True, None, [1, "a"], "18", "it's"], ids=repr)
def test_the_target_of_a_variable_condition_keeps_its_type_in_python(target, tmp_path):
    path = tmp_path / "agent.py"
    agent_model_to_code(_agent(None, [_age(target)]), str(path))

    ran = runpy.run_path(str(path))["agent"]
    imported = process_agent_diagram(
        {"title": "bot", "model": agent_buml_to_json(path.read_text(encoding="utf-8"))})

    [condition] = ran.states[0].transitions[0].conditions
    assert (type(condition.target), condition.target) == (type(target), target)
    # The editor holds it as text; a number would be shown as an empty field.
    [condition] = imported.states[0].transitions[0].conditions
    assert condition.target == str(target)


def test_a_target_without_a_python_form_is_refused(tmp_path):
    with pytest.raises(ValueError, match="cannot be written to B-UML code"):
        agent_model_to_code(_agent(None, [_age(object())]), str(tmp_path / "agent.py"))


def test_a_numeric_target_of_another_type_is_written_as_the_plain_number(tmp_path):
    """It was refused, because the ``repr`` of a ``Decimal`` is not a literal."""
    path = str(tmp_path / "agent.py")
    agent_model_to_code(_agent(None, [_age(Decimal("18.5"))]), path)

    [condition] = runpy.run_path(path)["agent"].states[0].transitions[0].conditions
    assert condition.target == 18.5
