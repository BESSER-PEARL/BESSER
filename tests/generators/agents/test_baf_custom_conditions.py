"""Custom transition conditions as the editor writes them."""

import operator
import os
import runpy
from types import SimpleNamespace

import pytest

from besser.BUML.metamodel.state_machine.agent import Agent, LLMOpenAI
from besser.BUML.metamodel.state_machine.state_machine import Condition
from besser.generators.agents.baf_generator import BAFGenerator, GenerationMode
from besser.generators.agents.module_names import takes_params
from besser.utilities.web_modeling_editor.backend.services.converters import process_agent_diagram

# CUSTOM_CONDITION_TEMPLATE of the editor's AgentDiagramEdgeEditPanel.tsx, as saved in existing diagrams.
EDITOR_TEMPLATE = '''def condition(session: 'Session', params: dict) -> bool:
    """Boolean function

    Args:
        session (Session): the current user session
        params (dict): the function parameters

    Returns:
        bool: True or False
    """
    if session.get('x') > 10:
        return True
    else:
        return False'''
ONE_ARGUMENT = "def condition(session):\n    return True"


def _diagram(event, *conditions) -> dict:
    nodes = [
        {"id": "a", "type": "AgentState", "position": {"x": 0, "y": 0}, "data": {"name": "start", "initial": True}},
        {"id": "b", "type": "AgentState", "position": {"x": 9, "y": 0}, "data": {"name": "reply"}},
    ]
    edges = [{"id": "e", "type": "AgentStateTransition", "source": "a", "target": "b", "data": {
        "transitionType": "custom", "custom": {"event": event, "condition": list(conditions)}}}]
    return {"title": "Helper", "config": {}, "model": {
        "version": "4.0.0", "type": "AgentDiagram", "nodes": nodes, "edges": edges, "components": {}}}


def _generate(agent, out, **options) -> str:
    BAFGenerator(agent, output_dir=str(out), generation_mode=GenerationMode.CODE_ONLY, **options).generate()
    with open(os.path.join(str(out), "Helper.py"), encoding="utf-8") as f:
        return f.read()


CASES = [
    ("None", [EDITOR_TEMPLATE, EDITOR_TEMPLATE],
     "start.when_condition(lambda session: condition_1_1(session, {}) and condition_1_2(session, {})).go_to(reply)"),
    ("None", [EDITOR_TEMPLATE], "start.when_condition(lambda session: condition_1_1(session, {})).go_to(reply)"),
    ("ReceiveTextEvent", [EDITOR_TEMPLATE],
     "start.when_event(ReceiveTextEvent()).with_condition(lambda session: condition_1_1(session, {})).go_to(reply)"),
    ("None", [ONE_ARGUMENT, ONE_ARGUMENT],
     "start.when_condition(lambda session: condition_1_1(session) and condition_1_2(session)).go_to(reply)"),
]


@pytest.mark.parametrize("event, conditions, chain", CASES)
def test_condition_with_params_is_called_with_params(tmp_path, event, conditions, chain):
    """The editor's template takes (session, params), and the agent registered it without ``params``."""
    assert chain in _generate(process_agent_diagram(_diagram(event, *conditions)), tmp_path)


@pytest.mark.parametrize("event, conditions, chain", CASES)
def test_agent_with_custom_conditions_loads_in_baf(tmp_path, monkeypatch, event, conditions, chain):
    """BAF raised "Wrong Event Condition Function Signature!" for the editor's template and, before
    Python 3.14, "name 'Session' is not defined" for two conditions, so the agent never started."""
    pytest.importorskip("baf.core.agent")
    _generate(process_agent_diagram(_diagram(event, *conditions)), tmp_path)
    monkeypatch.chdir(tmp_path)
    agent = runpy.run_path(str(tmp_path / "Helper.py"))["agent"]
    assert [len(state.transitions) for state in agent.states] == [1, 0]


@pytest.mark.parametrize("event, conditions, chain", CASES[:3])
def test_condition_that_raises_does_not_stop_the_session(tmp_path, monkeypatch, event, conditions, chain):
    """The editor's template raises while ``x`` is unset. Registered with ``params``, BAF's error handler
    then failed on ``functools.partial`` having no ``__name__``, and the session never checked again."""
    pytest.importorskip("baf.core.agent")
    _generate(process_agent_diagram(_diagram(event, *conditions)), tmp_path)
    monkeypatch.chdir(tmp_path)
    transition = runpy.run_path(str(tmp_path / "Helper.py"))["agent"].states[0].transitions[0]
    assert transition.is_condition_true(SimpleNamespace(get={}.get)) is False
    assert transition.is_condition_true(SimpleNamespace(get={"x": 11}.get)) is True


def test_variable_operation_on_an_unset_variable_does_not_stop_the_session(tmp_path, monkeypatch):
    """``x > 10`` raises while ``x`` is unset. BAF's own matcher is a ``functools.partial``, on which its
    error handler fails, so the session stopped at its first check."""
    agent = Agent("Helper")
    start, reply = agent.new_state("start", initial=True), agent.new_state("reply")
    start.when_variable_matches_operation("x", operator.gt, "10").go_to(reply)
    code = _generate(agent, tmp_path)
    assert "start.when_condition(_variable_matches('x', operator.gt, '10')).go_to(reply)" in code
    pytest.importorskip("baf.core.agent")
    monkeypatch.chdir(tmp_path)
    transition = runpy.run_path(str(tmp_path / "Helper.py"))["agent"].states[0].transitions[0]
    assert transition.is_condition_true(SimpleNamespace(get={}.get)) is False
    assert transition.is_condition_true(SimpleNamespace(get={"x": "11"}.get)) is True


# The value of the session -> whether it equals 3, '3', True and 'True' ('true' as a JSON or a form gives it); None: not set.
EQUALS = [(3, True, False), ("3", True, False), (3.0, True, False), ("03", False, False), (4, False, False),
          (True, False, True), ("True", False, True), ("true", False, True), ("false", False, False), (False, False, False), ("guest", False, False),
          (None, False, False)]


@pytest.mark.parametrize("as_text", [False, True])
def test_a_variable_equals_a_number_or_true_also_when_one_of_them_is_text(tmp_path, monkeypatch, as_text):
    """The editor keeps every target as text: ``visits == 3`` compared 3 with '3' and was never true, and ``!=`` always."""
    agent = Agent("Helper")
    start, reply = agent.new_state("start", initial=True), agent.new_state("reply")
    for target in (3, True):
        for operation in (operator.eq, operator.ne):
            start.when_variable_matches_operation("x", operation, str(target) if as_text else target).go_to(reply)
    _generate(agent, tmp_path)
    pytest.importorskip("baf.core.agent")
    monkeypatch.chdir(tmp_path)
    is_3, is_not_3, is_true, is_not_true = runpy.run_path(str(tmp_path / "Helper.py"))["agent"].states[0].transitions
    for value, three, true in EQUALS:
        session = SimpleNamespace(get={"x": value}.get)
        assert [way.is_condition_true(session) for way in (is_3, is_not_3, is_true, is_not_true)] == [
            three, not three, true, not true], value


@pytest.mark.parametrize("target", ["guest", "007", None, "None", ""])
def test_a_comparison_with_any_other_target_is_written_as_before(tmp_path, target):
    agent = Agent("Helper")
    start, reply = agent.new_state("start", initial=True), agent.new_state("reply")
    start.when_variable_matches_operation("x", operator.eq, target).go_to(reply)
    code = _generate(agent, tmp_path)
    assert f"start.when_variable_matches_operation('x', operator.eq, {target!r}).go_to(reply)" in code
    assert "def _variable_" not in code


def test_intent_matcher_with_a_guard_is_refused(tmp_path):
    """An intent and a custom condition on one transition wrote ``with_condition(intent_matched)``,
    a name nothing defines, so the agent stopped with a NameError."""
    agent = Agent("Helper")
    start, reply = agent.new_state("start", initial=True), agent.new_state("reply")
    greet = agent.new_intent("greet", ["hello"])
    start.when_intent_matched(greet).with_condition(Condition("condition", source=ONE_ARGUMENT)).go_to(reply)
    with pytest.raises(ValueError, match="'intent_matched' does not define a function"):
        _generate(agent, tmp_path)


def test_condition_with_another_signature_is_refused():
    """BAF accepts (session) and (session, params) only and raises at start-up for anything else."""
    with pytest.raises(ValueError, match=r"Condition 'ready' takes \(session, limit\)"):
        takes_params(Condition("ready", source="def ready(session, limit=3):\n    return True"))


@pytest.mark.parametrize("source, expected", [
    ("ready = lambda session: True", False), ("ready = lambda session, params: True", True),
    ("from functools import partial\nready = partial(print)", False),
])
def test_condition_can_be_an_assignment(source, expected):
    """A name bound to a lambda is as good as a function definition."""
    assert takes_params(Condition("ready", source=source)) is expected


def test_the_names_of_the_generator_module_can_be_imported_from_it():
    from besser.generators.agents import baf_generator

    agent = Agent("helper")
    LLMOpenAI(agent=agent, name="gpt-4o", parameters={})
    assert baf_generator.takes_params is takes_params
    assert baf_generator.llm_variables(agent) == {"gpt-4o": "gpt_4o"}
