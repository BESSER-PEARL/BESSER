"""An exported agent keeps every body, transition and function on the element it belongs to.

Names were turned into Python variables with no check that they stay unique. With states
``Help`` and ``help`` the second one took over the first one's variable: the first state came
back without a body, the second with both, and the transition between them became a self-loop.
A state called like an intent, like a code function or ``agent`` gave a file that did not run.
"""
import runpy

import pytest

from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.state_machine.agent import Agent, AgentReply, ReceiveTextEvent
from besser.BUML.metamodel.state_machine.state_machine import Body, Condition, CustomCodeAction
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import (
    agent_buml_to_json, process_agent_diagram, project_to_json,
)


def _function(name, text):
    return f"def {name}(session):\n    session.set('{text}', 1)\n"


def _guard(name, value):
    return f"def {name}(session, params):\n    return {value}\n"


def _reply(name, *texts):
    body = Body(name)
    for text in texts:
        body.add_action(AgentReply(text))
    return body


def _described(agent):
    """Bodies and transitions by state, with names and code but without ids."""
    def actions(body):
        return [(action.code or "").strip() if isinstance(action, CustomCodeAction) else action.message
                for action in body.actions] if body else []

    return {state.name: {
        "body": actions(state.body), "fallback": actions(state.fallback_body),
        "transitions": [(
            transition.dest.name, type(transition.event).__name__,
            [condition.intent.name if hasattr(condition, "intent") else (condition.code or "").strip()
             for condition in transition.conditions],
        ) for transition in state.transitions],
    } for state in agent.states}


def _runs(agent, tmp_path):
    """The agent after running its exported file, alone and in a project."""
    alone, project = str(tmp_path / "agent.py"), str(tmp_path / "project.py")
    agent_model_to_code(agent, alone)
    project_to_code(Project(name="P", models=[agent]), project)
    return runpy.run_path(alone)["agent"], runpy.run_path(project)["project"].models[0]


def _imports(agent, tmp_path):
    """The agent after the editor import of its exported file, alone and in a project."""
    _runs(agent, tmp_path)
    alone, project = ((tmp_path / name).read_text(encoding="utf-8") for name in ("agent.py", "project.py"))
    [diagram] = project_to_json(project)["diagrams"]["AgentDiagram"]
    return (process_agent_diagram({"title": "bot", "model": agent_buml_to_json(alone)}),
            process_agent_diagram(diagram))


def _two_states(first, second, intent="go", reasoning=False):
    agent = Agent("bot")
    intent = agent.new_intent(intent, ["please"])
    start = agent.new_state(first, initial=True)
    start.set_body(_reply("a", "A1", "A2"))
    start.set_fallback_body(_reply("af", "A failed"))
    if reasoning:
        agent.new_llm(name="gpt", provider="openai", parameters={})
        end = agent.new_reasoning_state(second, llm="gpt")
    else:
        end = agent.new_state(second)
        end.set_body(_reply("b", "B"))
    start.when_intent_matched(intent).go_to(end)
    end.when_no_intent_matched().go_to(start)
    return agent


@pytest.mark.parametrize("agent", [
    _two_states("Help", "help"),
    _two_states("order?", "order!"),
    _two_states("hello!", "end", intent="hello?"),
    _two_states("agent", "end"),
    _two_states("operator", "datetime"),
    _two_states("x", "x_body"),
    _two_states("x", "x_fallback"),
    _two_states("gpt", "gpt!", intent="GPT."),
    _two_states("help", "Help", reasoning=True),
    _two_states("start", "end"),
], ids=lambda agent: "/".join(state.name for state in agent.states))
def test_similar_names_stay_apart(agent, tmp_path):
    expected = _described(agent)

    for result in (*_runs(agent, tmp_path), *_imports(agent, tmp_path)):
        assert _described(result) == expected


def test_a_function_called_like_its_state_does_not_replace_it(tmp_path):
    agent = Agent("bot")
    greet = agent.new_state("greet", initial=True)
    greet.set_body(Body("b", actions=[CustomCodeAction(source=_function("greet", "x"))]))
    agent.new_state("agent").set_body(Body("b", actions=[CustomCodeAction(source=_function("agent", "y"))]))
    greet.when_event(ReceiveTextEvent()).go_to(agent.states[1])
    expected = _described(agent)

    for result in (*_runs(agent, tmp_path), *_imports(agent, tmp_path)):
        assert _described(result) == expected


def test_functions_of_the_same_name_keep_their_own_code(tmp_path):
    """The import gave both states the code of the last ``action`` function."""
    nested = "def outer(session):\n    def action(session):\n        return 3\n    action(session)\n"
    agent = Agent("bot")
    for name, code in [("one", _function("action", "x")), ("two", _function("action", "y")), ("three", nested),
                       ("four", _function("action", "x"))]:
        agent.new_state(name, initial=name == "one").set_body(Body("b", actions=[CustomCodeAction(source=code)]))
    expected = _described(agent)

    for result in (*_runs(agent, tmp_path), *_imports(agent, tmp_path)):
        assert _described(result) == expected


def test_conditions_of_the_same_name_keep_their_own_code(tmp_path):
    """The second condition was dropped and its transition used the first one."""
    agent = Agent("bot")
    start, yes, no = (agent.new_state(name, initial=name == "ready") for name in ("ready", "yes", "no"))
    start.when_condition(Condition("ready", source=_guard("ready", True))).go_to(yes)
    start.when_event(ReceiveTextEvent()).with_condition(
        Condition("ready", source=_guard("ready", False))).go_to(no)
    yes.set_body(Body("b", actions=[CustomCodeAction(source=_function("ready", "x"))]))
    no.when_condition(Condition("Ready?", source=_guard("ready", True))).go_to(start)
    expected = _described(agent)

    for result in _runs(agent, tmp_path):
        assert _described(result) == expected
    # The editor names each condition function itself, after the transition it guards.
    alone, _ = _imports(agent, tmp_path)
    assert [transition.conditions[0].code.splitlines()[1] for state in alone.states
            for transition in state.transitions] == ["    return True", "    return False", "    return True"]


def test_a_tool_does_not_replace_a_state_or_an_intent(tmp_path):
    agent = _two_states("search", "end", intent="lookup")
    agent.new_tool(name="search", description="d", code="def search(q):\n    return q\n\n\ndef lookup(q):\n    return q")
    expected = _described(agent)

    for result in (*_runs(agent, tmp_path), *_imports(agent, tmp_path)):
        assert _described(result) == expected
        assert [tool.name for tool in result.tools] == ["search"]


@pytest.mark.parametrize("code", [
    "session.reply('x')", "import json\n\ndef action(session):\n    session.set('x', json.dumps({}))\n",
], ids=["no-function", "import-and-function"])
def test_code_that_is_not_one_function_is_kept_in_full(code, tmp_path):
    """Without a ``def`` the export failed with ``'CustomCodeAction' object has no attribute 'name'``;
    an import above the function was lost when the file was read again."""
    agent = Agent("bot")
    agent.new_state("start", initial=True).set_body(Body("b", actions=[CustomCodeAction(source=code)]))

    for result in _runs(agent, tmp_path):
        assert _described(result) == _described(agent)
    model = agent_buml_to_json((tmp_path / "agent.py").read_text(encoding="utf-8"))
    [row] = [row for node in model["nodes"] for row in node["data"]["bodies"]]
    assert (row["replyType"], row["code"]) == ("code", code)
