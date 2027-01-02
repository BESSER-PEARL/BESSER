"""An exported state machine runs, and comes back from an import as it was drawn.

Found on the shipped Traffic Light template and on machines drawn in the editor: an
event with code was written with an argument ``Event`` did not accept, a guard
expression became a bare statement of the file (``NameError``, or a file no import
could parse), names that sanitise alike shared one variable, and transitions without
a label, transition parameters and the diagram comment were lost.
"""
import asyncio
import runpy

import pytest

from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.state_machine.state_machine import (
    Body, Condition, CustomCodeAction, Event, StateMachine,
)
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.buml_code_builder.state_machine_builder import state_machine_to_code
from besser.utilities.web_modeling_editor.backend.models import DiagramInput, ProjectInput
from besser.utilities.web_modeling_editor.backend.routers.validation_router import validate_diagram
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_state_machine, project_to_json, state_machine_object_to_json, state_machine_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.model_assembly import (
    assemble_models_from_project,
)


def _node(node_id, node_type, **data):
    return {"id": node_id, "type": node_type, "position": {"x": 0, "y": 0}, "width": 160, "height": 100, "data": data}


def _state(name, body=None, fallback=None):
    return _node(name, "State", name=name,
                 bodies=[{"id": f"b-{name}", "name": body}] if body else [],
                 fallbackBodies=[{"id": f"f-{name}", "name": fallback}] if fallback else [])


def _block(name, code):
    return _node(f"code-{name}", "StateCodeBlock", name=name, code=code, language="python")


def _edge(source, target, name="", **data):
    return {"id": f"{source}-{target}-{name}-{data}", "source": source, "target": target,
            "type": "StateTransition", "data": {"name": name, "points": [], **data}}


def _diagram(states, edges, blocks=(), comment=None):
    """The editor JSON of a machine whose first state is the initial one."""
    nodes = [_node("init", "StateInitialNode", name=""), *states, *blocks]
    if comment:
        nodes.append(_node("note", "comment", name=comment))
    return {"id": "sm", "title": "Machine", "model": {
        "version": "4.0.0", "type": "StateMachineDiagram", "nodes": nodes,
        "edges": [_edge("init", states[0]["id"]), *edges],
    }}


def _content(model):
    """What a user sees of a diagram: states, code blocks, comments and transitions, without ids."""
    names = {node["id"]: node["data"].get("name") or node["type"] for node in model["nodes"]}
    return {
        "states": [(n["data"]["name"], [b["name"] for b in n["data"]["bodies"]],
                    [b["name"] for b in n["data"]["fallbackBodies"]])
                   for n in model["nodes"] if n["type"] == "State"],
        "blocks": sorted((n["data"]["name"], n["data"]["code"]) for n in model["nodes"]
                         if n["type"] == "StateCodeBlock"),
        "comments": [n["data"]["name"] for n in model["nodes"] if n["type"] == "comment"],
        "transitions": sorted((names[e["source"]], names[e["target"]], e["data"].get("name") or "",
                               e["data"].get("guard") or "", str(e["data"].get("params") or ""))
                              for e in model["edges"] if e["type"] == "StateTransition"),
    }


def _transitions(machine):
    return [(t.source.name, t.dest.name, t.event and t.event.name, [c.code and c.code.strip() for c in t.conditions])
            for state in machine.states for t in state.transitions]


def _round_trip(diagram, tmp_path):
    """Export ``diagram`` alone and in a project; run both files and import both back.

    Returns the machine the files build and the diagram content, equal for both routes.
    """
    machine = process_state_machine(diagram)
    single, project = tmp_path / "sm.py", tmp_path / "project.py"
    state_machine_to_code(machine, str(single))
    project_to_code(Project(name="P", models=[machine]), str(project))

    rebuilt = runpy.run_path(str(single))["sm"]
    [in_project] = runpy.run_path(str(project))["project"].models
    assert _transitions(in_project) == _transitions(rebuilt) == _transitions(machine)

    content = _content(state_machine_to_json(single.read_text(encoding="utf-8")))
    [imported] = project_to_json(project.read_text(encoding="utf-8"))["diagrams"]["StateMachineDiagram"]
    assert _content(imported["model"]) == content
    return rebuilt, content


TIMER = "def timer(session: Session, event_params: dict):\n    return True"


def test_an_event_with_code_runs_and_keeps_its_code(tmp_path):
    """``Event(name=..., callable=...)`` raised TypeError: the Traffic Light template did not run."""
    diagram = _diagram([_state("Red"), _state("Green")], [_edge("Red", "Green", "timer")], [_block("timer", TIMER)])

    machine, content = _round_trip(diagram, tmp_path)

    [transition] = machine.states[0].transitions
    assert transition.event.code.strip() == TIMER
    assert content == _content(diagram["model"])


@pytest.mark.parametrize("guard", ["amount > 100", "payment received", "name == \"it's\"", "is_ok"])
def test_a_guard_expression_is_kept_as_typed(guard, tmp_path):
    """``amount > 100`` was written as a statement (NameError) and came back as ``amount___100``;
    ``payment received`` gave a project file that could not be imported at all."""
    diagram = _diagram([_state("Open"), _state("Paid")], [_edge("Open", "Paid", "pay", guard=guard)])

    _, content = _round_trip(diagram, tmp_path)

    assert content == _content(diagram["model"])


@pytest.mark.parametrize("code", [
    "def is_ok(session, params):\n    return True",
    "import math\ndef is_ok(session, params):\n    return math.pi > 3",
    "session.get('ok')",
    "return ok if",
    "def Event(session, params):\n    return True",
    "def sm(session, params):\n    return True",
], ids=["def", "import-and-def", "expression", "not-python", "def-named-like-an-import", "def-named-like-the-model"])
def test_code_blocks_of_every_shape_are_kept(code, tmp_path):
    """Code that is not one function was written at module level, next to ``callable=<undefined name>``."""
    diagram = _diagram(
        [_state("A", body="is_ok", fallback="is_ok"), _state("B")],
        [_edge("A", "B", "is_ok"), _edge("B", "A", "go", guard="is_ok")], [_block("is_ok", code)],
    )

    machine, content = _round_trip(diagram, tmp_path)

    assert machine.states[0].body.code.strip() == code
    assert content == _content(diagram["model"])


@pytest.mark.parametrize("event", ["continue", "class", "Event", "sm", "pay?"])
def test_an_event_name_that_is_no_free_variable_is_kept(event, tmp_path):
    """An event named with a keyword exported a file with a syntax error."""
    diagram = _diagram([_state("Open"), _state("Paid")], [_edge("Open", "Paid", event)])

    _, content = _round_trip(diagram, tmp_path)

    assert content == _content(diagram["model"])


def test_a_function_named_unlike_its_code_block(tmp_path):
    """``Body(name='greet', callable=greet)`` was written although the code defines ``say_hi``."""
    diagram = _diagram([_state("A", body="greet")], [], [_block("greet", "def say_hi(session):\n    pass")])

    _, content = _round_trip(diagram, tmp_path)

    assert content == _content(diagram["model"])


@pytest.mark.parametrize("names", [("1", "2"), ("Pay?", "Pay!"), ("a:b", "a;b")])
def test_states_whose_names_sanitise_alike_stay_apart(names, tmp_path):
    """States ``1`` and ``2`` shared the variable ``unnamed_state``: 1 -> 2 came back as 2 -> 2."""
    first, second = names
    diagram = _diagram([_state(first), _state(second)], [_edge(first, second, "go")])

    machine, content = _round_trip(diagram, tmp_path)

    assert _transitions(machine) == [(first, second, "go", [])]
    assert content == _content(diagram["model"])


def test_guards_that_sanitise_alike_stay_apart(tmp_path):
    """``a < 1`` and ``a > 1`` are both named ``a___1``: the second transition got the first guard."""
    diagram = _diagram([_state("A"), _state("B")],
                       [_edge("A", "B", "go", guard="a < 1"), _edge("B", "A", "go", guard="a > 1")])

    _, content = _round_trip(diagram, tmp_path)

    assert content == _content(diagram["model"])


def test_two_functions_with_one_name_keep_their_own_code(tmp_path):
    """A second ``def run`` in another code block replaced the first one on import."""
    blocks = [_block("one", "def run(session):\n    return 1"), _block("two", "def run(session):\n    return 2")]
    diagram = _diagram([_state("A", body="one"), _state("B", body="two")], [_edge("A", "B", "go")], blocks)

    machine, content = _round_trip(diagram, tmp_path)

    assert [state.body.code.strip()[-1] for state in machine.states] == ["1", "2"]
    assert content == _content(diagram["model"])


def test_a_body_or_condition_without_code_runs(tmp_path):
    """They were written with ``callable=`` naming nothing, or with an invented lambda."""
    machine = StateMachine("M")
    start, end = machine.new_state("start", initial=True), machine.new_state("end")
    start.set_body(Body("empty"))
    end.set_body(Body("raw", actions=[CustomCodeAction(source="print(1)")]))
    start.when_event(Event("go")).with_condition(Condition("ready")).go_to(end)
    path = tmp_path / "sm.py"
    state_machine_to_code(machine, str(path))

    rebuilt = runpy.run_path(str(path))["sm"]

    assert [state.body.code for state in rebuilt.states] == ["", "print(1)"]
    [transition] = rebuilt.states[0].transitions
    assert (transition.conditions[0].name, transition.conditions[0].code) == ("ready", None)


def test_a_file_written_by_an_older_version_still_imports():
    """BESSER 9.0.3 and older passed every event and guard with ``callable=``."""
    content = (
        "sm = StateMachine(name='Old')\n"
        "def body(session: Session):\n    pass\n"
        "body = Body(name='body', callable=body)\n"
        f"{TIMER}\n"
        "timer = Event(name='timer', callable=timer)\n"
        "ready = Condition(name='ready', callable=lambda session, params: True)\n"
        "A_state = sm.new_state(name='A', initial=True, final=False)\n"
        "B_state = sm.new_state(name='B', initial=False, final=False)\n"
        "A_state.set_body(body=body)\n"
        "A_state.when_event(timer).with_condition(ready).go_to(B_state)\n"
    )

    imported = _content(state_machine_to_json(content))

    assert imported["states"] == [("A", ["body"], []), ("B", [], [])]
    assert imported["blocks"] == [("body", "def body(session: Session):\n    pass"), ("timer", TIMER)]
    assert ("A", "B", "timer", "ready", "") in imported["transitions"]


def test_a_transition_without_event_or_guard_is_kept(tmp_path):
    """Heating -> Done, drawn without a label, was dropped by the export without a message."""
    diagram = _diagram([_state("Heating"), _state("Done")],
                       [_edge("Heating", "Done"), _edge("Heating", "Heating", "tick")])

    machine, content = _round_trip(diagram, tmp_path)

    assert [t.is_auto() for t in machine.states[0].transitions] == [False, True]
    assert content == _content(diagram["model"])
    assert _content(state_machine_object_to_json(machine)) == content


def _draft():
    return _diagram([_state("A"), _state("B"), _state("C")],
                    [_edge("A", "B"), {**_edge("A", "C"), "id": "a-to-c"}, _edge("A", "A", "tick"), _edge("B", "C", "tick")])


def test_a_draft_with_two_transitions_without_event_or_guard_is_kept(tmp_path):
    """The export of the machine was refused, and with it the export of its whole project."""
    diagram = _draft()

    machine, content = _round_trip(diagram, tmp_path)

    assert content == _content(diagram["model"])
    assert _content(state_machine_object_to_json(machine)) == content


def test_validation_reports_two_transitions_without_event_or_guard():
    """Only one of them could ever fire: the message names the state and points at the others."""
    diagram = _draft()

    result = process_state_machine(diagram).validate(raise_exception=False)
    response = asyncio.run(validate_diagram(DiagramInput(title="M", model=diagram["model"]), None, None))

    [problem] = result["errors"]
    assert "State 'A' has 2 transitions without an event or a guard (to 'B', 'C')" in problem
    assert response["isValid"] is False and response["errors"] == [problem]
    [finding] = response["findings"]
    assert finding["elementIds"] == ["a-to-c"]


def test_a_spec_driven_run_receives_a_draft_machine():
    """It lost the whole machine, its labelled transitions included."""
    diagram = _draft()
    project = ProjectInput.model_validate({
        "id": "p", "type": "Project", "name": "P", "description": "", "owner": "",
        "createdAt": "2026-01-01T00:00:00Z", "schemaVersion": 3, "currentDiagramType": "StateMachineDiagram",
        "diagrams": {"StateMachineDiagram": [{"id": "m", "title": "M", "model": diagram["model"]}]},
    })

    assembled = assemble_models_from_project(project)

    [machine] = assembled.state_machines
    assert assembled.assembly_issues == []
    assert sorted((t.source.name, t.dest.name, t.event.name if t.event else None)
                  for state in machine.states for t in state.transitions) == [
        ("A", "A", "tick"), ("A", "B", None), ("A", "C", None), ("B", "C", "tick")]


@pytest.mark.parametrize("params", [["{60}", "it's"], "{'seconds': 60}", {"seconds": 60}])
def test_transition_parameters_are_kept(params, tmp_path):
    """The parameters typed on a transition were not written to the file."""
    diagram = _diagram([_state("A"), _state("B")],
                       [_edge("A", "B", "tick", params=params), _edge("B", "A", guard="late", params=params)])

    machine, content = _round_trip(diagram, tmp_path)

    assert content == _content(diagram["model"])
    assert _content(state_machine_object_to_json(machine)) == content


def test_the_comment_of_the_diagram_is_kept(tmp_path):
    """A comment linked to no state was written but not read back."""
    diagram = _diagram([_state("A")], [], comment="Heats the water")

    _, content = _round_trip(diagram, tmp_path)

    assert content == _content(diagram["model"])
