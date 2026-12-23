"""An exported GUI keeps its screens and modules apart, whatever they are called.

A screen or module whose variable was taken got another one, but the module, the GUI model,
buttons and transitions still used the variable its name gives: screens ``Home`` and ``home``
came back as one, and a text called ``orders`` before a screen ``Orders``, or a button to a
screen of a later module, gave a file that did not run.
"""
import runpy
import textwrap

import pytest

from besser.BUML.metamodel.gui import Button, ButtonActionType, ButtonType, Form, GUIModel, Module, Screen, Text
from besser.BUML.metamodel.gui.events_actions import Event, EventType, Transition
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.state_machine.agent import Agent, GUIReplyAction
from besser.BUML.metamodel.state_machine.state_machine import Body
from besser.BUML.metamodel.structural import Class, DomainModel
from besser.utilities.buml_code_builder.agent_model_builder import agent_model_to_code
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import (
    agent_buml_to_json, gui_buml_to_json, process_agent_diagram, project_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import empty_model


def _screen(name, *elements):
    screen = Screen(name=name, description=name, view_elements=set(elements))
    screen.page_id = f"page-{name}"
    return screen


def _button(name, target):
    button = Button(name=name, description="", label=name, buttonType=ButtonType.RaisedButton,
                    actionType=ButtonActionType.Navigate)
    button.targetScreen = target
    button.events = {Event(name="click", event_type=EventType.OnClick, actions={
        Transition(name="go", description="", target_screen=target)})}
    return button


def _form(name, target):
    form = Form(name=name, description="", inputFields=set())
    form.events = {Event(name="submit", event_type=EventType.OnSubmit, actions={
        Transition(name="go", description="", target_screen=target)})}
    return form


def _gui(**modules):
    return GUIModel(name="Shop", package="", versionCode="1", versionName="1", description="",
                    modules={Module(name=name, screens=set(screens))
                             for name, screens in modules.items()})


def _similar_screens():
    home = _screen("home", Text(name="t", content="two"))
    return _gui(main=[_screen("Home", _button("go", home)), home])


def _same_screen_in_two_modules():
    second = _screen("Home", Text(name="t", content="two"))
    return _gui(a=[_screen("Home", Text(name="t", content="one"), _button("go", second))], b=[second])


def _module_named_like_its_screen():
    return _gui(home=[_screen("Home", Text(name="home", content="one"))])


def _component_named_like_a_later_screen():
    orders = _screen("Orders", Text(name="t", content="two"))
    return _gui(main=[_screen("Home", Text(name="orders", content="one"), _button("main", orders)), orders])


def _screen_of_a_later_module():
    orders = _screen("Orders")
    return _gui(a=[_screen("Home", _button("go", orders), _form("search", orders))], b=[orders])


def _form_to_a_later_screen():
    results = _screen("Results")
    return _gui(main=[_screen("Home", _form("search", results)), results])


def _plain():
    orders = _screen("Orders", Text(name="t", content="two"))
    return _gui(main=[_screen("Home", _button("go", orders)), orders])


SHAPES = {function.__name__.strip("_"): function for function in (
    _similar_screens, _same_screen_in_two_modules, _module_named_like_its_screen,
    _component_named_like_a_later_screen, _screen_of_a_later_module, _form_to_a_later_screen, _plain)}


def _described(gui):
    def element(item):
        targets = [getattr(item, "targetScreen", None)] + [
            action.target_screen for event in getattr(item, "events", None) or () for action in event.actions]
        return (type(item).__name__, item.name, getattr(item, "content", None),
                [(target.name, sorted(e.name for e in target.view_elements)) for target in targets if target])

    return sorted((module.name, sorted(
        (screen.name, sorted(map(element, screen.view_elements), key=repr)) for screen in module.screens))
        for module in gui.modules)


@pytest.mark.parametrize("name", SHAPES)
def test_every_reference_leads_to_its_own_screen(name, tmp_path):
    gui = SHAPES[name]()
    path = str(tmp_path / "gui.py")
    gui_model_to_code(gui, path)

    assert _described(runpy.run_path(path)["gui_model"]) == _described(gui)


def test_the_editor_import_keeps_both_screens(tmp_path):
    path = tmp_path / "gui.py"
    gui_model_to_code(_similar_screens(), str(path))

    pages = gui_buml_to_json(path.read_text(encoding="utf-8"))["pages"]

    assert sorted(page["name"] for page in pages) == ["Home", "home"]


# Files written before the fix can hold a component where a module belongs.
UNREADABLE = {
    "component-as-module": ("home", "Failed to read the GUI model"),
    "unknown-name": ("orders", "unknown name: 'orders'"),
}


def _unreadable_gui(module):
    return (
        "from besser.BUML.metamodel.gui import GUIModel, Text\n"
        'home = Text(name="home", content="one")\n'
        f'gui_model = GUIModel(name="Shop", package="", versionCode="1", versionName="1", modules={{{module}}}, '
        'description="")\n'
    )


@pytest.mark.parametrize("module, reason", UNREADABLE.values(), ids=UNREADABLE)
def test_a_gui_that_cannot_be_read_is_refused(module, reason):
    """The first one opened as one blank page."""
    with pytest.raises(ValueError, match=reason):
        gui_buml_to_json(_unreadable_gui(module))


@pytest.mark.parametrize("module, reason", UNREADABLE.values(), ids=UNREADABLE)
def test_a_gui_that_cannot_be_read_does_not_lose_the_other_diagrams_of_the_project(module, reason, tmp_path):
    """The whole project file was refused, its class diagram included."""
    path = tmp_path / "project.py"
    domain = DomainModel(name="Orders", types={Class(name="Order")})
    project_to_code(Project(name="P", models=[domain, _plain()]), str(path))
    content = path.read_text(encoding="utf-8")
    start = content.index("from besser.BUML.metamodel.gui import")
    end = content.index("# PROJECT DEFINITION")
    end = content.rindex("\n#####", 0, end)
    warnings = []

    project = project_to_json(content[:start] + _unreadable_gui(module) + content[end:], warnings)

    [classes] = project["diagrams"]["ClassDiagram"]
    [gui] = project["diagrams"]["GUINoCodeDiagram"]
    assert [node["data"]["name"] for node in classes["model"]["nodes"]] == ["Order"]
    assert gui["model"] == empty_model("GUINoCodeDiagram")
    [warning] = warnings
    assert warning.startswith("Skipped the GUI diagram 'Shop'") and reason in warning


@pytest.mark.parametrize("in_project", [False, True], ids=["file", "project"])
@pytest.mark.parametrize("module, reason", UNREADABLE.values(), ids=UNREADABLE)
def test_an_agent_keeps_its_states_when_one_of_its_guis_cannot_be_read(module, reason, in_project, tmp_path):
    """The whole agent was refused; the GUI stays, empty, because a reply of the agent shows it."""
    agent = Agent("bot")
    body = Body("greet")
    body.actions.append(GUIReplyAction("shop"))
    agent.new_state("start", initial=True).set_body(body)
    agent.add_gui_model("shop", _plain())
    path = tmp_path / "agent.py"
    if in_project:
        project_to_code(Project(name="P", models=[agent]), str(path))
    else:
        agent_model_to_code(agent, str(path))
    content = path.read_text(encoding="utf-8")
    start = content.index("\n", content.index("def _agent_gui_")) + 1
    end = content.index("    return gui_model", start)
    content = content[:start] + textwrap.indent(_unreadable_gui(module), "    ") + content[end:]
    warnings = []

    if in_project:
        [diagram] = project_to_json(content, warnings)["diagrams"]["AgentDiagram"]
        model = diagram["model"]
    else:
        model = agent_buml_to_json(content, warnings)
        as_project = []
        project_to_json(content, as_project)
        assert as_project == warnings, "the file imported as a project says the same"

    imported = process_agent_diagram({"title": "bot", "model": model})
    assert [(state.name, len(state.body.actions)) for state in imported.states] == [("start", 1)]
    assert list(imported.gui_models) == ["shop"]
    [warning] = warnings
    assert "the GUI 'shop'" in warning and reason in warning
