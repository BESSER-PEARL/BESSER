"""The login component of a page: editor project -> B-UML -> Python file -> editor project keeps its settings."""
import logging

import pytest

from besser.BUML.metamodel.gui import GUIModel, LoginComponent, Module, Screen, ViewContainer
from besser.BUML.metamodel.gui.dashboard import login_components
from besser.utilities.buml_code_builder.gui_model_builder import gui_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import gui_buml_to_json, process_gui_diagram
from tests.generators.react.conftest import class_diagram, gui_json


def _read(attributes):
    page = [{"tagName": "div", "components": [{"type": "login", "attributes": {"id": "login", **attributes}}]}]
    return process_gui_diagram(gui_json({"Sign in": page}), class_diagram({"Book": [("title", "str")]}), None)


def _write(gui_model, tmp_path):
    path = tmp_path / "gui.py"
    gui_model_to_code(gui_model, str(path))
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("attributes, providers, password, title", [
    ({}, [], True, None),
    ({"data-providers": "", "data-password": "true"}, [], True, None),
    ({"data-providers": "microsoft, google", "data-password": "false", "data-title": 'Say "hi"'},
     ["microsoft", "google"], False, 'Say "hi"'),
    ({"data-providers": "google", "data-title": ""}, ["google"], True, ""),
])
def test_the_settings_are_kept(tmp_path, attributes, providers, password, title):
    gui_model = _read(attributes)
    [login] = login_components(gui_model)
    assert (login.providers, login.password, login.title) == (providers, password, title)

    [component] = gui_buml_to_json(_write(gui_model, tmp_path))["pages"][0]["frames"][0]["component"]["components"][0]["components"]
    assert component["type"] == "login"
    written = {name: value for name, value in component["attributes"].items() if name.startswith("data-")}
    assert written == {"data-providers": ",".join(providers), "data-password": "true" if password else "false",
                       **({} if title is None else {"data-title": title})}
    [again] = login_components(_read(written))
    assert (again.providers, again.password, again.title) == (providers, password, title)


@pytest.mark.parametrize("providers", [
    ["google", "microsoft"], ["Google ", "Microsoft"], '["google", "microsoft"]', "['google','microsoft']"])
def test_the_providers_as_a_json_list_are_the_same(caplog, providers):
    [login] = login_components(_read({"data-providers": providers}))
    assert login.providers == ["google", "microsoft"] and "offers no sign-in" not in caplog.text
    assert login_components(_read({"data-providers": []}))[0].providers == []


def test_a_change_in_python_wins_over_what_the_editor_stored(tmp_path):
    gui_model = _read({"data-providers": "google", "data-title": "Old"})
    [login] = login_components(gui_model)
    login.providers, login.password, login.title = ["microsoft"], False, None
    [component] = gui_buml_to_json(_write(gui_model, tmp_path))["pages"][0]["frames"][0]["component"]["components"][0]["components"]
    assert component["attributes"] == {"id": "login", "data-providers": "microsoft", "data-password": "false"}


def test_a_provider_nobody_knows_is_left_out_with_a_warning(caplog):
    with caplog.at_level(logging.WARNING):
        [login] = login_components(_read({"data-providers": "github,google,google"}))
    assert login.providers == ["google"]
    assert "github" in caplog.text


def test_a_file_without_the_component_does_not_name_it(tmp_path):
    assert "LoginComponent" not in _write(GUIModel("Gui", "p", "1", "1", {Module("m", {Screen("s", "S", set())})}, ""),
                                          tmp_path)


def test_the_metamodel_refuses_what_no_app_can_offer():
    for wrong in ({"providers": ["github"]}, {"providers": "google"}, {"password": "false"}):
        with pytest.raises(ValueError):
            LoginComponent("login", **wrong)


def test_login_components_are_found_at_any_depth_in_page_order():
    inner, second = LoginComponent("inner"), LoginComponent("second")
    first_page = Screen("a", "A", {ViewContainer("box", "", {ViewContainer("deeper", "", {inner})})},
                        is_main_page=True)
    gui_model = GUIModel("Gui", "p", "1", "1", {Module("m", {Screen("b", "B", {second}), first_page})}, "")
    assert login_components(gui_model) == [inner, second]
    assert login_components(None) == []
