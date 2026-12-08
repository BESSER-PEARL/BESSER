"""A method button with "Confirmation required" asks before the method runs.

Only create/update/delete buttons got the confirmation; a student group's
"Delete User" (run-method, confirmation ticked) ran without asking.
"""
import os

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from tests.generators.react.conftest import class_diagram, gui_json, jsx_tag


def _build(tmp_path, **button_flags):
    classes = class_diagram({"User": [("name", "str")]})
    classes["nodes"][0]["data"]["methods"] = [{
        "id": "meth-User-deleteUserAndComments", "name": "+ deleteUserAndComments(): bool",
        "visibility": "public", "code": "", "implementationType": "none",
    }]
    button = {
        "type": "action-button", "tagName": "button", "button-label": "Delete User",
        "action-type": "run-method", "method-class": "cls-User", "method": "meth-User-deleteUserAndComments",
        "instance-source": "users", "attributes": {"id": "btn-delete"}, **button_flags,
    }
    table = {"type": "table", "attributes": {"id": "users", "data-source": "cls-User"}}
    project_gui = gui_json({"Users": [table, button]})
    domain = process_class_diagram({"title": "Domain", "model": classes})
    gui_model = process_gui_diagram(project_gui, classes, domain)
    ReactGenerator(model=domain, gui_model=gui_model, output_dir=str(tmp_path)).generate()
    src = os.path.join(str(tmp_path), "src")
    with open(os.path.join(src, "pages", "Users.tsx"), encoding="utf-8") as handle:
        page = handle.read()
    with open(os.path.join(src, "components", "MethodButton.tsx"), encoding="utf-8") as handle:
        component = handle.read()
    return jsx_tag(page, "MethodButton"), component


def test_a_ticked_confirmation_reaches_the_method_button(tmp_path):
    # The editor stores the ticked checkbox as a JSON boolean.
    button, component = _build(tmp_path, **{"confirmation-required": True,
                                            "confirmation-message": "Delete this user and all comments?"})
    assert 'endpoint="/user/{user_id}/methods/deleteUserAndComments/"' in button
    assert 'confirmMessage="Delete this user and all comments?"' in button
    # Asked before anything is sent, also after the parameter dialog.
    execute = component[component.index("const handleExecute = async () => {"):]
    assert execute.index("if (confirmMessage && !window.confirm(confirmMessage)) return;") < execute.index(
        "setLoading(true);")


def test_without_a_message_the_default_question_is_asked(tmp_path):
    button, _ = _build(tmp_path, **{"confirmation-required": True})
    assert 'confirmMessage="Are you sure?"' in button


def test_an_unticked_button_runs_without_asking(tmp_path):
    button, _ = _build(tmp_path)
    assert "confirmMessage" not in button
