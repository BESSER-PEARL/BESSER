"""A form bound to a class must create a record in the generated app.

The processor kept only a form's inputs (its labels and submit button were
dropped) and never read the editor's ``data-source``; the generator rendered
``onSubmit={(e) => { e.preventDefault(); }}`` with a hard-coded "Submit" and
labels made from element ids. A bound form now posts to ``/<entity>/`` with
its own labels and submit text and shows the outcome.
"""
import json
import re

import pytest

from besser.BUML.metamodel.gui import Form, InputField

CLASSES = {
    "Guest": [("full_name", "str"), ("email", "str"), ("age", "int"), ("vip", "bool"), ("nickname", "str", {"isOptional": True})],
    "Room": [("number", "int"), ("floor", "int")],
}


def _input(name, input_type="text", **extra):
    attributes = {"type": input_type, "name": name, **extra}
    return {"tagName": "input", "type": "input", "attributes": attributes}


def _label(text, for_=None):
    attributes = {"for": for_} if for_ else {}
    return {"tagName": "label", "attributes": attributes, "components": [{"type": "textnode", "content": text}]}


def _editor_form(data_source="cls-Guest"):
    """The editor's gui-form block: bound class + labelled inputs + button."""
    return {
        "type": "gui-form", "tagName": "form",
        "attributes": {"id": "guest-form", "data-gui-type": "Form", "data-source": data_source, "method": "POST"},
        "components": [
            {"tagName": "div", "components": [_label("Your name", for_="gf-name"),
                                              _input("full_name", id="gf-name")]},
            {"tagName": "div", "components": [_label("Age"), _input("age", "number")]},
            _input("email", "email", placeholder="Email"),
            {"tagName": "button", "attributes": {"type": "submit"},
             "components": [{"type": "textnode", "content": "Register guest"}]},
        ],
    }


def _form(gui_model):
    for module in gui_model.modules:
        for screen in module.screens:
            stack = list(screen.view_elements)
            while stack:
                element = stack.pop()
                if isinstance(element, Form):
                    return element
                stack.extend(getattr(element, "view_elements", ()) or ())
    return None


def test_the_processor_binds_the_form_and_keeps_labels_and_submit_text(build_app):
    app = build_app(CLASSES, {"Register": [_editor_form()]})
    form = _form(app.gui_model)

    assert form.data_binding is not None and form.data_binding.domain_concept.name == "Guest"
    assert form.submit_label == "Register guest"
    inputs = {i.custom_attributes["name"]: i for i in form.inputFields if isinstance(i, InputField)}
    assert inputs["full_name"].label == "Your name"  # <label for=...>
    assert inputs["age"].label == "Age"  # label right before the input
    assert {name: i.data_binding.data_field.name for name, i in inputs.items()} == {
        "full_name": "full_name", "age": "age", "email": "email",
    }


def test_a_bound_form_posts_to_the_class_endpoint(build_app, jsx):
    app = build_app(CLASSES, {"Register": [_editor_form()]})
    page = app.page("Register")

    assert 'import { FormBlock } from "../components/runtime/FormBlock";' in page
    form = jsx(page, "FormBlock")
    assert 'endpoint="/guest/"' in form
    assert 'submitLabel="Register guest"' in form
    # Each control is read by its name (the input's id) and sets one attribute.
    fields = json.JSONDecoder().raw_decode(form[form.index("fields={") + len("fields={"):])[0]
    assert {"name": "gf_name", "field": "full_name", "type": "str", "label": "Your name"} in fields
    assert {"name": "age", "field": "age", "type": "int"} in fields
    assert '{...{"name": "gf_name"}}' in page and '{...{"name": "age"}}' in page
    assert "e.preventDefault(); }}" not in page
    # Real labels: <label for> or the preceding label; an input drawn with only a placeholder shows only that.
    assert '{"Your name"}<span' in page and '{"Age"}<span' in page
    assert '"aria-label": "Email"' in page and '{"Email"}' not in page

    block = app.file("components", "runtime", "FormBlock.tsx")
    assert 'await apiRequest("POST", endpoint, { body: payload });' in block
    assert 'role={status.ok ? "status" : "alert"}' in block  # success/error feedback


def test_a_form_whose_inputs_name_one_class_is_bound_without_data_source(build_app, jsx):
    form = {"tagName": "form", "components": [
        _input("number", "number", placeholder="Number"), _input("floor", "number", placeholder="Floor"),
        {"tagName": "button", "attributes": {"type": "button"}, "components": [{"type": "textnode", "content": "Add room"}]},
    ]}
    app = build_app(CLASSES, {"Rooms": [form]})

    block = jsx(app.page("Rooms"), "FormBlock")
    assert 'endpoint="/room/"' in block and 'submitLabel="Add room"' in block


def test_an_unbound_form_keeps_its_own_submit_text(build_app, jsx):
    form = {"tagName": "form", "components": [
        _input("message"), {"tagName": "button", "components": [{"type": "textnode", "content": "Send"}]},
    ]}
    app = build_app(CLASSES, {"Contact": [form]})
    page = app.page("Contact")

    # Without a class nothing is saved, and the form says so when it is submitted
    form = jsx(page, "FormBlock")
    assert "endpoint" not in form and 'submitLabel="Send"' in form


def test_the_binding_survives_export_and_reimport(build_app):
    """Export B-UML -> re-import -> process again gives the same bound form."""
    import os
    import tempfile

    from besser.BUML.metamodel.project import Project
    from besser.BUML.metamodel.structural import Metadata
    from besser.utilities.buml_code_builder.project_builder import project_to_code
    from besser.utilities.web_modeling_editor.backend.services.converters import (
        process_class_diagram,
        process_gui_diagram,
    )
    from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
        project_to_json,
    )

    rooms_form = {"tagName": "form", "components": [
        _input("number", "number"), _input("floor", "number"),
        {"tagName": "button", "components": [{"type": "textnode", "content": "Add room"}]},
    ]}
    app = build_app(CLASSES, {"Register": [_editor_form()], "Rooms": [rooms_form]})
    class_json = app.class_json
    domain = process_class_diagram({"title": "Domain", "model": class_json})
    gui = process_gui_diagram(app.gui_json, class_json, domain)
    path = os.path.join(tempfile.mkdtemp(), "project.py")
    project_to_code(Project(name="p", models=[domain, gui], metadata=Metadata(description="d")), path)
    with open(path, encoding="utf-8") as handle:
        code = handle.read()
    assert ".data_binding = " in code and 'submit_label="Register guest"' in code

    diagrams = project_to_json(code)["diagrams"]
    class_json = diagrams["ClassDiagram"][0]["model"]
    domain = process_class_diagram({"title": "Domain", "model": class_json})
    again = process_gui_diagram(diagrams["GUINoCodeDiagram"][0]["model"], class_json, domain)

    forms = {}
    for module in again.modules:
        for screen in module.screens:
            stack = list(screen.view_elements)
            while stack:
                element = stack.pop()
                if isinstance(element, Form):
                    forms[screen.description] = element
                stack.extend(getattr(element, "view_elements", ()) or ())
    register, rooms = forms["Register"], forms["Rooms"]
    assert register.data_binding.domain_concept.name == "Guest"
    assert register.submit_label == "Register guest"
    labels = {i.data_binding.data_field.name: i.label for i in register.inputFields}
    assert labels["full_name"] == "Your name" and labels["age"] == "Age"
    assert rooms.data_binding.domain_concept.name == "Room"
    assert {i.data_binding.data_field.name for i in rooms.inputFields} == {"number", "floor"}


def test_a_lookup_form_is_not_inferred_as_a_create_form(build_app, jsx):
    """Measured on an AI hotel design: a "Find a booking" form (booking id +
    email) named two Person attributes and would have POSTed a Person."""
    form = {"tagName": "form", "components": [
        _input("email", placeholder="Email address"),
        {"tagName": "button", "components": [{"type": "textnode", "content": "Find booking"}]},
    ]}
    app = build_app(CLASSES, {"Lookup": [form]})

    assert _form(app.gui_model).data_binding is None
    assert "endpoint" not in jsx(app.page("Lookup"), "FormBlock")


def test_a_boolean_checkbox_in_a_bound_form_is_named_once(build_app, jsx):
    """The checkbox renderer set name={id} and the bound form spread
    {"name": id} too: a duplicate JSX attribute, TS2783 under tsc."""
    form = _editor_form()
    form["components"].insert(-1, _input("vip", "checkbox", id="vip"))
    app = build_app(CLASSES, {"Register": [form]})
    page = app.page("Register")

    checkbox = jsx(page, "input", 'type="checkbox"')
    assert len(re.findall(r'\bname=|"name":', checkbox)) == 1, checkbox
    assert 'name="vip"' in checkbox
    block = jsx(page, "FormBlock")
    fields = json.JSONDecoder().raw_decode(block[block.index("fields={") + len("fields={"):])[0]
    assert {"name": "vip", "field": "vip", "type": "bool"} in fields


def test_a_bare_required_attribute_makes_the_input_required(build_app, jsx):
    """``<input required>`` is saved as ``required=""``: present means required."""
    form = _editor_form()
    form["components"] = [
        _input("full_name", id="gf-name", required=""),
        _input("email", "email", id="gf-email", required="false"),
        _input("age", "number", id="gf-age"), _input("nickname", required="false"),
        {"tagName": "button", "attributes": {"type": "submit"},
         "components": [{"type": "textnode", "content": "Register guest"}]},
    ]
    app = build_app(CLASSES, {"Register": [form]})

    required = {i.custom_attributes["name"]: i.required for i in _form(app.gui_model).inputFields}
    assert required == {"full_name": True, "email": False, "age": False, "nickname": False}
    page = app.page("Register")
    assert "required={true}" in jsx(page, "input", 'id="gf-name"')
    # A new guest is refused without an email, whatever the field says; its nickname may be left out
    assert "required={true}" in jsx(page, "input", 'id="gf-email"')
    assert "required" not in jsx(page, "input", 'id="nickname"')


def test_only_a_required_value_meaning_yes_makes_the_input_required(build_app):
    values = {"a": True, "b": "true", "c": "required", "d": "", "e": None, "f": 0, "g": False, "h": "false"}
    form = {"tagName": "form", "components": [_input(name, required=value) for name, value in values.items()]}
    app = build_app(CLASSES, {"Register": [form]})

    required = {i.custom_attributes["name"]: i.required for i in _form(app.gui_model).inputFields}
    assert required == {"a": True, "b": True, "c": True, "d": True,
                        "e": False, "f": False, "g": False, "h": False}


def test_the_submit_button_keeps_its_design_classes(build_app, jsx):
    form = _editor_form()
    form["components"][-1]["attributes"]["class"] = "btn btn-primary"
    app = build_app(CLASSES, {"Register": [form]})

    assert 'submitClassName="btn btn-primary"' in jsx(app.page("Register"), "FormBlock")
    block = app.file("components", "runtime", "FormBlock.tsx")
    assert '<button type="submit" id={submitId} className={submitClassName || "bsr-submit"}' in block


def test_an_unbound_form_keeps_the_classes_of_its_submit_button(build_app, jsx):
    form = {"tagName": "form", "components": [
        _input("message"),
        {"tagName": "button", "classes": ["btn", {"name": "btn-primary"}],
         "components": [{"type": "textnode", "content": "Send"}]},
    ]}
    app = build_app(CLASSES, {"Contact": [form]})

    form = jsx(app.page("Contact"), "FormBlock")
    assert 'submitLabel="Send" submitClassName="btn btn-primary"' in form


@pytest.mark.parametrize("input_type, component", [
    ("Toggle", "ToggleInput"), ("Slider", "SliderInput"), ("Rating", "RatingInput"), ("Tags", "TagsInput"),
    ("OTP", "OTPInput"), ("DateRange", "DateRangeInput"), ("MultiSelect", "MultiSelectInput"),
])
def test_a_special_input_inside_a_form_is_imported(build_app, input_type, component):
    """The page used <SliderInput> without importing it when the slider was inside a form: ``vite build``
    passed and the page was blank in the browser ("SliderInput is not defined")."""
    form = _editor_form()
    form["components"].append({
        "type": f"gui-input-{input_type.lower()}",
        "attributes": {"class": "gui-input-field", "data-gui-type": input_type, "data-field-name": "extra",
                       "data-label": "Extra"},
    })
    page = build_app(CLASSES, {"Register": [form]}).page("Register")

    assert f"<{component} " in page
    imported = re.search(r'import \{ (.*) \} from "\.\./components/InputComponents";', page)
    assert imported and component in imported.group(1).split(", ")
