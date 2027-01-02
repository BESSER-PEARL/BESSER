"""The parameter form of a method button."""
from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from tests.generators.react.conftest import class_diagram, gui_json, jsx_tag


def test_the_button_does_not_ask_for_the_database_session(tmp_path):
    """The form of the documented ``get_expensive_books(database, min_price)`` had a required field ``database``."""
    classes = class_diagram({"Book": [("title", "str")]})
    classes["nodes"][0]["data"]["methods"] = [{
        "id": "meth", "name": "get_expensive_books", "visibility": "public", "implementationType": "code",
        "code": "def get_expensive_books(database, min_price: int):\n    return []\n",
        "parameters": [{"id": "p0", "name": "database"}, {"id": "p1", "name": "min_price", "parameterType": "int"}],
    }]
    button = {"type": "action-button", "tagName": "button", "button-label": "Expensive", "action-type": "run-method",
              "method-class": "cls-Book", "method": "meth", "attributes": {"id": "btn"}}
    domain = process_class_diagram({"title": "Domain", "model": classes})
    gui_model = process_gui_diagram(gui_json({"Books": [button]}), classes, domain)
    ReactGenerator(model=domain, gui_model=gui_model, output_dir=str(tmp_path)).generate()
    tag = jsx_tag((tmp_path / "src" / "pages" / "Books.tsx").read_text(encoding="utf-8"), "MethodButton")
    assert "min_price" in tag
    assert "database" not in tag


def _button(build_app):
    return build_app({"Book": [("title", "str")]}, {"Books": []}).file("components", "MethodButton.tsx")


def test_an_empty_parameter_is_left_out(build_app, run_ts):
    """An empty number was written as 0: no "-5" could be typed, and an optional number was always sent."""
    button = _button(build_app)
    steps = button[button.index("const NUMBER_STEPS"):button.index("export const MethodButton")]
    field = button[button.index("    const inputType = "):button.index("    return (\n      <input\n        id={fieldId}\n        type={inputType}")]
    typed = run_ts(steps + "const field = (type: string, text: string) => {\n" + field + "    return [inputType, typed(text)];\n};\n"
                   + 'console.log(JSON.stringify([field("int", "").length, field("int", "")[1] === undefined, field("int", "-5"), '
                     'field("float", "0"), field("date", "")[1] === undefined, field("datetime", "2025-01-02T10:00"), field("str", "")]));\n')

    assert typed == [2, True, ["number", -5], ["number", 0], True, ["datetime-local", "2025-01-02T10:00"], ["text", ""]]


def test_choices_that_could_not_be_loaded_are_not_called_empty(build_app):
    """A failed request and a class without records both said "No options available"."""
    button = _button(build_app)

    assert "optionsByParam[param.name] = null;" in button
    assert "onRetry={() => setLookupAttempt((last) => last + 1)}" in button
    assert '{loaded ? "No options available" : LOADING_TEXT}' in button


def test_the_dialogs_of_a_method_are_used_by_keyboard(build_app):
    """Escape did nothing, Tab left the dialog, and the labels did not name their fields."""
    button = _button(build_app)

    for dialog in ("paramsRef = useDialog(showModal, () => setShowModal(false))",
                   "resultRef = useDialog(showResultModal, () => setShowResultModal(false))",
                   '<div ref={paramsRef} role="dialog" aria-modal="true" aria-labelledby={titleId}',
                   '<div ref={resultRef} role="dialog" aria-modal="true" aria-labelledby={`${titleId}-result`}'):
        assert dialog in button
    assert "htmlFor={`${titleId}-${param.name}`}" in button and button.count("id={fieldId}") == 4
