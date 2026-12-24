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
