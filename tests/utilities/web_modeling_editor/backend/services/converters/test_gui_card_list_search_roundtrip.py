"""The search box of a card list survives editor JSON -> GUIModel -> Python code -> editor JSON,
and a card list without one gains nothing."""
import json

from besser.BUML.metamodel.gui import GUIModel
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.models.project import ProjectInput
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.gui_diagram_converter import (
    _serialize_gui_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import (
    project_to_json,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.project_converter import (
    json_to_buml_project,
)

CLASS_DIAGRAM = {
    "version": "4.0.0", "type": "ClassDiagram", "title": "Domain", "edges": [],
    "nodes": [{"id": "cls-Product", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
               "data": {"name": "Product", "methods": [], "attributes": [
                   {"id": "attr-name", "name": "name", "visibility": "public", "attributeType": "str"}]}}],
}


def _cards(component_id, **settings):
    return {"type": "card-list", "attributes": {"id": component_id, "data-source": "cls-Product", **settings}}


PROJECT = {"styles": [], "pages": [{
    "id": "shop", "name": "Shop", "route_path": "/shop", "is_main_page": True,
    "frames": [{"component": {"type": "wrapper", "attributes": {"id": "shop"}, "components": [
        _cards("searched", searchable=True), _cards("plain")]}}],
}]}


def _read(gui, class_diagram=CLASS_DIAGRAM):
    return process_gui_diagram(gui, class_diagram, process_class_diagram({"title": "Domain", "model": class_diagram}))


def _lists(gui_model):
    return {element.component_id: element for module in gui_model.modules for screen in module.screens
            for element in screen.view_elements}


def _searchable(gui_model):
    return {component_id: card_list.searchable for component_id, card_list in _lists(gui_model).items()}


def _stored(gui):
    return {component["attributes"]["id"]: component["attributes"]
            for page in gui["pages"] for component in page["frames"][0]["component"]["components"]}


def test_it_is_read_from_the_editor():
    assert _searchable(_read(PROJECT)) == {"searched": True, "plain": False}


def test_it_is_written_only_for_a_list_that_has_one():
    gui_model = _read(PROJECT)
    for card_list in _lists(gui_model).values():
        card_list.custom_attributes = {}  # only the model speaks

    stored = _stored(json.loads(json.dumps(_serialize_gui_model(gui_model))))

    assert stored["searched"]["searchable"] is True
    assert "searchable" not in stored["plain"]


def test_a_model_changed_in_python_wins_over_the_stored_setting():
    gui_model = _read(PROJECT)
    _lists(gui_model)["searched"].searchable = False

    assert "searchable" not in _stored(_serialize_gui_model(gui_model))["searched"]


def test_it_survives_python_code(tmp_path):
    project = json_to_buml_project(ProjectInput(id="p", type="BesserProject", name="p", createdAt="2026-12-25", diagrams={
        "ClassDiagram": [{"id": "domain", "title": "Domain", "model": CLASS_DIAGRAM}],
        "GUINoCodeDiagram": [{"id": "gui", "title": "GUI", "model": PROJECT}],
    }))
    for card_list in _lists(next(model for model in project.models if isinstance(model, GUIModel))).values():
        card_list.custom_attributes = {}
    path = tmp_path / "project.py"
    project_to_code(project, str(path))
    code = path.read_text(encoding="utf-8")
    assert code.count("searchable=True") == 1

    diagrams = project_to_json(code)["diagrams"]
    gui, class_diagram = ((entry[0] if isinstance(entry, list) else entry)["model"]
                          for entry in (diagrams["GUINoCodeDiagram"], diagrams["ClassDiagram"]))

    assert _searchable(_read(gui, class_diagram)) == {"searched": True, "plain": False}
