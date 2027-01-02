"""A diagram whose JSON holds a value of the wrong kind is refused with the field and its element, not with a crash.

Such a file comes from a script, a language model or a hand edit. Each test damages one value of a valid diagram.
"""

import copy

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram, process_gui_diagram, process_object_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from tests.generators.react.conftest import class_diagram, gui_json

CLASS = {"id": "d1", "title": "Shop", "model": {"type": "ClassDiagram", "version": "4.0.0", **class_diagram(
    {"Order": [("total", "float")], "Line": [("qty", "int")]},
    [("has", ("Order", "order", "1"), ("Line", "lines", "*"))])}}
OBJECTS = {"id": "d2", "title": "Objects", "model": {"type": "ObjectDiagram", "version": "4.0.0", "edges": [], "nodes": [
    {"id": "o1", "type": "objectName", "position": {"x": 0, "y": 0}, "data": {
        "name": "first", "classId": "cls-Order", "className": "Order",
        "attributes": [{"id": "s1", "name": "total", "value": "3"}]}}]}}
TABLE = {"type": "table", "attributes": {"id": "t", "data-gui-type": "Table", "data-source": "cls-Order"}}
GUI = gui_json({"Orders": [TABLE]})


def _damaged(diagram, path, value):
    diagram = copy.deepcopy(diagram)
    place = diagram
    for key in path[:-1]:
        place = place[key]
    place[path[-1]] = value
    return diagram


def _read(diagram):
    if "pages" in diagram:
        return process_gui_diagram(diagram, CLASS["model"], process_class_diagram(CLASS))
    if diagram["title"] == "Objects":
        return process_object_diagram(diagram, process_class_diagram(CLASS))
    return process_class_diagram(diagram)


NODE = ("model", "nodes", 0)


@pytest.mark.parametrize("diagram, path, value, said, ids", [
    (CLASS, ("model",), "text", "'model' of the element 'd1' has to be an object", ("d1",)),
    (CLASS, ("title",), 7, "'title' of the element 'd1' has to be text", ("d1",)),
    (CLASS, (*NODE, "position"), 7, "'position' of the element 'cls-Order' has to be an object", ("cls-Order", "d1")),
    (CLASS, (*NODE, "data", "name"), 7, "'name' of the element 'cls-Order' has to be text", ("cls-Order", "d1")),
    (CLASS, ("model", "edges", 0, "data", "sourceRole"), ["order"], "'sourceRole' of 'has' has to be text", None),
    (OBJECTS, (*NODE, "data", "attributes"), ["total"], "'attributes' of 'first' has to be a list of objects",
     ("o1", "d2")),
    (OBJECTS, (*NODE, "data", "attributes", 0, "name"), 7, "'name' of the element 's1' has to be text", None),
    (GUI, ("pages",), "text", "'pages' of the diagram has to be a list of objects", ()),
    (GUI, ("pages", 0, "frames", 0, "component", "components", 0, "attributes"), ["id"],
     "'attributes' of 'Orders' has to be an object", None),
])
def test_a_value_of_the_wrong_kind_is_named(diagram, path, value, said, ids):
    with pytest.raises(ConversionError) as refused:
        _read(_damaged(diagram, path, value))
    assert said in str(refused.value)
    assert ids is None or refused.value.element_ids == ids


@pytest.mark.parametrize("diagram, path, value", [
    (CLASS, (*NODE, "data", "methods"), None),
    (CLASS, (*NODE, "data", "methods"), [{"id": "m1", "name": "go", "parameters": [None, {"name": "n"}]}]),
    (CLASS, (*NODE, "data", "stereotype"), ""),
    (OBJECTS, (*NODE, "data", "attributes"), []),
    (GUI, ("pages", 0, "frames", 0, "component", "components", 0, "attributes"), []),
])
def test_an_empty_value_is_read_as_an_absent_one(diagram, path, value):
    assert _read(_damaged(diagram, path, value)) is not None
