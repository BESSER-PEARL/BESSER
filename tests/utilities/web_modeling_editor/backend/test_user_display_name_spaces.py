"""A profile's display name may contain spaces: links named after it must still convert."""

import asyncio

from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.models import DiagramInput
from besser.utilities.web_modeling_editor.backend.routers.validation_router import validate_diagram
from besser.utilities.web_modeling_editor.backend.services.converters import process_object_diagram
from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import (
    reinject_hidden_containers,
)


def _box(node_id, name, class_name, rows):
    return {"id": node_id, "type": "UserModelName", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
            "data": {"name": name, "classId": None, "className": class_name, "attributes": rows, "methods": []}}


def _model(name_row="name = Alice Smith"):
    # The editor labels the User box with the profile name and writes `name = <value>`.
    return {
        "version": "4.0.0",
        "type": "UserDiagram",
        "nodes": [
            _box("u", "Alice Smith", "User", [{"id": "un", "name": name_row, "attributeOperator": "=="}]),
            _box("d", "low vision", "Disability", []),
        ],
        "edges": [
            {"id": "l", "type": "UserModelLink", "source": "u", "target": "d",
             "sourceHandle": "right", "targetHandle": "left", "data": {"name": "", "points": []}},
        ],
    }


def test_generated_link_names_are_sanitised():
    payload = reinject_hidden_containers({"title": "Users", "model": _model()})
    object_model = process_object_diagram(payload, user_reference_domain_model)
    link_names = {link.name for obj in object_model.objects for link in obj.links}
    assert link_names
    assert all(" " not in name for name in link_names)


def test_display_name_with_spaces_validates():
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=_model()), None, None))
    assert result["isValid"] is True, result["errors"]


def test_display_name_with_spaces_validates_with_double_equals():
    model = _model(name_row="name == Alice Smith")
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert result["isValid"] is True, result["errors"]
