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


def _box():
    return {"x": 0, "y": 0, "width": 200, "height": 100}


def _model(name_row="name = Alice Smith"):
    # The editor labels the User box with the profile name and writes `name = <value>`.
    return {
        "type": "UserDiagram",
        "elements": {
            "u": {"id": "u", "type": "UserModelName", "className": "User", "name": "Alice Smith",
                  "attributes": ["un"], "methods": [], "owner": None, "bounds": _box()},
            "un": {"id": "un", "type": "UserModelAttribute", "name": name_row, "owner": "u", "bounds": _box()},
            "d": {"id": "d", "type": "UserModelName", "className": "Disability", "name": "low vision",
                  "attributes": [], "methods": [], "owner": None, "bounds": _box()},
        },
        "relationships": {
            "l": {"id": "l", "name": "", "type": "ObjectLink", "owner": None, "bounds": _box(),
                  "source": {"element": "u", "direction": "Right"},
                  "target": {"element": "d", "direction": "Left"}},
        },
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
