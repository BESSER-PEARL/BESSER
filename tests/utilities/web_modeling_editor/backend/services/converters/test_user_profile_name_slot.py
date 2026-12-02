"""The root ``User`` box's ``name`` attribute must reach the object model as a slot."""

from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.object_diagram_processor import (
    process_object_diagram,
)


def _box():
    return {"x": 0, "y": 0, "width": 200, "height": 100}


def test_user_name_attribute_becomes_a_slot():
    payload = {
        "title": "Profiles",
        "model": {
            "type": "UserDiagram",
            "elements": {
                "u-user": {
                    "id": "u-user", "name": "user_1", "type": "UserModelName", "owner": None,
                    "bounds": _box(), "attributes": ["a-name"], "methods": [], "className": "User",
                },
                "a-name": {
                    "id": "a-name", "name": "name = Alice", "type": "UserModelAttribute",
                    "owner": "u-user", "bounds": _box(), "attributeOperator": "==",
                },
            },
            "relationships": {},
        },
    }

    object_model = process_object_diagram(payload, user_reference_domain_model)

    (user,) = object_model.objects
    assert {slot.attribute.name: slot.value.value for slot in user.slots} == {"name": "Alice"}
