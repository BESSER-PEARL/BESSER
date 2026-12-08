"""The root ``User`` box's ``name`` attribute must reach the object model as a slot."""

from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.object_diagram_processor import (
    process_object_diagram,
)



def test_user_name_attribute_becomes_a_slot():
    payload = {
        "title": "Profiles",
        "model": {
            "version": "4.0.0",
            "type": "UserDiagram",
            "nodes": [{
                "id": "u-user", "type": "UserModelName", "position": {"x": 0, "y": 0},
                "width": 200, "height": 100,
                "data": {
                    "name": "user_1", "className": "User", "methods": [],
                    "attributes": [{"id": "a-name", "name": "name = Alice", "attributeOperator": "=="}],
                },
            }],
            "edges": [],
        },
    }

    object_model = process_object_diagram(payload, user_reference_domain_model)

    (user,) = object_model.objects
    assert {slot.attribute.name: slot.value.value for slot in user.slots} == {"name": "Alice"}
