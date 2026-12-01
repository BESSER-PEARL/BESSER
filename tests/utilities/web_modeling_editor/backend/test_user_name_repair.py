import asyncio

from besser.utilities.web_modeling_editor.backend.models import DiagramInput
from besser.utilities.web_modeling_editor.backend.routers.validation_router import validate_diagram


def test_unnamed_users_return_error_and_only_missing_fields_are_repaired():
    model = {"type": "UserDiagram", "elements": {
        "old": {"type": "UserModelName", "className": "User", "attributes": []},
        "empty": {"type": "UserModelName", "className": "User", "attributes": ["empty_name"]},
        "empty_name": {"type": "UserModelAttribute", "name": "name = "},
        "named": {"type": "UserModelName", "className": "User", "attributes": ["named_name"]},
        "named_name": {"type": "UserModelAttribute", "name": "name = Alice"},
    }}
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert result["isValid"] is False
    assert result["errors"]
    assert result["missing_user_name_fields"] == ["old"]
