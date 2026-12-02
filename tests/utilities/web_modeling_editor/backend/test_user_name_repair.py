import asyncio

from besser.utilities.web_modeling_editor.backend.models import DiagramInput
from besser.utilities.web_modeling_editor.backend.routers.validation_router import validate_diagram


def test_unnamed_users_warn_without_blocking_and_only_missing_fields_are_repaired():
    # Profiles saved before User.name existed, and those the modeling agent builds
    # (its User metamodel has no name), must still validate and generate.
    model = {"type": "UserDiagram", "elements": {
        "old": {"type": "UserModelName", "className": "User", "name": "user_1", "attributes": []},
        "empty": {"type": "UserModelName", "className": "User", "name": "user_2", "attributes": ["empty_name"]},
        "empty_name": {"type": "UserModelAttribute", "name": "name = "},
        "named": {"type": "UserModelName", "className": "User", "name": "user_3", "attributes": ["named_name"]},
        "named_name": {"type": "UserModelAttribute", "name": "name = Alice"},
    }, "relationships": {}}
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert result["isValid"] is True, result["errors"]
    assert any("no name" in warning for warning in result["warnings"])
    assert result["missing_user_name_fields"] == ["old"]


def test_named_users_carry_no_name_warning():
    model = {"type": "UserDiagram", "elements": {
        "named": {"type": "UserModelName", "className": "User", "name": "user_1", "attributes": ["named_name"]},
        "named_name": {"type": "UserModelAttribute", "name": "name = Alice"},
    }, "relationships": {}}
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert result["isValid"] is True, result["errors"]
    assert not any("no name" in warning for warning in result["warnings"])
    assert result.get("missing_user_name_fields", []) == []
