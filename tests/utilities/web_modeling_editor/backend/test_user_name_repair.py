import asyncio

from besser.utilities.web_modeling_editor.backend.models import DiagramInput
from besser.utilities.web_modeling_editor.backend.routers.validation_router import validate_diagram


def _user(node_id, name, rows):
    return {"id": node_id, "type": "UserModelName", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
            "data": {"name": name, "className": "User", "attributes": rows}}


def test_unnamed_users_warn_without_blocking_and_only_missing_fields_are_repaired():
    # Profiles saved before User.name existed, and those the modeling agent builds
    # (its User metamodel has no name), must still validate and generate.
    model = {"version": "4.0.0", "type": "UserDiagram", "nodes": [
        _user("old", "user_1", []),
        _user("empty", "user_2", [{"id": "empty_name", "name": "name = "}]),
        _user("named", "user_3", [{"id": "named_name", "name": "name = Alice"}]),
    ], "edges": []}
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert result["isValid"] is True, result["errors"]
    assert any("no name" in warning for warning in result["warnings"])
    assert result["missing_user_name_fields"] == ["old"]


def test_named_users_carry_no_name_warning():
    model = {"version": "4.0.0", "type": "UserDiagram", "nodes": [
        _user("named", "user_1", [{"id": "named_name", "name": "name = Alice"}]),
    ], "edges": []}
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert result["isValid"] is True, result["errors"]
    assert not any("no name" in warning for warning in result["warnings"])
    assert result.get("missing_user_name_fields", []) == []
