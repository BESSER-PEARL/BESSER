import asyncio

from besser.utilities.web_modeling_editor.backend.models import DiagramInput
from besser.utilities.web_modeling_editor.backend.routers.validation_router import validate_diagram


def _user(node_id, name, rows):
    return {"id": node_id, "type": "UserModelName", "position": {"x": 0, "y": 0},
            "data": {"name": name, "classId": None, "className": "User", "attributes": rows, "methods": []}}


def _row(row_id, name):
    return {"id": row_id, "name": name, "attributeOperator": "=="}


def _users(*nodes):
    return {"version": "4.0.0", "type": "UserDiagram", "nodes": list(nodes), "edges": []}


def test_unnamed_users_warn_without_blocking_and_only_missing_fields_are_repaired():
    # Profiles saved before User.name existed, and those the modeling agent builds
    # (its User metamodel has no name), must still validate and generate.
    model = _users(
        _user("old", "user_1", []),
        _user("empty", "user_2", [_row("empty_name", "name = ")]),
        _user("named", "user_3", [_row("named_name", "name = Alice")]),
    )
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert result["isValid"] is True, result["errors"]
    assert any("no name" in warning for warning in result["warnings"])
    assert result["missing_user_name_fields"] == ["old"]


def test_a_name_row_with_its_value_apart_counts_as_named():
    # The v4 inspector keeps the value in ``value`` and the bare attribute in ``name``.
    model = _users(_user("named", "user_1", [{"id": "n", "name": "name", "value": "Alice", "attributeOperator": "=="}]))
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert not any("no name" in warning for warning in result["warnings"])


def test_named_users_carry_no_name_warning():
    model = _users(_user("named", "user_1", [_row("named_name", "name = Alice")]))
    result = asyncio.run(validate_diagram(DiagramInput(title="Users", model=model), None, None))
    assert result["isValid"] is True, result["errors"]
    assert not any("no name" in warning for warning in result["warnings"])
    assert result.get("missing_user_name_fields", []) == []
