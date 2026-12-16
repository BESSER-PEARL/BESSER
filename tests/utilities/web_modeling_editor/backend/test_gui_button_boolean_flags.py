"""Button flags ticked in the GUI editor arrive as JSON booleans, not strings.

A student project (Dec 2026) had "Delete User" with ``"confirmation-required": true``;
``parse_button`` called ``.lower()`` on it and the whole Web App generation answered
500 "Internal server error".
"""

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors.component_parsers import (
    parse_button,
)


def _run_method_button(**flags):
    # Shape of the student's "Delete User" button, trimmed to what parse_button reads.
    return {
        "type": "action-button",
        "button-label": "Delete User",
        "action-type": "run-method",
        "confirmation-message": "Are you sure you want to delete this user?",
        "method-class": "class-id",
        "method": "method-id",
        "instance-source": "table-useraccount-1",
        "attributes": {"type": "button", "id": "i8p3aw"},
        **flags,
    }


@pytest.mark.parametrize("value", [True, "true"])
def test_confirmation_required_accepts_bool_and_string(value):
    button = parse_button(_run_method_button(**{"confirmation-required": value}), None, "delete_user", {"tagName": "button"})
    assert button.confirmation_required is True


@pytest.mark.parametrize("value", [True, "true"])
def test_instance_method_flag_accepts_bool_and_string(value):
    component = _run_method_button(**{"instance-method": value})
    component["instance-source"] = ""
    button = parse_button(component, None, "delete_user", {"tagName": "button"})
    assert button.is_instance_method is True


def test_flags_in_attributes_accept_bool():
    component = _run_method_button()
    component["instance-source"] = ""
    component["attributes"].update({"confirmation-required": True, "instance-method": True})
    button = parse_button(component, None, "delete_user", {"tagName": "button"})
    assert button.confirmation_required is True
    assert button.is_instance_method is True
