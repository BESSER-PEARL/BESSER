"""The address typed for a button gets the scheme that people leave out, and keeps the one it has."""

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors.component_parsers import (
    parse_button,
)


def _address_of(typed):
    component = {"type": "action-button", "button-label": "Help", "action-type": "navigate",
                 "target-screen": "custom", "target-url": typed}
    return parse_button(component, None, "help", {"tagName": "button"}).target_url


@pytest.mark.parametrize("typed, address", [
    ("example.org", "https://example.org"),
    ("example.org:8080/help", "https://example.org:8080/help"),
    ("localhost:8080", "https://localhost:8080"),
    ("127.0.0.1:8080", "https://127.0.0.1:8080"),
    ("example.org/a:b", "https://example.org/a:b"),
    ("HTTPS://example.org:8080", "HTTPS://example.org:8080"),
    ("mailto:ann@example.org", "mailto:ann@example.org"),
])
def test_the_colon_of_a_port_is_not_the_one_of_a_scheme(typed, address):
    assert _address_of(typed) == address


@pytest.mark.parametrize("typed", ["tel:help", "web+help:me", "help:", "/help", "#help"])
def test_an_address_with_another_scheme_or_in_the_app_is_not_completed(typed):
    """A button opens only web and e-mail addresses, so the one that stays as it is typed is refused."""
    assert _address_of(typed) is None


@pytest.mark.parametrize("typed, address", [
    ("ann.lee+shop@example.org", "mailto:ann.lee+shop@example.org"),
    ("zoé@example.org", "mailto:zoé@example.org"),
    ("example.org/@ann", "https://example.org/@ann"),
    ("ann@example.org/help", "https://ann@example.org/help"),
    ("ann@bob@example.org", "https://ann@bob@example.org"),
    ("ann lee@example.org", "https://ann lee@example.org"),
    ("ann\u00a0lee@example.org", "https://ann\u00a0lee@example.org"),
    ("@ann", "https://@ann"),
    ("ann@", "https://ann@"),
])
def test_only_one_name_and_one_host_make_an_email_address(typed, address):
    assert _address_of(typed) == address
