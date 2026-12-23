"""Number settings of charts, tables, metric cards and maps, as the GUI editor stores them: text."""

import logging

import pytest

from besser.BUML.metamodel.structural import DomainModel
from besser.utilities.web_modeling_editor.backend.services.converters import process_gui_diagram

# Component type -> (setting, attribute of the B-UML component, default).
SETTINGS = {
    "line-chart": [("line-width", "line_width", 2), ("dot-size", "dot_size", 5)],
    "bar-chart": [("bar-width", "bar_width", 30), ("bar-gap", "bar_gap", 4)],
    "pie-chart": [("padding-angle", "padding_angle", 0), ("inner-radius", "inner_radius", 0),
                  ("outer-radius", "outer_radius", 80), ("start-angle", "start_angle", 0),
                  ("end-angle", "end_angle", 360)],
    "radar-chart": [("dot-size", "dot_size", 3), ("stroke-width", "stroke_width", 2)],
    "radial-bar-chart": [("start-angle", "start_angle", 0), ("end-angle", "end_angle", 360),
                         ("inner-radius", "inner_radius", 30), ("outer-radius", "outer_radius", 80)],
    "table": [("rows-per-page", "rows_per_page", 5)],
    "metric-card": [("value-size", "value_size", 32)],
    "map": [("map-zoom", "zoom", 10), ("map-latitude", "center_latitude", 0.0),
            ("map-longitude", "center_longitude", 0.0)],
}
CASES = [pytest.param(kind, *setting, id=f"{kind}-{setting[0]}") for kind in SETTINGS for setting in SETTINGS[kind]]


def _component(kind, **attributes):
    component = {"type": kind, "attributes": {"id": "c1", "chart-title": "Sales", **attributes}}
    page = {"id": "p", "name": "Home", "frames": [{"component": {"type": "wrapper", "components": [component]}}]}
    gui = process_gui_diagram({"pages": [page], "styles": []}, {}, DomainModel("D"))
    [screen] = next(iter(gui.modules)).screens
    [parsed] = screen.view_elements
    return parsed


@pytest.mark.parametrize("kind, setting, attribute, default", CASES)
def test_a_number_field_may_be_empty_or_hold_a_decimal(caplog, kind, setting, attribute, default):
    """Clearing "Bar width" stores '' and typing 1.5 stores '1.5': either stopped the generation of the
    whole app with "invalid literal for int() with base 10", naming neither the chart nor the setting."""
    with caplog.at_level(logging.WARNING, logger="besser"):
        assert getattr(_component(kind, **{setting: ""}), attribute) == default
        assert getattr(_component(kind, **{setting: "1.5"}), attribute) == (1.5 if isinstance(default, float) else 2)
        assert getattr(_component(kind, **{setting: "7"}), attribute) == 7
    assert "is not a number" not in caplog.text


@pytest.mark.parametrize("value", ["wide", "nan", "inf"])
def test_a_setting_that_is_no_number_is_reported_and_defaulted(caplog, value):
    with caplog.at_level(logging.WARNING, logger="besser"):
        assert _component("bar-chart", **{"bar-width": value}).bar_width == 30
    assert "bar-width" in caplog.text and "Sales" in caplog.text
