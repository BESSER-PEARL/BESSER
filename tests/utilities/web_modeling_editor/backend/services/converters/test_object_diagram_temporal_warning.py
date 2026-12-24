"""An object-diagram value that is not a valid date/time is kept as text, with a warning that names
only the kind of value: never the value, never the caller's type-name string."""

import logging

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml import object_diagram_processor
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.object_diagram_processor import (
    parse_datetime_value,
)

VALUE = "s3cret-not-a-date"


@pytest.mark.parametrize("type_name, kind", [
    ("datetime", "datetime"), ("DateTimeType", "datetime"), ("date", "date"), ("DateType", "date"),
    ("time", "time"), ("TimeType", "time"), ("timedelta", "timedelta"), ("TimeDeltaType", "timedelta"),
])
def test_an_unparsable_value_is_kept_and_the_warning_names_its_kind(caplog, type_name, kind):
    with caplog.at_level(logging.WARNING, logger=object_diagram_processor.logger.name):
        assert parse_datetime_value(VALUE, type_name) == VALUE

    assert caplog.messages == [f"Could not parse a {kind} value; keeping it as text"]


def test_a_valid_value_is_parsed_without_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger=object_diagram_processor.logger.name):
        assert str(parse_datetime_value("2026-01-15", "DateType")) == "2026-01-15"
    assert caplog.messages == []


@pytest.mark.parametrize("type_name", ["password", "GenderEnum", ""])
def test_the_warning_kind_never_repeats_a_type_name_outside_the_table(type_name):
    assert object_diagram_processor._temporal_kind(type_name) == "temporal"
