"""A date, datetime or time default that is no ISO text ("now", "31/01/2026") is left out of the generated code.

The text was written as the default of the column and of the Pydantic field, where no record can take it: a class
with ``createdAt = now`` answered 500 on every create.
"""
import logging
from datetime import datetime

import pytest

from besser.BUML.metamodel.structural import Class, DateTimeType, DateType, DomainModel, Property, StringType
from besser.generators.backend import BackendGenerator
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _shop():
    order = Class(name="Order", attributes={
        Property(name="title", type=StringType),
        Property(name="createdAt", type=DateTimeType, default_value="now"),
        Property(name="due", type=DateType, default_value="31/01/2026", is_optional=True),
        Property(name="paidOn", type=DateType, default_value="2026-01-31"),
    })
    return DomainModel(name="Shop", types={order})


def test_a_record_is_created_and_the_server_stamps_it(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        BackendGenerator(_shop(), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        answer = client.post("/order/", json={"title": "x"})
        assert answer.status_code == 200, answer.text
        order = answer.json()

    order = order.get("order", order)
    assert order["createdAt"] and order["due"] is None and order["paidOn"] == "2026-01-31"
    assert "Order.createdAt" in caplog.text and "'now'" in caplog.text and "Order.due" in caplog.text
    assert "Order.paidOn" not in caplog.text


def test_the_generated_classes_hold_no_text_as_a_date(tmp_path):
    SQLAlchemyGenerator(_shop(), output_dir=str(tmp_path)).generate()
    PydanticGenerator(_shop(), output_dir=str(tmp_path)).generate()
    written = (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8") + (tmp_path / "pydantic_classes.py").read_text(
        encoding="utf-8")
    assert "'now'" not in written and "31/01/2026" not in written
    assert "2026-01-31" in written


def test_a_day_given_as_a_moment_at_midnight_is_that_day(tmp_path):
    """Pydantic reads such a default for a date; a moment with a time of day names no day."""
    visit = Class(name="Visit", attributes={
        Property(name="title", type=StringType),
        Property(name="due", type=DateType, default_value="2026-01-31T00:00:00"),
        Property(name="booked", type=DateType, default_value=datetime(2026, 2, 1)),
        Property(name="seen", type=DateType, default_value="2026-03-01T10:30:00", is_optional=True),
    })
    BackendGenerator(DomainModel(name="Clinic", types={visit}), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        answer = client.post("/visit/", json={"title": "x"})
        assert answer.status_code == 200, answer.text
        visit = answer.json()

    visit = visit.get("visit", visit)
    assert (visit["due"], visit["booked"], visit["seen"]) == ("2026-01-31", "2026-02-01", None)
    assert "10:30" not in (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("server_sets", [{"is_read_only": True}, {"is_derived": True}])
def test_a_date_only_the_server_sets_is_empty_until_it_does(tmp_path, server_sets):
    """The client cannot send it, so without a readable default the column must take no value."""
    ticket = Class(name="Ticket", attributes={
        Property(name="title", type=StringType),
        Property(name="openedAt", type=DateTimeType, default_value="now", **server_sets),
    })
    BackendGenerator(DomainModel(name="Desk", types={ticket}), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        answer = client.post("/ticket/", json={"title": "x"})
        assert answer.status_code == 200, answer.text
        ticket = answer.json()

    assert ticket.get("ticket", ticket)["openedAt"] is None
