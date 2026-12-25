"""An attribute named ``createdAt``, ``updatedAt`` or ``id`` is the server's only when the server fills it.

The name alone decided, so the create schema left out a required ``createdAt: int`` (the clock is written for a
date or datetime only) and an ``id`` beside a declared key (only the key column is numbered): no record of the
class could be created.
"""
import pytest

from besser.BUML.metamodel.structural import (
    Class, DateTimeType, DateType, DomainModel, IntegerType, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.structural_utils import is_server_owned_attribute
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _model():
    event = Class(name="Event", attributes={Property(name="createdAt", type=IntegerType),
                                            Property(name="name", type=StringType)})
    log = Class(name="Log", attributes={Property(name="updated_at", type=StringType),
                                        Property(name="text", type=StringType)})
    item = Class(name="Item", attributes={Property(name="code", type=StringType, is_id=True),
                                          Property(name="id", type=IntegerType),
                                          Property(name="label", type=StringType)})
    good = Class(name="Good", attributes={Property(name="createdAt", type=DateTimeType),
                                          Property(name="updatedAt", type=DateType),
                                          Property(name="id", type=IntegerType),
                                          Property(name="name", type=StringType)})
    return DomainModel(name="Stamps", types={event, log, item, good})


def test_the_rule_follows_what_the_server_fills():
    owned = {f"{cls.name}.{attribute.name}" for cls in _model().get_classes() for attribute in cls.attributes
             if is_server_owned_attribute(attribute)}
    assert owned == {"Good.createdAt", "Good.updatedAt", "Good.id"}


def test_a_record_is_created_with_the_values_the_client_sends(tmp_path):
    BackendGenerator(_model(), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        answers = [client.post("/event/", json={"name": "e", "createdAt": 5}),
                   client.post("/log/", json={"text": "x", "updated_at": "now"}),
                   client.post("/item/", json={"code": "c1", "id": 5, "label": "l"}),
                   client.post("/good/", json={"name": "g"})]
        assert [answer.status_code for answer in answers] == [200] * 4, [answer.text for answer in answers]
        event, log, item, good = (answer.json() for answer in answers)
        missing = client.post("/event/", json={"name": "e"}).status_code

    unwrap = lambda record, name: record.get(name, record)
    assert unwrap(event, "event")["createdAt"] == 5 and unwrap(log, "log")["updated_at"] == "now"
    assert unwrap(item, "item")["id"] == 5
    assert unwrap(good, "good")["createdAt"] and unwrap(good, "good")["updatedAt"]
    assert missing == 422
