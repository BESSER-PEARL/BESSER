"""A class can be identified by any plain type or an enumeration.

Every key that was no text or number was typed ``int`` in the routes, schemas and foreign keys: ``GET /day/2026-01-01/``
answered 422, and no record could point to a ``Day``.
"""
import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, Generalization, IntegerType, Multiplicity, Property, StringType, TimeDeltaType, TimeType,
)
from tests.generators.backend.generated_app import booted
from tests.generators.backend.test_boot_gate import generated

MANY, OPTIONAL = Multiplicity(0, "*"), Multiplicity(0, 1)
COLOR = Enumeration("Color", {EnumerationLiteral("RED"), EnumerationLiteral("BLUE"), EnumerationLiteral("GREY")})
KEYS = {
    "date": (DateType, "2026-01-01", "2026-01-02"),
    "datetime": (DateTimeType, "2026-01-01T10:00:00", "2026-01-01T11:30:00"),
    "time": (TimeType, "10:00:00", "11:30:00"),
    "timedelta": (TimeDeltaType, 86400.0, 90.0),
    "bool": (BooleanType, True, False),
    "enumeration": (COLOR, "RED", "BLUE"),
}


def _linked(name, first, first_end, first_multiplicity, second, second_end, second_multiplicity):
    return BinaryAssociation(name, {Property(first_end, first, multiplicity=first_multiplicity),
                                    Property(second_end, second, multiplicity=second_multiplicity)})


def _model(key):
    """``Slot``, identified by ``key``, at each end an association can have, and a subclass of it."""
    slot = Class("Slot", attributes={Property("key", key, is_id=True), Property("label", StringType)})
    free = Class("Free", attributes={Property("note", StringType, is_optional=True)})
    visit = Class("Visit", attributes={Property("name", StringType)})
    room = Class("Room", attributes={Property("name", StringType, is_id=True)})
    booked = _linked("booked", slot, "slots", MANY, room, "rooms", MANY)
    # A bare id is no payload to read ``day`` from, although a date has one.
    booking = AssociationClass("Booking", {Property("day", IntegerType, is_optional=True)}, booked)
    return DomainModel("Agenda", types={slot, free, visit, room, booking} | ({key} if key is COLOR else set()),
                       generalizations={Generalization(slot, free)}, associations={
        booked,
        _linked("at", visit, "visits", MANY, slot, "slot", OPTIONAL),
        _linked("options", visit, "wanted_by", MANY, slot, "options", MANY),
        _linked("follows", slot, "before", OPTIONAL, slot, "after", MANY)})


@pytest.mark.parametrize("name", KEYS)
def test_records_with_the_key_are_read_changed_linked_and_deleted(tmp_path, name):
    key, first, second = KEYS[name]
    folder = generated(_model(key), tmp_path)
    with booted(folder) as (client, _):
        def call(method, path, **body):
            answer = client.request(method, path, **({"json": body} if body else {}))
            assert answer.status_code == 200, (method, path, answer.text)
            return answer.json()

        def segment(value):
            return str(value).lower() if isinstance(value, bool) else value

        slot = f"/slot/{segment(first)}/"
        for value in (first, second):
            call("POST", "/slot/", key=value, label="a")
        assert call("GET", slot)["slot"]["key"] == first
        call("PUT", slot, key=first, label="b", after=[second])
        assert call("GET", slot)["slot"]["label"] == "b"
        assert call("GET", slot)["after_ids"] == [second]

        visit = call("POST", "/visit/", name="v", slot=first, options=[first])["visit"]
        assert visit["slot_id"] == first
        # An update keeps the links it repeats and only adds the new one.
        for options in ([first, second], [second]):
            changed = call("PUT", f"/visit/{visit['id']}/", name="v", slot=second, options=options)
            assert sorted(changed["slot_ids"], key=str) == sorted(options, key=str)
        listed = client.get("/visit/", params={"detailed": True}).json()[0]
        assert [listed["slot"]["key"], [option["key"] for option in listed["options"]]] == [second, [second]]

        room = call("POST", "/room/", name="r", slots=[first])["room"]["name"]
        call("PUT", f"/room/{room}/", name="r", slots=[first, {"target": second, "day": 3}])
        assert sorted([str(link["slots_id"]), link["day"]] for link in call("GET", "/booking/")) == sorted(
            [[str(first), None], [str(second), 3]])
        if name == "timedelta":
            assert call("GET", "/slot/P1D/") == call("GET", slot)
        call("DELETE", f"/room/{room}/slots/{segment(first)}/")
        call("DELETE", slot)
        assert client.get(slot).status_code == 404
