"""A hand-written rule on a record being created reads its to-one ends: the key and the related record.

Custom rules go in ``extensions.py`` as SQLAlchemy listeners (``before_insert``). The create routes set the
foreign key (``booking.room_id``), and SQLAlchemy does not load ``booking.room`` of a record that is not stored
yet: it read as ``None``, so a rule written on the related record ("no booking in a closed room") was skipped
on create and applied on update.
"""
import textwrap

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property, StringType,
)

EXTENSIONS = textwrap.dedent("""
    from fastapi import HTTPException
    from sqlalchemy import event

    from sql_alchemy import Booking, Employee

    SEEN = []


    @event.listens_for(Booking, "before_insert", propagate=True)
    def no_booking_in_a_closed_room(mapper, connection, booking):
        SEEN.append([booking.guest, booking.room_id, booking.room.number if booking.room else None])
        if booking.room is not None and booking.room.number == "closed":
            raise HTTPException(status_code=422, detail="The room is closed")


    @event.listens_for(Employee, "before_insert")
    def see_manager(mapper, connection, employee):
        SEEN.append([employee.name, employee.manager_id, employee.manager.name if employee.manager else None])


    def setup(app):
        @app.get("/seen")
        def seen():
            return SEEN
""")

SCRIPT = """
    room = client.post("/room/", json={"number": "101"}).json()["room"]["id"]
    closed = client.post("/room/", json={"number": "closed"}).json()["room"]["id"]
    boss = client.post("/employee/", json={"name": "boss"}).json()["employee"]["id"]
    answers = {
        "create": client.post("/booking/", json={"guest": "single", "room": room}).status_code,
        "subclass": client.post("/groupbooking/", json={"guest": "group", "room": room}).status_code,
        "bulk": client.post("/booking/bulk/", json=[{"guest": "bulk", "room": room}]).status_code,
        "self": client.post("/employee/", json={"name": "clerk", "manager": boss}).status_code,
        "closed": client.post("/booking/", json={"guest": "refused", "room": closed}).status_code,
        "bookings": len(client.get("/booking/").json()),
    }
    print(json.dumps({"answers": answers, "seen": client.get("/seen").json()}))
"""


def _model() -> DomainModel:
    room = Class(name="Room", attributes={Property(name="number", type=StringType)})
    booking = Class(name="Booking", attributes={Property(name="guest", type=StringType)})
    group_booking = Class(name="GroupBooking")
    employee = Class(name="Employee", attributes={Property(name="name", type=StringType)})
    in_room = BinaryAssociation(name="in_room", ends={
        Property(name="room", type=room, multiplicity=Multiplicity(1, 1)),
        Property(name="bookings", type=booking, multiplicity=Multiplicity(0, "*")),
    })
    reports_to = BinaryAssociation(name="reports_to", ends={
        Property(name="manager", type=employee, multiplicity=Multiplicity(0, 1)),
        Property(name="reports", type=employee, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel(name="Hotel", types={room, booking, group_booking, employee},
                       associations={in_room, reports_to},
                       generalizations={Generalization(general=booking, specific=group_booking)})


@pytest.mark.parametrize("nested_creations", [False, True])
def test_a_before_insert_listener_reads_the_key_and_the_related_record(run_generated_backend, tmp_path,
                                                                       nested_creations):
    (tmp_path / "extensions.py").write_text(EXTENSIONS, encoding="utf-8")

    result = run_generated_backend(_model(), SCRIPT, nested_creations=nested_creations)

    answers = result["answers"]
    assert [answers[name] for name in ("create", "subclass", "bulk", "self")] == [200, 200, 200, 200], answers
    # On every create path the listener has the key and the record it names.
    assert result["seen"][:5] == [
        ["boss", None, None],
        ["single", 1, "101"], ["group", 1, "101"], ["bulk", 1, "101"],
        ["clerk", 1, "boss"],
    ]
    # So a rule on the related record applies on create: the booking is refused and not stored.
    assert answers["closed"] == 422 and answers["bookings"] == 3
