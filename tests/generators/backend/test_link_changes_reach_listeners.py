"""A hand-written rule (a ``before_update`` listener) runs when a link is changed from the other side.

``PUT /room/1/ {"bookings": [3]}`` and ``POST /room/`` write the foreign key of the bookings. They did it with
a bulk ``UPDATE`` only, which sends no event: a rule on ``Booking`` in ``extensions.py`` was skipped, so a
room could be booked twice on one day through the room.
"""
import textwrap

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Multiplicity, Property, StringType,
)

EXTENSIONS = textwrap.dedent("""
    from fastapi import HTTPException
    from sqlalchemy import event, func, inspect, select

    from sql_alchemy import Booking, Employee, Room, Step

    SEEN = []


    def saw(record, key, related):
        former = [old for old in inspect(record).attrs[key].history.deleted if old]
        SEEN.append([record.name, former, getattr(record, key), related.name if related else None])


    @event.listens_for(Booking, "before_update", propagate=True)
    def one_booking_a_day(mapper, connection, booking):
        saw(booking, "room_id", booking.room)
        same = select(func.count()).select_from(Booking.__table__).where(
            Booking.room_id == booking.room_id, Booking.day == booking.day, Booking.id != booking.id)
        if booking.room_id and connection.execute(same).scalar():
            raise HTTPException(422, "The room is taken that day")


    @event.listens_for(Room, "before_update")
    def not_more_than_it_holds(mapper, connection, room):
        if len(room.bookings) > room.beds:
            raise HTTPException(422, "The room is full")


    @event.listens_for(Employee, "before_update")
    def employee(mapper, connection, employee):
        saw(employee, "manager_id", employee.manager)


    @event.listens_for(Step, "before_update")
    def step(mapper, connection, step):
        saw(step, "preceding_id", step.preceding)


    def setup(app):
        @app.get("/seen")
        def seen():
            found = sorted(SEEN)
            SEEN.clear()
            return found
""")

SCRIPT = """
    def send(method, path, body):
        response = client.request(method, path, json=body)
        answer = response.json()
        return [response.status_code, answer.get("detail") or next(v for k, v in answer.items() if k.endswith("_ids")),
                client.get("/seen").json()]

    def rooms():
        return [record["room_id"] for record in client.get("/booking/").json()]

    for name, day in (("a", 1), ("b", 1), ("c", 2)):
        client.post("/booking/", json={"name": name, "day": day})
    client.post("/groupbooking/", json={"name": "group", "day": 3})
    found = {
        "create": send("POST", "/room/", {"name": "r1", "beds": 2, "bookings": [1, 4]}),
        "swap": send("PUT", "/room/1/", {"name": "r1", "beds": 2, "bookings": [2, 3]}),
        "take over": send("POST", "/room/", {"name": "r2", "beds": 2, "bookings": [3]}),
        "same": send("PUT", "/room/2/", {"name": "r2", "beds": 2, "bookings": [3]}),
        "create twice a day": send("POST", "/room/", {"name": "r3", "beds": 9, "bookings": [1, 2]}),
        "add twice a day": send("PUT", "/room/2/", {"name": "new", "beds": 9, "bookings": [3, 1, 2]}),
        "too many": send("PUT", "/room/1/", {"name": "r1", "beds": 1, "bookings": [1, 4]}),
        "unknown": send("PUT", "/room/1/", {"name": "r1", "beds": 1, "bookings": [1, 99]}),
    }
    found["stored"] = [rooms(), [room["name"] for room in client.get("/room/").json()]]

    for name in ("x", "y", "z"):
        client.post("/employee/", json={"name": name})
    found["reports"] = send("POST", "/employee/", {"name": "boss", "reports": [1, 2]})
    found["other reports"] = send("PUT", "/employee/4/", {"name": "boss", "reports": [2, 3]})

    for name in ("one", "two", "three"):
        client.post("/step/", json={"name": name})
    client.put("/step/3/", json={"name": "three", "following": 1})
    client.get("/seen")
    client.put("/step/3/", json={"name": "three", "following": 2})
    found["one-to-one"] = client.get("/seen").json()
    found["steps"] = [step["preceding_id"] for step in client.get("/step/").json()]
    print(json.dumps(found))
"""


def _model() -> DomainModel:
    room = Class(name="Room", attributes={Property(name="name", type=StringType),
                                          Property(name="beds", type=IntegerType)})
    booking = Class(name="Booking", attributes={Property(name="name", type=StringType),
                                                Property(name="day", type=IntegerType)})
    group = Class(name="GroupBooking")
    employee = Class(name="Employee", attributes={Property(name="name", type=StringType)})
    step = Class(name="Step", attributes={Property(name="name", type=StringType)})
    return DomainModel(name="Hotel", types={room, booking, group, employee, step}, associations={
        BinaryAssociation(name="in_room", ends={
            Property(name="room", type=room, multiplicity=Multiplicity(0, 1)),
            Property(name="bookings", type=booking, multiplicity=Multiplicity(0, "*"))}),
        BinaryAssociation(name="reports_to", ends={
            Property(name="manager", type=employee, multiplicity=Multiplicity(0, 1)),
            Property(name="reports", type=employee, multiplicity=Multiplicity(0, "*"))}),
        BinaryAssociation(name="follows", ends={
            Property(name="following", type=step, multiplicity=Multiplicity(0, 1)),
            Property(name="preceding", type=step, multiplicity=Multiplicity(0, 1))}),
    }, generalizations={Generalization(general=booking, specific=group)})


def test_a_rule_runs_when_the_link_is_changed_from_the_other_side(run_generated_backend, tmp_path):
    (tmp_path / "extensions.py").write_text(EXTENSIONS, encoding="utf-8")

    found = run_generated_backend(_model(), SCRIPT, uniform_responses=True)

    # Each record is seen with its former key, its new one and the record that one names.
    assert found["create"] == [200, [1, 4], [["a", [], 1, "r1"], ["group", [], 1, "r1"]]]
    assert found["swap"] == [200, [2, 3], [["a", [1], None, None], ["b", [], 1, "r1"], ["c", [], 1, "r1"],
                                           ["group", [1], None, None]]]
    assert found["take over"] == [200, [3], [["c", [1], 2, "r2"]]]
    assert found["same"] == [200, [3], []]
    # Records linked by one request see each other: neither alone breaks the rule.
    taken = "The room is taken that day"
    assert found["create twice a day"][:2] == [422, taken] and found["add twice a day"][:2] == [422, taken]
    # The rule of the record that is sent reads its new links and its new attributes.
    assert found["too many"][:2] == [422, "The room is full"]
    assert found["unknown"] == [400, "Booking with id 99 not found", []]
    # What was refused left nothing behind.
    assert found["stored"] == [[None, 1, 2, None], ["r1", "r2"]]
    assert found["reports"] == [200, [1, 2], [["x", [], 4, "boss"], ["y", [], 4, "boss"]]]
    assert ["x", [4], None, None] in found["other reports"][2] and ["z", [], 4, "boss"] in found["other reports"][2]
    # The other end of a one-to-one is one unique key: the record that held it lets go first.
    assert ["one", [3], None, None] in found["one-to-one"] and ["two", [], 3, "three"] in found["one-to-one"]
    assert found["steps"] == [None, 3, None]


def test_a_rule_reads_the_key_an_inherited_link_refers_to(run_generated_backend, tmp_path):
    """The tasks of a manager hold the ``badge`` that Employee declares, not the ``id`` a manager is addressed by.

    The key is written by a statement and again on each record: both have to write the badge.
    """
    person = Class(name="Person", attributes={Property(name="name", type=StringType)})
    employee = Class(name="Employee", attributes={Property(name="badge", type=StringType, is_id=True)})
    manager = Class(name="Manager")
    task = Class(name="Task", attributes={Property(name="title", type=StringType)})
    model = DomainModel(name="Staff", types={person, employee, manager, task}, associations={
        BinaryAssociation(name="assigned", ends={
            Property(name="assignee", type=employee, multiplicity=Multiplicity(0, 1)),
            Property(name="tasks", type=task, multiplicity=Multiplicity(0, "*"))}),
        BinaryAssociation(name="deputises", ends={
            Property(name="deputy", type=employee, multiplicity=Multiplicity(0, 1)),
            Property(name="principal", type=employee, multiplicity=Multiplicity(0, 1))}),
    }, generalizations={Generalization(general=person, specific=employee),
                        Generalization(general=employee, specific=manager)})
    (tmp_path / "extensions.py").write_text(textwrap.dedent("""
        from sqlalchemy import event
        from sql_alchemy import Employee, Task

        SEEN = []


        @event.listens_for(Task, "before_update")
        def task(mapper, connection, task):
            SEEN.append([task.title, task.assignee_id, task.assignee.name if task.assignee else None])


        @event.listens_for(Employee, "before_update", propagate=True)
        def employee(mapper, connection, employee):
            SEEN.append([employee.name, employee.principal_id])


        def setup(app):
            @app.get("/seen")
            def seen():
                found = sorted(SEEN)
                SEEN.clear()
                return found
    """), encoding="utf-8")

    found = run_generated_backend(model, """
        def send(method, path, body):
            assert client.request(method, path, json=body).status_code == 200
            return client.get("/seen").json()

        client.post("/person/", json={"name": "p"})
        for title in ("a", "b", "c"):
            client.post("/task/", json={"title": title})
        for name in ("x", "y"):
            client.post("/employee/", json={"name": name, "badge": "b-" + name})
        print(json.dumps({
            "create": send("POST", "/manager/", {"name": "m", "badge": "b-m", "tasks": [1, 2], "deputy": "b-x"}),
            "update": send("PUT", "/manager/4/", {"name": "m", "badge": "b-m", "tasks": [2, 3], "deputy": "b-y"}),
            "tasks": client.get("/manager/4/tasks/").json()["tasks_count"],
            "stored": [[task["title"], task["assignee_id"]] for task in client.get("/task/").json()]}))
    """)

    assert found["create"] == [["a", "b-m", "m"], ["b", "b-m", "m"], ["x", "b-m"]]
    # PUT also runs the listener of the manager it is sent to.
    assert found["update"] == [["a", None, None], ["c", "b-m", "m"], ["m", None], ["x", None], ["y", "b-m"]]
    assert found["tasks"] == 2
    assert found["stored"] == [["a", None], ["b", "b-m"], ["c", "b-m"]]


def test_a_rule_runs_for_each_record_a_delete_leaves_without_an_optional_link(run_generated_backend, tmp_path):
    """The rule of a category without its parent saw the parent it had, so that the delete went through."""
    (tmp_path / "extensions.py").write_text(textwrap.dedent("""
        from fastapi import HTTPException
        from sqlalchemy import event
        from sql_alchemy import Booking, Employee, Step

        SEEN = []


        @event.listens_for(Employee, "before_update")
        @event.listens_for(Step, "before_update")
        @event.listens_for(Booking, "before_update", propagate=True)
        def rule(mapper, connection, record):
            key = {"Employee": "manager_id", "Step": "preceding_id"}.get(type(record).__name__, "room_id")
            SEEN.append([record.name, getattr(record, key)])
            if record.name == "strict" and getattr(record, key) is None:
                raise HTTPException(422, "This one keeps its link")


        def setup(app):
            @app.get("/seen")
            def seen():
                found = sorted(SEEN)
                SEEN.clear()
                return found
    """), encoding="utf-8")

    found = run_generated_backend(_model(), """
        def delete(path, body=None):
            client.get("/seen")
            answer = client.request("DELETE", path, json=body)
            return [answer.status_code, client.get("/seen").json()]

        def add(path, **values):
            assert client.post(path, json=values).status_code == 200

        found = {}
        for name, manager in (("a", None), ("b", 1), ("c", 2), ("strict", 3), ("own", None)):
            add("/employee/", name=name, manager=manager)
        client.put("/employee/5/", json={"name": "own", "manager": 5})
        found["manager"] = delete("/employee/1/")
        found["refused"] = [delete("/employee/3/"), delete("/employee/bulk/", [2, 3])]
        found["together"] = delete("/employee/bulk/", [3, 4])
        found["its own manager"] = delete("/employee/5/")
        found["employees"] = [[row["name"], row["manager_id"]] for row in client.get("/employee/").json()]

        add("/step/", name="one")
        add("/step/", name="two", preceding=1)
        found["step"] = delete("/step/1/")

        add("/room/", name="r", beds=2)
        add("/booking/", name="x", day=1, room=1)
        add("/groupbooking/", name="y", day=2, room=1)
        found["room"] = delete("/room/1/")
        print(json.dumps(found))
    """)

    assert found["manager"] == [200, [["b", None]]]
    assert found["refused"] == [[422, [["strict", None]]]] * 2
    # No rule runs for a record that is deleted too.
    assert found["together"] == found["its own manager"] == [200, []]
    assert found["employees"] == [["b", None]]
    assert found["step"] == [200, [["two", None]]]
    assert found["room"] == [200, [["x", None], ["y", None]]]
