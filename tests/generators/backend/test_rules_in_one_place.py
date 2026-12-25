"""One place for a hand-written rule: every route that writes a record runs it.

A rule on a record belongs in ``extensions.py`` as a ``before_insert`` and a ``before_update`` listener
(``docs/source/generators/backend.rst``, "Rules on a record"). In two real apps it was written into the routes
of ``Booking`` instead, and ``PUT /machine/{machine_id}/`` with a list of ``bookings`` got round it in one of
them. Here every writing route of a generated backend is called with a rule that refuses, and then without it:
the first call must be refused and leave nothing behind, the second must work.

A link of a many-to-many association is no record. The place for a rule on those is the session's
``before_commit``, which every route passes.
"""
import textwrap

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, IntegerType, Method, MethodImplementationType,
    Multiplicity, Property, StringType,
)

EXTENSIONS = textwrap.dedent("""
    from fastapi import HTTPException
    from sqlalchemy import event, func, select

    from database import SessionLocal
    from sql_alchemy import Booking, Machine, Participation, Person, Tag, booking_tags

    REFUSED = set()  # the classes no record of which may be written now


    @event.listens_for(Booking, "before_insert")
    @event.listens_for(Booking, "before_update")
    @event.listens_for(Machine, "before_insert")
    @event.listens_for(Machine, "before_update")
    @event.listens_for(Participation, "before_insert")
    @event.listens_for(Participation, "before_update")
    @event.listens_for(Person, "before_insert")
    @event.listens_for(Person, "before_update")
    @event.listens_for(Tag, "before_insert")
    @event.listens_for(Tag, "before_update")
    def rule(mapper, connection, record):
        if type(record).__name__ in REFUSED:
            raise HTTPException(409, "refused by the rule")


    @event.listens_for(Booking, "before_insert")
    @event.listens_for(Booking, "before_update")
    def one_booking_a_day(mapper, connection, booking):
        same = select(Booking.id).where(Booking.machine_id == booking.machine_id, Booking.day == booking.day)
        if booking.id is not None:
            same = same.where(Booking.id != booking.id)
        if booking.machine_id and connection.execute(same).first():
            raise HTTPException(409, "The machine is booked that day")


    @event.listens_for(SessionLocal, "before_commit")
    def at_most_two_tags(session):
        session.flush()
        count = func.count()
        if session.execute(select(booking_tags.c.tagged).group_by(booking_tags.c.tagged).having(count > 2)).first():
            raise HTTPException(409, "A booking has two tags at most")
""")

SCRIPT = """
    import extensions

    def stored():
        lists = {name: client.get(f"/{name}/").json() for name in ("machine", "booking", "person", "tag", "participation")}
        return [lists, client.get("/booking/1/tags/").json()]

    def both(written, method, route, body=None, **keys):
        '''The answer while no record of the class ``written`` may be written, whether that left the data alone, and
        the answer without the rule.'''
        path, before = route.format(**keys), stored()
        extensions.REFUSED.add(written)
        refused = client.request(method, path, json=body)
        extensions.REFUSED.clear()
        kept = stored() == before
        called.append([method, route])
        return [refused.status_code, "refused by the rule" in refused.text, kept,
                client.request(method, path, json=body).status_code]

    called, found = [], {}
    machine = {"name": "Lathe"}
    booking = {"note": "a", "day": 1}
    calls = [
        ("Machine", "POST", "/machine/", machine), ("Machine", "POST", "/machine/bulk/", [machine]),
        ("Booking", "POST", "/booking/", booking), ("Booking", "POST", "/booking/bulk/", [{**booking, "day": 2}]),
        ("Person", "POST", "/person/", {"name": "Ann"}), ("Person", "POST", "/person/bulk/", [{"name": "Ben"}]),
        ("Tag", "POST", "/tag/", {"word": "x"}), ("Tag", "POST", "/tag/bulk/", [{"word": "y"}, {"word": "z"}]),
        ("Machine", "PUT", "/machine/{machine_id}/", {"name": "Mill"}),
        ("Booking", "PUT", "/booking/{booking_id}/", {**booking, "machine": 1}),
        ("Person", "PUT", "/person/{person_id}/", {"name": "Cat"}),
        ("Tag", "PUT", "/tag/{tag_id}/", {"word": "w"}),
        # The key of a booking, written by the routes of the machine.
        ("Booking", "POST", "/machine/", {"name": "Saw", "bookings": [1]}),
        ("Booking", "PUT", "/machine/{machine_id}/", {"name": "Mill", "bookings": [1, 2]}),
        ("Booking", "PUT", "/machine/{machine_id}/", {"name": "Mill", "bookings": [1]}),
        ("Booking", "POST", "/booking/{booking_id}/methods/confirm/", {}),
        # The records of the association class, written by the routes of both ends and by its own.
        ("Participation", "POST", "/booking/", {**booking, "day": 3, "people": [{"target": 1, "role": "host"}]}),
        ("Participation", "PUT", "/booking/{booking_id}/", {**booking, "people": [{"target": 1, "role": "host"}]}),
        ("Participation", "PUT", "/booking/{booking_id}/", {**booking, "people": [{"target": 1, "role": "guest"}]}),
        ("Participation", "POST", "/person/", {"name": "Dan", "attended": [{"target": 1, "role": "host"}]}),
        ("Participation", "PUT", "/person/{person_id}/", {"name": "Cat", "attended": [{"target": 2, "role": "host"}]}),
        ("Participation", "POST", "/booking/{booking_id}/people/{person_id}/", {"role": "host"}),
        ("Participation", "POST", "/person/{person_id}/attended/{booking_id}/", {"role": "host"}),
        ("Participation", "POST", "/participation/", {"people": 2, "attended": 2, "role": "host"}),
        ("Participation", "PUT", "/participation/{attended_id}/{people_id}/", {"people": 2, "attended": 2, "role": "guest"}),
    ]
    keys = dict(machine_id=1, booking_id=1, person_id=1, tag_id=1, attended_id=2, people_id=2)
    other = {17 + 4: {"person_id": 2}, 17 + 5: {"person_id": 3, "booking_id": 2}}
    found["records"] = [[f"{index} {written} {method} {route}",
                         both(written, method, route, body, **{**keys, **other.get(index, {})})]
                        for index, (written, method, route, body) in enumerate(calls)]
    contract = client.get("/openapi.json").json()["paths"]
    found["not called"] = sorted(f"{method.upper()} {route}" for route, methods in contract.items() for method in methods
                                 if method in ("post", "put", "patch") and [method.upper(), route] not in called)
    print(json.dumps(found))
"""


def _model() -> DomainModel:
    machine = Class(name="Machine", attributes={Property(name="name", type=StringType)})
    booking = Class(name="Booking", attributes={
        Property(name="note", type=StringType), Property(name="day", type=IntegerType)})
    confirm = Method(name="confirm", parameters=[], implementation_type=MethodImplementationType.BAL)
    confirm.code = 'def confirm() -> nothing { this.note = "confirmed"; }'
    booking.add_method(confirm)
    person = Class(name="Person", attributes={Property(name="name", type=StringType)})
    tag = Class(name="Tag", attributes={Property(name="word", type=StringType)})
    many = Multiplicity(0, "*")
    attends = BinaryAssociation(name="attends", ends={
        Property(name="people", type=person, multiplicity=many),
        Property(name="attended", type=booking, multiplicity=many)})
    participation = AssociationClass(name="Participation", association=attends,
                                     attributes={Property(name="role", type=StringType)})
    return DomainModel(name="Workshop", types={machine, booking, person, tag, participation}, associations={
        BinaryAssociation(name="on_machine", ends={
            Property(name="machine", type=machine, multiplicity=Multiplicity(0, 1)),
            Property(name="bookings", type=booking, multiplicity=many)}),
        attends,
        BinaryAssociation(name="booking_tags", ends={
            Property(name="tagged", type=booking, multiplicity=many),
            Property(name="tags", type=tag, multiplicity=many)})})


def test_every_route_that_writes_a_record_runs_its_rule(run_generated_backend, tmp_path):
    (tmp_path / "extensions.py").write_text(EXTENSIONS, encoding="utf-8")

    found = run_generated_backend(_model(), SCRIPT, uniform_responses=True)

    wrong = [call for call in found["records"] if call[1] != [409, True, True, 200]]
    assert not wrong, wrong
    # Only the routes of the many-to-many links are left, which write no record.
    assert found["not called"] == ["POST /booking/{booking_id}/tags/{tag_id}/", "POST /tag/{tag_id}/tagged/{booking_id}/"]


def test_a_rule_sees_the_records_of_the_same_request(run_generated_backend, tmp_path):
    (tmp_path / "extensions.py").write_text(EXTENSIONS, encoding="utf-8")

    found = run_generated_backend(_model(), """
        client.post("/machine/", json={"name": "Lathe"})
        same_day = [{"note": "a", "day": 1, "machine": 1}, {"note": "b", "day": 1, "machine": 1}]
        answers = [client.post("/booking/bulk/", json=same_day).status_code]
        client.post("/booking/bulk/", json=[{"note": "a", "day": 1}, {"note": "b", "day": 1}])
        answers += [client.put("/machine/1/", json={"name": "Lathe", "bookings": [1, 2]}).status_code,
                    client.post("/machine/", json={"name": "Mill", "bookings": [1, 2]}).status_code]
        print(json.dumps([answers, [[b["note"], b["machine_id"]] for b in client.get("/booking/").json()]]))
    """, uniform_responses=True)

    assert found == [[409, 409, 409], [["a", None], ["b", None]]]


def test_every_route_that_writes_a_many_to_many_link_passes_before_commit(run_generated_backend, tmp_path):
    (tmp_path / "extensions.py").write_text(EXTENSIONS, encoding="utf-8")

    found = run_generated_backend(_model(), """
        import extensions

        for word in "abc":
            client.post("/tag/", json={"word": word})
        booking = {"note": "a", "day": 1}
        client.post("/booking/", json={**booking, "tags": [1, 2]})
        extensions.REFUSED.update({"Booking", "Tag"})
        linked = client.post("/booking/1/tags/3/")
        extensions.REFUSED.clear()
        answers = {
            "create": client.post("/booking/", json={**booking, "tags": [1, 2, 3]}),
            "update": client.put("/booking/1/", json={**booking, "tags": [1, 2, 3]}),
            "link": linked,
            "create from the other side": client.post("/tag/", json={"word": "d", "tagged": [1]}),
            "update from the other side": client.put("/tag/3/", json={"word": "c", "tagged": [1]}),
            "link from the other side": client.post("/tag/3/tagged/1/"),
        }
        print(json.dumps([{name: [answer.status_code, answer.json()["detail"]] for name, answer in answers.items()},
                          client.get("/booking/1/tags/").json()["tags_count"], len(client.get("/tag/").json())]))
    """, uniform_responses=True)

    answers, linked, tags = found
    # "link" was refused by before_commit although no record's listener would have let it: none ran.
    assert {tuple(answer) for answer in answers.values()} == {(409, "A booking has two tags at most")}, answers
    assert (linked, tags) == (2, 3)
