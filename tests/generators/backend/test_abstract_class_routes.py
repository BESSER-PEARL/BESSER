"""An abstract class has no instances of its own: no route of its router creates
one. Its other routes work on the records of the subclasses.

    Vehicle (abstract)  <|-- Car, Truck          no association: one table per subclass
    Party (abstract)    <|-- Person, Company     Party 1..1 -- 0..* Note: joined tables
                                                 Party 0..* -- 0..* Group
"""
import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Method, Multiplicity, Property, StringType,
)

SCRIPT = """
    car = client.post("/car/", json={"plate": "AB-1", "seats": 4}).json()
    truck = client.post("/truck/", json={"plate": "CD-2", "payload": 9}).json()
    person = client.post("/person/", json={"name": "Ann", "age": 41}).json()["person"]
    company = client.post("/company/", json={"name": "Acme", "staff": 12}).json()["company"]
    extra = client.post("/company/", json={"name": "Bolt", "staff": 3}).json()["company"]
    group = client.post("/group/", json={"label": "vip"}).json()["group"]["id"]
    note = client.post("/note/", json={"text": "call back", "party": person["id"]}).json()

    def status(method, url, **kwargs):
        return client.request(method, url, **kwargs).status_code

    creates = {
        "create": status("POST", "/party/", json={"name": "Nobody"}),
        "bulk_create": status("POST", "/party/bulk/", json=[{"name": "Nobody"}]),
        "create_concrete_table": status("POST", "/vehicle/", json={"plate": "ZZ-9"}),
    }
    reads = {
        "parties": sorted(item["name"] for item in client.get("/party/").json()),
        "party": client.get(f"/party/{company['id']}/").json()["party"]["name"],
        "party_notes": client.get(f"/party/{person['id']}/notes/").json()["notes_count"],
        "vehicles": sorted(item["plate"] for item in client.get("/vehicle/").json()),
        "vehicle_ids": sorted(item["id"] for item in client.get("/vehicle/").json()),
        "vehicle_count": client.get("/vehicle/count/").json()["count"],
    }
    through_parent = {
        "update": status("PUT", f"/party/{person['id']}/", json={"name": "Ann B"}),
        "link": status("POST", f"/party/{person['id']}/groups/{group}/"),
        "linked": client.get(f"/party/{person['id']}/").json()["group_ids"],
        "unlink": status("DELETE", f"/party/{person['id']}/groups/{group}/"),
        "delete": status("DELETE", f"/party/{extra['id']}/"),
        "bulk_delete_of_a_required_party": status("DELETE", "/party/bulk/", json=[company["id"], person["id"]]),
        "bulk_delete": status("DELETE", "/party/bulk/", json=[company["id"]]),
    }
    # The car and the truck both have id 1: nothing is read or changed through that id alone
    by_repeated_id = {
        "get": status("GET", "/vehicle/1/"),
        "update": status("PUT", "/vehicle/1/", json={"plate": "XX-0"}),
        "delete": status("DELETE", "/vehicle/1/"),
        "bulk_delete": status("DELETE", "/vehicle/bulk/", json=[1]),
        "method": status("POST", "/vehicle/1/methods/scrap/", json={}),
        "plates_after": sorted(item["plate"] for item in client.get("/vehicle/").json()),
    }
    print(json.dumps({
        "by_repeated_id": by_repeated_id,
        "creates": creates, "reads": reads, "through_parent": through_parent,
        "after": sorted(item["name"] for item in client.get("/party/").json()),
        "person": client.get(f"/person/{person['id']}/").json()["person"],
    }))
"""


def _model() -> DomainModel:
    vehicle = Class(name="Vehicle", is_abstract=True, attributes={Property(name="plate", type=StringType)},
                    methods={Method(name="scrap", code="def scrap(self):\n    self.plate = ''")})
    car = Class(name="Car", attributes={Property(name="seats", type=IntegerType)})
    truck = Class(name="Truck", attributes={Property(name="payload", type=IntegerType)})
    party = Class(name="Party", is_abstract=True, attributes={Property(name="name", type=StringType)})
    person = Class(name="Person", attributes={Property(name="age", type=IntegerType)})
    company = Class(name="Company", attributes={Property(name="staff", type=IntegerType)})
    note = Class(name="Note", attributes={Property(name="text", type=StringType)})
    group = Class(name="Group", attributes={Property(name="label", type=StringType)})
    notes = BinaryAssociation(name="Party_Notes", ends={
        Property(name="party", type=party, multiplicity=Multiplicity(1, 1)),
        Property(name="notes", type=note, multiplicity=Multiplicity(0, "*")),
    })
    groups = BinaryAssociation(name="Party_Groups", ends={
        Property(name="members", type=party, multiplicity=Multiplicity(0, "*")),
        Property(name="groups", type=group, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel(
        name="Registry", types={vehicle, car, truck, party, person, company, note, group},
        associations={notes, groups},
        generalizations={
            Generalization(general=vehicle, specific=car), Generalization(general=vehicle, specific=truck),
            Generalization(general=party, specific=person), Generalization(general=party, specific=company),
        })


@pytest.fixture
def result(run_generated_backend):
    return run_generated_backend(_model(), SCRIPT)


def test_no_route_creates_a_record_of_the_abstract_class(result):
    # 405: the path exists for other methods; 404/405 for the bulk path, which only deletes.
    assert result["creates"]["create"] == 405
    assert result["creates"]["create_concrete_table"] == 405
    assert result["creates"]["bulk_create"] in (404, 405)
    assert result["reads"]["parties"] == ["Acme", "Ann", "Bolt"]


def test_an_abstract_class_is_read_across_its_subclasses(result):
    reads = result["reads"]
    assert reads["party"] == "Acme"
    assert reads["party_notes"] == 1
    assert reads["vehicles"] == ["AB-1", "CD-2"]
    assert reads["vehicle_count"] == 2


def test_an_id_two_subclasses_share_names_no_record(result):
    """PUT and DELETE /vehicle/1/ changed the car when the user meant the truck."""
    assert result["reads"]["vehicle_ids"] == [1, 1]
    by_id = result["by_repeated_id"]
    assert by_id.pop("plates_after") == ["AB-1", "CD-2"]
    assert set(by_id.values()) == {409}


def test_subclass_records_are_changed_linked_and_deleted_through_the_parent(result):
    through_parent = result["through_parent"]
    assert through_parent["update"] == 200
    assert result["person"]["name"] == "Ann B" and result["person"]["age"] == 41
    assert (through_parent["link"], through_parent["unlink"]) == (200, 200)
    assert through_parent["linked"] == [1]
    assert through_parent["delete"] == 200
    # Ann has a Note, which requires its party: nothing is deleted
    assert (through_parent["bulk_delete_of_a_required_party"], through_parent["bulk_delete"]) == (409, 200)
    assert result["after"] == ["Ann B"]


def test_a_declared_id_is_not_given_to_two_subclasses(run_generated_backend):
    """The student and the teacher could both have id 1, and DELETE /person/1/ removed the student."""
    person = Class(name="Person", is_abstract=True, attributes={
        Property(name="id", type=IntegerType, is_id=True), Property(name="name", type=StringType)})
    student, teacher = Class(name="Student", attributes=set()), Class(name="Teacher", attributes=set())
    model = DomainModel(name="School", types={person, student, teacher}, generalizations={
        Generalization(general=person, specific=student), Generalization(general=person, specific=teacher)})

    result = run_generated_backend(model, """
        created = [client.post(f"/{kind}/", json={"id": 1, "name": kind}).status_code for kind in ("student", "teacher")]
        print(json.dumps({"created": created, "names": [item["name"] for item in client.get("/person/").json()]}))
    """)

    assert result == {"created": [200, 409], "names": ["student"]}


def test_an_abstract_class_is_read_right_after_the_start(run_generated_backend, tmp_path):
    """Before: 500 until a request read a class with a table. A subclass of extensions.py counts too."""
    (tmp_path / "extensions.py").write_text("""
from sqlalchemy.orm import Mapped, mapped_column
from database import SessionLocal
from sql_alchemy import Base, Vehicle

class Bus(Vehicle):
    __tablename__ = "bus"
    id: Mapped[int] = mapped_column(primary_key=True)
    __mapper_args__ = {"polymorphic_identity": "bus", "concrete": True}

Base.metadata.create_all(SessionLocal.kw["bind"])
with SessionLocal.kw["bind"].begin() as connection:  # not a session, which would have the classes mapped
    connection.execute(Bus.__table__.insert().values(plate="EF-3"))
""", encoding="utf-8")
    answer = run_generated_backend(_model(), """
    answer = client.get("/vehicle/")
    print(json.dumps({"status": answer.status_code, "plates": [item["plate"] for item in answer.json()]}))
    """)
    assert answer == {"status": 200, "plates": ["EF-3"]}
