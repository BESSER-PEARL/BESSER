"""A class that must reference another can be created whichever way the association is navigable.

The Digital Product Passport template has ``Reparation --> 1 Use`` navigable from Use only: ReparationCreate had
no field for the use and the router did not set it, so every POST /reparation/ answered 409 "NOT NULL constraint
failed". Below such a class it was a 500: the router of a subclass read the field its schema does not have, also
when the end is optional.
"""
import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.api_contract import build_api_contract
from tests.generators.backend.generated_app import route_failures

_FAMILY = """
    uses = [client.post("/use/", json={"place": place}).json()["use"]["id"] for place in ("lab", "shop")]
    answers = {}
    for name, body in (("repair", {"what": "screen"}), ("warrantyrepair", {"what": "screen", "claim": "c"})):
        created = client.post(f"/{name}/", json={**body, "stage": uses[0]})
        answers[name] = {
            "without": client.post(f"/{name}/", json=body).status_code,
            "unknown": client.post(f"/{name}/", json={**body, "stage": 99}).status_code,
            "created": [created.status_code, created.json().get("stage_id")],
            "bulk": client.post(f"/{name}/bulk/", json=[{**body, "stage": uses[0]}]).status_code,
            "moved": client.put(f"/{name}/{created.json().get('id')}/",
                                json={**body, "stage": uses[1]}).json().get("stage_id"),
        }
    print(json.dumps(answers))
"""


def _model(minimum: int, use_is_navigable: bool = False) -> DomainModel:
    use = Class("Use", attributes={Property("place", StringType)})
    repair = Class("Repair", attributes={Property("what", StringType)})
    warranty = Class("WarrantyRepair", attributes={Property("claim", StringType)})
    repairs = BinaryAssociation("Product_Repair", ends={
        Property("stage", use, multiplicity=Multiplicity(minimum, 1), is_navigable=use_is_navigable),
        Property("repairs", repair, multiplicity=Multiplicity(0, "*"))})
    return DomainModel("Passport", types={use, repair, warranty}, associations={repairs},
                       generalizations={Generalization(repair, warranty)})


def test_a_mandatory_end_is_accepted_and_stored(run_generated_backend):
    answers = run_generated_backend(_model(minimum=1), _FAMILY)

    expected = {"without": 422, "unknown": 400, "created": [200, 1], "bulk": 200, "moved": 2}
    assert answers == {"repair": expected, "warrantyrepair": expected}


def test_an_optional_end_stays_out_of_the_schema(run_generated_backend):
    answers = run_generated_backend(_model(minimum=0), _FAMILY)

    expected = {"without": 200, "unknown": 200, "created": [200, None], "bulk": 200, "moved": None}
    assert answers == {"repair": expected, "warrantyrepair": expected}


def test_an_update_through_a_subclass_changes_an_inherited_reference(run_generated_backend):
    """PUT /warrantyrepair/{id}/ answered 200 and kept the old reference."""
    answers = run_generated_backend(_model(minimum=0, use_is_navigable=True), _FAMILY)

    assert answers["warrantyrepair"]["moved"] == answers["repair"]["moved"] == 2


def test_an_update_through_a_subclass_changes_an_inherited_reference_to_its_own_kind(run_generated_backend):
    person = Class("Person", attributes={Property("name", StringType)})
    boss = Class("Boss", attributes={Property("title", StringType)})
    manages = BinaryAssociation("manages", ends={
        Property("manager", person, multiplicity=Multiplicity(0, 1)),
        Property("reports", person, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel("Org", types={person, boss}, associations={manages},
                        generalizations={Generalization(person, boss)})

    assert run_generated_backend(model, """
        client.post("/person/", json={"name": "Ann"})
        client.post("/boss/", json={"name": "Bo", "title": "t"})
        answer = client.put("/boss/2/", json={"name": "Bo", "title": "t", "manager": 1}).json()
        print(json.dumps(answer["boss"]["manager_id"]))
    """) == 1


@pytest.mark.parametrize("minimum", [0, 1])
def test_the_contract_and_the_generated_tests_agree(minimum, tmp_path):
    model = _model(minimum)
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()

    fields = {entity["name"]: [field["name"] for field in entity["write"]]
              for entity in build_api_contract(model)["entities"]}
    assert ("stage" in fields["Repair"]) == ("stage" in fields["WarrantyRepair"]) == (minimum == 1)
    assert route_failures(tmp_path) == []
    assert not any(end.is_navigable for association in model.associations for end in association.ends
                   if end.name == "stage")


def test_the_reference_that_breaks_a_cycle_is_not_demanded(run_generated_backend):
    """Booking --> 1 Guest, and Guest --> 1 Booking navigable from Booking only. The key of the second is nullable
    so that a Guest can be stored first: demanding it as well left both tables empty for good."""
    booking, guest = Class("Booking", attributes={Property("code", StringType)}), Class("Guest")
    contact = BinaryAssociation("contact", ends={
        Property("contact", guest, multiplicity=Multiplicity(1, 1)),
        Property("bookings", booking, multiplicity=Multiplicity(0, "*"))})
    stay = BinaryAssociation("stay", ends={
        Property("stay", booking, multiplicity=Multiplicity(1, 1), is_navigable=False),
        Property("guests", guest, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel("Hotel", types={booking, guest}, associations={contact, stay})

    assert run_generated_backend(model, """
        guest = client.post("/guest/", json={})
        booking = client.post("/booking/", json={"code": "b", "contact": 1, "guests": [1]})
        print(json.dumps([guest.status_code, booking.status_code, client.get("/guest/1/").json()["guest"]["stay_id"]]))
    """) == [200, 200, 1]
