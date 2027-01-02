"""The routes of a class whose name is not ASCII answer.

``/étudiant/{étudiant_id}/`` was served as literal text, because Starlette reads only an ASCII ``{name}`` as a path
parameter: a record could be created and listed, but every route by id answered 404.
"""
import json

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, IntegerType, Method, MethodImplementationType,
    Multiplicity, Parameter, Property, StringType,
)
from besser.generators.backend.endpoints import class_endpoints
from besser.generators.structural_utils import path_parameters
from tests.generators.backend.generated_app import booted, route_failures
from tests.generators.backend.test_boot_gate import generated

MANY = Multiplicity(0, "*")


def _model(name, other, course):
    """Two classes linked many-to-many and by an association class, and one linked to itself."""
    student = Class(name, attributes={Property("nom", StringType)}, methods={
        Method("saluer", parameters=[Parameter("fois", IntegerType, default_value=1)], implementation_type=MethodImplementationType.CODE,
               code="def saluer(self, fois):\n    return self.nom * fois"),
        Method("total", implementation_type=MethodImplementationType.CODE, code="def total(database):\n    return 0")})
    group = Class(other, attributes={Property("titre", StringType)})
    subject = Class(course, attributes={Property("code", StringType, is_id=True)})
    member = BinaryAssociation("member", {Property("membres", student, multiplicity=MANY),
                                          Property("groupes", group, multiplicity=MANY)})
    friends = BinaryAssociation("friends", {Property("amis", student, multiplicity=MANY),
                                            Property("amis_de", student, multiplicity=MANY)})
    enrolled = BinaryAssociation("enrolled", {Property("élève", student, multiplicity=MANY),
                                              Property("matière", subject, multiplicity=MANY)})
    grade = AssociationClass("Évaluation", {Property("note", IntegerType, is_optional=True)}, enrolled)
    return DomainModel("École", types={student, group, subject, grade}, associations={member, friends, enrolled})


@pytest.mark.parametrize("names", [("Étudiant", "Groupe", "Cours"), ("Étudiant", "Etudiant", "Matière"),
                                   ("学生", "Группа", "Τάξη")], ids=["accented", "same-in-ascii", "no-ascii-letter"])
def test_every_route_of_a_class_with_a_name_outside_ascii_answers(tmp_path, names):
    model = _model(*names)
    folder = generated(model, tmp_path)
    assert route_failures(folder) == []
    path, other = names[0].lower(), names[1].lower()
    with booted(folder) as (client, _):
        body = {"nom": "Léa", "groupes": [], "amis": [], "amis_de": []}
        first, second = (client.post(f"/{path}/", json=body).json()[path]["id"] for _ in range(2))
        group = client.post(f"/{other}/", json={"titre": "A", "membres": []}).json()[other]["id"]
        assert client.get(f"/{path}/{first}/").json()[path]["nom"] == "Léa"
        assert client.put(f"/{path}/{first}/", json={**body, "nom": "Zoé"}).status_code == 200
        assert client.post(f"/{path}/{first}/methods/saluer/", json={"params": {"fois": 2}}).json()["result"] == "ZoéZoé"
        assert client.post(f"/{path}/{first}/groupes/{group}/").status_code == 200
        assert client.post(f"/{path}/{first}/amis/{second}/").status_code == 200
        assert client.get(f"/{path}/{first}/groupes/").json()["groupes"][0]["titre"] == "A"
        assert client.delete(f"/{path}/{first}/").status_code == 200
        assert client.get(f"/{path}/{first}/").status_code == 404

        # besser info and the contract list the routes the app serves.
        served = {f"{method.upper()} {route}" for route, methods in client.get("/openapi.json").json()["paths"].items()
                  for method in methods}
    contract = json.loads((folder / "api_contract.json").read_text(encoding="utf-8"))
    assert {f"{route['method']} {route['path']}" for route in contract["routes"]} <= served
    for cls in model.get_classes():
        listed = {route.replace(":int}", "}") for route in class_endpoints(cls, model)}
        assert listed <= served, sorted(listed - served)


@pytest.mark.parametrize("name", ["Annotated", "typing"])
def test_a_class_named_like_an_import_beside_one_with_an_accent(tmp_path, name):
    """Importing the app failed: the import became ``Annotated as Annotated_``, but the handlers still wrote
    ``Annotated[int, Path(...)]``, the model's class."""
    folder = generated(_model("Étudiant", name, "Path"), tmp_path)
    assert route_failures(folder) == []


def test_an_ascii_name_is_its_own_path_parameter():
    assert path_parameters("book_id", "related_book_id") == ["book_id", "related_book_id"]
    assert path_parameters("étudiant_id", "etudiant_id") == ["etudiant_id", "etudiant_id_"]
    assert path_parameters("学生_id") == ["_id"]
