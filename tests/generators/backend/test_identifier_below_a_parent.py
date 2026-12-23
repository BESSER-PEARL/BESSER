"""A class with its own identifier below a parent that has a table.

    Person  <|-- Employee (badge: identifier)  <|-- Manager          Task 0..* -- 1..1 Employee, or Manager

The table of Employee was keyed by ``(id, badge)``, so a foreign key to the badge alone was invalid: POST /task/
answered 500 on SQLite and PostgreSQL refused to create the table. No record of Manager could be stored either.
"""
import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.python_names import UnusableModelError
from tests.generators.backend.generated_app import route_failures


def _staff(manager: bool) -> DomainModel:
    person = Class("Person", attributes={Property("name", StringType)})
    employee = Class("Employee", attributes={Property("badge", StringType, is_id=True)})
    boss = Class("Manager", attributes={Property("level", StringType)})
    task = Class("Task", attributes={Property("title", StringType)})
    assignee = BinaryAssociation("assigned", ends={
        Property("assignee", boss if manager else employee, multiplicity=Multiplicity(1, 1)),
        Property("tasks", task, multiplicity=Multiplicity(0, "*"))})
    return DomainModel("Staff", types={person, employee, boss, task}, associations={assignee},
                       generalizations={Generalization(person, employee), Generalization(employee, boss)})


@pytest.mark.parametrize("manager", [False, True], ids=["identified", "below"])
def test_an_identifier_below_a_parent_with_a_table(manager, run_generated_backend):
    """``PRIMARY KEY (id, badge)``: a task could not reference the badge (500; PostgreSQL refused the table), and no
    record of a class below Employee could be stored."""
    answers = run_generated_backend(_staff(manager), """
        from sql_alchemy import Base
        client.post("/person/", json={"name": "p"})
        body = {"name": "n", "badge": "b1", "level": "l"}
        created = client.post("/%s/", json=body).json()["%s"]
        task = client.post("/task/", json={"title": "t", "assignee": created["%s"]})
        print(json.dumps({"key": [column.name for column in Base.metadata.tables["employee"].primary_key],
                          "created": [created["id"], created["badge"]], "task": task.json().get("assignee_id"),
                          "again": client.post("/employee/", json=body).status_code,
                          "by_badge": client.get("/employee/b1/").json()["employee"]["name"]}))
    """ % (("manager", "manager", "id") if manager else ("employee", "employee", "badge")))

    assert answers["key"] == ["id"]
    assert answers["created"] == [2, "b1"]
    assert answers["task"] == (2 if manager else "b1")
    assert answers["again"] == 409


@pytest.mark.parametrize("manager", [False, True], ids=["identified", "below"])
def test_every_route_answers_with_an_identifier_below_a_parent(manager, tmp_path):
    BackendGenerator(_staff(manager), output_dir=str(tmp_path), tests=True).generate()

    assert route_failures(tmp_path) == []


def test_an_identifier_of_an_abstract_class_beside_the_key_of_a_table_is_refused(tmp_path):
    """Two columns would be the key again: the identifier of the one parent and the ``id`` of the other."""
    audited = Class("Audited", is_abstract=True, attributes={Property("code", StringType, is_id=True)})
    person, employee = Class("Person", attributes={Property("name", StringType)}), Class("Employee")
    model = DomainModel("Audit", types={audited, person, employee}, generalizations={
        Generalization(audited, employee), Generalization(person, employee)})

    with pytest.raises(UnusableModelError, match="'Employee' specializes 'Audited', which declares the identifier 'code'"
                                                 ", and 'Person'.*remove that identifier"):
        BackendGenerator(model, output_dir=str(tmp_path / "out")).generate()
