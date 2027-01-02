"""BAL methods read and write records with an enumeration attribute.

The method files see the database's enumeration, while ``<Class>Create`` has one of its own. Any assignment on
such a class passed it the database's and answered 500, also when it set another attribute, and reading
the attribute called a ``get_status`` that does not exist.
"""
import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, IntegerType, Multiplicity, Parameter,
    Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import add_bal_method, call, create
from tests.generators.backend.generated_app import booted


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    status = Enumeration("Status", {EnumerationLiteral("OPEN"), EnumerationLiteral("CLOSED")})
    task = Class("Task", {Property("title", StringType), Property("status", status),
                          Property("before", status, is_optional=True)})
    project = Class("Project", {Property("name", StringType)})
    add_bal_method(task, "is_open", IntegerType, "return this.status == Status::OPEN ? 1 : 0;")
    add_bal_method(task, "retitle", None, "this.title = 'new';")
    add_bal_method(task, "close", None, "this.before = this.status; this.status = Status::CLOSED;")
    add_bal_method(task, "forget", None, "this.before = null;")
    add_bal_method(task, "move", None, "this.status = to;", [Parameter("to", status)])
    add_bal_method(task, "reopen", None, "this.move(Status::OPEN);")
    add_bal_method(project, "spawn", StringType, "t = new Task('made', Status::CLOSED); return t.title;")
    add_bal_method(task, "plan", StringType, "p = new Project('planned'); return p.name;")
    model = DomainModel("Work", types={task, project, status}, associations={BinaryAssociation("work", {
        Property("project", project, multiplicity=Multiplicity(0, 1)),
        Property("tasks", task, multiplicity=Multiplicity(0, "*"))})})
    folder = tmp_path_factory.mktemp("bal_enumerations")
    BackendGenerator(model, output_dir=str(folder), tests=True).generate()
    with booted(folder) as (client, _):
        yield client


@pytest.fixture
def task_id(app):
    return create(app, "task", title="old", status="OPEN")


def _task(client, record_id):
    record = client.get(f"/task/{record_id}/").json()["task"]
    return record["title"], record["status"], record["before"]


def test_an_enumeration_attribute_is_read(app, task_id):
    assert call(app, "task", task_id, "is_open") == "1"


def test_another_attribute_is_written(app, task_id):
    call(app, "task", task_id, "retitle")
    assert _task(app, task_id) == ("new", "OPEN", None)


def test_an_enumeration_attribute_is_written(app, task_id):
    call(app, "task", task_id, "close")
    assert _task(app, task_id) == ("old", "CLOSED", "OPEN")
    assert call(app, "task", task_id, "is_open") == "0"
    call(app, "task", task_id, "forget")
    assert _task(app, task_id) == ("old", "CLOSED", None)


def test_an_enumeration_is_passed_to_a_method(app, task_id):
    """Such a parameter crashed the type checker with a KeyError."""
    call(app, "task", task_id, "move", to="CLOSED")
    assert _task(app, task_id)[1] == "CLOSED"
    call(app, "task", task_id, "reopen")
    assert _task(app, task_id)[1] == "OPEN"


def test_new_creates_a_record_from_its_attributes_in_order(app, task_id):
    """The type checker refused every use of what ``new`` returns, and any argument crashed it."""
    project_id = create(app, "project", name="P")
    assert call(app, "project", project_id, "spawn") == "made"
    assert ("made", "CLOSED", None) in [(task["title"], task["status"], task["before"]) for task in app.get("/task/").json()]
    assert call(app, "task", task_id, "plan") == "planned"
