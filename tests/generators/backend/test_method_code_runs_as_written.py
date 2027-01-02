"""The Python code of a method runs in its route as it was written.

The route used to replace the letters "self" in the code by the name of its record variable, wherever they stood:
in an attribute name, in a word of a message.
"""
import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, DomainModel, IntegerType, Method, MethodImplementationType, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import call, create
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

OPEN = """def open_desk(self):
    self.self_service = True
    return 'done'
"""
REFUSE = """def assign(self):
    raise ValueError('You cannot assign a ticket to yourself')
"""
VOTE = """def vote(self):
    self.votes = self.votes + 1
    return self.votes
"""
DESCRIBE = """def describe(self):
    selfish = [f"{self.title}: {self.votes}" for _ in range(1)]
    return selfish[0]
"""


@pytest.fixture(scope="module")
def desk(tmp_path_factory):
    folder = tmp_path_factory.mktemp("desk")
    ticket = Class(name="Ticket", attributes={
        Property(name="title", type=StringType), Property(name="votes", type=IntegerType),
        Property(name="self_service", type=BooleanType)})
    for name, code in (("open_desk", OPEN), ("assign", REFUSE), ("vote", VOTE), ("describe", DESCRIBE)):
        ticket.add_method(Method(name, parameters=[], code=code, implementation_type=MethodImplementationType.CODE))
    BackendGenerator(DomainModel(name="Desk", types={ticket}), output_dir=str(folder), tests=True).generate()
    return folder


def test_an_attribute_with_self_in_its_name_is_changed(desk):
    with booted(desk) as (client, _):
        ticket = create(client, "ticket", title="Printer", votes=2, self_service=False)
        assert call(client, "ticket", ticket, "open_desk") == "done"
        stored = client.get(f"/ticket/{ticket}/").json()
    assert stored.get("ticket", stored)["self_service"] is True


def test_a_message_keeps_its_words(desk):
    with booted(desk) as (client, _):
        ticket = create(client, "ticket", title="Printer", votes=2, self_service=False)
        answer = client.post(f"/ticket/{ticket}/methods/assign/", json={"params": {}})
    assert (answer.status_code, answer.json()["detail"]) == (400, "You cannot assign a ticket to yourself")


def test_the_record_is_still_read_and_changed_through_self(desk):
    with booted(desk) as (client, _):
        ticket = create(client, "ticket", title="Printer", votes=2, self_service=False)
        assert call(client, "ticket", ticket, "vote") == "3"
        assert call(client, "ticket", ticket, "describe") == "Printer: 3"
