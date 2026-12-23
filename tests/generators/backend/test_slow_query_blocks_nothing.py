"""A request that waits for the database holds up no other request, and no change is lost."""
import asyncio
import json
import sys
import threading
import time

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, IntegerType, Method, MethodImplementationType,
    Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import add_bal_method, call, create
from tests.generators.backend.generated_app import _Caller, booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from sqlalchemy import event  # noqa: E402  (a generated backend needs it too)

#: How long a held request waits to be let go before the test fails. No passing test waits for it.
_GIVE_UP = 10


def _python_method(owner, name, code):
    owner.add_method(Method(name, parameters=[], implementation_type=MethodImplementationType.CODE, code=code))


def _school():
    """Methods in BAL and in Python, an association class, a required end and a many-to-many association."""
    student = Class(name="Student", attributes={
        Property(name="name", type=StringType), Property(name="credits", type=IntegerType)})
    add_bal_method(student, "earn", IntegerType, "this.credits = this.credits + 1; return this.credits;")
    _python_method(student, "shout", (
        "def shout(self):\n    self.name = self.name.upper()\n    print(self.name, 'shouts')\n    return self.name"))
    _python_method(student, "gain", "def gain(self):\n    self.credits = self.credits + 1\n    return self.credits")
    course = Class(name="Course", attributes={Property(name="title", type=StringType)})
    room = Class(name="Room", attributes={Property(name="code", type=StringType)})
    many = Multiplicity(0, "*")
    held_in = BinaryAssociation(name="held_in", ends={
        Property(name="lessons", type=course, multiplicity=many),
        Property(name="room", type=room, multiplicity=Multiplicity(1, 1))})
    likes = BinaryAssociation(name="likes", ends={
        Property(name="fans", type=student, multiplicity=many),
        Property(name="favourites", type=course, multiplicity=many)})
    takes = BinaryAssociation(name="takes", ends={
        Property(name="students", type=student, multiplicity=many),
        Property(name="courses", type=course, multiplicity=many)})
    enrolment = AssociationClass(
        name="Enrolment", attributes={Property(name="grade", type=IntegerType)}, association=takes)
    return DomainModel(name="School", types={student, course, room, enrolment},
                       associations={held_in, likes, takes})


def _engine():
    return sys.modules["database"].SessionLocal.kw["bind"]


def _on_the_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


@pytest.mark.parametrize("nested_creations", [False, True])
def test_no_route_waits_for_the_database_on_the_event_loop(tmp_path, nested_creations):
    """The event loop serves every request: a statement that runs on it stops them all."""
    BackendGenerator(_school(), output_dir=str(tmp_path), nested_creations=nested_creations, tests=True).generate()
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    in_a_worker, on_the_loop = [], []

    with booted(tmp_path) as (client, samples):
        @event.listens_for(_engine(), "before_cursor_execute")
        def note(connection, cursor, statement, *_):
            (on_the_loop if _on_the_event_loop() else in_a_worker).append(statement)

        failures = _Caller(contract, client, samples).failures()

    assert failures == []
    assert on_the_loop == []
    for statement in ("SELECT", "INSERT", "UPDATE", "DELETE"):
        assert any(text.startswith(statement) for text in in_a_worker), f"no route ran a {statement}"


@pytest.mark.parametrize("method, path, body", [
    ("GET", "/student/", None),
    ("GET", "/student/{id}/", None),
    ("POST", "/student/", {"name": "Eve", "credits": 0}),
    ("PUT", "/student/{id}/", {"name": "Eve", "credits": 0}),
    ("POST", "/student/{id}/methods/earn/", {"params": {}}),
    ("POST", "/student/{id}/methods/shout/", {"params": {}}),
    ("DELETE", "/student/{id}/", None),
], ids=["list", "get", "create", "update", "bal-method", "python-method", "delete"])
def test_another_route_answers_while_one_waits_for_the_database(tmp_path, method, path, body):
    BackendGenerator(_school(), output_dir=str(tmp_path), tests=True).generate()
    waiting, let_go = threading.Event(), threading.Event()
    held, answers = [], []

    with booted(tmp_path) as (client, _):
        path = path.replace("{id}", str(create(client, "student", name="Ada", credits=1)))

        @event.listens_for(_engine(), "before_cursor_execute")
        def hold(*_):
            if not held:
                held.append(None)
                waiting.set()
                held[0] = let_go.wait(_GIVE_UP)

        slow = threading.Thread(target=lambda: answers.append(client.request(method, path, json=body)))
        slow.start()
        try:
            assert waiting.wait(_GIVE_UP)
            assert client.get("/").status_code == 200
            assert answers == [], "the slow request was over before the other one was answered"
        finally:
            let_go.set()
            slow.join()

    assert held == [True], "the other route answered only after the slow request gave up"
    assert answers[0].status_code == 200, answers[0].text


@pytest.mark.parametrize("method", ["earn", "gain"], ids=["bal-method", "python-method"])
def test_two_methods_at_the_same_time_both_count(tmp_path, method):
    """Each reads the credits and writes them back plus one: overlapping, they would add one in all."""
    BackendGenerator(_school(), output_dir=str(tmp_path), tests=True).generate()
    first_writes, second_reads = threading.Event(), threading.Event()

    with booted(tmp_path) as (client, _):
        ada = create(client, "student", name="Ada", credits=0)

        @event.listens_for(_engine(), "before_cursor_execute")
        def overlap(connection, cursor, statement, *_):
            """Hold the first UPDATE until the second request has read the old value, if it can."""
            if first_writes.is_set():
                second_reads.set()
            elif statement.startswith("UPDATE"):
                first_writes.set()
                second_reads.wait(1)

        calls = [threading.Thread(target=call, args=(client, "student", ada, method)) for _ in range(2)]
        calls[0].start()
        assert first_writes.wait(_GIVE_UP)
        calls[1].start()
        for thread in calls:
            thread.join()

        assert client.get(f"/student/{ada}/").json()["student"]["credits"] == 2


def test_writes_that_wait_for_their_turn_leave_the_reads_alone(tmp_path):
    """More of them than there are worker threads (40): they wait without one, so a read still gets one."""
    BackendGenerator(_school(), output_dir=str(tmp_path), tests=True).generate()
    waiting, let_go = threading.Event(), threading.Event()
    held, answers = [], []

    with booted(tmp_path) as (client, _):
        @event.listens_for(_engine(), "before_cursor_execute")
        def hold(connection, cursor, statement, *_):
            if statement.startswith("INSERT") and not held:
                held.append(None)
                waiting.set()
                held[0] = let_go.wait(_GIVE_UP)

        def add():
            answers.append(client.post("/student/", json={"name": "Eve", "credits": 0}).status_code)

        writes = [threading.Thread(target=add) for _ in range(60)]
        for thread in writes:
            thread.start()
        try:
            assert waiting.wait(_GIVE_UP)
            turns, deadline = sys.modules["bal_stdlib"]._writes, time.monotonic() + _GIVE_UP
            while turns.statistics().tasks_waiting < len(writes) - 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert client.get("/student/count/").json() == {"count": 0}
            assert answers == []
        finally:
            let_go.set()
            for thread in writes:
                thread.join()

        assert held == [True], "the read was answered only after the first write gave up"
        assert answers == [200] * len(writes)
        assert client.get("/student/count/").json() == {"count": len(writes)}


def test_what_a_method_prints_is_in_its_answer_and_in_no_other(tmp_path):
    BackendGenerator(_school(), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        ada = create(client, "student", name="Ada", credits=0)
        outputs = [client.post(f"/student/{ada}/methods/{method}/", json={"params": {}}).json()["output"]
                   for method in ("shout", "gain")]
    assert outputs == ["ADA shouts\n", None]


def test_python_code_that_awaits_a_route_still_runs(tmp_path):
    """Methods written when the routes were coroutines call them with ``await``."""
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    _python_method(book, "retitle", (
        "def retitle(self):\n    self.title = self.title + '!'\n    print('retitled')\n    return self.title"))
    _python_method(book, "copy", (
        "async def copy(self):\n"
        "    await execute_book_retitle(self.id, {}, database)\n"
        "    copied = await create_book(BookCreate(title=self.title), database)\n"
        "    print('copied')\n"
        "    return copied.title"))
    BackendGenerator(DomainModel(name="Library", types={book}), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        first = create(client, "book", title="Dune")
        assert call(client, "book", first, "copy") == "Dune!"
        assert [record["title"] for record in client.get("/book/").json()] == ["Dune!", "Dune!"]
