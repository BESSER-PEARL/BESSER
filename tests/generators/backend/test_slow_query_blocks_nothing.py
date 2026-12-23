"""A request that waits, for the database or for something else, holds up no other request, and no change is lost."""
import asyncio
import contextlib
import json
import re
import sys
import threading
import time

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Method,
    MethodImplementationType, Multiplicity, Property, StringType,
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


@contextlib.contextmanager
def _held(request, statement=""):
    """Run ``request`` in a thread, stopped at its first SQL statement that starts with ``statement``, for as long as
    the ``with`` runs. Yields the list its answer goes into."""
    waiting, let_go = threading.Event(), threading.Event()
    held, answers = [], []

    def hold(connection, cursor, text, *_):
        if not held and text.startswith(statement):
            held.append(None)
            waiting.set()
            held[0] = let_go.wait(_GIVE_UP)

    event.listen(_engine(), "before_cursor_execute", hold)
    slow = threading.Thread(target=lambda: answers.append(request()))
    slow.start()
    try:
        assert waiting.wait(_GIVE_UP)
        yield answers
        assert answers == [], "the slow request was over before the other ones were answered"
    finally:
        let_go.set()
        slow.join()
        event.remove(_engine(), "before_cursor_execute", hold)
    assert held == [True], "the others were answered only after the slow request gave up"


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
    """Also one that writes, to another table."""
    BackendGenerator(_school(), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        path = path.replace("{id}", str(create(client, "student", name="Ada", credits=1)))
        room = create(client, "room", code="A1")
        with _held(lambda: client.request(method, path, json=body)) as answers:
            assert client.get("/").status_code == 200
            create(client, "room", code="A2")
            assert client.put(f"/room/{room}/", json={"code": "A3"}).status_code == 200
    assert answers[0].status_code == 200, answers[0].text


@pytest.mark.parametrize("statement", ["INSERT", "SELECT"], ids=["its insert", "reading the record back"])
def test_a_create_that_waits_keeps_no_other_table_locked(tmp_path, statement):
    """SQLite has one writer at a time: a create that read its record back before the commit kept the others out."""
    BackendGenerator(_school(), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        with _held(lambda: client.post("/student/", json={"name": "Eve", "credits": 0}), statement) as answers:
            create(client, "room", code="A1")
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


def test_methods_of_two_classes_that_change_the_same_record_both_count(tmp_path):
    """Two sales of one product: no route says that a sale changes a product, only the method's code does."""
    sale = Class(name="Sale", attributes={Property(name="day", type=IntegerType)})
    gift = Class(name="Gift", attributes={Property(name="day", type=IntegerType)})
    product = Class(name="Product", attributes={Property(name="stock", type=IntegerType)})
    for owner in (sale, gift):
        _python_method(owner, "hand_over", (
            "def hand_over(self):\n    self.goods.stock = self.goods.stock - 1\n    return self.goods.stock"))
    ends = [BinaryAssociation(name=f"{owner.name}_goods", ends={
        Property(name=f"{owner.name.lower()}s", type=owner, multiplicity=Multiplicity(0, "*")),
        Property(name="goods", type=product, multiplicity=Multiplicity(1, 1))}) for owner in (sale, gift)]
    model = DomainModel(name="Shop", types={sale, gift, product}, associations=set(ends))
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        stock = create(client, "product", stock=100)
        records = [(path, create(client, path, day=1, goods=stock)) for path in ("sale", "gift")]
        calls = [threading.Thread(target=call, args=(client, *record, "hand_over")) for record in records * 15]
        for thread in calls:
            thread.start()
        for thread in calls:
            thread.join()
        assert client.get(f"/product/{stock}/").json()["product"]["stock"] == 70


def test_a_method_takes_the_turn_of_every_class_it_may_change(tmp_path):
    """Those its code names, those named by a method it calls, and their subclasses; no other one."""
    order, line, product, book, customer = (
        Class(name=name, attributes={Property(name="day", type=IntegerType)})
        for name in ("Order", "Line", "Product", "Book", "Customer"))
    book.attributes = {Property(name="pages", type=IntegerType)}
    _python_method(order, "close", "def close(self):\n    for line in self.lines:\n        line.take_out()")
    _python_method(line, "take_out", "def take_out(self):\n    self.goods.day = 1")
    one, many = Multiplicity(1, 1), Multiplicity(0, "*")
    model = DomainModel(name="Shop", types={order, line, product, book, customer}, associations={
        BinaryAssociation(name="Order_lines", ends={
            Property(name="of_order", type=order, multiplicity=one),
            Property(name="lines", type=line, multiplicity=many)}),
        BinaryAssociation(name="Line_goods", ends={
            Property(name="sold_in", type=line, multiplicity=many),
            Property(name="goods", type=product, multiplicity=one)}),
    }, generalizations={Generalization(general=product, specific=book)})
    BackendGenerator(model, output_dir=str(tmp_path)).generate()

    def turns(router, route):
        source = (tmp_path / "routers" / router).read_text(encoding="utf-8")
        [classes] = re.findall(rf"^@takes_turns\((.*)\)\n(?:async )?def {route}\(", source, re.MULTILINE)
        return re.findall(r'"(\w+)"', classes)

    assert turns("order_methods.py", "execute_order_close") == ["Book", "Line", "Order", "Product"]
    assert turns("line_methods.py", "execute_line_take_out") == ["Book", "Line", "Product"]
    assert turns("product.py", "create_product") == ["Product", "Book"]
    assert turns("customer.py", "create_customer") == ["Customer"]


def test_requests_that_wait_for_their_turn_leave_the_reads_alone(tmp_path):
    """More of them than there are worker threads (40): they wait without one, so a read still gets one."""
    BackendGenerator(_school(), output_dir=str(tmp_path), tests=True).generate()
    codes = []
    with booted(tmp_path) as (client, _):
        def add():
            codes.append(client.post("/student/", json={"name": "Eve", "credits": 0}).status_code)

        with _held(add, "INSERT"):
            others = [threading.Thread(target=add) for _ in range(60)]
            for thread in others:
                thread.start()
            waiting, deadline = sys.modules["bal_stdlib"]._waiting, time.monotonic() + _GIVE_UP
            while len(waiting) < len(others) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert client.get("/student/count/").json() == {"count": 0}
            create(client, "room", code="A1")
            assert codes == []
        for thread in others:
            thread.join()
        assert codes == [200] * 61
        assert client.get("/student/count/").json() == {"count": 61}


# ── methods that wait for something other than the database ────────────────


def _library(*methods):
    """Books with these ``(name, Python code)`` methods, and authors."""
    book = Class(name="Book", attributes={
        Property(name="title", type=StringType), Property(name="stock", type=IntegerType)})
    for name, code in methods:
        _python_method(book, name, code)
    return DomainModel(name="Library", types={
        book, Class(name="Author", attributes={Property(name="name", type=StringType)})})


_WAITS = """async def ask(self):
    import asyncio, sys
    waiting, let_go = sys.modules["bal_stdlib"].signals
    waiting.set()
    while not let_go.is_set():
        await asyncio.sleep(0.01)
    return "answered"
"""


def test_a_method_that_waits_for_a_service_stops_no_write(tmp_path):
    BackendGenerator(_library(("ask", _WAITS)), output_dir=str(tmp_path), tests=True).generate()
    answers = []
    with booted(tmp_path) as (client, _):
        waiting, let_go = sys.modules["bal_stdlib"].signals = threading.Event(), threading.Event()
        book = create(client, "book", title="Dune", stock=1)
        slow = threading.Thread(target=lambda: answers.append(call(client, "book", book, "ask")))
        slow.start()
        try:
            assert waiting.wait(_GIVE_UP)
            create(client, "book", title="Emma", stock=1)  # the same class as the method's
            create(client, "author", name="Ann")
            assert answers == []
        finally:
            let_go.set()
            slow.join()
    assert answers == ["answered"]


def test_a_method_can_call_its_own_api_over_http(tmp_path):
    """It waited for the turn it held itself."""
    code = """async def order(self):
    import httpx
    from main_api import app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api") as api:
        answer = await api.post("/book/", json={"title": "Ordered", "stock": 1})
    self.stock = self.stock + 1
    return answer.status_code
"""
    BackendGenerator(_library(("order", code)), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        book = create(client, "book", title="Dune", stock=1)
        answers = []
        ordering = threading.Thread(target=lambda: answers.append(call(client, "book", book, "order")), daemon=True)
        ordering.start()
        ordering.join(_GIVE_UP)
        assert answers == ["200"]
        assert [(record["title"], record["stock"]) for record in client.get("/book/").json()] == [
            ("Dune", 2), ("Ordered", 1)]


def test_a_method_that_awaits_and_one_that_does_not_both_count(tmp_path):
    """One runs on the event loop, the other in a worker thread."""
    BackendGenerator(_library(
        ("sell", "async def sell(self):\n    stock = self.stock\n    await get_book(self.id, database)\n"
                 "    self.stock = stock - 1\n    return self.stock"),
        ("lend", "def lend(self):\n    self.stock = self.stock - 1\n    return self.stock"),
    ), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        book = create(client, "book", title="Dune", stock=100)
        calls = [threading.Thread(target=call, args=(client, "book", book, name)) for name in ("sell", "lend") * 15]
        for thread in calls:
            thread.start()
        for thread in calls:
            thread.join()
        assert client.get(f"/book/{book}/").json()["book"]["stock"] == 70


def test_a_client_that_does_not_read_its_answer_stops_no_write(tmp_path):
    """The turn ends before the answer is sent."""
    import httpx

    BackendGenerator(_library(), output_dir=str(tmp_path), tests=True).generate()

    async def stalled_and_another(app):
        body, sending, read_on = b'{"title": "Dune", "stock": 1}', asyncio.Event(), asyncio.Event()
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
                 "path": "/book/", "raw_path": b"/book/", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json")], "client": ("c", 1), "server": ("s", 80)}
        requests = [{"type": "http.request", "body": body, "more_body": False}]

        async def receive():
            if requests:
                return requests.pop()
            await read_on.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sending.set()
            await read_on.wait()

        stalled = asyncio.create_task(app(scope, receive, send))
        try:
            await asyncio.wait_for(sending.wait(), _GIVE_UP)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://api") as other:
                return await asyncio.wait_for(other.post("/book/", json={"title": "Emma", "stock": 1}), _GIVE_UP)
        finally:
            read_on.set()
            await stalled

    with booted(tmp_path):
        assert asyncio.run(stalled_and_another(sys.modules["main_api"].app)).status_code == 200


def test_a_request_that_gives_up_waiting_leaves_its_place(tmp_path):
    """Whether it is cancelled before its turn or in the moment it comes."""
    BackendGenerator(_library(), output_dir=str(tmp_path), tests=True).generate()

    async def turn_comes(turns):
        await turns._take_turn(["Book", "Author"])

    async def give_up(turns, just_come):
        await turns._take_turn(["Book"])
        waiting = asyncio.create_task(turn_comes(turns))
        await asyncio.sleep(0)
        if just_come:
            turns._end_turn(["Book"])
        waiting.cancel()
        await asyncio.wait([waiting])
        if not just_come:
            turns._end_turn(["Book"])
        await asyncio.wait_for(turn_comes(turns), _GIVE_UP)
        turns._end_turn(["Book", "Author"])

    with booted(tmp_path):
        for just_come in (False, True):
            asyncio.run(give_up(sys.modules["bal_stdlib"], just_come))


# ── what a method prints, and the routes it calls ──────────────────────────


def test_what_a_method_prints_is_in_its_answer_and_in_no_other(tmp_path):
    BackendGenerator(_school(), output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        ada = create(client, "student", name="Ada", credits=0)
        outputs = [client.post(f"/student/{ada}/methods/{method}/", json={"params": {}}).json()["output"]
                   for method in ("shout", "gain")]
    assert outputs == ["ADA shouts\n", None]


def test_methods_that_run_at_the_same_time_print_into_their_own_answers(tmp_path):
    chat = "def chat(self):\n    print('{0} starts')\n    database.query({0}).count()\n    print('{0} ends')"
    left, right = (Class(name=name, attributes={Property(name="label", type=StringType)}) for name in ("Left", "Right"))
    for owner in (left, right):
        _python_method(owner, "chat", chat.format(owner.name))
    BackendGenerator(DomainModel(name="Pair", types={left, right}), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        paths = [f"/{name}/{create(client, name, label='x')}/methods/chat/" for name in ("left", "right")]
        with _held(lambda: client.post(paths[0], json={"params": {}}), "SELECT count") as answers:
            assert client.post(paths[1], json={"params": {}}).json()["output"] == "Right starts\nRight ends\n"
    assert answers[0].json()["output"] == "Left starts\nLeft ends\n"


_AWAITS_A_ROUTE = {
    "by its name": "    found = await get_book(self.id, database)",
    "under another name": "    from routers.book import get_book as fetch\n    found = await fetch(self.id, database)",
    "later": "    pending = get_book(self.id, database)\n    found = await pending",
    "together": "    import asyncio\n    found, _ = await asyncio.gather(\n"
                "        get_book(self.id, database), get_book(self.id, database))",
}


@pytest.mark.parametrize("lines", _AWAITS_A_ROUTE.values(), ids=_AWAITS_A_ROUTE)
def test_a_method_awaits_a_route_in_any_form(tmp_path, lines):
    """Written when every route was a coroutine."""
    code = f"async def look_up(self):\n{lines}\n    return found['book'].title if 'book' in found else found.title"
    BackendGenerator(_library(("look_up", code)), output_dir=str(tmp_path), uniform_responses=True, tests=True).generate()
    with booted(tmp_path) as (client, _):
        book = create(client, "book", title="Dune", stock=1)
        assert call(client, "book", book, "look_up") == "Dune"


def test_python_code_that_awaits_routes_that_write_still_runs(tmp_path):
    BackendGenerator(_library(
        ("retitle", "def retitle(self):\n    self.title = self.title + '!'\n    print('retitled')\n    return self.title"),
        ("copy", "async def copy(self):\n"
                 "    await execute_book_retitle(self.id, {}, database)\n"
                 "    copied = await create_book(BookCreate(title=self.title, stock=await BAL_size([1, 2])), database)\n"
                 "    print('copied')\n"
                 "    return copied.title"),
    ), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        first = create(client, "book", title="Dune", stock=1)
        assert call(client, "book", first, "copy") == "Dune!"
        assert [(record["title"], record["stock"]) for record in client.get("/book/").json()] == [
            ("Dune!", 1), ("Dune!", 2)]


def test_an_extension_that_awaits_generated_routes_still_runs(tmp_path):
    """BESSER never rewrites extensions.py, so what it calls must stay what it was."""
    BackendGenerator(_library(("lend", "def lend(self):\n    self.stock = self.stock - 1\n    return self.stock")),
                     output_dir=str(tmp_path), tests=True).generate()
    (tmp_path / "extensions.py").write_text("""
from fastapi import Depends
from database import get_db
from pydantic_classes import AuthorCreate, BookCreate
from routers.author import create_author
from routers.book import create_book, get_book
from routers.book_methods import execute_book_lend


def setup(app):
    @app.post("/quickstart/")
    async def quickstart(database=Depends(get_db)):
        author = await create_author(AuthorCreate(name="Ann"), database)
        book = await create_book(BookCreate(title="Dune", stock=5), database)
        lent = await execute_book_lend(book.id, {}, database)
        await get_book(book.id, database)
        return {"author": author.name, "stock": lent["result"]}
""", encoding="utf-8")
    with booted(tmp_path) as (client, _):
        answer = client.post("/quickstart/")
        assert (answer.status_code, answer.json()) == (200, {"author": "Ann", "stock": "4"})
        assert sys.modules["bal_stdlib"]._changing == set()
