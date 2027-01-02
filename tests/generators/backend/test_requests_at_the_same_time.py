"""Requests that change data run one after another on the event loop, and the code of a method may await on it.

Both are promises to the code people put in a generated backend: a rule that one request checks still holds when it
commits, and ``await`` works in a method, in a stub filled in by hand and in ``extensions.py``.
"""
import threading
import time

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Generalization, IntegerType, Method, MethodImplementationType,
    Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import add_bal_method, call, create
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _class(name, /, **attributes):
    return Class(name=name, attributes={Property(name=key, type=kind) for key, kind in attributes.items()})


def _library(**methods):
    """Books with these methods, each given as its Python code, and authors."""
    book = _class("Book", title=StringType, stock=IntegerType)
    for name, code in methods.items():
        book.add_method(Method(name, parameters=[], code=code, implementation_type=MethodImplementationType.CODE))
    return DomainModel(name="Library", types={book, _class("Author", name=StringType)})


def _at_the_same_time(*requests):
    """What each of ``requests`` answers when all are sent together."""
    answers = [None] * len(requests)

    def send(number):
        answers[number] = requests[number]()

    threads = [threading.Thread(target=send, args=(number,)) for number in range(len(requests))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return answers


def test_two_removals_at_once_leave_the_link_a_rule_requires(tmp_path):
    """A student has 1..* courses. Each request removes one of the last two, from its own side of the association."""
    from sqlalchemy import event

    student, course = _class("Student", name=StringType), _class("Course", title=StringType)
    takes = BinaryAssociation(name="takes", ends={
        Property(name="students", type=student, multiplicity=Multiplicity(0, "*")),
        Property(name="courses", type=course, multiplicity=Multiplicity(1, "*"))})
    BackendGenerator(DomainModel(name="School", types={student, course}, associations={takes}),
                     output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        import database
        first, second = (create(client, "course", title=title) for title in ("Logic", "Music"))
        ada = create(client, "student", name="Ada", courses=[first, second])
        both_checked = threading.Barrier(2)

        @event.listens_for(database.SessionLocal.kw["bind"], "before_cursor_execute")
        def overlap(connection, cursor, statement, *_):
            """Hold the first removal, its rule already checked, until the other one is there too, if it can be."""
            if statement.startswith("DELETE"):
                try:
                    both_checked.wait(1)
                except threading.BrokenBarrierError:
                    pass

        answers = _at_the_same_time(lambda: client.delete(f"/student/{ada}/courses/{first}/"),
                                    lambda: client.delete(f"/course/{second}/students/{ada}/"))
        left = client.get(f"/student/{ada}/courses/").json()["courses"]

    assert sorted(answer.status_code for answer in answers) == [200, 409], [answer.text for answer in answers]
    assert len(left) == 1


def test_a_bal_method_calls_a_python_method_that_awaits_a_service(tmp_path):
    model = _library(ask="async def ask(self):\n    import asyncio\n    await asyncio.sleep(0.01)\n    return 7")
    add_bal_method(model.get_class_by_name("Book"), "order", IntegerType, "this.ask(); return this.stock;")
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        book = create(client, "book", title="Dune", stock=2)
        assert call(client, "book", book, "ask") == "7"
        assert call(client, "book", book, "order") == "2"


def test_a_method_without_await_starts_work_in_the_background(tmp_path):
    code = """def notify(self):
    import asyncio
    from extensions import send
    asyncio.create_task(send(self.title))
    return "queued"
"""
    BackendGenerator(_library(notify=code), output_dir=str(tmp_path), tests=True).generate()
    (tmp_path / "extensions.py").write_text("""
import threading

sent, done = [], threading.Event()


async def send(title):
    sent.append(title)
    done.set()
""", encoding="utf-8")

    with booted(tmp_path) as (client, _):
        import extensions
        assert call(client, "book", create(client, "book", title="Dune", stock=1), "notify") == "queued"
        assert extensions.done.wait(5)
        assert extensions.sent == ["Dune"]


def test_what_a_method_prints_from_a_thread_it_starts_is_in_its_answer(tmp_path):
    code = """def count(self):
    import threading
    worker = threading.Thread(target=print, args=("from a thread",))
    worker.start()
    worker.join()
"""
    BackendGenerator(_library(count=code), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        book = create(client, "book", title="Dune", stock=1)
        answer = client.post(f"/book/{book}/methods/count/", json={"params": {}}).json()
    assert answer["output"] == "from a thread\n"


def test_a_stub_filled_in_with_await_still_starts_after_regenerating(tmp_path):
    pytest.importorskip("pygit2")

    def shop(*more):
        book = _class("Book", title=StringType, stock=IntegerType)
        book.add_method(Method("invoice", parameters=[]))
        return BackendGenerator(DomainModel(name="Shop", types={
            book, _class("Invoice", title=StringType), *(_class(name, name=StringType) for name in more)}),
            output_dir=str(tmp_path), tests=True)

    shop().regenerate()
    router = tmp_path / "routers" / "book_methods.py"
    before, stub = router.read_text(encoding="utf-8").split("    # Book.invoice\n    raise HTTPException(")
    router.write_text(before + """    # Book.invoice
    from pydantic_classes import InvoiceCreate
    from routers.invoice import create_invoice
    invoice = await create_invoice(InvoiceCreate(title=_book_object.title), database)
    return {"book_id": book_id, "method": "invoice", "status": "executed", "result": invoice.title, "output": None}
""" + stub.split("\n    )\n", 1)[1], encoding="utf-8")

    report = shop("Customer").regenerate()
    assert not report.conflicted
    with booted(tmp_path) as (client, _):
        create(client, "customer", name="Ann")
        assert call(client, "book", create(client, "book", title="Dune", stock=1), "invoice") == "Dune"
        assert [record["title"] for record in client.get("/invoice/").json()] == ["Dune"]


def test_an_extension_and_a_slow_method_do_not_lock_each_other_out(tmp_path):
    """The extension has written an author, not committed yet, when it asks for a book on the same session."""
    code = "def compute(self):\n    import time\n    time.sleep(0.3)\n    self.stock = 7\n    return self.stock"
    BackendGenerator(_library(compute=code), output_dir=str(tmp_path), tests=True).generate()
    (tmp_path / "extensions.py").write_text("""
from fastapi import Depends
from database import get_db
from pydantic_classes import BookCreate
from routers.book import create_book
from sql_alchemy import Author


def setup(app):
    @app.post("/quickstart/")
    async def quickstart(database=Depends(get_db)):
        database.add(Author(name="Ann"))
        database.flush()
        return (await create_book(BookCreate(title="Emma", stock=1), database)).title
""", encoding="utf-8")

    with booted(tmp_path) as (client, _):
        book = create(client, "book", title="Dune", stock=1)

        def quickstart():
            time.sleep(0.1)  # the method is computing by now
            return client.post("/quickstart/").json()

        started = time.monotonic()
        assert _at_the_same_time(lambda: call(client, "book", book, "compute"), quickstart) == ["7", "Emma"]
        assert time.monotonic() - started < 5
        assert client.get(f"/book/{book}/").json()["book"]["stock"] == 7


def test_a_change_to_several_classes_is_answered_while_others_keep_writing(tmp_path):
    """A person may be a student or a teacher, and new ones of both keep coming."""
    from sqlalchemy import event

    person = _class("Person", name=StringType)
    kinds = [_class(name, **{name.lower() + "_code": StringType}) for name in ("Student", "Teacher")]
    BackendGenerator(DomainModel(name="School", types={person, *kinds}, generalizations={
        Generalization(general=person, specific=kind) for kind in kinds}), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        import database
        ada = create(client, "person", name="Ada")
        answered, deadline, others = threading.Event(), time.monotonic() + 5, []

        @event.listens_for(database.SessionLocal.kw["bind"], "before_cursor_execute")
        def slow_insert(connection, cursor, statement, *_):
            if statement.startswith("INSERT"):
                time.sleep(0.01)

        def keep_writing(kind):
            while not answered.is_set() and time.monotonic() < deadline:
                others.append(client.post(f"/{kind}/", json={"name": "Eve", f"{kind}_code": "x"}).status_code)

        def rename():
            while len(others) < 12:
                time.sleep(0.01)
            code = client.put(f"/person/{ada}/", json={"name": "Ann"}).status_code
            in_time = time.monotonic() < deadline
            answered.set()
            return code, in_time

        writers = [lambda kind=kind: keep_writing(kind) for kind in ("student", "teacher") * 6]
        assert _at_the_same_time(rename, *writers)[0] == (200, True)
        assert set(others) == {200}
