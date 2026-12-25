"""More requests at the same moment than the pool has connections are all answered.

A request keeps its connection until its answer is sent. One that finds none free used to wait for it inside
an ``async def`` route, so on the event loop: nothing else ran, also not the code that gives a connection back.
"""
import asyncio

import pytest

from besser.BUML.metamodel.structural import Class, DomainModel, IntegerType, Property, StringType
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import create
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")


def _library():
    book = Class(name="Book", attributes={Property(name="title", type=StringType),
                                          Property(name="stock", type=IntegerType)})
    return DomainModel(name="Library", types={book})


def _burst(app, send, count):
    """The status of each of ``count`` requests sent together on one event loop."""
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://app") as api:
            return [answer.status_code for answer in await asyncio.gather(*(send(api) for _ in range(count)))]
    return asyncio.run(run())


@pytest.mark.parametrize("send", [
    lambda api: api.get("/book/1/"),
    lambda api: api.get("/book/"),
    lambda api: api.post("/book/", json={"title": "Emma", "stock": 2}),
], ids=["read", "list", "create"])
def test_a_burst_larger_than_the_pool_is_answered(tmp_path, send):
    BackendGenerator(_library(), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        import database
        import main_api
        create(client, "book", title="Dune", stock=1)
        pool = database.SessionLocal.kw["bind"].pool
        pool._timeout = 1  # a request without a connection fails after a second instead of thirty
        statuses = _burst(main_api.app, send, 3 * (pool.size() + pool._max_overflow))

    assert set(statuses) == {200}, sorted(statuses)


def test_the_requests_let_in_are_as_many_as_the_pool_has_connections(tmp_path):
    BackendGenerator(_library(), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path):
        import database
        pool = database.SessionLocal.kw["bind"].pool
        assert database.POOL_SIZE + database.MAX_OVERFLOW == pool.size() + pool._max_overflow


def test_a_second_event_loop_in_the_process_is_served_too(tmp_path):
    """Tests start a loop per client; a count kept by the first loop would refuse the second."""
    BackendGenerator(_library(), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        import database
        import main_api
        create(client, "book", title="Dune", stock=1)
        count = 2 * (database.POOL_SIZE + database.MAX_OVERFLOW)
        first = _burst(main_api.app, lambda api: api.get("/book/1/"), count)
        second = _burst(main_api.app, lambda api: api.get("/book/1/"), count)

    assert set(first) == set(second) == {200}


def test_code_that_opens_a_session_itself_still_gets_one(tmp_path):
    """``next(get_db())`` in a script or a hand-written test, outside any request."""
    BackendGenerator(_library(), output_dir=str(tmp_path), tests=True).generate()

    with booted(tmp_path) as (client, _):
        import database
        import sql_alchemy
        create(client, "book", title="Dune", stock=1)
        sessions = database.get_db()
        db = next(sessions)
        titles = [book.title for book in db.query(sql_alchemy.Book).all()]
        sessions.close()

    assert titles == ["Dune"]
