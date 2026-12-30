"""A list of an association class's own is stored with its record: it was in the contract and dropped without a word."""
import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def _end(name, cls, low, high):
    return Property(name=name, type=cls, multiplicity=Multiplicity(low, high))


def _shop():
    """An OrderLine between Order and Product with Discounts (1:N), Tags (N:M) and the lines it replaces (itself)."""
    order, product, discount, tag = (Class(name, attributes={Property("name", StringType)})
                                     for name in ("Order", "Product", "Discount", "Tag"))
    contains = BinaryAssociation("contains", ends={_end("order", order, 0, "*"), _end("product", product, 0, "*")})
    line = AssociationClass("OrderLine", attributes={Property("qty", IntegerType)}, association=contains)
    return DomainModel("Shop", types={order, product, discount, tag, line}, associations={
        contains,
        BinaryAssociation("reduced", ends={_end("line", line, 0, 1), _end("discounts", discount, 0, "*")}),
        BinaryAssociation("tagged", ends={_end("lines", line, 0, "*"), _end("tags", tag, 0, "*")}),
        BinaryAssociation("replaces", ends={_end("former", line, 0, 1), _end("newer", line, 0, "*")})})


@pytest.fixture(name="shop", scope="module")
def _shop_app(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shop")
    BackendGenerator(_shop(), output_dir=str(folder), tests=True).generate()
    return folder


@pytest.fixture(name="client")
def _client(shop):
    (shop / "boot_gate.db").unlink(missing_ok=True)
    with booted(shop) as (client, _samples):
        for path, names in {"order": "r", "product": "pq", "discount": "abc", "tag": "xyz"}.items():
            for name in names:
                assert client.post(f"/{path}/", json={"name": name}).status_code == 200
        yield client


def _line(**values):
    return {"order": 1, "product": 1, "qty": 1, **values}


def _discounts(client):
    return sorted(row["id"] for row in client.get("/discount/").json() if row["line_id"] is not None)


def _tags(client):
    return sorted(tag["id"] for tag in client.get("/orderline/1/tags/").json()["tags"])


def test_the_lists_are_stored_replaced_and_kept(client):
    created = client.post("/orderline/", json=_line(discounts=[1, 2], tags=[1]))
    assert created.status_code == 200, created.text
    # The answer is the bare record, as before
    assert created.json()["qty"] == 1 and "orderline" not in created.json()
    assert (_discounts(client), _tags(client)) == ([1, 2], [1])

    assert client.put("/orderline/1/1/", json=_line(discounts=[2, 3], tags=[2, 3])).status_code == 200
    assert (_discounts(client), _tags(client)) == ([2, 3], [2, 3])

    # Left out, a list stays as it is
    assert client.put("/orderline/1/1/", json=_line(qty=5)).json()["qty"] == 5
    assert (_discounts(client), _tags(client)) == ([2, 3], [2, 3])

    assert client.put("/orderline/1/1/", json=_line(discounts=[], tags=[])).status_code == 200
    assert (_discounts(client), _tags(client)) == ([], [])


@pytest.mark.parametrize("lists", [{"discounts": [1, 99]}, {"tags": [1, 99]}])
def test_an_unknown_record_in_a_list_is_refused_and_nothing_is_stored(client, lists):
    refused = client.post("/orderline/", json=_line(**lists))
    assert refused.status_code in (400, 404) and "not found" in refused.json()["detail"]
    assert client.get("/orderline/").json() == [] and _discounts(client) == []


def test_a_link_to_another_link_of_the_class_is_stored(client):
    first = client.post("/orderline/", json=_line()).json()["id"]
    second = client.post("/orderline/", json=_line(product=2, former=first)).json()
    assert second["former_id"] == first
    assert client.put("/orderline/1/2/", json=_line(product=2, former=None)).json()["former_id"] is None
    assert client.put("/orderline/1/1/", json=_line(newer=[second["id"]])).status_code == 200
    assert {row["id"]: row["former_id"] for row in client.get("/orderline/").json()}[second["id"]] == first
