"""What the generated API answers when a request body names a related record that does not exist, or leaves out
one that is required: 404 for an unknown id at every kind of association end, as for an id in the path, and 422
for a required one that is missing, as for any other missing field.
"""
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Multiplicity, Property, StringType,
)

SCRIPT = """
    shelf = client.post("/shelf/", json={"label": "A"}).json()["shelf"]["id"]
    empty = client.post("/shelf/", json={"label": "B"}).json()["shelf"]["id"]
    book = client.post("/book/", json={"title": "Maps", "shelf": shelf}).json()["book"]["id"]

    def answer(method, path, body):
        response = client.request(method, path, json=body)
        return [response.status_code, response.json()["detail"]]

    print(json.dumps({
        "to_one_create": answer("POST", "/book/", {"title": "Lost", "shelf": 999}),
        "to_one_update": answer("PUT", f"/book/{book}/", {"title": "Maps", "shelf": 999}),
        "one_to_many_create": answer("POST", "/shelf/", {"label": "C", "books": [999]}),
        "one_to_many_update": answer("PUT", f"/shelf/{empty}/", {"label": "B", "books": [999]}),
        "many_to_many_create": answer("POST", "/book/", {"title": "Lost", "shelf": shelf, "tags": [999]}),
        "many_to_many_update": answer("PUT", f"/book/{book}/", {"title": "Maps", "shelf": shelf, "tags": [999]}),
        "path": answer("POST", f"/book/{book}/tags/999/", None),
        "stored": [len(client.get("/book/").json()), len(client.get("/shelf/").json())],
    }))
"""


def _model() -> DomainModel:
    shelf = Class(name="Shelf", attributes={Property(name="label", type=StringType)})
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    tag = Class(name="Tag", attributes={Property(name="word", type=StringType)})
    shelving = BinaryAssociation(name="shelving", ends={
        Property(name="shelf", type=shelf, multiplicity=Multiplicity(1, 1)),
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
    })
    tagging = BinaryAssociation(name="tagging", ends={
        Property(name="tagged", type=book, multiplicity=Multiplicity(0, "*")),
        Property(name="tags", type=tag, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel(name="Library", types={shelf, book, tag}, associations={shelving, tagging})


def test_an_unknown_related_id_is_refused_with_404_at_every_kind_of_end(run_generated_backend):
    result = run_generated_backend(_model(), SCRIPT)

    assert result == {
        # In the request body, at an end stored as a foreign key.
        "to_one_create": [404, "Shelf not found"],
        "to_one_update": [404, "Shelf not found"],
        "one_to_many_create": [404, "Book with id 999 not found"],
        "one_to_many_update": [404, "Book with id 999 not found"],
        # In the request body, at a many-to-many end.
        "many_to_many_create": [404, "Tag with ID 999 not found"],
        "many_to_many_update": [404, "Tag with ID 999 not found"],
        # In the path, the record is the resource asked for.
        "path": [404, "Tag not found"],
        # A refused request stores nothing.
        "stored": [1, 2],
    }


def test_a_required_related_id_that_is_missing_is_refused_with_422(run_generated_backend):
    """An empty list for an end that needs a record was refused with 400, a list left out with 422."""
    author = Class(name="Author", attributes={Property(name="name", type=StringType)})
    book = Class(name="Book", attributes={Property(name="title", type=StringType)})
    writing = BinaryAssociation(name="writing", ends={
        Property(name="books", type=book, multiplicity=Multiplicity(0, "*")),
        Property(name="authors", type=author, multiplicity=Multiplicity(1, "*")),
    })
    model = DomainModel(name="Library", types={author, book}, associations={writing})

    assert run_generated_backend(model, """
    client.post("/author/", json={"name": "Ada"})
    client.post("/book/", json={"title": "Maps", "authors": [1]})
    print(json.dumps([client.request(method, path, json=body).status_code for method, path, body in (
        ("POST", "/book/", {"title": "Lost"}), ("POST", "/book/", {"title": "Lost", "authors": []}),
        ("POST", "/book/", {"title": "Lost", "authors": None}), ("PUT", "/book/1/", {"title": "Maps", "authors": []}),
        ("PUT", "/book/1/", {"title": "Maps", "authors": [1]}))]))
""") == [422, 422, 422, 422, 200]
