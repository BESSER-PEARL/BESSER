"""What the generated API answers when a request body names a related record that does not exist.

The routes of ``router.py.j2`` do not agree, and this test only records it. An unknown id at a to-one end or
in the id list of a one-to-many end is refused with 400; an unknown id in the id list of a many-to-many end
is refused with 404, as is an unknown target of an association-class link
(``test_backend_assoc_class.test_create_rejects_unknown_link_target``). Both codes are relied on:
``test_error_responses`` expects the 400 and ``test_backend_assoc_class`` the 404, so making them one code
changes an answer some client reads. Whoever settles it changes this table with the template.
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


def test_an_unknown_related_id_is_refused_with_the_code_of_its_kind_of_end(run_generated_backend):
    result = run_generated_backend(_model(), SCRIPT)

    assert result == {
        # In the request body, at an end stored as a foreign key: 400.
        "to_one_create": [400, "Shelf not found"],
        "to_one_update": [400, "Shelf not found"],
        "one_to_many_create": [400, "Book with id 999 not found"],
        "one_to_many_update": [400, "Book with id 999 not found"],
        # In the request body, at a many-to-many end: 404.
        "many_to_many_create": [404, "Tag with ID 999 not found"],
        "many_to_many_update": [404, "Tag with ID 999 not found"],
        # In the path, the record is the resource asked for: 404, in every route.
        "path": [404, "Tag not found"],
        # A refused request stores nothing.
        "stored": [1, 2],
    }
