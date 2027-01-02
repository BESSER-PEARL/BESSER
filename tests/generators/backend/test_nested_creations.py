"""With ``nested_creations=True`` a many-to-many end takes ids and new objects.

Every such create answered 500: the insert into the join table used column names the table does not have
(``book_id`` for ``books``), and a text id was read as an object.
"""
import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateTimeType, DomainModel, IntegerType, Multiplicity, Property, StringType,
)

MANY = Multiplicity(0, "*")


@pytest.mark.parametrize("key, first, second", [(StringType, "a1", "a2"), (IntegerType, 7, 8)])
def test_a_many_to_many_end_takes_an_id_and_a_new_object(run_generated_backend, key, first, second):
    book = Class("Book", attributes={Property("title", StringType)})
    author = Class("Author", attributes={Property("code", key, is_id=True), Property("name", StringType),
                                         Property("createdAt", DateTimeType)})
    model = DomainModel("Library", types={book, author}, associations={
        BinaryAssociation("wrote", {Property("books", book, multiplicity=MANY),
                                    Property("authors", author, multiplicity=MANY)})})
    seen = run_generated_backend(model, f"""
        client.post("/author/", json={{"code": {first!r}, "name": "Ana"}})
        made = client.post("/book/", json={{"title": "T", "authors": [{first!r}, {{"code": {second!r}, "name": "Ben"}}]}})
        unknown = client.post("/book/", json={{"title": "U", "authors": [{'9' if key is IntegerType else '"zz"'}]}})
        print(json.dumps([made.status_code, made.json(), client.get("/author/").json(), unknown.status_code]))
    """, nested_creations=True)
    status, made, authors, unknown = seen
    assert status == 200, made
    assert made["author_ids"] == [first, second]
    assert [author["name"] for author in authors] == ["Ana", "Ben"]
    assert unknown == 404


def test_a_new_object_of_a_class_named_like_the_loop_variable(run_generated_backend):
    """The create answered 500: the loop ran over ``x_``, but the new record was built from ``x.name``, the class."""
    team, marker = (Class(name, attributes={Property("name", StringType)}) for name in ("Team", "x"))
    model = DomainModel("M", types={team, marker}, associations={
        BinaryAssociation("marks", {Property("teams", team, multiplicity=MANY),
                                    Property("markers", marker, multiplicity=MANY)})})
    status, markers = run_generated_backend(model, """
        made = client.post("/team/", json={"name": "T", "markers": [{"name": "new"}]})
        print(json.dumps([made.status_code, client.get("/x/").json()]))
    """, nested_creations=True)
    assert status == 200
    assert [marker["name"] for marker in markers] == ["new"]
