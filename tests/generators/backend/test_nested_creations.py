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
