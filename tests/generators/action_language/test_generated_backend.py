"""BAL methods run in a generated backend: methods that call each other, and records, lists and links they write."""
import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, DomainModel, Enumeration, EnumerationLiteral, Generalization,
    IntegerType, Multiplicity, Parameter, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import add_bal_method, call
from tests.generators.backend.generated_app import booted

MANY, OPTIONAL = Multiplicity(0, "*"), Multiplicity(0, 1)


def _model():
    role = Enumeration("Role", {EnumerationLiteral("ADMIN"), EnumerationLiteral("GUEST")})
    # In this order: ``new`` takes the values of the attributes as they were made
    author = Class("Author", {Property("name", StringType)})
    for attribute in (Property("n", IntegerType), Property("roles", role, multiplicity=MANY),
                      Property("tags", StringType, multiplicity=MANY)):
        author.add_attribute(attribute)
    # A key that is not called id
    book = Class("Book", {Property("isbn", StringType, is_id=True), Property("title", StringType)})
    club = Class("Club", {Property("label", StringType)})
    shape = Class("Shape", {Property("side", IntegerType)}, is_abstract=True)
    square, circle = Class("Square", set()), Class("Circle", set())

    add_bal_method(author, "is_full", BooleanType, "return false;")
    add_bal_method(author, "total", IntegerType, "return this.n;")
    add_bal_method(author, "itself", author, "return this;")
    add_bal_method(author, "role", role, "return Role::ADMIN;")
    add_bal_method(author, "nothing_at_all", None, "x = 1;")
    add_bal_method(author, "reserve", StringType, 'if (this.is_full()) { return "full"; } return "ok";')
    add_bal_method(author, "one_more", IntegerType, "x = this.total() + 1; return x;")
    add_bal_method(author, "own_name", StringType, "return this.itself().name;")
    add_bal_method(author, "admin", BooleanType, "return this.role() == Role::ADMIN;")
    add_bal_method(author, "after_nothing", IntegerType, "this.nothing_at_all(); return this.total();")
    add_bal_method(author, "factorial", IntegerType, "if (k < 2) { return 1; } return k * this.factorial(k - 1);",
                   [Parameter("k", IntegerType)])
    add_bal_method(author, "rename", None, 'this.name = "x";')
    add_bal_method(author, "first_tag", None, 'this.tags[0] = "x";')
    add_bal_method(author, "first_role", None, "this.roles[0] = Role::GUEST;")
    add_bal_method(author, "copy", IntegerType,
                   'a = new Author("copy", 1, Role[]{Role::GUEST}, str[]{"a", "b"}); return a.tags.size();')
    add_bal_method(author, "publish", None, "this.books.add(b);", [Parameter("b", book)])
    add_bal_method(author, "withdraw", None, "this.books.remove(b);", [Parameter("b", book)])
    add_bal_method(author, "replace", None, "this.books[0] = b;", [Parameter("b", book)])
    add_bal_method(author, "join", None, "this.clubs.add(c); this.clubs.add(c);", [Parameter("c", club)])
    add_bal_method(author, "leave", None, "this.clubs.remove(c);", [Parameter("c", club)])
    add_bal_method(author, "loud", StringType, "return this.books[0].shout();")
    add_bal_method(book, "retitle", None, "this.title = 'x';")
    add_bal_method(book, "shout", StringType, "return this.title + '!';")
    add_bal_method(book, "sign", StringType, "this.writer = a; return this.writer.name;", [Parameter("a", author)])
    add_bal_method(shape, "base", IntegerType, "return this.side;")
    add_bal_method(shape, "twice", IntegerType, "return this.base() * 2;")
    add_bal_method(shape, "itself", shape, "return this;")
    add_bal_method(shape, "grow", IntegerType, "this.side = this.side + 1; return this.itself().twice();")
    add_bal_method(author, "measure", IntegerType, "s.side = 9; return s.twice();", [Parameter("s", shape)])
    member = BinaryAssociation("member", {Property("members", author, multiplicity=MANY),
                                          Property("clubs", club, multiplicity=MANY)})
    membership = AssociationClass("Membership", {Property("since", IntegerType, is_optional=True)}, member)
    writes = BinaryAssociation("writes", {Property("writer", author, multiplicity=OPTIONAL),
                                          Property("books", book, multiplicity=MANY)})
    return DomainModel("Library", types={author, book, club, membership, shape, square, circle, role},
                       associations={member, writes},
                       generalizations={Generalization(shape, square), Generalization(shape, circle)})


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    folder = tmp_path_factory.mktemp("bal_backend")
    BackendGenerator(_model(), output_dir=str(folder), tests=True).generate()
    with booted(folder) as (client, _):
        yield client


def _post(app, path, **values):
    answer = app.post(f"/{path}/", json=values)
    assert answer.status_code == 200, answer.text
    return answer.json().get(path, answer.json())


@pytest.fixture
def author(app):
    return _post(app, "author", name="Ann", n=4, roles=["ADMIN"], tags=["p", "q"])["id"]


@pytest.fixture
def isbn(app, request):
    return _post(app, "book", isbn=request.node.name, title="Emma")["isbn"]


def _author(app, author):
    return app.get(f"/author/{author}/").json()["author"]


def _books(app, author):
    return [book["isbn"] for book in app.get(f"/author/{author}/books/").json()["books"]]


@pytest.mark.parametrize("method, params, result", [
    ("reserve", {}, "ok"), ("one_more", {}, "5"), ("own_name", {}, "Ann"), ("admin", {}, "True"),
    ("after_nothing", {}, "4"), ("factorial", {"k": 5}, "120"),
])
def test_a_method_gets_the_value_of_the_method_it_calls(app, author, method, params, result):
    """It got the answer of the route, a dict: always true, no number, without the attributes of the record."""
    assert call(app, "author", author, method, **params) == result


def test_a_called_method_answers_a_client_as_before(app, author):
    assert app.post(f"/author/{author}/methods/total/").json() == {
        "author_id": author, "method": "total", "status": "executed", "result": "4", "output": None}


def test_a_method_of_an_abstract_class_without_a_table_calls_another(app, author):
    """The database session was passed as the parameter that says which subclass is meant; without that, a record of
    another subclass with the same identifier stopped the call."""
    ids = {kind: _post(app, kind, side=side)["id"] for kind, side in (("square", 3), ("circle", 5))}
    assert ids["square"] == ids["circle"]

    def answer(path, **params):
        return app.post(path, json={"params": params}).json().get("result")

    shape = f"/shape/{ids['square']}/methods"
    assert [answer(f"{shape}/{method}/?type={kind}") for method in ("twice", "grow") for kind in ids] == [
        "6", "10", "8", "12"]
    assert answer(f"/author/{author}/methods/measure/", s={"id": ids["circle"], "type": "circle"}) == "18"
    assert [app.get(f"/{kind}/{ids[kind]}/").json()[kind]["side"] for kind in ids] == [4, 9]
    assert app.post(f"{shape}/twice/", json={"params": {}}).status_code == 409  # as before: which one is meant?


def test_a_field_is_written_beside_an_enumeration_with_several_values(app, author):
    call(app, "author", author, "rename")
    record = _author(app, author)
    assert (record["name"], record["roles"], record["tags"]) == ("x", ["ADMIN"], ["p", "q"])


def test_one_of_several_values_is_written(app, author):
    call(app, "author", author, "first_tag")
    call(app, "author", author, "first_role")
    record = _author(app, author)
    assert (record["roles"], record["tags"]) == (["GUEST"], ["x", "q"])


def test_new_takes_several_values(app, author):
    assert call(app, "author", author, "copy") == "2"
    created = next(record for record in app.get("/author/").json() if record["name"] == "copy")
    assert (created["roles"], created["tags"]) == (["GUEST"], ["a", "b"])


def test_records_are_linked_and_unlinked(app, author, isbn):
    """``add`` and ``remove`` changed a copy of the list and answered as if they had linked the record."""
    call(app, "author", author, "publish", b=isbn)
    assert _books(app, author) == [isbn]
    call(app, "author", author, "withdraw", b=isbn)
    assert _books(app, author) == []
    refused = app.post(f"/author/{author}/methods/withdraw/", json={"params": {"b": isbn}})
    assert refused.status_code == 400  # it is not there, as before


def test_links_with_an_association_class_keep_their_attributes(app, author):
    club, other = (_post(app, "club", label=label)["id"] for label in "ab")
    app.post(f"/author/{author}/clubs/{club}/", json={"since": 1999})
    call(app, "author", author, "join", c=other)
    links = app.get(f"/author/{author}/clubs/").json()["clubs_links"]
    assert {link["clubs_id"]: link["since"] for link in links} == {club: 1999, other: None}
    call(app, "author", author, "leave", c=club)
    assert [record["id"] for record in app.get(f"/author/{author}/clubs/").json()["clubs"]] == [other]


def test_a_record_is_known_by_its_own_key(app, author, isbn):
    """Every record was asked for its ``id``, which a class with another identifier has not."""
    call(app, "book", isbn, "retitle")
    assert call(app, "book", isbn, "shout") == "x!"
    assert call(app, "book", isbn, "sign", a=author) == "Ann"
    assert call(app, "author", author, "loud") == "x!"
    second = _post(app, "book", isbn=f"{isbn}-2", title="Second")["isbn"]
    call(app, "author", author, "replace", b=second)
    assert _books(app, author) == [second]


def test_a_class_with_an_accented_name_reads_and_writes_its_links(tmp_path):
    """The functions its methods call were only imported when their names had no accent."""
    team = Class("Équipe", {Property("name", StringType)})
    book = Class("Book", {Property("isbn", StringType, is_id=True)})
    add_bal_method(team, "publish", None, "this.books.add(b);", [Parameter("b", book)])
    add_bal_method(team, "how_many", IntegerType, "return this.books.size();")
    add_bal_method(team, "one_more", IntegerType, "return this.how_many() + 1;")
    writes = BinaryAssociation("writes", {Property("writer", team, multiplicity=OPTIONAL),
                                          Property("books", book, multiplicity=MANY)})
    BackendGenerator(DomainModel("Shop", types={team, book}, associations={writes}),
                     output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        writer = _post(client, "équipe", name="Zoë")["id"]
        _post(client, "book", isbn="b1")
        call(client, "équipe", writer, "publish", b="b1")
        assert call(client, "équipe", writer, "one_more") == "2"
