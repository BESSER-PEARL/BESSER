"""Every function of the BAL standard library answers in a generated backend.

The functions are ``async`` and were called without ``await``: ``this.books.size()`` returned a coroutine,
``size() > 0`` answered 500 and ``is_empty()`` was true for any library. The functions given to ``filter`` and
the like were not awaited either, so every element passed.
"""
import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, BooleanType, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import add_bal_method, call, create
from tests.generators.backend.generated_app import booted

LONG = "def long(b: Book) -> bool { return b.pages > 150; }\n"
PAGES = "def pages(b: Book) -> any { return b.pages; }\n"
NUMBERS = "xs = int[]{1..4};\n"

# method: (type, body, answer for a library with books of 100, 200 and 200 pages)
METHODS = {
    "size": (IntegerType, "return this.books.size();", "3"),
    "size_kept": (IntegerType, "count = this.books.size(); return count + 1;", "4"),
    "size_compared": (BooleanType, "return this.books.size() > 0;", "True"),
    "is_empty": (IntegerType, "if (this.books.is_empty()) { return 1; } else { return 0; }", "0"),
    "add": (IntegerType, NUMBERS + "xs.add(9); return xs[4];", "9"),
    "remove": (IntegerType, NUMBERS + "xs.remove(1); return xs[0];", "2"),
    "contains": (BooleanType, NUMBERS + "return xs.contains(7);", "False"),
    "filter": (IntegerType, LONG + "return this.books.filter(long).size();", "2"),
    "loop_filter": (IntegerType, LONG + "s = 0; for (b in this.books.filter(long)) { s = s + b.pages; } return s;", "400"),
    "forall": (BooleanType, LONG + "return this.books.forall(long);", "False"),
    "exists": (BooleanType, LONG.replace("150", "900") + "return this.books.exists(long);", "False"),
    "one": (BooleanType, LONG + "return this.books.one(long);", "False"),
    "is_unique": (BooleanType, PAGES + "return this.books.is_unique(pages);", "False"),
    "map": (IntegerType, PAGES + "return this.books.map(pages).size();", "3"),
    "map_contains": (BooleanType, PAGES + "return this.books.map(pages).contains(200);", "True"),
    "reduce": (IntegerType, "def plus(a: int, b: int) -> int { return a + b; }\n" + NUMBERS
               + "return xs.reduce(plus, 0);", "10"),
}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    library, book = Class("Library", {Property("name", StringType)}), Class("Book", {Property("pages", IntegerType)})
    for name, (returns, body, _) in METHODS.items():
        add_bal_method(library, f"m_{name}", returns, body)
    model = DomainModel("Books", types={library, book}, associations={BinaryAssociation("shelf", {
        Property("library", library, multiplicity=Multiplicity(0, 1)),
        Property("books", book, multiplicity=Multiplicity(0, "*"))})})
    folder = tmp_path_factory.mktemp("bal_library")
    BackendGenerator(model, output_dir=str(folder), tests=True).generate()
    with booted(folder) as (client, _):
        library_id = create(client, "library", name="Central")
        for pages in (100, 200, 200):
            create(client, "book", pages=pages, library=library_id)
        yield client, library_id


@pytest.mark.parametrize("name", METHODS)
def test_a_library_function_answers(app, name):
    client, library_id = app
    assert call(client, "library", library_id, f"m_{name}") == METHODS[name][2]
