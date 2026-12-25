"""BAL methods read and write float attributes and attributes with a multiplicity above 1."""
import contextlib

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, FloatType, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.bal_app import add_bal_method, call, create
from tests.generators.backend.generated_app import booted


@contextlib.contextmanager
def _library(folder, book_methods, shelf_methods=()):
    """A client of the backend whose Book and Shelf have these methods, each a (name, type, body)."""
    book = Class("Book", {Property("pages", IntegerType), Property("price", FloatType),
                          Property("tags", StringType, multiplicity=Multiplicity(0, "*"))})
    shelf = Class("Shelf", {Property("name", StringType)})
    for owner, methods in ((book, book_methods), (shelf, shelf_methods)):
        for method in methods:
            add_bal_method(owner, *method)
    model = DomainModel("Library", types={book, shelf}, associations={BinaryAssociation("holds", {
        Property("shelf", shelf, multiplicity=Multiplicity(0, 1)),
        Property("books", book, multiplicity=Multiplicity(0, "*"))})})
    BackendGenerator(model, output_dir=str(folder), tests=True).generate()
    with booted(folder) as (client, _):
        yield client


def test_the_remainder_of_a_float_is_saved_in_a_float_attribute(tmp_path):
    """The whole backend was refused: ``price * pages % 100`` was typed int."""
    wrap = ("wrap", FloatType, "this.price = this.price * this.pages % 100; return this.price;")
    with _library(tmp_path, [wrap]) as client:
        book = create(client, "book", pages=7, price=2.0)
        assert call(client, "book", book, "wrap") == "14.0"
        assert client.get(f"/book/{book}/").json()["book"]["price"] == 14.0


def test_an_attribute_with_several_values_has_the_type_the_backend_stores(tmp_path):
    """It is a list, like an association end, and a change inside the list is saved."""
    with _library(tmp_path, [
        ("label", StringType, 'this.tags = str[]{"x", "y"}; return this.tags[1];'),
        ("more", IntegerType, 'this.tags.add("z"); return this.tags.size();'),
    ], [
        ("first", IntegerType, "books = this.books; return books[0].pages;"),
        ("total", IntegerType, "s = 0; for (b in this.books) { s = s + b.pages; } return s;"),
    ]) as client:
        book = create(client, "book", pages=7, price=2.0)
        assert call(client, "book", book, "label") == "y"
        assert call(client, "book", book, "more") == "3"
        assert client.get(f"/book/{book}/").json()["book"]["tags"] == ["x", "y", "z"]
        shelf = create(client, "shelf", name="S", books=[book])
        assert call(client, "shelf", shelf, "first") == "7"
        assert call(client, "shelf", shelf, "total") == "7"
