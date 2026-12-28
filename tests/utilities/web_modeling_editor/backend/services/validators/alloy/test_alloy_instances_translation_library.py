"""Translation of Alloy instances (XML) of the library model into B-UML object models.

The instances in ``alloy_instances/library`` were generated from ``library_with_ocl_v2`` with
``AlloySolver.generate_object_models_to_files(scope=3, num_models=30)``: they are the solutions 0, 2 and 8.
Its invariants require every author to be 'cortazar', and to have written the three books of the scope.
"""
import datetime
from pathlib import Path

import pytest

from besser.utilities.web_modeling_editor.backend.services.validators.alloy import AlloySolver
from tests.generators.alloy.BUML_library_with_ocl_v2 import library_with_ocl_v2  # noqa: F401
from tests.utilities.web_modeling_editor.backend.services.validators.alloy.utils_alloy_solver import needs_alloy

# Creating an AlloySolver needs JAVA_HOME and BESSER_ALLOY_JAR
pytestmark = needs_alloy

INSTANCES_DIR = Path(__file__).parent / "alloy_instances" / "library"


@pytest.fixture
def object_models(library_with_ocl_v2, tmp_path):  # noqa: F811
    """The object models of the saved instances, converted with the specification they were generated from."""
    solver = AlloySolver(library_with_ocl_v2, output_dir=str(tmp_path))
    solver.generate_specification(scope=3)
    xml_files = [str(INSTANCES_DIR / f"instance_{i}.xml") for i in range(3)]
    return solver._instances_to_object_models(xml_files)


def test_one_object_model_per_instance(object_models):
    assert len(object_models) == 3
    assert object_models[0].name == "Object_Diagram_0"
    assert object_models[1].name == "Object_Diagram_1"
    assert object_models[2].name == "Object_Diagram_2"


def test_one_library_and_one_author(object_models):
    object_model = object_models[0]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 5
    assert len(object_model.links) == 6

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    library_0 = objects["Library_0"]
    book_0 = objects["Book_0"]
    book_1 = objects["Book_1"]
    book_2 = objects["Book_2"]
    author_0 = objects["Author_0"]
    assert library_0.classifier.name == "Library"
    assert book_0.classifier.name == "Book"
    assert book_1.classifier.name == "Book"
    assert book_2.classifier.name == "Book"
    assert author_0.classifier.name == "Author"

    # Library attributes
    assert len(library_0.slots) == 4
    assert library_0.name == "cortazar"
    assert library_0.web_page == "borges"
    assert library_0.address == "str0"
    assert library_0.telephone == "borges"

    # Book attributes
    assert len(book_0.slots) == 6
    assert book_0.title == "cortazar"
    assert book_0.pages == 11
    assert book_0.stock == 15
    assert book_0.price == 14
    assert book_0.release == datetime.date(2017, 4, 12)
    assert book_0.genre.name == "Thriller"

    assert len(book_1.slots) == 6
    assert book_1.title == "cortazar"
    assert book_1.pages == 15
    assert book_1.stock == 15
    assert book_1.price == 12
    assert book_1.release == datetime.date(2033, 12, 31)
    assert book_1.genre.name == "History"

    assert len(book_2.slots) == 6
    assert book_2.title == "str0"
    assert book_2.pages == 12
    assert book_2.stock == 14
    assert book_2.price == 14
    assert book_2.release == datetime.date(2017, 4, 12)
    assert book_2.genre.name == "Fantasy"

    # Author attributes
    assert len(author_0.slots) == 2
    assert author_0.name == "cortazar"
    assert author_0.birth == datetime.date(2033, 12, 31)

    # Library.books field
    assert len(library_0.books) == 3
    assert book_0 in library_0.books
    assert book_1 in library_0.books
    assert book_2 in library_0.books

    # Book.library field
    assert book_0.library == library_0
    assert book_1.library == library_0
    assert book_2.library == library_0

    # Author.books field
    assert len(author_0.books) == 3
    assert book_0 in author_0.books
    assert book_1 in author_0.books
    assert book_2 in author_0.books

    # Book.authors field
    assert book_0.authors == author_0
    assert book_1.authors == author_0
    assert book_2.authors == author_0


def test_three_libraries_with_a_book_in_two_of_them(object_models):
    object_model = object_models[1]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 7
    assert len(object_model.links) == 7

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    library_0 = objects["Library_0"]
    library_1 = objects["Library_1"]
    library_2 = objects["Library_2"]
    book_0 = objects["Book_0"]
    book_1 = objects["Book_1"]
    book_2 = objects["Book_2"]
    author_0 = objects["Author_0"]
    assert library_0.classifier.name == "Library"
    assert library_1.classifier.name == "Library"
    assert library_2.classifier.name == "Library"
    assert book_0.classifier.name == "Book"
    assert book_1.classifier.name == "Book"
    assert book_2.classifier.name == "Book"
    assert author_0.classifier.name == "Author"

    # Library attributes
    assert len(library_0.slots) == 4
    assert library_0.name == "str0"
    assert library_0.web_page == "cortazar"
    assert library_0.address == "str0"
    assert library_0.telephone == "cortazar"

    assert len(library_1.slots) == 4
    assert library_1.name == "borges"
    assert library_1.web_page == "borges"
    assert library_1.address == "str0"
    assert library_1.telephone == "borges"

    assert len(library_2.slots) == 4
    assert library_2.name == "str0"
    assert library_2.web_page == "str0"
    assert library_2.address == "str0"
    assert library_2.telephone == "str0"

    # Book attributes
    assert len(book_0.slots) == 6
    assert book_0.title == "borges"
    assert book_0.pages == 14
    assert book_0.stock == 12
    assert book_0.price == 14
    assert book_0.release == datetime.date(2037, 11, 17)
    assert book_0.genre.name == "Thriller"

    assert len(book_1.slots) == 6
    assert book_1.title == "str0"
    assert book_1.pages == 11
    assert book_1.stock == 0
    assert book_1.price == 15
    assert book_1.release == datetime.date(2037, 11, 17)
    assert book_1.genre.name == "Technology"

    assert len(book_2.slots) == 6
    assert book_2.title == "str0"
    assert book_2.pages == 11
    assert book_2.stock == 0
    assert book_2.price == 13
    assert book_2.release == datetime.date(2033, 12, 31)
    assert book_2.genre.name == "Romance"

    # Author attributes
    assert len(author_0.slots) == 2
    assert author_0.name == "cortazar"
    assert author_0.birth == datetime.date(2037, 11, 17)

    # Library.books field
    assert library_0.books == book_2
    assert library_1.books == book_2
    assert len(library_2.books) == 2
    assert book_0 in library_2.books
    assert book_1 in library_2.books

    # Book.library field
    assert book_0.library == library_2
    assert book_1.library == library_2
    assert len(book_2.library) == 2
    assert library_0 in book_2.library
    assert library_1 in book_2.library

    # Author.books field
    assert len(author_0.books) == 3
    assert book_0 in author_0.books
    assert book_1 in author_0.books
    assert book_2 in author_0.books

    # Book.authors field
    assert book_0.authors == author_0
    assert book_1.authors == author_0
    assert book_2.authors == author_0


def test_two_authors_of_the_same_books(object_models):
    object_model = object_models[2]
    validation = object_model.validate(raise_exception=False)
    assert validation["errors"] == []
    assert len(object_model.objects) == 6
    assert len(object_model.links) == 9

    # objects
    objects = {obj.name_: obj for obj in object_model.objects}
    library_0 = objects["Library_0"]
    book_0 = objects["Book_0"]
    book_1 = objects["Book_1"]
    book_2 = objects["Book_2"]
    author_0 = objects["Author_0"]
    author_1 = objects["Author_1"]
    assert library_0.classifier.name == "Library"
    assert book_0.classifier.name == "Book"
    assert book_1.classifier.name == "Book"
    assert book_2.classifier.name == "Book"
    assert author_0.classifier.name == "Author"
    assert author_1.classifier.name == "Author"

    # Library attributes
    assert len(library_0.slots) == 4
    assert library_0.name == "str0"
    assert library_0.web_page == "borges"
    assert library_0.address == "str0"
    assert library_0.telephone == "str0"

    # Book attributes
    assert len(book_0.slots) == 6
    assert book_0.title == "str0"
    assert book_0.pages == 14
    assert book_0.stock == 0
    assert book_0.price == 0
    assert book_0.release == datetime.date(2033, 12, 31)
    assert book_0.genre.name == "Thriller"

    assert len(book_1.slots) == 6
    assert book_1.title == "str0"
    assert book_1.pages == 11
    assert book_1.stock == 0
    assert book_1.price == 0
    assert book_1.release == datetime.date(2017, 4, 12)
    assert book_1.genre.name == "Thriller"

    assert len(book_2.slots) == 6
    assert book_2.title == "str0"
    assert book_2.pages == 12
    assert book_2.stock == 0
    assert book_2.price == 0
    assert book_2.release == datetime.date(2037, 11, 17)
    assert book_2.genre.name == "Technology"

    # Author attributes
    assert len(author_0.slots) == 2
    assert author_0.name == "cortazar"
    assert author_0.birth == datetime.date(2017, 4, 12)

    assert len(author_1.slots) == 2
    assert author_1.name == "cortazar"
    assert author_1.birth == datetime.date(2017, 4, 12)

    # Library.books field
    assert len(library_0.books) == 3
    assert book_0 in library_0.books
    assert book_1 in library_0.books
    assert book_2 in library_0.books

    # Book.library field
    assert book_0.library == library_0
    assert book_1.library == library_0
    assert book_2.library == library_0

    # Author.books field
    assert len(author_0.books) == 3
    assert book_0 in author_0.books
    assert book_1 in author_0.books
    assert book_2 in author_0.books
    assert len(author_1.books) == 3
    assert book_0 in author_1.books
    assert book_1 in author_1.books
    assert book_2 in author_1.books

    # Book.authors field
    assert len(book_0.authors) == 2
    assert author_0 in book_0.authors
    assert author_1 in book_0.authors
    assert len(book_1.authors) == 2
    assert author_0 in book_1.authors
    assert author_1 in book_1.authors
    assert len(book_2.authors) == 2
    assert author_0 in book_2.authors
    assert author_1 in book_2.authors
