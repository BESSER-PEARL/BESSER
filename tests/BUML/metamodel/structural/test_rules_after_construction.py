"""``validate()`` checks again what construction enforces, for elements changed afterwards.

Renaming ``pages`` to ``title`` next to another ``title`` was valid, with a warning that the two
"differ only in case", and the generated class declared ``title`` twice. Two identifiers and an
attribute multiplicity of 5..2 gave no message.
"""

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Enumeration, EnumerationLiteral, IntegerType, Method, Multiplicity,
    Property, StringType,
)


@pytest.fixture
def model():
    book = Class("Book", id="book", attributes={
        Property("title", StringType, id="title"), Property("pages", IntegerType, id="pages"),
        Property("tags", StringType, multiplicity=Multiplicity(0, 2), id="tags"),
    }, methods={Method("open"), Method("close")})
    author = Class("Author")
    kind = Enumeration("Kind", literals={EnumerationLiteral("NOVEL"), EnumerationLiteral("ESSAY")})
    links = {
        BinaryAssociation(name, ends={Property(f"{name}_author", author), Property(f"{name}_book", book)})
        for name in ("writes", "reads")
    }
    return DomainModel("Library", types={book, author, kind}, associations=links)


def _result(model):
    return model.validate(raise_exception=False)


def _named(elements, name):
    return next(element for element in elements if element.name == name)


def test_the_model_is_valid_before_the_change(model):
    assert not _result(model)["errors"]


def test_a_renamed_attribute(model):
    book = model.get_class_by_name("Book")
    _named(book.attributes, "pages").name = "title"

    result = _result(model)

    assert result["errors"] == ["Class 'Book' has more than one attribute named 'title'. Rename all but one."]
    assert set(result["errors"][0].element_ids) == {"title", "pages", "book"}
    assert not [w for w in result["warnings"] if "only in case" in w]


def test_a_renamed_class(model):
    model.get_class_by_name("Book").name = "Author"

    result = _result(model)

    assert "Domain model 'Library' has more than one type named 'Author'. Rename all but one." in result["errors"]
    assert not [w for w in result["warnings"] if "only in case" in w]


def test_a_renamed_method_literal_and_association(model):
    _named(model.get_class_by_name("Book").methods, "close").name = "open"
    _named(model.get_type_by_name("Kind").literals, "ESSAY").name = "NOVEL"
    _named(model.associations, "reads").name = "writes"

    assert sorted(_result(model)["errors"]) == [
        "Class 'Book' has more than one method named 'open'. Rename all but one.",
        "Domain model 'Library' has more than one association named 'writes'. Rename all but one.",
        "Enumeration 'Kind' has more than one literal named 'NOVEL'. Rename all but one.",
    ]


def test_a_second_identifier(model):
    attributes = model.get_class_by_name("Book").attributes
    _named(attributes, "pages").is_id = True
    assert not _result(model)["errors"]

    _named(attributes, "title").is_id = True

    assert _result(model)["errors"] == ["Class 'Book' has more than one attribute marked as 'id': 'pages', 'title'. Keep one."]


def test_the_multiplicity_of_an_attribute(model):
    _named(model.get_class_by_name("Book").attributes, "tags").multiplicity.min = 5

    assert _result(model)["errors"] == [
        "Class 'Book', attribute 'tags': min multiplicity (5) cannot exceed max (2).",
    ]


def test_names_that_differ_in_case_are_still_a_warning(model):
    _named(model.get_class_by_name("Book").attributes, "pages").name = "Title"

    result = _result(model)

    assert not result["errors"]
    assert [w for w in result["warnings"] if "Attribute names differ only in case: 'Title', 'title'" in w]
