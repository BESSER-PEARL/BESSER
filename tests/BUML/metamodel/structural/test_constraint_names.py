"""An OCL constraint with a misspelled attribute is reported, and the backend still imports.

A ``Constraint`` built in Python is not parsed when it is created. With ``self.pagez`` for
``self.pages`` it passed ``validate()`` without a message, and the generated Pydantic module had a
validator for a field that does not exist, so the backend stopped at import. A rule that navigates
to another class (``self.shelf.width``) got the same validator.
"""

import importlib.util

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, BooleanType, Class, Constraint, DomainModel, IntegerType, Method, Multiplicity, Parameter,
    Property,
)
from besser.BUML.notations.ocl import BOCLSyntaxError, parse_ocl
from besser.generators.pydantic_classes import PydanticGenerator


def _library(*expressions, method_pre=None):
    book = Class("Book", attributes={Property("pages", IntegerType), Property("year", IntegerType)})
    shelf = Class("Shelf", attributes={Property("width", IntegerType)})
    holds = BinaryAssociation("Holds", ends={
        Property("shelf", shelf), Property("books", book, multiplicity=Multiplicity(0, "*")),
    })
    if method_pre:
        book.add_method(Method("follows", parameters=[Parameter("other", book)],
                               pre=[Constraint("ordered", book, method_pre, "OCL")]))
    return DomainModel("Library", types={book, shelf}, associations={holds}, constraints={
        Constraint(f"c{i}", book, expression, "OCL") for i, expression in enumerate(expressions)
    })


def _constraint_warnings(model):
    return [w for w in model.validate()["warnings"] if "cannot be enforced" in w]


def test_validate_names_the_constraint_and_the_unknown_attribute():
    [warning] = _constraint_warnings(_library("context Book inv c0: self.pagez > 0"))

    assert "'c0'" in warning and "'Book'" in warning and "'pagez'" in warning


def test_a_constraint_without_a_header_is_checked_too():
    [warning] = _constraint_warnings(_library("self.pagez > 0"))

    assert "'pagez'" in warning


def test_a_precondition_on_a_parameter_is_not_reported():
    """The parser does not know the type of ``other``, so its attributes cannot be checked."""
    model = _library(method_pre="context Book::follows(other: Book) pre: other.shelf.width > 0")

    assert not _constraint_warnings(model)


def test_a_constraint_that_resolves_is_not_reported():
    model = _library("context Book inv: self.pages > 0 and self.shelf.width > 0", "self.pages > -1")
    assert not _constraint_warnings(model)

    parsed = parse_ocl("context Book inv: self.pages > 0", model)
    model.add_constraint(parsed)
    assert not _constraint_warnings(model)


@pytest.mark.parametrize("body, reason", [
    ("self.pagez > 0", "'Book' has no attribute or association end 'pagez'"),
    ("self.pagez > 0 and self.pagez < 9", "'Book' has no attribute or association end 'pagez'"),
    ("self.pagez > self.pages", "'Book' has no attribute or association end 'pagez'"),
    ("self.shelf.width > 3", "not transpilable"),
])
def test_the_pydantic_module_imports_and_says_the_rule_is_not_enforced(tmp_path, body, reason):
    PydanticGenerator(model=_library(f"context Book inv c0: {body}"), backend=True, output_dir=str(tmp_path)).generate()
    path = tmp_path / "pydantic_classes.py"

    spec = importlib.util.spec_from_file_location("generated_pydantic_classes", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))

    source = path.read_text(encoding="utf-8")
    assert "OCL constraint 'c0' is NOT enforced in this file" in source
    assert reason in source


def test_a_rule_on_existing_attributes_is_still_enforced(tmp_path):
    PydanticGenerator(model=_library("context Book inv c0: self.pages > 0"), backend=True,
                      output_dir=str(tmp_path)).generate()

    assert "if not (v > 0)" in (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("text", [
    "active",
    "context Book inv: (active)",
    "context Book inv: null",
    "context Book inv a: active inv b: self.pages > 0",
])
def test_a_rule_that_is_a_bare_attribute_or_null_does_not_stop_validation(text):
    """The parser gave no expression node for these, and the ``TypeError`` came out of ``validate()``."""
    model = _library(text)
    model.get_class_by_name("Book").add_attribute(Property("active", BooleanType))

    result = model.validate(raise_exception=False)

    assert result["success"] and not result["warnings"]


@pytest.mark.parametrize("body", [
    "self.books->union(self.books)->forAll(b | b.pages > 0)",
    "if self.width > 1 then self.books else self.books endif->forAll(b | b.pages > 0)",
])
def test_a_property_of_an_unknown_type_is_not_reported_as_missing(body):
    """The parser does not infer the type of ``b`` here, and the warning said that ``Shelf`` has no ``pages``."""
    model = _library()
    model.add_constraint(Constraint("c", model.get_class_by_name("Shelf"), f"context Shelf inv: {body}", "OCL"))

    assert not _constraint_warnings(model)
    with pytest.raises(BOCLSyntaxError, match="the type of the expression it is navigated from is not known") as error:
        parse_ocl(f"context Shelf inv: {body}", model)
    assert error.value.missing_element is None
