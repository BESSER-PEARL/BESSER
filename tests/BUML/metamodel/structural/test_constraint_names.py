"""An OCL constraint with a misspelled attribute is reported, and the backend still imports.

A ``Constraint`` built in Python is not parsed when it is created. With ``self.pagez`` for
``self.pages`` the generated Pydantic module had a validator for a field that does not exist, so the
backend stopped at import. A rule that navigates
to another class (``self.shelf.width``) got the same validator.
"""

import importlib.util

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, IntegerType, Multiplicity, Property,
)
from besser.BUML.notations.ocl import BOCLSyntaxError, parse_ocl
from besser.generators.pydantic_classes import PydanticGenerator


def _library(*expressions):
    book = Class("Book", attributes={Property("pages", IntegerType), Property("year", IntegerType)})
    shelf = Class("Shelf", attributes={Property("width", IntegerType)})
    holds = BinaryAssociation("Holds", ends={
        Property("shelf", shelf), Property("books", book, multiplicity=Multiplicity(0, "*")),
    })
    return DomainModel("Library", types={book, shelf}, associations={holds}, constraints={
        Constraint(f"c{i}", book, expression, "OCL") for i, expression in enumerate(expressions)
    })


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


@pytest.mark.parametrize("body", [
    "self.books->union(self.books)->forAll(b | b.pages > 0)",
    "if self.width > 1 then self.books else self.books endif->forAll(b | b.pages > 0)",
])
def test_the_elements_of_a_computed_collection_have_a_type(body):
    """The parser did not infer the type of ``b`` here and refused the rule."""
    model = _library()
    assert parse_ocl(f"context Shelf inv: {body}", model)
    with pytest.raises(BOCLSyntaxError, match="Property 'nope' not found") as error:
        parse_ocl(f"context Shelf inv: {body.replace('b.pages', 'b.nope')}", model)
    assert error.value.missing_element == "Book.nope"
