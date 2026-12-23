"""A ``--`` comment is no part of the rule, for every reader of a constraint's text.

The lexer reads ``--`` as two minus signs. A comment of several words made a rule invalid in the
editor's validation, and since negative numbers are read, ``self.pages > 10 -- self.low`` was
parsed as ``10 - (-self.low)``.
"""

import pytest

from besser.BUML.metamodel.object import ObjectModel
from besser.BUML.metamodel.object.builder import ObjectBuilder
from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.BUML.notations.ocl import parse_ocl
from besser.generators.backend.ocl_invariants import collect_invariants
from besser.generators.pydantic_classes.ocl_utils import parse_ocl_constraint
from besser.utilities.web_modeling_editor.backend.services.validators.ocl_checker import check_ocl_constraint

COMMENTS = ["-- positive", "-- it's what the shop needs", "-- 5", "-- self.low", "-- self.missing", "--"]


def _library(rule):
    book = Class("Book", attributes={
        Property("pages", IntegerType), Property("low", IntegerType), Property("code", StringType)})
    shelf = Class("Shelf", attributes={Property("width", IntegerType)})
    holds = BinaryAssociation("Holds", ends={
        Property("shelf", shelf), Property("books", book, multiplicity=Multiplicity(0, "*"))})
    return DomainModel("Library", types={book, shelf}, associations={holds},
                       constraints={Constraint("rule", book, f"context Book inv rule: {rule}", "OCL")})


@pytest.mark.parametrize("comment", COMMENTS)
def test_the_parser_and_validation_skip_the_comment(comment):
    model = _library(f"self.pages > 10 {comment}")
    [constraint] = model.constraints

    assert parse_ocl(constraint.expression, model).expression == "self.pages > 10"
    assert not model.validate()["warnings"]


def test_a_double_minus_in_a_string_is_no_comment():
    model = _library("self.code <> 'a--b' -- it's a code")
    [constraint] = model.constraints

    assert parse_ocl(constraint.expression, model).expression == "self.code <> 'a--b'"


@pytest.mark.parametrize("comment", COMMENTS)
def test_the_generated_backend_enforces_the_rule_without_its_comment(comment):
    model = _library(f"self.pages > 10 {comment}")
    [constraint] = model.constraints
    parsed = parse_ocl_constraint(constraint, model)
    assert (parsed["property"], parsed["python_operator"], parsed["value_repr"]) == ("pages", ">", "10")

    [invariant] = collect_invariants(_library(f"self.shelf.width > 3 {comment}"))
    assert invariant["python"] == "_cmp(_nav(_nav(obj, 'shelf'), 'width'), '>', 3)"


@pytest.mark.parametrize("comment", COMMENTS)
@pytest.mark.parametrize("pages, holds", [(11, True), (9, False)])
def test_the_editor_checks_and_evaluates_the_rule_without_its_comment(comment, pages, holds):
    model = _library(f"self.pages > 10 {comment}")
    assert check_ocl_constraint(model)["success"]

    objects = ObjectModel("objects")
    objects.add_object(ObjectBuilder(model.get_class_by_name("Book")).name("b").attributes(pages=pages).build())
    result = check_ocl_constraint(model, objects)
    assert result["success"] is holds and not result["warnings"]
