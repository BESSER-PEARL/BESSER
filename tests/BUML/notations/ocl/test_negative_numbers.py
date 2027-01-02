"""A constraint with a negative number is parsed and enforced.

The visitor named the unary minus node ``unary_-``, and a name may not hold a hyphen: every
constraint with a negative number was refused with "'unary_-' is invalid. Hyphens are not
allowed" and left out of the generated code.
"""

import pytest

from besser.BUML.metamodel.ocl.ocl import (
    DateLiteralExpression, IntegerLiteralExpression, OperationCallExpression, RealLiteralExpression,
)
from besser.BUML.metamodel.structural import Class, Constraint, DateType, DomainModel, FloatType, IntegerType, Property
from besser.BUML.notations.ocl import parse_ocl
from besser.BUML.notations.ocl.pretty_printer import pretty_print
from besser.BUML.notations.ocl.visitor import BOCLVisitorImpl
from besser.generators.pydantic_classes.ocl_utils import parse_ocl_constraint
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.generators.sql_alchemy.ocl_check_constraints import translate_constraint
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram


@pytest.fixture(scope="module")
def sensor_model():
    sensor = Class("Sensor", attributes={
        Property("temperature", FloatType), Property("offset", IntegerType), Property("checked", DateType),
    })
    return DomainModel("Sensors", types={sensor})


@pytest.mark.parametrize("literal, node_type, value", [
    ("-40", IntegerLiteralExpression, -40),
    ("-0.5", RealLiteralExpression, -0.5),
    ("-(40)", IntegerLiteralExpression, -40),
    ("-(-40)", IntegerLiteralExpression, 40),
])
def test_a_negated_number_is_a_literal(sensor_model, literal, node_type, value):
    operand = parse_ocl(f"context Sensor inv: self.temperature > {literal}", sensor_model).ast.arguments[2]

    assert isinstance(operand, node_type) and operand.value == value


def test_the_minus_of_an_expression_is_a_unary_operation(sensor_model):
    negated = parse_ocl("context Sensor inv: -self.offset < 40", sensor_model).ast.arguments[0]

    assert isinstance(negated, OperationCallExpression)
    # The Alloy translator and the B-OCL evaluator look for the ``unary_`` prefix.
    assert (negated.name, negated.operation, len(negated.arguments)) == ("unary_minus", "-", 1)


def test_a_date_in_the_past_keeps_its_number_of_days(sensor_model):
    limit = parse_ocl("context Sensor inv: self.checked > Date::today().addDays(-30)", sensor_model).ast.arguments[2]

    assert isinstance(limit, DateLiteralExpression)
    assert limit.value == "Date::today().addDays(-30)"


@pytest.mark.parametrize("body", [
    "self.temperature > -40",
    "self.temperature * -1 < 40",
    "-self.offset < 40",
    "self.offset - -5 > 0",
    "-(self.offset + 1) < 40",
    "-(-self.offset) < 40",
    "not self.offset < -1",
    "(-5).abs() > self.offset",
    "-self.offset.abs() < 1",
])
def test_the_printed_constraint_parses_to_the_same_text(sensor_model, body):
    """``--`` must not be printed either: it starts a comment in the editor's constraint box."""
    text = f"context Sensor inv: {body}"
    printed = pretty_print(parse_ocl(text, sensor_model))

    assert printed == text


def _constraint(model, body):
    sensor = model.get_class_by_name("Sensor")
    return Constraint("low", sensor, f"context Sensor inv low: {body}", "OCL")


def test_the_generators_enforce_a_negative_bound(sensor_model):
    rule = _constraint(sensor_model, "self.temperature > -40")

    parsed = parse_ocl_constraint(rule, sensor_model)
    assert (parsed["property"], parsed["python_operator"], parsed["value_repr"]) == ("temperature", ">", "-40")
    assert translate_constraint(rule, sensor_model, SQLAlchemyGenerator.TYPES) == \
        "_sa_column('temperature', Float_) > -40"


def _diagram(expression):
    return {"title": "Sensors", "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": [
        {"id": "c1", "type": "class", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
         "data": {"name": "Sensor", "methods": [], "attributes": [
             {"id": "a1", "name": "temperature", "attributeType": "float", "visibility": "public"}]}},
        {"id": "k1", "type": "ClassOCLConstraint", "position": {"x": 0, "y": 200}, "width": 200, "height": 80,
         "data": {"name": "", "expression": expression}},
    ], "edges": []}}


@pytest.mark.parametrize("body", ["self.temperature > -40", "self.temperature * -1 < 40"])
def test_the_editor_keeps_the_constraint(body):
    model = process_class_diagram(_diagram(f"context Sensor inv lo: {body}"))

    assert model.ocl_warnings == []
    assert [c.name for c in model.constraints] == ["lo"]


def test_the_visitor_of_the_evaluator_reads_the_same_literal(sensor_model):
    """``bocl`` evaluates with ``BOCLVisitorImpl``, which must agree with ``parse_ocl``."""
    from antlr4 import CommonTokenStream, InputStream
    from besser.BUML.notations.ocl.BOCLLexer import BOCLLexer
    from besser.BUML.notations.ocl.BOCLParser import BOCLParser

    text = "context Sensor inv: self.temperature > -40"
    tree = BOCLParser(CommonTokenStream(BOCLLexer(InputStream(text)))).oclFile()
    ast = BOCLVisitorImpl(sensor_model, None, sensor_model.get_class_by_name("Sensor")).visit(tree)

    assert ast.arguments[2].value == -40
