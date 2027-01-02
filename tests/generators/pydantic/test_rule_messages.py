"""What a generated application answers for a broken rule: words of the model, not cut or raw OCL."""
import pytest

from besser.BUML.metamodel.structural import (
    BooleanType, Class, Constraint, DomainModel, IntegerType, Property, StringType,
)
from besser.generators.django.django_generator import _rules_of
from besser.generators.pydantic_classes.ocl_utils import build_constraints_map


def _messages(*rules, **ranges):
    order = Class("Order", attributes={
        Property("total", IntegerType, **ranges), Property("vip", BooleanType), Property("email", StringType),
        Property("starts", IntegerType), Property("ends", IntegerType)})
    constraints = {Constraint(name, order, f"context Order inv {name}: {body}", "OCL", description=description)
                   for name, body, description in rules}
    model = DomainModel("Shop", types={order}, constraints=constraints)
    schema = build_constraints_map(model, include_model_level=True)["Order"]
    admin = _rules_of(model, set())["Order"]
    found = {rule["constraint_name"]: eval(rule["message_repr"]) for rule in schema}
    assert {rule["constraint_name"]: eval(rule["message_repr"]) for rule in admin} == found
    return found


@pytest.mark.parametrize("body, message", [
    ("self.total > 0", "total must be > 0"),
    ("0 < self.total", "total must be > 0"),
    ("not (self.total < 50)", "total must be >= 50"),
    ("not (50 >= self.total)", "total must be > 50"),
    ("self.total > 1 and 9 > self.total", "total must be > 1 and < 9"),
    ("self.vip", "vip must be yes"),
    ("not self.vip", "vip must be no"),
    ("self.vip = false", "vip must be no"),
    ("self.vip <> false", "vip must be yes"),
])
def test_a_comparison_is_said_as_one(body, message):
    assert _messages(("Order_inv_1_1", body, None)) == {"Order_inv_1_1": message}
    assert _messages(("author_name", body, None)) == {"author_name": message}


@pytest.mark.parametrize("body, named, unnamed", [
    ("self.email.matches('a+')", "Constraint 'my_rule' violated: email must match 'a+'",
     "Constraint violated: email must match 'a+'"),
    ("self.starts <= self.ends", "Constraint 'my_rule' violated: self.starts <= self.ends",
     "ends and starts do not go together"),
])
def test_any_other_rule_goes_by_its_name(body, named, unnamed):
    assert _messages(("my_rule", body, None)) == {"my_rule": named}
    assert _messages(("Order_inv_1_1", body, None)) == {"Order_inv_1_1": unnamed}


def test_the_description_of_a_rule_is_its_message():
    said = "The start must not be\n  after the end."
    assert _messages(("a", "self.starts <= self.ends", said), ("b", "self.total > 0", "Order something")) == {
        "a": "The start must not be after the end.", "b": "Order something"}


def test_a_description_two_rules_of_a_class_share_names_neither():
    assert _messages(("a", "self.total > 0", "Rules of an order"), ("b", "self.vip", "Rules of an order")) == {
        "a": "total must be > 0", "b": "vip must be yes"}


def test_a_value_range_keeps_the_text_of_its_comparison():
    assert _messages(min_value=1, max_value=5) == {"Order_total_range": "total must be >= 1 and <= 5"}
