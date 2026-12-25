"""``validate()`` on a model whose parts disagree after an edit, and the order of its findings."""
import copy
import inspect
import json
import os
import subprocess
import sys
import textwrap
from datetime import date

import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, BooleanType, Class, DateTimeType, DateType, DomainModel, Enumeration,
    EnumerationLiteral, FloatType, Generalization, IntegerType, Method, Multiplicity, Parameter, Property,
    StringType, TimeType,
)


def _end(name, cls, low=0, high="*"):
    return Property(name=name, type=cls, multiplicity=Multiplicity(low, high))


def _model():
    order = Class(name="Order", attributes={Property(name="number", type=IntegerType)})
    product = Class(name="Product", attributes={Property(name="title", type=StringType)})
    tag = Class(name="Tag", attributes={Property(name="label", type=StringType)})
    bought = BinaryAssociation(name="bought", ends={_end("orders", order), _end("products", product)})
    line = AssociationClass(name="Line", attributes={Property(name="quantity", type=IntegerType)}, association=bought)
    return DomainModel(name="Shop", types={order, product, tag, line}, associations={bought})


def _warnings(model, start):
    result = model.validate(raise_exception=False)
    assert result["errors"] == []
    return [warning for warning in result["warnings"] if warning.startswith(start)]


def _errors(model, start):
    return [error for error in model.validate(raise_exception=False)["errors"] if error.startswith(start)]


def test_the_model_has_no_finding_before_the_edit():
    assert _model().validate(raise_exception=False) == {"success": True, "errors": [], "warnings": []}


def test_an_association_that_was_never_added_to_the_model():
    model = _model()
    BinaryAssociation(name="labels", ends={
        _end("tags", model.get_class_by_name("Tag")), _end("tagged", model.get_class_by_name("Product"))})
    found = _errors(model, "Association outside the model")
    assert len(found) == 1
    assert "association 'labels' links 'Product' and 'Tag' but is not in the domain model 'Shop'" in found[0]
    assert "Add it with add_association()" in found[0]


def test_a_generalization_that_was_never_added_to_the_model():
    model = _model()
    Generalization(general=model.get_class_by_name("Product"), specific=model.get_class_by_name("Tag"))
    found = _errors(model, "Generalization outside the model")
    assert len(found) == 1 and "'Tag' specializes 'Product'" in found[0]
    assert found[0].endswith("Add it with add_generalization(), and 'Product' with add_type() if the model "
                             "does not hold it.")


def test_an_association_class_whose_association_was_removed():
    model = _model()
    model.remove_association(next(iter(model.associations)))
    found = _errors(model, "Association class without its association")
    assert len(found) == 1 and "'Line' is built on association 'bought'" in found[0]
    assert found[0].endswith("Add the association back with add_association(), or remove 'Line'.")


def test_one_class_copied_into_the_model_keeps_links_the_model_does_not_hold():
    model = _model()
    twin = copy.deepcopy(model.get_class_by_name("Order"))
    twin.name = "OrderCopy"
    model.add_type(twin)
    found = _errors(model, "Association outside the model")
    assert len(found) == 1 and "association 'bought' links 'OrderCopy'" in found[0]


@pytest.mark.parametrize("method, what", [
    (Method(name="ship", parameters=[Parameter(name="to", type=Class(name="Address"))]), "parameter 'to'"),
    (Method(name="state", type=Enumeration(name="State", literals={EnumerationLiteral(name="OPEN")})), "result"),
])
def test_a_method_typed_by_an_element_outside_the_model(method, what):
    model = _model()
    model.get_class_by_name("Order").add_method(method)
    found = _warnings(model, "Method type outside the model")
    assert len(found) == 1 and f"the {what} of method '{method.name}' of class 'Order'" in found[0]


def test_a_method_typed_by_a_name_that_is_no_type_of_the_model():
    """``Parameter("p", "Money")`` keeps the name as text; the generators then fail on ``'str'.name``."""
    model = _model()
    model.get_class_by_name("Order").add_method(
        Method(name="pay", parameters=[Parameter(name="amount", type="Money")], type="Receipt"))
    found = _warnings(model, "Method type outside the model")
    assert len(found) == 2
    assert "the parameter 'amount' of method 'pay' of class 'Order' has type 'Money'" in found[0]
    assert "the result of method 'pay' of class 'Order' has type 'Receipt'" in found[1]


def test_a_removed_association_that_a_later_edit_puts_back_on_its_classes():
    """``remove_association`` takes the link off its classes; moving one of its ends afterwards puts it back."""
    model = _model()
    tagged = BinaryAssociation(name="tagged", ends={
        _end("tags", model.get_class_by_name("Tag")), _end("orders", model.get_class_by_name("Order"))})
    model.add_association(tagged)
    model.remove_association(tagged)
    assert _errors(model, "Association outside the model") == []
    next(end for end in tagged.ends if end.name == "orders").type = model.get_class_by_name("Product")
    found = _errors(model, "Association outside the model")
    assert len(found) == 1 and "association 'tagged' links 'Product' and 'Tag'" in found[0]


def test_the_links_of_a_hidden_class_are_not_outside_the_model():
    model = _model()
    hidden, product = Class(name="..."), model.get_class_by_name("Product")
    model.add_type(hidden)
    model.add_association(BinaryAssociation(name="more", ends={_end("rest", hidden), _end("shown", product)}))
    model.add_generalization(Generalization(general=hidden, specific=product))
    assert model.validate(raise_exception=False)["errors"] == []


def test_a_method_typed_by_a_hidden_class_is_not_reported():
    """The editor's "..." class is left out of validation; a method that names it is no finding."""
    model = _model()
    hidden = Class(name="...")
    model.add_type(hidden)
    model.get_class_by_name("Order").add_method(Method(name="peek", parameters=[Parameter(name="at", type=hidden)]))
    assert _warnings(model, "Method type outside the model") == []


def test_the_elements_of_a_duplicate_name_come_in_the_order_of_their_ids():
    model = _model()
    first, second = Property(name="code", type=StringType), Property(name="label", type=StringType)
    tag = model.get_class_by_name("Tag")
    tag.add_attribute(first)
    first.id, second.id, tag.id = "b", "a", "tag"
    for attribute in tag.attributes:
        if attribute.name == "label" and attribute is not second:
            attribute.name = "code"
            attribute.id = "a"
    [error] = model.validate(raise_exception=False)["errors"]
    assert error.element_ids == ("a", "b", "tag")


def test_a_method_typed_by_elements_of_the_model_is_fine():
    model = _model()
    product = model.get_class_by_name("Product")
    model.get_class_by_name("Order").add_method(
        Method(name="add", parameters=[Parameter(name="item", type=product)], type=IntegerType))
    assert model.validate(raise_exception=False)["warnings"] == []


def test_an_enumeration_default_error_carries_the_attribute():
    model = _model()
    state = Enumeration(name="State", literals={EnumerationLiteral(name="OPEN")})
    attribute = Property(name="state", type=state, default_value="CLOSED")
    attribute.id = "attribute-1"
    model.get_class_by_name("Order").add_attribute(attribute)
    model.add_type(state)
    errors = model.validate(raise_exception=False)["errors"]
    assert len(errors) == 1 and errors[0].element_ids == ("attribute-1",)
    assert errors[0].endswith("Use one of them, or add the literal.")


def test_validate_runs_every_check_it_defines():
    """A check that is defined and not in the table of ``validate()`` reports nothing, and nobody notices."""
    table = inspect.getsource(DomainModel.validate)
    checks = [name for name in vars(DomainModel) if name.startswith("_validate_")]
    assert len(checks) > 30
    assert [name for name in checks if f"self.{name}," not in table] == []


ORDER_SCRIPT = textwrap.dedent('''
    import json
    from besser.BUML.metamodel.structural import (
        BinaryAssociation, Class, Constraint, DomainModel, Generalization, Multiplicity, Property)

    classes = [Class(name=f"C{i}") for i in range(12)]
    def link(name, a, b):
        return BinaryAssociation(name=name, ends={
            Property(name=f"{name}_a", type=a, multiplicity=Multiplicity(0, 1)),
            Property(name=f"{name}_b", type=b, multiplicity=Multiplicity(0, "*"))})
    associations = {link(f"l{i}_{n}", classes[i], classes[i + 1]) for i in range(11) for n in (1, 2)}
    generalizations = {Generalization(general=classes[0], specific=cls) for cls in classes[6:]}
    constraints = {Constraint(name=f"rule{i}", context=cls, expression="true", language="OCL")
                   for i, cls in enumerate(classes)}
    # Classes left out of the model: every relationship and constraint on them is an error.
    model = DomainModel(name="M", types=set(classes[:3]), associations=associations,
                        generalizations=generalizations, constraints=constraints)
    result = model.validate(raise_exception=False)
    print(json.dumps([result["errors"], result["warnings"]]))
''')


def _findings(seed):
    env = {**os.environ, "PYTHONHASHSEED": seed}
    return json.loads(subprocess.run([sys.executable, "-c", ORDER_SCRIPT], env=env, check=True,
                                     capture_output=True, text=True).stdout)


def test_findings_come_in_the_same_order_whatever_the_order_of_the_sets():
    first = _findings("1")
    assert len(first[0]) > 30 and len(first[1]) > 5
    assert [_findings(seed) for seed in ("2", "3", "4")] == [first] * 3


@pytest.mark.parametrize("type_, default, wrong", [
    (IntegerType, "12", None), (IntegerType, 12, None), (IntegerType, " 7 ", None), (IntegerType, "", None),
    (IntegerType, "0.0", "'0.0'"), (IntegerType, "none", "'none'"),
    (FloatType, "1e3", None), (FloatType, 2, None), (FloatType, "abc", "'abc'"), (FloatType, float("nan"), "nan"),
    (BooleanType, True, None), (BooleanType, "Yes", None), (BooleanType, "0", None), (BooleanType, "maybe", "'maybe'"),
    (StringType, "anything", None),
    (DateType, "2026-01-31", None), (DateType, date(2026, 1, 31), None), (DateType, "tomorrow", "'tomorrow'"),
    (DateTimeType, "2026-01-31T08:30", None), (DateTimeType, "now", "'now'"),
    (TimeType, "08:30", None), (TimeType, "noon", "'noon'"),
])
def test_a_default_that_is_no_value_of_its_type(type_, default, wrong):
    model = _model()
    model.get_class_by_name("Tag").add_attribute(Property(name="rank", type=type_, default_value=default))
    found = _warnings(model, "Default that is no value of its type")
    if wrong is None:
        assert found == []
    else:
        assert len(found) == 1 and f"attribute 'rank' of class 'Tag' has the default {wrong}" in found[0]


def test_each_of_several_default_values_is_checked():
    model = _model()
    model.get_class_by_name("Tag").add_attribute(Property(
        name="ranks", type=IntegerType, default_value="1, 2, x", multiplicity=Multiplicity(0, "*")))
    assert len(_warnings(model, "Default that is no value of its type")) == 1
