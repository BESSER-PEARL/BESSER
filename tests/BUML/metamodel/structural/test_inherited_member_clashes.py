"""``validate()`` warns about members of one name that meet through inheritance.

Two parents with an ``email`` attribute passed validation, and the generated Python and Java
declared ``email`` twice in one constructor. A subclass attribute ``total`` with the name of an
inherited method passed too, and ``order.total()`` failed with "'float' object is not callable".
Both are warnings: Pydantic, JSON Schema and RDF generate correctly from these models.
"""
import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, FloatType, Generalization, IntegerType, Method, Property, StringType,
)


def _model(classes, parents):
    """``parents``: {child: [parent, ...]}."""
    return DomainModel("M", types=set(classes), generalizations={
        Generalization(general=parent, specific=child) for child, group in parents.items() for parent in group
    })


def _clashes(model):
    result = model.validate(raise_exception=False)
    assert not result["errors"]
    return [warning for warning in result["warnings"] if warning.startswith("Inherited ")]


def test_two_parents_with_one_attribute_name():
    employee = Class("Employee", attributes={Property("email", StringType)})
    customer = Class("Customer", attributes={Property("email", StringType), Property("points", IntegerType)})
    both, manager = Class("StaffCustomer", id="both"), Class("Manager")

    [warning] = _clashes(_model([employee, customer, both, manager], {both: [employee, customer], manager: [both]}))

    assert warning.startswith("Inherited attributes share a name: class 'StaffCustomer' inherits more than one "
                              "attribute named 'email', from 'Customer' and 'Employee'.")
    assert warning.element_ids == ("both",)


def test_an_attribute_of_a_grandparent_counts():
    person = Class("Person", attributes={Property("email", StringType)})
    employee, both = Class("Employee"), Class("Both")
    customer = Class("Customer", attributes={Property("email", StringType)})

    [warning] = _clashes(_model([person, employee, customer, both], {employee: [person], both: [employee, customer]}))

    assert "'Both'" in warning and "from 'Customer' and 'Person'" in warning


def test_a_shared_ancestor_is_one_attribute():
    person = Class("Person", attributes={Property("email", StringType)})
    employee, customer, both = Class("Employee"), Class("Customer"), Class("Both")

    assert not _clashes(_model([person, employee, customer, both],
                              {employee: [person], customer: [person], both: [employee, customer]}))


def test_an_attribute_with_the_name_of_an_inherited_method():
    order = Class("Order", methods={Method("total", type=FloatType)})
    online = Class("OnlineOrder", attributes={Property("total", FloatType, id="attr")}, id="online")
    express = Class("ExpressOrder")

    [warning] = _clashes(_model([order, online, express], {online: [order], express: [online]}))

    assert "class 'OnlineOrder'" in warning and "a method it inherits from 'Order'" in warning
    assert warning.element_ids == ("attr", "online")


def test_an_association_end_and_a_method_meet_in_both_directions():
    item = Class("Item")
    order = Class("Order", methods={Method("items")})
    online = Class("OnlineOrder")
    contains = BinaryAssociation("Contains", ends={Property("items", item), Property("order", online)})
    model = _model([item, order, online], {online: [order]})
    model.associations = {contains}
    [warning] = _clashes(model)
    assert "class 'OnlineOrder' has an attribute or association end 'items'" in warning

    item, base, special = Class("Item"), Class("Base"), Class("Special", methods={Method("items")})
    contains = BinaryAssociation("Contains", ends={Property("items", item), Property("base", base)})
    model = _model([item, base, special], {special: [base]})
    model.associations = {contains}
    [warning] = _clashes(model)
    assert "class 'Special' defines method 'items'" in warning


def test_a_method_of_one_parent_and_an_attribute_of_the_other():
    order, priced, both = (Class("Order", methods={Method("total")}),
                           Class("Priced", attributes={Property("total", FloatType)}), Class("Both"))

    [warning] = _clashes(_model([order, priced, both], {both: [order, priced]}))

    assert "class 'Both' inherits a method 'total' from 'Order'" in warning and "from 'Priced'" in warning


def test_overriding_a_method_is_allowed():
    order, online = Class("Order", methods={Method("total")}), Class("OnlineOrder", methods={Method("total")})

    assert not _clashes(_model([order, online], {online: [order]}))


@pytest.mark.parametrize("inherited", [False, True])
def test_a_method_with_the_name_of_an_attribute_the_class_has_is_an_error(inherited):
    base, order = Class("Base"), Class("Order", methods={Method("total")})
    (base if inherited else order).attributes = {Property("total", FloatType)}

    item = Class("Item")
    model = _model([base, order, item], {order: [base]})
    model.associations = {BinaryAssociation("Sums", ends={Property("total", item), Property("base", base)})}

    [error] = model.validate(raise_exception=False)["errors"]

    assert error.startswith("Class 'Order' defines method 'total' with the name of one of its attributes")
