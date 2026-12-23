"""``validate()`` reports members of one name that meet through inheritance.

Two parents with an ``email`` attribute passed validation, and the generated Python and Java
declared ``email`` twice in one constructor.
"""

from besser.BUML.metamodel.structural import (
    Class, DomainModel, Generalization, IntegerType, Property, StringType,
)


def _model(classes, parents):
    """``parents``: {child: [parent, ...]}."""
    return DomainModel("M", types=set(classes), generalizations={
        Generalization(general=parent, specific=child) for child, group in parents.items() for parent in group
    })


def _errors(model):
    return model.validate(raise_exception=False)["errors"]


def test_two_parents_with_one_attribute_name():
    employee = Class("Employee", attributes={Property("email", StringType)})
    customer = Class("Customer", attributes={Property("email", StringType), Property("points", IntegerType)})
    both, manager = Class("StaffCustomer", id="both"), Class("Manager")

    [error] = _errors(_model([employee, customer, both, manager], {both: [employee, customer], manager: [both]}))

    assert error.startswith("Class 'StaffCustomer' inherits more than one attribute named 'email', "
                            "from 'Customer' and 'Employee'.")
    assert error.element_ids == ("both",)


def test_an_attribute_of_a_grandparent_counts():
    person = Class("Person", attributes={Property("email", StringType)})
    employee, both = Class("Employee"), Class("Both")
    customer = Class("Customer", attributes={Property("email", StringType)})

    [error] = _errors(_model([person, employee, customer, both], {employee: [person], both: [employee, customer]}))

    assert "'Both'" in error and "from 'Customer' and 'Person'" in error


def test_a_shared_ancestor_is_one_attribute():
    person = Class("Person", attributes={Property("email", StringType)})
    employee, customer, both = Class("Employee"), Class("Customer"), Class("Both")

    assert not _errors(_model([person, employee, customer, both],
                              {employee: [person], customer: [person], both: [employee, customer]}))
