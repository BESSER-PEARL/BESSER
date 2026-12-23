"""``ObjectModel.validate()`` checks what an object is an instance of.

An object of an abstract class, or with a value for an attribute of another class, was valid.
"""

from besser.BUML.metamodel.object import AttributeLink, DataValue, Object, ObjectModel
from besser.BUML.metamodel.structural import Class, Generalization, IntegerType, Property


def _errors(*objects):
    return ObjectModel("Objects", objects=set(objects)).validate(raise_exception=False)["errors"]


def _slot(attribute, value):
    return AttributeLink(attribute=attribute, value=DataValue(classifier=attribute.type, value=value))


def test_an_object_of_an_abstract_class():
    vehicle, car = Class("Vehicle", is_abstract=True), Class("Car")
    Generalization(general=vehicle, specific=car)

    assert not _errors(Object("mine", car))
    [error] = _errors(Object("mine", vehicle))
    assert "'mine'" in error and "abstract class 'Vehicle'" in error and "'Car'" in error


def test_a_slot_of_another_class():
    wheels, floors = Property("wheels", IntegerType), Property("floors", IntegerType)
    vehicle, car = Class("Vehicle", attributes={wheels}), Class("Car")
    Class("House", attributes={floors})
    Generalization(general=vehicle, specific=car)

    assert not _errors(Object("mine", car, slots=[_slot(wheels, 4)]))
    [error] = _errors(Object("mine", car, slots=[_slot(floors, 2)]))
    assert "'floors'" in error and "'Car'" in error
