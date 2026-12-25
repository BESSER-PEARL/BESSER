"""Every finding of ``validate()`` carries the id of an element, so that the editor can point at it."""
import pytest

from besser.BUML.metamodel.structural import (
    AssociationClass, BinaryAssociation, Class, Constraint, DomainModel, Enumeration, EnumerationLiteral,
    Generalization, IntegerType, Method, Multiplicity, Parameter, Property, StringType, ValidationIssue,
)


def _end(name, cls, low=0, high="*", **options):
    return Property(name=name, type=cls, multiplicity=Multiplicity(low, high), **options)


def _shop():
    state = Enumeration(name="State", literals={EnumerationLiteral(name="OPEN"), EnumerationLiteral(name="DONE")})
    party = Class(name="Party", attributes={Property(name="name", type=StringType)}, is_abstract=True)
    person = Class(name="Person", attributes={Property(name="age", type=IntegerType)})
    order = Class(name="Order", attributes={Property(name="number", type=IntegerType),
                                            Property(name="state", type=state)},
                  methods={Method(name="ship", parameters=[Parameter(name="fast", type=IntegerType)])})
    product = Class(name="Product", attributes={Property(name="title", type=StringType)})
    places = BinaryAssociation(name="places", ends={_end("customer", person, 1, 1), _end("orders", order)})
    holds = BinaryAssociation(name="holds", ends={_end("held", order), _end("products", product)})
    line = AssociationClass(name="Line", attributes={Property(name="quantity", type=IntegerType)}, association=holds)
    return DomainModel(name="Shop", types={state, party, person, order, product, line},
                       associations={places, holds}, generalizations={Generalization(party, person)},
                       constraints={Constraint(name="adult", context=person, expression="true", language="OCL")})


def _class(model, name):
    return model.get_class_by_name(name)


def _attribute(model, cls, name):
    return next(a for a in _class(model, cls).attributes if a.name == name)


def _association(model, name):
    return next(a for a in model.associations if a.name == name)


def _raw_multiplicity(model, low, high):
    multiplicity = next(iter(_association(model, "places").ends)).multiplicity
    multiplicity._Multiplicity__min, multiplicity._Multiplicity__max = low, high


EDITS = {
    "class removed, relationships left": lambda m: m.remove_type(_class(m, "Person")),
    "enumeration removed while in use": lambda m: m.remove_type(m.get_type_by_name("State")),
    "two classes of one name": lambda m: setattr(_class(m, "Product"), "name", "Order"),
    "two attributes of one name": lambda m: setattr(_attribute(m, "Order", "state"), "name", "number"),
    "two identifiers": lambda m: [setattr(a, "is_id", True) for a in _class(m, "Order").attributes],
    "attribute redeclared in a subclass": lambda m: setattr(_attribute(m, "Person", "age"), "name", "name"),
    "name that is no identifier": lambda m: setattr(_class(m, "Product"), "name", "2nd"),
    "model name with a quote": lambda m: setattr(m, "name", "it's"),
    "python keyword": lambda m: setattr(_attribute(m, "Product", "title"), "name", "from"),
    "names that differ in case": lambda m: setattr(_class(m, "Product"), "name", "order"),
    "attribute named like an end": lambda m: setattr(_attribute(m, "Order", "number"), "name", "customer"),
    "method named like an attribute": lambda m: _class(m, "Order").add_method(Method(name="number")),
    "default that is no literal": lambda m: setattr(_attribute(m, "Order", "state"), "default_value", "LOST"),
    "default that is no number": lambda m: setattr(_attribute(m, "Order", "number"), "default_value", "many"),
    "enumeration without literals": lambda m: setattr(m.get_type_by_name("State"), "literals", set()),
    "attribute typed by a class": lambda m: _class(m, "Order").add_attribute(
        Property(name="item", type=_class(m, "Product"))),
    "attribute with several values": lambda m: setattr(
        _attribute(m, "Product", "title"), "multiplicity", Multiplicity(0, "*")),
    "broken multiplicity": lambda m: _raw_multiplicity(m, 2, 1),
    "two associations of one pair": lambda m: m.add_association(BinaryAssociation(name="again", ends={
        _end("buyer", _class(m, "Person"), 0, 1), _end("bought", _class(m, "Order"))})),
    "links required both ways": lambda m: [setattr(end, "multiplicity", Multiplicity(1, "*"))
                                           for end in _association(m, "holds").ends],
    "association never added": lambda m: BinaryAssociation(name="likes", ends={
        _end("fans", _class(m, "Person")), _end("liked", _class(m, "Product"))}),
    "association of an association class removed": lambda m: m.remove_association(_association(m, "holds")),
    "method typed outside the model": lambda m: _class(m, "Order").add_method(
        Method(name="route", parameters=[Parameter(name="to", type=Class(name="Address"))])),
    "abstract class without concrete subclass": lambda m: setattr(_class(m, "Person"), "is_abstract", True),
    "class with nothing": lambda m: m.add_type(Class(name="Empty")),
    "id that is not the identifier": lambda m: _class(m, "Product").add_attribute(
        Property(name="id", type=StringType)),
}


def _give_ids(model):
    elements = [model, *model.types, *model.associations, *model.generalizations, *model.constraints]
    for cls in model.get_classes():
        elements += [*cls.attributes, *cls.methods]
    for enumeration in model.get_enumerations():
        elements += enumeration.literals
    for association in model.associations:
        elements += association.ends
    for number, element in enumerate(elements):
        element.id = f"element-{number}"


def test_the_model_has_no_finding_before_an_edit():
    assert _shop().validate(raise_exception=False) == {"success": True, "errors": [], "warnings": []}


@pytest.mark.parametrize("edit", EDITS.values(), ids=EDITS.keys())
def test_each_finding_carries_an_element_and_names_it(edit):
    model = _shop()
    edit(model)
    _give_ids(model)
    result = model.validate(raise_exception=False)
    findings = result["errors"] + result["warnings"]
    assert findings, "the edit is meant to give a finding"
    for finding in findings:
        assert isinstance(finding, ValidationIssue) and finding.element_ids, finding
        assert "'" in finding or "->" in finding, finding
