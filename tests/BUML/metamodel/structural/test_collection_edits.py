"""Public collection operations should preserve ownership and validation rules."""

import pytest

from besser.BUML.metamodel.structural import (
    Class, DomainModel, IntegerType, Method, Package, Parameter, Property, StringType,
)

pytestmark = pytest.mark.unit


def test_default_multiplicity_belongs_to_one_property():
    first = Property("first", StringType)
    second = Property("second", StringType)
    first.multiplicity.min = 0
    assert first.is_optional
    assert not second.is_optional
    assert not Property("third", StringType).is_optional


def test_adding_a_second_identifier_does_not_move_it_from_another_class():
    other_id = Property("key", IntegerType, is_id=True)
    source = Class("Source", attributes={other_id})
    target = Class("Target", attributes={Property("id", IntegerType, is_id=True)})
    with pytest.raises(ValueError, match="more than one attribute"):
        target.add_attribute(other_id)
    assert other_id.owner is source
    assert source.attributes == {other_id}
    assert other_id not in target.attributes


def test_parameter_edits_keep_order_and_ownership():
    first = Parameter("first", StringType)
    second = Parameter("second", IntegerType)
    method = Method("run", parameters=[first])
    method.add_parameter(second)
    assert method.parameters == [first, second]
    assert first.owner is second.owner is method
    method.parameters = [second]
    assert first.owner is None
    assert second.owner is method


def test_invalid_parameter_list_does_not_take_ownership():
    existing = Parameter("arg", StringType)
    source = Method("source", parameters=[existing])
    target = Method("target")
    with pytest.raises(ValueError, match="duplicate names: arg"):
        target.parameters = [existing, Parameter("arg", IntegerType)]
    assert existing.owner is source
    assert not target.parameters


def test_duplicate_names_are_reported_in_stable_order():
    with pytest.raises(ValueError, match="duplicate names: Alpha, Zebra"):
        DomainModel("Example", types={Class(name) for name in ("Zebra", "Alpha", "Zebra", "Alpha")})


@pytest.mark.parametrize("field", ["types", "associations", "generalizations", "packages", "constraints"])
def test_failed_collection_assignment_preserves_model_elements(field):
    package = Package("Catalog", set())
    model = DomainModel("Example", packages={package})
    original = getattr(model, field)
    elements = model.elements.copy()
    with pytest.raises(TypeError, match="Expected"):
        setattr(model, field, {"wrong type"})
    assert getattr(model, field) is original
    assert model.elements == elements


def test_moving_a_live_attribute_set_does_not_mutate_it_during_iteration():
    attributes = {Property("key", IntegerType), Property("title", StringType)}
    source = Class("Source", attributes=attributes)
    target = Class("Target")
    target.attributes = source.attributes
    assert not source.attributes
    assert target.attributes == attributes
    assert all(attr.owner is target for attr in target.attributes)


def test_replacing_members_detaches_discarded_members_only():
    removed, kept = Property("removed", StringType), Property("kept", StringType)
    method = Method("run")
    cls = Class("Example", attributes={removed, kept}, methods={method})
    cls.attributes = {kept}
    cls.methods = None
    assert removed.owner is None
    assert method.owner is None
    assert kept.owner is cls


def test_moving_a_method_and_its_parameters_keeps_owners_consistent():
    first, second = Parameter("first", StringType), Parameter("second", IntegerType)
    method = Method("run", parameters=[first, second])
    source = Class("Source", methods={method})
    target = Class("Target")
    target.add_method(method)
    assert method.owner is target
    assert not source.methods
    replacement = Method("replacement")
    replacement.parameters = method.parameters
    assert not method.parameters
    assert replacement.parameters == [first, second]
    assert first.owner is second.owner is replacement


def test_rejected_transfers_preserve_previous_owners():
    param = Parameter("value", StringType)
    original = Method("run", parameters=[param])
    source = Class("Source", methods={original})
    other = Method("run", parameters=[Parameter("value", IntegerType)])
    target = Class("Target", methods={other})
    with pytest.raises(ValueError, match="same name"):
        target.add_method(original)
    with pytest.raises(ValueError, match="same name"):
        other.add_parameter(param)
    assert source.methods == {original} and original.owner is source
    assert original.parameters == [param] and param.owner is original
