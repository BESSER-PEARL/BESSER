"""Rejected relationship edits must leave the class graph usable."""

import pytest

from besser.BUML.metamodel.structural import BinaryAssociation, Class, Generalization, Property

pytestmark = pytest.mark.unit


def ends(source, target, role):
    return {Property("owner", source), Property(role, target)}


def link(source, target, role):
    return BinaryAssociation(source.name + role, ends(source, target, role))


def test_rejected_inheritance_does_not_leave_an_incomplete_relationship():
    parent, child = Class("Parent"), Class("Child")
    link(parent, Class("A"), "item")
    link(child, Class("B"), "item")
    with pytest.raises(ValueError, match="item"):
        Generalization(parent, child)
    assert not parent.generalizations
    assert not child.generalizations
    assert not parent.specializations()


def test_rejected_reparenting_preserves_both_sides():
    old, new, child = Class("Old"), Class("New"), Class("Child")
    relation = Generalization(old, child)
    link(new, Class("A"), "item")
    link(child, Class("B"), "item")
    with pytest.raises(ValueError, match="item"):
        relation.general = new
    assert relation.general is old
    assert child.parents() == {old}
    assert old.specializations() == {child}
    assert not new.generalizations


def test_reparenting_can_replace_a_role_inherited_only_from_the_old_parent():
    old, new, child = Class("Old"), Class("New"), Class("Child")
    link(old, Class("A"), "item")
    link(new, Class("B"), "item")
    relation = Generalization(old, child)
    relation.general = new
    assert not old.generalizations
    assert new.specializations() == {child}
    assert child.all_association_ends() == new.association_ends()


@pytest.mark.parametrize("endpoint", ["general", "specific"])
def test_self_inheritance_is_rejected_from_either_side(endpoint):
    parent, child = Class("Parent"), Class("Child")
    relation = Generalization(parent, child)
    with pytest.raises(ValueError, match="itself"):
        setattr(relation, endpoint, child if endpoint == "general" else parent)
    assert child.parents() == {parent}
    assert parent.specializations() == {child}


def test_rejected_end_replacement_preserves_old_links_and_owners():
    source, target, other = Class("Source"), Class("Target"), Class("Other")
    association = link(source, target, "item")
    occupied = link(source, Class("Existing"), "taken")
    old = association.ends.copy()
    proposed = ends(source, other, "taken")
    with pytest.raises(ValueError, match="taken"):
        association.ends = proposed
    assert association.ends == old
    assert source.associations == {association, occupied}
    assert target.associations == {association}
    assert not other.associations
    assert all(end.owner is association for end in old)
    assert all(end.owner is None for end in proposed)


def test_replacing_ends_releases_only_the_retired_properties():
    source, target, other = Class("Source"), Class("Target"), Class("Other")
    association = link(source, target, "item")
    retained = next(end for end in association.ends if end.type is source)
    retired = next(end for end in association.ends if end.type is target)
    replacement = Property("item", other)
    association.ends = {retained, replacement}
    assert retired.owner is None
    assert retained.owner is replacement.owner is association
    assert not target.associations
    assert source.associations == other.associations == {association}
