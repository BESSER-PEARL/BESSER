"""Only the required links that have to wait may be added later (``structural_utils.get_deferred_ends``).

Circles of required links can overlap: one link that is in two of them breaks both. The rule used to break them one
after the other, so a second link could wait for nothing, depending on the names of the associations.
"""
import itertools
import random

import pytest

from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY, BinaryAssociation, Class, DomainModel, Multiplicity, Property, StringType,
)
from besser.generators.structural_utils import (
    end_key, get_deferred_ends, get_deferred_fk_associations, get_demanded_ends,
)

MANY = UNLIMITED_MAX_MULTIPLICITY


def _model(names, links, abstract=()):
    """``links`` are ``(association, (role, class, min, max), (role, class, min, max))``."""
    classes = {name: Class(name, attributes={Property("label", StringType)}, is_abstract=name in abstract)
               for name in names}
    return DomainModel("M", types=set(classes.values()), associations={
        BinaryAssociation(name, ends={Property(role, classes[cls], multiplicity=Multiplicity(low, high))
                                      for role, cls, low, high in ends})
        for name, *ends in links})


@pytest.mark.parametrize("names", ["".join(names) for names in itertools.permutations("abcd")])
def test_one_link_in_two_circles_breaks_both_whatever_the_associations_are_called(names):
    """A team needs a lead, a lead a site and a team, a site a team."""
    model = _model(["Team", "Lead", "Site"], [
        (names[0], ("teams", "Team", 0, MANY), ("lead", "Lead", 1, 1)),
        (names[1], ("leads", "Lead", 0, MANY), ("site", "Site", 1, 1)),
        (names[2], ("sites", "Site", 0, MANY), ("home_team", "Team", 1, 1)),
        (names[3], ("reports", "Lead", 0, MANY), ("team", "Team", 1, 1)),
    ])

    assert get_deferred_ends(model) == {(names[0], "Lead", "lead")}


def _first_records(needs, waiting):
    """The classes that get a record, starting from an empty database."""
    entered = set()
    while True:
        more = {cls for cls, ends in needs.items()
                if cls not in entered and all(key in waiting or target in entered for target, key in ends)}
        if not more:
            return entered
        entered |= more


def _asked_for(model):
    """Class -> the ``(class, end)`` its records would have to name if no link could wait: a foreign key, and an end
    of a many-to-many. The many side of a one-to-many is never asked for."""
    deferred, demanded = get_deferred_ends(model), get_demanded_ends(model)
    needs = {cls.name: [] for cls in model.get_classes()}
    for association in model.associations:
        for end in association.ends:
            near = end.opposite_end()
            asked = near.multiplicity.max > 1 or end.multiplicity.max == 1
            assert end_key(end) not in demanded & deferred
            if end_key(end) in demanded or asked and end_key(end) in deferred:
                needs[near.type.name].append((end.type.name, end_key(end)))
    return needs


def _random_model(seed):
    chance = random.Random(seed)
    names = chance.sample(["Ant", "Bee", "Cat", "Dog", "Eel", "Fox", "Gnu", "Hen"], chance.randint(2, 5))
    shapes = [((0, MANY), (1, 1)), ((0, MANY), (1, 1)), ((1, MANY), (1, MANY)), ((1, 1), (1, MANY)), ((1, 1), (1, 1))]
    pairs = [chance.sample(names, 2) for _ in range(chance.randint(len(names), 2 * len(names)))]
    links = []
    for number, (one, other) in enumerate(pairs):
        near, far = chance.choice(shapes)
        links.append((f"{chance.choice('abcxyz')}_{number}", (f"near_{number}", one, *near),
                      (f"far_{number}", other, *far)))
    return _model(names, links)


def test_as_few_links_as_possible_wait_and_every_class_gets_its_first_record():
    overlapping = 0
    for seed in range(400):
        model = _random_model(seed)
        needs = _asked_for(model)
        keys = sorted(key for ends in needs.values() for _, key in ends)
        waiting = get_deferred_ends(model).intersection(keys)

        assert _first_records(needs, waiting) == set(needs), seed
        for fewer in itertools.combinations(keys, max(len(waiting) - 1, 0)):
            assert not waiting or _first_records(needs, fewer) != set(needs), (seed, sorted(waiting), fewer)
        overlapping += len(waiting) > 1
    assert overlapping > 100  # The models do have circles that can overlap


def test_two_tables_that_need_each_other_can_be_created_also_when_one_holds_no_records():
    """No class says what a vehicle is, so nobody enters one; its table still points at the other."""
    model = _model(["Vehicle", "Garage"], [
        ("parks", ("vehicles", "Vehicle", 0, MANY), ("garage", "Garage", 1, 1)),
        ("shows", ("garages", "Garage", 0, MANY), ("model", "Vehicle", 1, 1)),
    ], abstract=["Vehicle"])

    assert get_deferred_fk_associations(model) == {"shows"}


def test_many_classes_that_all_need_each_other_do_not_hold_up_a_generation():
    names = [f"C{number:02}" for number in range(14)]
    model = _model(names, [
        (f"{one}_{other}", (f"of_{one}_{other}", one, 0, MANY), (f"to_{one}_{other}", other, 1, 1))
        for one, other in itertools.permutations(names, 2)])

    # Of each two classes that need each other, one waits
    assert len(get_deferred_ends(model)) == 14 * 13 / 2
