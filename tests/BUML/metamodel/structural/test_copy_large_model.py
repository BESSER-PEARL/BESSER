"""A large model can be copied, and so validated and generated when it has a ``"..."`` class.

``copy.deepcopy`` followed the associations from class to class and raised ``RecursionError`` at
about 100 linked classes. Validation and every generator copy a model that has a placeholder.
"""

import copy

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DomainModel, Generalization, IntegerType, Multiplicity, Property,
)
from besser.generators.python_classes import PythonGenerator

SIZE = 400


@pytest.fixture
def chain():
    """C0 - C1 - ... linked by associations, S0 <- S1 <- ... by generalizations, and one ``"..."`` class."""
    classes = [Class(f"C{i}", attributes={Property("n", IntegerType)}) for i in range(SIZE)]
    links = {
        BinaryAssociation(f"L{i}", ends={
            Property(f"next{i}", classes[i + 1]), Property(f"prev{i}", classes[i], multiplicity=Multiplicity(0, "*")),
        }) for i in range(SIZE - 1)
    }
    rule = Constraint("positive", classes[0], "context C0 inv positive: self.n > 0", "OCL")
    return DomainModel("Chain", types={*classes, Class("...")}, associations=links, constraints={rule})


def test_a_long_chain_with_a_placeholder_is_validated(chain):
    assert chain.validate()["success"]


def test_a_long_chain_with_a_placeholder_is_generated(chain, tmp_path):
    PythonGenerator(model=chain, output_dir=str(tmp_path)).generate()

    assert f"class C{SIZE - 1}" in (tmp_path / "classes.py").read_text(encoding="utf-8")


def test_the_copy_refers_to_its_own_elements_only(chain):
    memo = {}
    twin = copy.deepcopy(chain, memo)

    originals = {id(cls) for cls in chain.get_classes()}
    assert len(twin.types) == len(chain.types) and len(twin.associations) == SIZE - 1
    assert not originals & {id(cls) for cls in twin.get_classes()}
    for association in twin.associations:
        for end in association.ends:
            assert end.type in twin.get_classes() and end.owner is association
            assert association in end.type.associations
    [rule] = twin.constraints
    assert rule.context is twin.get_class_by_name("C0") is memo[id(chain.get_class_by_name("C0"))]


def test_a_deep_hierarchy_is_copied():
    classes = [Class(f"S{i}") for i in range(SIZE)]
    model = DomainModel("Deep", types=set(classes), generalizations={
        Generalization(general=classes[i], specific=classes[i + 1]) for i in range(SIZE - 1)
    })

    twin = copy.deepcopy(model)

    assert len(twin.get_class_by_name("S5").all_parents()) == 5
