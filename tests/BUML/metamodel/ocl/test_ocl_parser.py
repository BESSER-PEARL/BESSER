"""Evaluate every named OCL constraint against the two books in the library."""

import pytest
from bocl.OCLWrapper import OCLWrapper

from tests.BUML.metamodel.object.library_object import library_model, object_model

# The library has books of 100 and 400 pages. Both page counts are integers,
# and the library name differs from 'NI', so the else branch checks both books.
EXPECTED = {
    "BookIsTypeOfInt": True,
    "BookIsTypeOfIntFalse": False,
    "BookIsTypeOfStr": True,
    "BookPageNumber": True,
    "BookTitle": True,
    "LibarayExistsConst": True,
    "LibaraySize": True,
    "LibaryCollect": True,
    "LibaryElse": True,
    "LibaryElseFalse": False,
    "LibaryIf": True,
    "libraryPageNumber": True,
}


def test_library_constraints_have_expected_outcomes():
    assert {constraint.name for constraint in library_model.constraints} == set(EXPECTED)


@pytest.mark.parametrize("name", EXPECTED)
def test_library_constraint(name):
    constraint = next(c for c in library_model.constraints if c.name == name)
    assert OCLWrapper(library_model, object_model).evaluate(constraint) is EXPECTED[name]
