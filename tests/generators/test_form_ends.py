"""The relations a form can set, on the examples the web editor is tested on too
(packages/webapp/.../gui/__tests__/form_ends_cases.json is a copy of the file next to this one)."""
import json
import os

import pytest

from besser.BUML.metamodel.structural import BinaryAssociation, Class, DomainModel, Multiplicity, Property
from besser.generators.structural_utils import form_ends

with open(os.path.join(os.path.dirname(__file__), "form_ends_cases.json"), encoding="utf-8") as handle:
    CASES = json.load(handle)


def _multiplicity(text):
    low, _, high = text.partition("..")
    return Multiplicity(int(low), "*" if high == "*" else int(high or low))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_the_relations_a_form_can_set(case):
    classes = {name: Class(name=name) for name in case["fields"]}
    ends = {Property(name=role, type=classes[name], multiplicity=_multiplicity(multiplicity),
                     is_navigable=role != case.get("hidden"))
            for name, role, multiplicity in case["ends"]}
    model = DomainModel(name="M", types=set(classes.values()), associations={BinaryAssociation(name="linked", ends=ends)})

    assert {name: sorted(end.name for end in form_ends(cls, model)) for name, cls in classes.items()} == case["fields"]
