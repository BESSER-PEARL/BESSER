"""Which attribute labels a record, on the examples the web editor is tested on too
(packages/webapp/.../gui/__tests__/display_attribute_cases.json is a copy of the file next to this one)."""
import json
import os

import pytest

from besser.BUML.metamodel.structural import Class, Generalization, PrimitiveDataType, Property
from besser.generators.structural_utils import display_attribute

with open(os.path.join(os.path.dirname(__file__), "display_attribute_cases.json"), encoding="utf-8") as handle:
    CASES = json.load(handle)


def _attribute(row):
    return Property(name=row["name"], type=PrimitiveDataType(row["type"]), is_id=row.get("isId", False),
                    is_optional=row.get("isOptional", False), is_external_id=row.get("isExternalId", False))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
def test_the_attribute_that_labels_a_record(case):
    own = [_attribute(row) for row in case["attributes"]]
    inherited = [_attribute(row) for row in case.get("inherited", [])]
    parent, child = Class(name="Parent", attributes=set(inherited)), Class(name="Child", attributes=set(own))
    Generalization(general=parent, specific=child)

    assert display_attribute(own + inherited).name == case["display"]
