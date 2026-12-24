"""Which attribute labels a record and in what order its attributes are shown, on the examples the web editor is
tested on too (packages/webapp/.../gui/__tests__/ has copies of the two JSON files next to this one)."""
import json
import os

import pytest

from besser.BUML.metamodel.structural import Class, Generalization, PrimitiveDataType, Property
from besser.generators.structural_utils import display_attribute, heading_attribute, shown_attributes


def _cases(file_name):
    with open(os.path.join(os.path.dirname(__file__), file_name), encoding="utf-8") as handle:
        return pytest.mark.parametrize("case", json.load(handle), ids=lambda case: case["name"])


def _attribute(row):
    return Property(name=row["name"], type=PrimitiveDataType(row["type"]), is_id=row.get("isId", False),
                    is_optional=row.get("isOptional", False), is_external_id=row.get("isExternalId", False))


def _attributes(case):
    own = [_attribute(row) for row in case["attributes"]]
    inherited = [_attribute(row) for row in case.get("inherited", [])]
    parent, child = Class(name="Parent", attributes=set(inherited)), Class(name="Child", attributes=set(own))
    Generalization(general=parent, specific=child)
    return own + inherited


@_cases("display_attribute_cases.json")
def test_the_attribute_that_labels_a_record(case):
    assert display_attribute(_attributes(case)).name == case["display"]


@_cases("record_layout_cases.json")
def test_the_heading_and_the_attributes_of_a_record(case):
    attributes = _attributes(case)

    assert heading_attribute(attributes).name == case["heading"]
    assert [attribute.name for attribute in shown_attributes(attributes)] == case["shown"]
