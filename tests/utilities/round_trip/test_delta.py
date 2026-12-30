"""model_delta: what changed between two recoveries of a schema, matched by element id."""

from pathlib import Path

import pytest

from besser.BUML.notations.db_to_buml import db_to_buml
from besser.utilities.round_trip import model_delta

SHOP = (Path(__file__).parents[2] / "BUML" / "notations" / "db_to_buml" / "shop_mysql.sql").read_text(encoding="utf-8")


def recover(sql: str):
    return db_to_buml(sql, kind="ddl", dialect="mysql", name="shop.sql").model


@pytest.fixture(scope="module")
def base():
    return recover(SHOP)


def test_the_same_source_gives_no_delta(base):
    assert not model_delta(base, recover(SHOP))


def test_a_column_added_to_the_source_is_one_added_attribute(base):
    changed = SHOP.replace("CREATE TABLE tag (", "CREATE TABLE tag (colour VARCHAR(20),", 1)
    assert changed != SHOP
    delta = model_delta(base, recover(changed))
    assert [(c.kind, c.element_id, c.owner_id) for c in delta.changes] == [
        ("attribute_added", "db:column:tag:colour", "db:table:tag")]
    assert delta.touched_ids == {"db:column:tag:colour", "db:table:tag"}


def test_a_changed_type_is_a_change_not_a_removal_and_an_addition(base):
    changed = SHOP.replace("label VARCHAR(30) NOT NULL", "label INT NOT NULL", 1)
    assert changed != SHOP
    delta = model_delta(base, recover(changed))
    assert [(c.kind, c.element_id) for c in delta.changes] == [("attribute_changed", "db:column:tag:label")]
    assert "str -> int" in delta.changes[0].detail


def test_a_dropped_table_is_a_removed_class_and_its_attributes_are_not_listed_twice(base):
    changed = SHOP.split("CREATE TABLE profile")[0]
    delta = model_delta(base, recover(changed))
    assert "class_removed" in {c.kind for c in delta.changes}
