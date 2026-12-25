"""An attribute with several values (``tags: str [0..*]``) in the requests of a generated backend."""

import pytest

from besser.BUML.metamodel.structural import (
    Class, Constraint, DomainModel, IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import booted

MANY = Multiplicity(0, "*")


@pytest.mark.parametrize("rule", ["self.sizes > 0", "self.sizes > 0 and self.sizes < 9", "self.sizes < self.most"])
def test_a_rule_that_reads_a_list_as_one_value_is_left_out(tmp_path, rule):
    """The schema compared the list with a number, and every POST failed with a 500."""
    item = Class("Item", {Property("sizes", IntegerType, multiplicity=MANY), Property("most", IntegerType)})
    model = DomainModel("Shop", types={item}, constraints={
        Constraint("positive", item, f"context Item inv positive: {rule}", "OCL")})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    schemas = (tmp_path / "pydantic_classes.py").read_text(encoding="utf-8")
    assert "OCL constraint 'positive' is NOT enforced" in schemas and "'sizes' holds several values" in schemas
    with booted(tmp_path) as (client, _):
        assert client.post("/item/", json={"sizes": [1, 2], "most": 3}).status_code == 200


def test_a_rule_over_the_values_of_a_list_is_checked(tmp_path):
    item = Class("Item", {Property("sizes", IntegerType, multiplicity=MANY)})
    model = DomainModel("Shop", types={item}, constraints={
        Constraint("positive", item, "context Item inv positive: self.sizes->forAll(s | s > 0)", "OCL")})
    BackendGenerator(model, output_dir=str(tmp_path), tests=True).generate()
    with booted(tmp_path) as (client, _):
        assert [client.post("/item/", json={"sizes": sizes}).status_code for sizes in ([1, 2], [1, 0])] == [200, 422]
