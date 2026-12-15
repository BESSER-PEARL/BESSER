"""Role naming conventions independent of the association graph."""

import pytest

from besser.BUML.metamodel.structural._role_names import renamed_role

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "role, old, new, expected",
    [
        ("orderItems", "OrderItem", "ProductCategory", "productCategories"),
        ("ORDERITEM", "OrderItem", "ProductCategory", "PRODUCTCATEGORY"),
        ("Status", "Status", "State", "State"),
        ("houses", "House", "City", "cities"),
        ("quizzes", "Quiz", "Analysis", "analyses"),
        ("preferredItems", "Item", "Product", "preferredItems"),
    ],
)
def test_renamed_role(role, old, new, expected):
    assert renamed_role(role, old, new) == expected
