"""Regression cases for class and association names during diagram conversion."""

import pytest

from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from tests.utilities.web_modeling_editor.backend.services.converters.placeholder_diagram import (
    class_diagram, class_node, edge,
)


def test_duplicate_class_name_identifies_second_node():
    diagram = class_diagram([class_node("a", "Book"), class_node("b", "Book")])
    with pytest.raises(ConversionError, match="duplicate names: Book") as exc:
        process_class_diagram(diagram)
    assert exc.value.element_ids == ("b",)


def test_generated_association_names_skip_existing_suffixes():
    nodes = [class_node(str(i), f"Class{i}") for i in range(5)]
    edges = [
        edge(f"edge{i}", "ClassBidirectional", str(i), str(i + 1), name=name)
        for i, name in enumerate(["link", "link_1", "link", "link"])
    ]
    model = process_class_diagram(class_diagram(nodes, edges))
    assert {assoc.name for assoc in model.associations} == {"link", "link_1", "link_2", "link_3"}
