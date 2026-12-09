"""A class or enumeration literal named "..." marks elements hidden from the diagram.

The editor JSON converts to a model that keeps them (several classes can share the name) and back to the
same diagram; validation and generators ignore them.
"""
import copy

import pytest

from besser.BUML.metamodel.structural import AssociationClass, PLACEHOLDER_NAME
from besser.utilities.web_modeling_editor.backend.services.converters import (
    class_buml_to_json, process_class_diagram,
)
from tests.utilities.web_modeling_editor.backend.services.converters.placeholder_diagram import (
    class_node, edge, placeholder_diagram,
)


@pytest.fixture
def diagram():
    return placeholder_diagram()


def test_every_placeholder_class_and_literal_is_kept_in_the_model(diagram):
    model = process_class_diagram(diagram)

    hidden = [cls for cls in model.get_classes() if cls.is_placeholder]
    assert sorted(cls.id for cls in hidden) == ["hidden-1", "hidden-2"]
    assert {literal.name for literal in model.get_type_by_name("Kind").literals} == {"RED", "GREEN", "..."}
    # Relationships are resolved by element id: both "..." classes keep their own.
    assert {(g.specific.id, g.general.id) for g in model.generalizations} == {
        ("dog", "animal"), ("hidden-1", "dog"), ("hidden-2", "animal")}
    [association] = model.associations
    assert {end.type.id for end in association.ends} == {"animal", "hidden-1"}


def test_the_model_validates_without_errors(diagram):
    result = process_class_diagram(diagram).validate(raise_exception=False)

    assert result["errors"] == []


def test_the_model_without_placeholders_is_the_visible_diagram(diagram):
    visible = process_class_diagram(diagram).without_placeholders()

    assert {cls.name for cls in visible.get_classes()} == {"Animal", "Dog"}
    assert {literal.name for literal in visible.get_type_by_name("Kind").literals} == {"RED", "GREEN"}
    assert {(g.specific.name, g.general.name) for g in visible.generalizations} == {("Dog", "Animal")}
    assert visible.associations == set()


def test_the_diagram_round_trips_with_its_placeholders(diagram):
    model = process_class_diagram(diagram)

    result = class_buml_to_json(model)

    nodes = {node["id"]: node for node in result["nodes"]}
    names = sorted(node["data"]["name"] for node in nodes.values() if node["type"] == "class")
    assert names == ["...", "...", "Animal", "Dog", "Kind"]
    # Each "..." class comes back as its own node, where the diagram had it.
    assert {(i, nodes[i]["position"]["x"]) for i in ("hidden-1", "hidden-2")} == {("hidden-1", 400), ("hidden-2", 600)}
    kind = nodes["kind"]
    assert sorted(row["name"] for row in kind["data"]["attributes"]) == ["...", "GREEN", "RED"]
    edges = result["edges"]
    assert {(e["source"], e["target"]) for e in edges
            if e["type"] == "ClassInheritance"} == {("dog", "animal"), ("hidden-1", "dog"), ("hidden-2", "animal")}
    assert {e["type"] for e in edges} == {"ClassInheritance", "ClassBidirectional"}


def test_the_converted_diagram_converts_to_the_same_model_again(diagram):
    first = process_class_diagram(diagram)
    again = process_class_diagram({"title": "Zoo", "model": class_buml_to_json(first)})

    def shape(model):
        return (sorted(cls.id for cls in model.get_classes()),
                sorted((g.specific.id, g.general.id) for g in model.generalizations),
                sorted(literal.name for literal in model.get_type_by_name("Kind").literals))

    assert shape(again) == shape(first)


def test_a_placeholder_association_class_is_resolved_by_id():
    diagram = placeholder_diagram()
    diagram["model"]["nodes"].append(class_node("link", PLACEHOLDER_NAME, 1000))
    diagram["model"]["edges"].append(edge("link-rel", "ClassLinkRel", "link", "animal-hidden-1"))

    model = process_class_diagram(copy.deepcopy(diagram))

    [link] = [cls for cls in model.get_classes() if cls.id == "link"]
    assert isinstance(link, AssociationClass)
    assert link.is_placeholder
    assert {end.type.id for end in link.association.ends} == {"animal", "hidden-1"}
    assert model.validate(raise_exception=False)["errors"] == []
    assert {cls.name for cls in model.without_placeholders().get_classes()} == {"Animal", "Dog"}
