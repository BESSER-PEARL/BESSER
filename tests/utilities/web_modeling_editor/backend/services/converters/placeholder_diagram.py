"""The editor JSON (v4) of a class diagram whose elements named "..." are hidden."""

from besser.BUML.metamodel.structural import PLACEHOLDER_NAME


def class_node(node_id, name, x=0, attributes=(), stereotype=None):
    """A ``class`` node; ``attributes`` are ``(row id, name)`` pairs."""
    rows = [{"id": row_id, "name": row_name, "attributeType": "str", "visibility": "public"}
            for row_id, row_name in attributes]
    return {"id": node_id, "type": "class", "position": {"x": x, "y": 0}, "width": 160, "height": 100,
            "data": {"name": name, "stereotype": stereotype, "attributes": rows, "methods": []}}


def edge(edge_id, edge_type, source, target, **data):
    return {"id": edge_id, "type": edge_type, "source": source, "target": target,
            "data": {"points": [{"x": 0, "y": 0}, {"x": 10, "y": 10}], **data}}


def association(edge_id, source, target, source_role, target_role):
    return edge(edge_id, "ClassBidirectional", source, target, name="", sourceMultiplicity="1",
                sourceRole=source_role, targetMultiplicity="0..*", targetRole=target_role)


def class_diagram(nodes, edges=()) -> dict:
    return {"title": "Zoo", "model": {"version": "4.0.0", "type": "ClassDiagram",
                                      "nodes": list(nodes), "edges": list(edges)}}


def placeholder_diagram() -> dict:
    """Animal <- Dog <- "..." and Animal <- "...", Animal -- "...", Kind {RED, GREEN, "..."}."""
    return class_diagram(
        [
            class_node("animal", "Animal", 0, [("animal-name", "name")]),
            class_node("dog", "Dog", 200),
            class_node("hidden-1", PLACEHOLDER_NAME, 400),
            class_node("hidden-2", PLACEHOLDER_NAME, 600),
            class_node("kind", "Kind", 800, [("red", "RED"), ("green", "GREEN"), ("hidden-lit", PLACEHOLDER_NAME)],
                       stereotype="Enumeration"),
        ],
        [
            edge("dog-animal", "ClassInheritance", "dog", "animal"),
            edge("hidden-1-dog", "ClassInheritance", "hidden-1", "dog"),
            edge("hidden-2-animal", "ClassInheritance", "hidden-2", "animal"),
            association("animal-hidden-1", "animal", "hidden-1", "owner", "hidden"),
        ],
    )
