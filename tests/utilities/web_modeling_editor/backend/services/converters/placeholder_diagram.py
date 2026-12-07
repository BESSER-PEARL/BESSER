"""The editor JSON of a class diagram whose elements named "..." are hidden."""

from besser.BUML.metamodel.structural import PLACEHOLDER_NAME


def _bounds(x, y):
    return {"x": x, "y": y, "width": 160, "height": 100}


def placeholder_diagram() -> dict:
    """Animal <- Dog <- "..." and Animal <- "...", Animal -- "...", Kind {RED, GREEN, "..."}."""
    def cls(name, x, attributes=()):
        return {"type": "Class", "name": name, "attributes": list(attributes), "methods": [], "bounds": _bounds(x, 0)}

    def inheritance(rel_id, specific, general):
        return {"id": rel_id, "type": "ClassInheritance",
                "source": {"element": specific, "bounds": _bounds(0, 0)},
                "target": {"element": general, "bounds": _bounds(0, 0)},
                "path": [{"x": 0, "y": 0}, {"x": 10, "y": 10}]}

    return {
        "title": "Zoo",
        "model": {
            "type": "ClassDiagram",
            "elements": {
                "animal": cls("Animal", 0, ["animal-name"]),
                "animal-name": {"type": "ClassAttribute", "name": "name", "attributeType": "str",
                                "visibility": "public", "owner": "animal"},
                "dog": cls("Dog", 200),
                "hidden-1": cls(PLACEHOLDER_NAME, 400),
                "hidden-2": cls(PLACEHOLDER_NAME, 600),
                "kind": {"type": "Enumeration", "name": "Kind", "attributes": ["red", "green", "hidden-lit"],
                         "methods": [], "bounds": _bounds(800, 0)},
                "red": {"type": "EnumerationLiteral", "name": "RED"},
                "green": {"type": "EnumerationLiteral", "name": "GREEN"},
                "hidden-lit": {"type": "EnumerationLiteral", "name": PLACEHOLDER_NAME},
            },
            "relationships": {
                "dog-animal": inheritance("dog-animal", "dog", "animal"),
                "hidden-1-dog": inheritance("hidden-1-dog", "hidden-1", "dog"),
                "hidden-2-animal": inheritance("hidden-2-animal", "hidden-2", "animal"),
                "animal-hidden-1": {
                    "id": "animal-hidden-1", "type": "ClassBidirectional",
                    "source": {"element": "animal", "multiplicity": "1", "role": "owner"},
                    "target": {"element": "hidden-1", "multiplicity": "0..*", "role": "hidden"},
                },
            },
        },
    }
