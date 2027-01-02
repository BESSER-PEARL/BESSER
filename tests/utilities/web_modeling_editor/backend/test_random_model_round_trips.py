"""Random class and object models survive the B-UML file and the editor's JSON, both ways."""

import datetime
import random

import pytest

from besser.BUML.metamodel.object import AttributeLink, DataValue, Object, ObjectModel
from besser.BUML.metamodel.structural import AssociationClass, Class, Enumeration, UNLIMITED_MAX_MULTIPLICITY
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.class_diagram_converter import (
    class_buml_to_json, parse_buml_content,
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.single_diagram_converter import (
    _load_objects,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.class_diagram_processor import (
    process_class_diagram,
)

PRIMITIVES = ["str", "int", "float", "bool", "date", "datetime", "time", "timedelta", "any"]
MULTIPLICITIES = ["1", "0..1", "*", "0..*", "1..*", "2..5", "3"]
TEXTS = ["plain", "it's", 'say "hi"', "a\\b", "line\nbreak", "é ü 漢字", "{x} % {{y}}", "a, b = c: d", "--", "#", "'''", " "]
RELATIONS = ["ClassBidirectional", "ClassUnidirectional", "ClassComposition"]
DEFAULTS = {
    "int": lambda r: r.randint(-9, 99), "float": lambda r: r.choice([0.5, -2.25, 1e9]),
    "bool": lambda r: r.random() < 0.5, "date": lambda r: "2026-01-31", "datetime": lambda r: "2026-01-31T08:30:00",
    "time": lambda r: "08:30:00", "str": lambda r: r.choice(TEXTS),
}


def _maybe(rng, chance=0.3):
    return rng.random() < chance


def random_diagram(rng):
    """The editor's JSON of a valid random class diagram."""
    enumerations = {f"Kind{i}": [f"LIT_{j}" for j in range(rng.randint(1, 4))] for i in range(rng.randint(0, 2))}
    classes = [f"Class{i}" for i in range(rng.randint(2, 6))]
    types = [*PRIMITIVES, *enumerations]

    def node(node_id, name, **data):
        return {"id": node_id, "type": "class", "position": {"x": 0, "y": 0}, "data": {"name": name, **data}}

    def attribute(node_id, index):
        type_name = rng.choice(types)
        row = {"id": f"{node_id}-a{index}", "name": f"{node_id}_attr{index}", "attributeType": type_name,
               "visibility": rng.choice(["public", "private", "protected", "package"]),
               "isOptional": _maybe(rng), "isDerived": _maybe(rng, 0.1), "isReadOnly": _maybe(rng, 0.1),
               "isId": index == 0 and type_name in ("str", "int")}
        if row["isId"]:
            row["isOptional"] = False
        elif _maybe(rng):
            if type_name in enumerations:
                row["defaultValue"] = rng.choice(enumerations[type_name])
            elif type_name in DEFAULTS:
                row["defaultValue"] = DEFAULTS[type_name](rng)
        if type_name == "int" and "defaultValue" not in row and _maybe(rng):
            row.update(minValue=rng.randint(-5, 5), maxValue=rng.randint(6, 90))
        if type_name == "str" and "defaultValue" not in row and _maybe(rng):
            row["maxLength"] = rng.randint(1, 200)
        return row

    def method(node_id, index):
        parameters = []
        for number in range(rng.randint(0, 3)):
            type_name = rng.choice([*types, *classes])
            parameter = {"name": f"p{number}", "parameterType": type_name}
            if type_name in DEFAULTS and _maybe(rng):
                parameter["defaultValue"] = DEFAULTS[type_name](rng)
            parameters.append(parameter)
        return {"id": f"{node_id}-m{index}", "name": f"do{index}", "parameters": parameters,
                "visibility": rng.choice(["public", "private"]), "returnType": rng.choice([*types, *classes])}

    nodes = [node(f"e{i}", name, stereotype="enumeration",
                  attributes=[{"id": f"e{i}-{j}", "name": literal} for j, literal in enumerate(literals)])
             for i, (name, literals) in enumerate(enumerations.items())]
    for i, name in enumerate(classes):
        data = {"attributes": [attribute(f"c{i}", j) for j in range(rng.randint(0, 5))],
                "methods": [method(f"c{i}", j) for j in range(rng.randint(0, 2))]}
        if _maybe(rng, 0.2):
            data["stereotype"] = "abstract"
        if _maybe(rng):
            data["description"] = rng.choice(TEXTS[:-1])
        rules = [f"context {name} inv rule_{i}_{j}: self.{row['name']} {rng.choice(['>', '<=', '<>'])} {rng.randint(0, 9)}"
                 for j, row in enumerate(data["attributes"]) if row["attributeType"] == "int" and _maybe(rng)]
        data["oclConstraints"] = [{"id": f"c{i}-o{j}", "expression": rule} for j, rule in enumerate(rules)]
        nodes.append(node(f"c{i}", name, **data))

    edges = [{"id": f"g{i}", "type": "ClassInheritance", "source": f"c{i}", "target": f"c{rng.randrange(i)}", "data": {}}
             for i in range(1, len(classes)) if _maybe(rng)]
    for i in range(rng.randint(1, 5)):
        kind = rng.choice(RELATIONS)
        edges.append({
            "id": f"r{i}", "type": kind, "source": f"c{rng.randrange(len(classes))}",
            "target": f"c{rng.randrange(len(classes))}",
            "data": {"name": f"rel{i}", "sourceRole": f"src{i}", "targetRole": f"tgt{i}",
                     "sourceMultiplicity": rng.choice(MULTIPLICITIES),
                     "targetMultiplicity": rng.choice(["1", "0..1"] if kind == "ClassComposition" else MULTIPLICITIES)},
        })
    if _maybe(rng):
        nodes.append(node("link", "LinkRow", attributes=[
            {"id": "link-a", "name": "since", "attributeType": "date", "visibility": "public"}]))
        edges.append({"id": "lr", "type": "ClassLinkRel", "source": "link", "target": "r0", "data": {}})
    return {"title": "Random", "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": nodes, "edges": edges}}


def described(model):
    """Everything the diagram said, as plain values that compare."""
    def value(raw):
        return getattr(raw, "name", raw)

    types = {}
    for type_ in model.types:
        if isinstance(type_, Enumeration):
            types[type_.name] = sorted(literal.name for literal in type_.literals)
        elif isinstance(type_, Class):
            types[type_.name] = (
                type_.is_abstract, getattr(type_.metadata, "description", None),
                type_.association.name if isinstance(type_, AssociationClass) else None,
                sorted((a.name, a.type.name, a.visibility, value(a.default_value), a.is_optional, a.is_id, a.is_derived,
                        a.is_read_only, a.min_value, a.max_value, a.max_length) for a in type_.attributes),
                sorted((m.name, m.visibility, getattr(m.type, "name", None),
                        tuple((p.name, p.type.name, value(p.default_value)) for p in m.parameters))
                       for m in type_.methods),
            )
    return (
        types,
        {a.name: sorted((e.name, e.type.name, e.multiplicity.min, min(e.multiplicity.max, UNLIMITED_MAX_MULTIPLICITY),
                         e.is_navigable, e.is_composite) for e in a.ends) for a in model.associations},
        sorted((g.general.name, g.specific.name) for g in model.generalizations),
        sorted((c.name, c.context.name, c.expression) for c in model.constraints),
    )


@pytest.mark.parametrize("seed", range(60))
def test_a_class_model_is_the_same_after_the_file_and_the_editor(seed, tmp_path):
    model = process_class_diagram(random_diagram(random.Random(seed)))
    assert model.conversion_issues == []
    expected = described(model)

    path = tmp_path / "model.py"
    domain_model_to_code(model, str(path))
    warnings = []
    from_file = parse_buml_content(path.read_text(encoding="utf-8"), warnings)
    assert described(from_file) == expected
    assert warnings == []

    for source in (model, from_file):
        back = process_class_diagram({"title": "Random", "model": class_buml_to_json(source)})
        assert described(back) == expected


VALUES = {
    "str": lambda r: r.choice(TEXTS), "int": lambda r: r.randint(-99, 99), "float": lambda r: r.choice([0.5, -3.25]),
    "bool": lambda r: r.random() < 0.5, "date": lambda r: datetime.date(2026, 1, r.randint(1, 31)),
    "datetime": lambda r: datetime.datetime(2026, 1, 1, 8, r.randint(0, 59)),
    "time": lambda r: datetime.time(8, r.randint(0, 59)),
}


@pytest.mark.parametrize("seed", range(30))
def test_an_object_model_is_the_same_after_the_file(seed, tmp_path):
    rng = random.Random(1000 + seed)
    model = process_class_diagram(random_diagram(rng))
    objects = {}
    for cls in sorted((c for c in model.get_classes() if not c.is_abstract), key=lambda c: c.name):
        for number in range(rng.randint(0, 2)):
            slots = []
            for attribute in sorted(cls.all_attributes(), key=lambda a: a.name):
                if attribute.type.name in VALUES and _maybe(rng, 0.7):
                    value = DataValue(classifier=attribute.type, value=VALUES[attribute.type.name](rng))
                    slots.append(AttributeLink(value=value, attribute=attribute))
            name = f"{cls.name.lower()}_{number}"
            objects[name] = Object(name=name, classifier=cls, slots=slots)
    linked = sorted(objects.values(), key=lambda o: o.name_)
    for source in linked:
        ends = sorted(source.classifier.all_association_ends(), key=lambda e: e.name)
        targets = [(end, target) for end in ends for target in linked
                   if target is not source and end.is_navigable
                   and end.type in {target.classifier, *target.classifier.all_parents()}]
        if targets:
            end, target = rng.choice(targets)
            source.add_link(target, end.name)
    object_model = ObjectModel(name="Objects", objects=set(objects.values()))

    def content(given):
        return {o.name_: (o.classifier.name, sorted((s.attribute.name, s.value.value) for s in o.slots),
                          sorted((e.association_end.name, e.object.name_) for e in o.link_ends())) for o in given.objects}

    path = tmp_path / "objects.py"
    domain_model_to_code(model, str(path), object_model)
    warnings = []
    _, loaded = _load_objects(path.read_text(encoding="utf-8"), warnings)
    assert content(loaded) == content(object_model)
    assert warnings == []
