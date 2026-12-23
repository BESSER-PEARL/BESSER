"""An association class with methods, or used by other elements, can be exported and loaded again.

The file gave ``AssociationClass`` a ``methods`` argument it did not accept, and wrote the
association classes after the attributes, methods and associations that refer to them
(``name 'OrderLine' is not defined``). Their description was not written at all.
"""
import runpy

import pytest

from besser.BUML.metamodel.structural import AssociationClass, Class
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import (
    class_buml_to_json, parse_buml_content, process_class_diagram,
)


def _class(name, attributes=(), methods=(), stereotype=None):
    return {"id": name, "type": "class", "position": {"x": 0, "y": 0}, "width": 160, "height": 100, "data": {
        "name": name, "attributes": [
            {"id": f"{name}-{attr}", "name": attr, "attributeType": type_, "visibility": "public"}
            for attr, type_ in attributes
        ], "methods": list(methods), "stereotype": stereotype,
    }}


def _method(name, returns="any", parameter=None):
    parameters = [{"id": f"{name}-p", "name": "arg", "parameterType": parameter}] if parameter else []
    return {"id": f"m-{name}", "name": name, "visibility": "public", "attributeType": returns, "returnType": returns,
            "parameters": parameters, "code": f"def {name}(self):\n    return 1", "implementationType": "code"}


def _association(edge_id, source, target, roles):
    return {"id": edge_id, "source": source, "target": target, "type": "ClassBidirectional", "data": {
        "name": edge_id, "sourceMultiplicity": "1", "targetMultiplicity": "*",
        "sourceRole": roles[0], "targetRole": roles[1],
    }}


def _link(class_id, association_id):
    return {"id": f"link-{class_id}", "source": class_id, "target": association_id, "type": "ClassLinkRel", "data": {}}


def _diagram(line=None, order=None, nodes=(), edges=(), first_edges=()):
    """Order - Product, with OrderLine as the class of that association."""
    return {"id": "d", "title": "Shop", "model": {"version": "4.0.0", "type": "ClassDiagram", "nodes": [
        order or _class("Order", [("number", "int")]), _class("Product"),
        line or _class("OrderLine", [("quantity", "int")]), *nodes,
    ], "edges": [*first_edges, _association("contains", "Order", "Product", ("orders", "products")),
                 _link("OrderLine", "contains"), *edges]}}


SHAPES = {
    "plain": _diagram(),
    "method": _diagram(line=_class("OrderLine", [("quantity", "int")], [_method("total", "int")])),
    "method-returning-itself": _diagram(line=_class("OrderLine", (), [_method("copy", "OrderLine", "OrderLine")])),
    "attribute-of-its-type": _diagram(order=_class("Order", [("main", "OrderLine"), ("number", "int")])),
    "method-returning-it": _diagram(order=_class("Order", (), [_method("first", "OrderLine", "OrderLine")])),
    "association-ending-on-it": _diagram(
        nodes=[_class("Discount")], edges=[_association("reduced", "OrderLine", "Discount", ("lines", "discounts"))]),
    # Alpha is promoted before OrderLine, on which its own association ends.
    "class-of-an-association-ending-on-it": _diagram(
        nodes=[_class("Discount"), _class("Alpha", [("rate", "float")])],
        first_edges=[_association("reduced", "OrderLine", "Discount", ("lines", "discounts")),
                     _link("Alpha", "reduced")]),
    "description": _diagram(
        nodes=[{"id": "note", "type": "comment", "position": {"x": 0, "y": 0}, "width": 160, "height": 100,
                "data": {"name": "One product of an order"}}],
        edges=[{"id": "tie", "source": "note", "target": "OrderLine", "type": "CommentLink", "data": {}}]),
    "abstract": _diagram(line=_class("OrderLine", [("quantity", "int")], stereotype="abstract")),
}


def _shape(model):
    """The model without timestamps and ids."""
    return {
        "classes": sorted((
            type(cls).__name__, cls.name, cls.is_abstract, (cls.metadata and cls.metadata.description) or "",
            sorted((attr.name, attr.type.name) for attr in cls.attributes),
            sorted((m.name, m.type.name if m.type else None, m.code, [p.type.name for p in m.parameters])
                   for m in cls.methods),
            cls.association.name if isinstance(cls, AssociationClass) else "",
        ) for cls in model.get_classes()),
        "associations": sorted((assoc.name, sorted((end.name, end.type.name) for end in assoc.ends))
                               for assoc in model.associations),
    }


def _foreign_types(model):
    """Classes an element refers to that are not the model's own objects."""
    classes = model.get_classes()
    used = [end.type for assoc in model.associations for end in assoc.ends]
    for cls in classes:
        used += [attr.type for attr in cls.attributes] + [method.type for method in cls.methods]
        used += [param.type for method in cls.methods for param in method.parameters]
    return [type_.name for type_ in used if isinstance(type_, Class) and type_ not in classes]


@pytest.mark.parametrize("name", SHAPES)
def test_the_exported_file_runs_and_imports(name, tmp_path):
    model = process_class_diagram(SHAPES[name])
    assert _foreign_types(model) == []
    path = tmp_path / "model.py"
    domain_model_to_code(model, str(path))

    ran = runpy.run_path(str(path))["domain_model"]
    imported = parse_buml_content(path.read_text(encoding="utf-8"))
    redrawn = process_class_diagram({"title": "Shop", "model": class_buml_to_json(imported)})

    assert _shape(ran) == _shape(imported) == _shape(redrawn) == _shape(model)


def test_the_description_and_abstract_flag_of_an_association_class_are_kept():
    [described] = [c for c in process_class_diagram(SHAPES["description"]).get_classes() if c.name == "OrderLine"]
    [abstract] = [c for c in process_class_diagram(SHAPES["abstract"]).get_classes() if c.name == "OrderLine"]

    assert described.metadata.description == "One product of an order"
    assert abstract.is_abstract


def test_a_file_that_passes_methods_to_the_association_class_loads():
    """BESSER 9.0.3 and older wrote it that way."""
    content = (
        'A = Class(name="A")\nB = Class(name="B")\n'
        'ab: BinaryAssociation = BinaryAssociation(name="ab", ends={\n'
        '    Property(name="a", type=A, multiplicity=Multiplicity(1, 1)),\n'
        '    Property(name="b", type=B, multiplicity=Multiplicity(1, 1))})\n'
        'L_m_total: Method = Method(name="total", parameters=[])\n'
        'L = AssociationClass(\n    name="L",\n    attributes=set(), association=ab, methods={L_m_total}\n)\n'
        'domain_model = DomainModel(name="M", types={A, B, L}, associations={ab}, generalizations=set())\n'
    )

    [line] = [cls for cls in parse_buml_content(content).get_classes() if cls.name == "L"]

    assert [method.name for method in line.methods] == ["total"]
