"""A B-UML NN imported into the editor draws its layers inside their container.

v4 child positions are relative to the parent (``parentId``). Development
placed each module inside its container, side by side; the v4 port passed the
absolute coordinates as offsets, so the layers landed outside and overlapped.
"""

from besser.BUML.metamodel.nn import NN, FlattenLayer, LinearLayer
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.nn_diagram_converter import (
    nn_model_to_json,
)


def _model():
    sub = NN(name="sub")
    sub.add_layer(LinearLayer(name="l0", in_features=8, out_features=4))
    nn = NN(name="main")
    nn.add_layer(FlattenLayer(name="f"))
    nn.add_sub_nn(sub)
    nn.add_layer(LinearLayer(name="l1", in_features=4, out_features=2))
    return nn


def _box(node):
    return node["position"]["x"], node["position"]["y"], node["width"], node["height"]


def test_layers_lie_inside_their_container_without_overlapping():
    nodes = {n["id"]: n for n in nn_model_to_json(_model())["nodes"]}
    children = {}
    for node in nodes.values():
        if node.get("parentId"):
            children.setdefault(node["parentId"], []).append(node)
    assert children, "no layer is nested in a container"

    for parent_id, kids in children.items():
        _, _, parent_w, parent_h = _box(nodes[parent_id])
        for kid in kids:
            x, y, w, h = _box(kid)
            assert 0 <= x and x + w <= parent_w and 0 <= y and y + h <= parent_h, (
                f"{kid['data'].get('name')} at {(x, y, w, h)} is outside its {parent_w}x{parent_h} container"
            )
        boxes = sorted(_box(k) for k in kids)
        for (x1, _, w1, _), (x2, _, _, _) in zip(boxes, boxes[1:]):
            assert x1 + w1 <= x2, "sibling layers overlap"
