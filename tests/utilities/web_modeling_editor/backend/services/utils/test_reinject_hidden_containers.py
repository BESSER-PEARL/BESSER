"""Hidden grouping containers are re-inserted per profile, with unique object names."""

from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters import process_object_diagram
from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import (
    _HIDDEN_CONTAINER_PARENT,
    reinject_hidden_containers,
)


def _name_box(box_id, name, class_name):
    return {"id": box_id, "type": "UserModelName", "position": {"x": 0, "y": 0}, "width": 200, "height": 100,
            "data": {"name": name, "classId": None, "className": class_name, "attributes": [], "methods": []}}


def _link(link_id, source, target):
    return {"id": link_id, "type": "UserModelLink", "source": source, "target": target,
            "sourceHandle": "right", "targetHandle": "left", "data": {"name": "", "points": []}}


def _two_profiles():
    return {"model": {
        "version": "4.0.0",
        "type": "UserDiagram",
        "nodes": [
            _name_box("u1", "user_1", "User"), _name_box("u2", "user_2", "User"),
            _name_box("d1", "blind", "Disability"), _name_box("d2", "deaf", "Disability"),
        ],
        "edges": [_link("l1", "u1", "d1"), _link("l2", "u2", "d2")],
    }}


def test_routes_come_from_the_reference_metamodel():
    assert _HIDDEN_CONTAINER_PARENT["Disability"] == "Accessibility"
    assert _HIDDEN_CONTAINER_PARENT["Skill"] == "Competence"
    # In the metamodel, not in a hand-kept list: Knowledge nests under Competence too.
    assert _HIDDEN_CONTAINER_PARENT["Knowledge"] == "Competence"
    assert "User" not in _HIDDEN_CONTAINER_PARENT


def test_each_profile_gets_its_own_container_with_a_unique_name():
    model = reinject_hidden_containers(_two_profiles())["model"]
    containers = [node["data"] for node in model["nodes"] if node["data"]["className"] == "Accessibility"]
    assert sorted(data["name"] for data in containers) == ["accessibility_1", "accessibility_2"]


def test_container_names_skip_names_already_in_use():
    payload = _two_profiles()
    payload["model"]["nodes"].append(_name_box("x", "accessibility_1", "Accessibility"))
    model = reinject_hidden_containers(payload)["model"]
    injected = [node["data"]["name"] for node in model["nodes"] if node["id"].startswith("reinject_")]
    assert sorted(injected) == ["accessibility_2", "accessibility_3"]


def test_profiles_do_not_leak_into_each_other():
    reinjected = reinject_hidden_containers(_two_profiles())
    model = reinjected["model"]
    boxes = {node["id"]: node["data"] for node in model["nodes"]}
    children_of: dict[str, set[str]] = {}
    for edge in model["edges"]:
        source, target = edge["source"], edge["target"]
        if boxes[source]["className"] == "Accessibility":
            children_of.setdefault(source, set()).add(boxes[target]["name"])
    assert sorted(map(sorted, children_of.values())) == [["blind"], ["deaf"]]

    # The object model keeps one object per name, so nothing is merged across profiles.
    object_model = process_object_diagram(reinjected, user_reference_domain_model)
    names = [obj.name for obj in object_model.objects]
    assert len(names) == len(set(names)) == 6
