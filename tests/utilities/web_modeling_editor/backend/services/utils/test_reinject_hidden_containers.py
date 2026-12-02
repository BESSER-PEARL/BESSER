"""Hidden grouping containers are re-inserted per profile, with unique object names."""

from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters import process_object_diagram
from besser.utilities.web_modeling_editor.backend.services.utils.user_profile_utils import (
    _HIDDEN_CONTAINER_PARENT,
    reinject_hidden_containers,
)


def _box():
    return {"x": 0, "y": 0, "width": 200, "height": 100}


def _name_box(box_id, name, class_name):
    return {"id": box_id, "name": name, "type": "UserModelName", "owner": None, "bounds": _box(),
            "attributes": [], "methods": [], "className": class_name}


def _link(link_id, source, target):
    return {"id": link_id, "name": "", "type": "ObjectLink", "owner": None, "bounds": _box(),
            "source": {"element": source, "direction": "Right"}, "target": {"element": target, "direction": "Left"}}


def _two_profiles():
    return {"model": {
        "type": "UserDiagram",
        "elements": {
            "u1": _name_box("u1", "user_1", "User"), "u2": _name_box("u2", "user_2", "User"),
            "d1": _name_box("d1", "blind", "Disability"), "d2": _name_box("d2", "deaf", "Disability"),
        },
        "relationships": {"l1": _link("l1", "u1", "d1"), "l2": _link("l2", "u2", "d2")},
    }}


def test_routes_come_from_the_reference_metamodel():
    assert _HIDDEN_CONTAINER_PARENT["Disability"] == "Accessibility"
    assert _HIDDEN_CONTAINER_PARENT["Skill"] == "Competence"
    # In the metamodel, not in a hand-kept list: Knowledge nests under Competence too.
    assert _HIDDEN_CONTAINER_PARENT["Knowledge"] == "Competence"
    assert "User" not in _HIDDEN_CONTAINER_PARENT


def test_each_profile_gets_its_own_container_with_a_unique_name():
    model = reinject_hidden_containers(_two_profiles())["model"]
    containers = [el for el in model["elements"].values() if el["className"] == "Accessibility"]
    assert sorted(el["name"] for el in containers) == ["accessibility_1", "accessibility_2"]


def test_container_names_skip_names_already_in_use():
    payload = _two_profiles()
    payload["model"]["elements"]["x"] = _name_box("x", "accessibility_1", "Accessibility")
    model = reinject_hidden_containers(payload)["model"]
    injected = [el["name"] for eid, el in model["elements"].items() if eid.startswith("reinject_")]
    assert sorted(injected) == ["accessibility_2", "accessibility_3"]


def test_profiles_do_not_leak_into_each_other():
    reinjected = reinject_hidden_containers(_two_profiles())
    model = reinjected["model"]
    class_of = {eid: el["className"] for eid, el in model["elements"].items()}
    children_of: dict[str, set[str]] = {}
    for rel in model["relationships"].values():
        source, target = rel["source"]["element"], rel["target"]["element"]
        if class_of.get(source) == "Accessibility":
            children_of.setdefault(source, set()).add(model["elements"][target]["name"])
    assert sorted(map(sorted, children_of.values())) == [["blind"], ["deaf"]]

    # The object model keeps one object per name, so nothing is merged across profiles.
    object_model = process_object_diagram(reinjected, user_reference_domain_model)
    names = [obj.name for obj in object_model.objects]
    assert len(names) == len(set(names)) == 6
