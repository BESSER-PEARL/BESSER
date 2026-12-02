"""Utilities for rendering a UserDiagram into a normalized user-profile JSON document.

Used by the generation service (``services/generation``) and the GitHub
deploy endpoints (``routers/github_deploy_api.py``).

This module is service-layer code: it raises BESSER's custom exceptions
(``ValidationError``, ``GenerationError``) rather than ``HTTPException`` so
the same helpers can be reused outside the FastAPI request lifecycle, and
router callers translate to HTTP status codes via ``@handle_endpoint_errors``.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import uuid
from collections import defaultdict
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set

from besser.utilities.web_modeling_editor.backend.constants.constants import (
    USER_PROFILE_TEMP_DIR_PREFIX,
)
from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_object_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    GenerationError,
    ValidationError,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hidden-container re-injection
# ---------------------------------------------------------------------------
# The canvas stores User→Disability and User→Skill directly (Accessibility and
# Competence are hidden from the canvas).  The backend domain model only has
# User→Accessibility→Disability and User→Competence→Skill/Language/Education/
# Experience.  Any caller that sends a raw canvas model must call
# reinject_hidden_containers first so process_object_diagram finds valid
# associations — both the validation and generation routers need this.

# Grouping classes the editor hides from the canvas (it draws User -> Disability, not
# User -> Accessibility -> Disability). Which classes nest under them is read from the
# reference metamodel, as the editor's ``getContainerRoutes`` does, so the two cannot drift.
_HIDDEN_USER_CONTAINERS = ("Accessibility", "Competence")


def _container_parent_by_child() -> dict[str, str]:
    """Map each class that sits under a hidden container to that container's class name."""
    parents: dict[str, str] = {}
    for association in user_reference_domain_model.associations:
        end_names = [end.type.name for end in association.ends]
        if len(end_names) != 2:
            continue
        for container in _HIDDEN_USER_CONTAINERS:
            if container in end_names:
                other = end_names[1] if end_names[0] == container else end_names[0]
                if other != "User" and other not in _HIDDEN_USER_CONTAINERS:
                    parents[other] = container
    return parents


_HIDDEN_CONTAINER_PARENT: dict[str, str] = _container_parent_by_child()


def reinject_hidden_containers(payload: dict) -> dict:
    """Insert hidden grouping containers (Accessibility, Competence) into a
    raw UserDiagram JSON payload before it reaches process_object_diagram.

    The canvas omits these containers: it connects User→Disability directly.
    This rewrites every such direct link to User→Container→Child, mirroring
    what the frontend's reinjectHiddenContainers does before submission.

    Safe to call on already-processed models: if no raw User→X links exist
    the payload is returned unchanged (same dict reference).

    Args:
        payload: The full ``input_data.model_dump()`` dict with a ``"model"``
                 key holding the raw ``UserDiagram`` model.

    Returns:
        The same dict with the ``"model"`` key replaced by the re-injected
        model when re-injection was needed; the original dict otherwise.
    """
    model = payload.get("model", {})
    if not isinstance(model, dict) or model.get("type") != "UserDiagram":
        return payload

    elements: dict = model.get("elements", {})
    relationships: dict = model.get("relationships", {})
    if not elements or not relationships:
        return payload

    box_class: dict[str, str] = {
        eid: el["className"]
        for eid, el in elements.items()
        if el and el.get("type") == "UserModelName" and el.get("className")
    }

    needs_reinject = any(
        (box_class.get(rel.get("source", {}).get("element", "")) == "User"
         and box_class.get(rel.get("target", {}).get("element", "")) in _HIDDEN_CONTAINER_PARENT)
        or
        (box_class.get(rel.get("target", {}).get("element", "")) == "User"
         and box_class.get(rel.get("source", {}).get("element", "")) in _HIDDEN_CONTAINER_PARENT)
        for rel in relationships.values()
        if rel
    )
    if not needs_reinject:
        return payload

    new_elements = dict(elements)
    new_relationships: dict = {}
    container_box_for: dict[tuple, str] = {}
    _seq = [0]
    # Object names must be unique across the diagram. Every profile gets its own container,
    # so take the first free ``<class>_<n>``: accessibility_1, accessibility_2, ...
    used_names = {el.get("name") for el in elements.values() if isinstance(el, dict) and el.get("name")}

    def _unique_container_name(container_class: str) -> str:
        base = f"{container_class[0].lower()}{container_class[1:]}"
        n = 1
        while f"{base}_{n}" in used_names:
            n += 1
        name = f"{base}_{n}"
        used_names.add(name)
        return name

    def _ensure_container(user_box_id: str, container_class: str) -> str:
        key = (user_box_id, container_class)
        if key in container_box_for:
            return container_box_for[key]
        box_id = f"reinject_{container_class.lower()}_{_seq[0]}"
        _seq[0] += 1
        new_elements[box_id] = {
            "type": "UserModelName",
            "id": box_id,
            "name": _unique_container_name(container_class),
            "owner": None,
            "bounds": {"x": 0, "y": 0, "width": 200, "height": 50},
            "attributes": [],
            "methods": [],
            "className": container_class,
        }
        container_box_for[key] = box_id
        return box_id

    def _make_link(link_id: str, src_id: str, tgt_id: str) -> dict:
        return {
            "id": link_id,
            "type": "ObjectLink",
            "source": {"element": src_id, "direction": "Right",
                       "bounds": {"x": 0, "y": 0, "width": 0, "height": 0}},
            "target": {"element": tgt_id, "direction": "Left",
                       "bounds": {"x": 0, "y": 0, "width": 0, "height": 0}},
            "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
            "name": "",
            "path": [{"x": 100, "y": 10}, {"x": 0, "y": 10}],
            "isManuallyLayouted": False,
        }

    for rel_id, rel in relationships.items():
        src_id = rel.get("source", {}).get("element", "")
        tgt_id = rel.get("target", {}).get("element", "")
        src_cls = box_class.get(src_id, "")
        tgt_cls = box_class.get(tgt_id, "")

        if src_cls == "User" and tgt_cls in _HIDDEN_CONTAINER_PARENT:
            container_cls = _HIDDEN_CONTAINER_PARENT[tgt_cls]
            container_id = _ensure_container(src_id, container_cls)
            new_relationships[rel_id] = _make_link(rel_id, src_id, container_id)
            child_link_id = f"reinject_link_{_seq[0]}"
            _seq[0] += 1
            new_relationships[child_link_id] = _make_link(child_link_id, container_id, tgt_id)
        elif tgt_cls == "User" and src_cls in _HIDDEN_CONTAINER_PARENT:
            container_cls = _HIDDEN_CONTAINER_PARENT[src_cls]
            container_id = _ensure_container(tgt_id, container_cls)
            new_relationships[rel_id] = _make_link(rel_id, container_id, tgt_id)
            child_link_id = f"reinject_link_{_seq[0]}"
            _seq[0] += 1
            new_relationships[child_link_id] = _make_link(child_link_id, src_id, container_id)
        else:
            new_relationships[rel_id] = rel

    new_model = {**model, "elements": new_elements, "relationships": new_relationships}
    return {**payload, "model": new_model}


def safe_path(base_dir: str, user_filename: str) -> str:
    """Resolve a user-provided filename safely within base_dir."""
    safe_name = os.path.basename(user_filename)
    full_path = os.path.realpath(os.path.join(base_dir, safe_name))
    real_base = os.path.realpath(base_dir)
    # A prefix check on the resolved path, the form CodeQL recognises as a
    # path-injection guard. Another drive never matches; the base itself
    # does not either, unless it is a filesystem root (``/``, ``C:\``).
    if not full_path.startswith(real_base.rstrip(os.sep) + os.sep):
        raise ValueError("Invalid path")
    return full_path


def sanitize_object_model_filename(name: Optional[str]) -> str:
    cleaned = re.sub(r'[^a-zA-Z0-9_-]', '_', (name or "object_model").strip())
    return cleaned or "object_model"


# Root class name of the user metamodel — the box that heads a profile.
_ROOT_CLASS_NAME = "User"
# Identity attribute on the root `User` box that names the profile.
_USER_NAME_ATTRIBUTE = "name"
# Mirror of the frontend `criterionValue` regex (user-profile-graph.ts): splits
# a criterion string "attr <op> value" into (attr, value) on the first operator.
_CRITERION_RE = re.compile(r"^(.*?)(?:<=|>=|==|=|<|>)(.*)$")


def _criterion_value(raw: str, attribute_name: str) -> Optional[str]:
    """Return the value of a named criterion (e.g. ``name = Frenchguy`` → ``Frenchguy``).

    Returns ``None`` when the criterion is for a different attribute, matching
    the frontend reader so backend file names track what the user typed.
    """
    text = raw or ""
    match = _CRITERION_RE.match(text)
    name = (match.group(1) if match else text).strip()
    if name != attribute_name:
        return None
    return (match.group(2) if match else "").strip()


def extract_user_profile_names(json_data: Dict[str, Any]) -> Dict[str, str]:
    """Map each ``User`` box's object name to its human profile name.

    The profile name is carried by a ``name`` ``UserModelAttribute`` on the
    ``User`` box (e.g. "Frenchguy"). It is not a domain property, so
    object-model conversion drops it — we read it straight from the raw diagram
    so output files can be named after the profile ("Frenchguy.json") instead
    of the auto-generated box id ("user_1.json").

    Keyed by the box ``name``, which becomes the generated object's ``id`` and
    thus the ``model.id`` that ``normalize_user_model_output`` matches on. Boxes
    without a filled-in ``name`` attribute are omitted (callers fall back).
    """
    names: Dict[str, str] = {}
    if not isinstance(json_data, dict):
        return names
    model_data = json_data.get("model", {})
    if not isinstance(model_data, dict):
        return names
    elements = model_data.get("elements", {})
    if not elements and isinstance(model_data.get("model"), dict):
        elements = model_data["model"].get("elements", {})
    if not isinstance(elements, dict):
        return names

    for element in elements.values():
        if not isinstance(element, dict):
            continue
        if (
            element.get("type") != "UserModelName"
            or element.get("className") != _ROOT_CLASS_NAME
        ):
            continue
        object_name = element.get("name")
        if not object_name:
            continue
        attribute_ids = element.get("attributes")
        if not isinstance(attribute_ids, list):
            continue
        for attr_id in attribute_ids:
            attr = elements.get(attr_id)
            if not isinstance(attr, dict) or attr.get("type") != "UserModelAttribute":
                continue
            value = _criterion_value(attr.get("name", ""), _USER_NAME_ATTRIBUTE)
            if value:
                names[object_name] = value
                break
    return names


def build_user_model_node(
    object_id: str,
    objects_by_id: Dict[str, Dict[str, Any]],
    include_identity: bool,
    path: Set[str],
) -> Optional[Dict[str, Any]]:
    if object_id in path:
        return None

    obj = objects_by_id.get(object_id)
    if not obj:
        return None

    path.add(object_id)
    try:
        node: Dict[str, Any] = {}
        if include_identity:
            node["id"] = obj.get("id")
            node["class"] = obj.get("class")

        attributes = obj.get("attributes")
        if isinstance(attributes, dict):
            node.update(attributes)

        child_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

        relationships = obj.get("relationships")
        if isinstance(relationships, dict):
            for target_ids in relationships.values():
                if not isinstance(target_ids, list):
                    continue
                for target_id in target_ids:
                    child_obj = objects_by_id.get(target_id)
                    if not child_obj:
                        continue
                    child_node = build_user_model_node(
                        target_id,
                        objects_by_id,
                        include_identity=False,
                        path=path,
                    )
                    if child_node is None:
                        continue
                    key = child_obj.get("class") or child_obj.get("id")
                    if not key:
                        continue
                    child_groups[key].append(child_node)

        for child_key, children in child_groups.items():
            if not children:
                continue
            if len(children) == 1:
                node[child_key] = children[0]
            else:
                node[child_key] = children

        return node
    finally:
        path.remove(object_id)


def build_user_model_hierarchies(document: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build one normalized model tree per ``User`` instance in the document.

    A single UserDiagram canvas can hold several user profiles — one ``User``
    object each. Each becomes its own normalized document (the shared metadata
    of ``document`` minus its flat ``objects`` list, plus a ``model`` tree
    rooted on that ``User``). Callers emit one file per entry, zipping when
    there is more than one.
    """
    objects = document.get("objects")
    if not isinstance(objects, list):
        return []

    objects_by_id: Dict[str, Dict[str, Any]] = {}
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        object_id = obj.get("id")
        if object_id:
            objects_by_id[object_id] = obj

    if not objects_by_id:
        return []

    user_ids = [
        obj_id for obj_id, obj in objects_by_id.items() if obj.get("class") == "User"
    ]
    if not user_ids:
        return []

    hierarchies: List[Dict[str, Any]] = []
    for root_id in user_ids:
        root_model = build_user_model_node(
            root_id, objects_by_id, include_identity=True, path=set()
        )
        if root_model is None:
            continue
        normalized_document = {
            key: value for key, value in document.items() if key != "objects"
        }
        normalized_document["model"] = root_model
        hierarchies.append(normalized_document)
    return hierarchies


_CRITERIA_COMPARATORS = ("<=", ">=", "<", ">")


def user_criteria_comparators(diagram_payload: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Map object name -> {attribute: comparator} for the UserDiagram's non-equality criteria.

    The object model keeps only a criterion's value, so without this ``age > 65``
    reaches the profile document as ``age: 65``.
    """
    model_data = diagram_payload.get("model") if isinstance(diagram_payload, dict) else None
    if not isinstance(model_data, dict):
        return {}
    nodes = model_data.get("nodes") or (model_data.get("model") or {}).get("nodes") or []
    comparators: Dict[str, Dict[str, str]] = defaultdict(dict)
    for node in nodes:
        if not isinstance(node, dict) or node.get("type") != "UserModelName":
            continue
        data = node.get("data") or {}
        owner_name = data.get("name")
        for row in data.get("attributes") or []:
            if not isinstance(row, dict):
                continue
            operator = row.get("attributeOperator")
            name = row.get("name") or ""
            # Rows carry either a bare name (value in ``value``) or a legacy
            # "age > 65" name with the comparator embedded.
            attribute = name.split(operator, 1)[0].strip() if operator and operator in name else name.strip()
            if operator in _CRITERIA_COMPARATORS and attribute and owner_name:
                comparators[owner_name][attribute] = operator
    return dict(comparators)



def build_user_model_hierarchy(document: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Backward-compatible single-root variant: the first ``User`` hierarchy."""
    hierarchies = build_user_model_hierarchies(document)
    return hierarchies[0] if hierarchies else None


def extract_profile_personalization_rules(diagram_payload: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Collect each User's rules without crossing into another User's profile."""
    model = diagram_payload.get('model', {}) if isinstance(diagram_payload, dict) else {}
    if not isinstance(model, dict):
        return {}
    if not model.get('elements') and isinstance(model.get('model'), dict):
        model = model['model']
    elements = model.get('elements') or {}
    relationships = model.get('relationships') or {}
    if not isinstance(elements, dict) or not isinstance(relationships, dict):
        return {}
    boxes = {key: value for key, value in elements.items()
             if isinstance(value, dict) and value.get('type') == 'UserModelName'}
    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for relation in relationships.values():
        if not isinstance(relation, dict):
            continue
        source_end = relation.get('source')
        target_end = relation.get('target')
        if not isinstance(source_end, dict) or not isinstance(target_end, dict):
            continue
        source = source_end.get('element')
        target = target_end.get('element')
        if source in boxes and target in boxes:
            adjacency[source].add(target)
            adjacency[target].add(source)

    result: Dict[str, List[Dict[str, Any]]] = {}
    for root_id, root in boxes.items():
        if root.get('className') != 'User' or not root.get('name'):
            continue
        # The editor captures these before merging singleton boxes, so no
        # original box-level rules are lost during B-UML conversion.
        captured = root.get('profilePersonalizationRules')
        if isinstance(captured, list):
            result[root['name']] = deepcopy(captured)
            continue
        visited = {root_id}
        queue = [root_id]
        rules: List[Dict[str, Any]] = []
        while queue:
            box_id = queue.pop(0)
            box = boxes[box_id]
            class_name = box.get('className') or ''
            if isinstance(box.get('personalization'), dict) and box['personalization']:
                rules.append({'source': 'profile' if box_id == root_id else 'box',
                              'elementId': box.get('id', box_id), 'className': class_name,
                              'rules': deepcopy(box['personalization'])})
            for attr_id in box.get('attributes') or []:
                attribute = elements.get(attr_id)
                if (isinstance(attribute, dict) and attribute.get('type') == 'UserModelAttribute'
                        and isinstance(attribute.get('personalization'), dict) and attribute['personalization']):
                    rules.append({'source': 'attribute', 'elementId': attribute.get('id', attr_id),
                                  'className': class_name, 'attribute': attribute.get('name') or '',
                                  'rules': deepcopy(attribute['personalization'])})
            for neighbor in sorted(adjacency[box_id]):
                if neighbor not in visited and boxes[neighbor].get('className') != 'User':
                    visited.add(neighbor)
                    queue.append(neighbor)
        if rules:
            result[root['name']] = rules
    return result


def normalize_user_model_output(
    object_model,
    temp_dir: str,
    comparators: Optional[Dict[str, Dict[str, str]]] = None,
    profile_names: Optional[Dict[str, str]] = None,
    personalization_rules: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> List[str]:
    """Rewrite the generated JSON so the flat ``objects`` list is folded into a
    hierarchical ``model`` tree rooted on each ``User`` instance.

    Returns the list of JSON basenames written to ``temp_dir``:

    * A single ``User`` (the common case, including every stored single-profile
      diagram) rewrites the generated file in place and returns ``[basename]``.
    * Multiple ``User`` instances (several profiles on one canvas) replace the
      combined file with one file per profile, named after the profile — its
      ``name`` attribute value when known (via ``profile_names``, keyed by the
      root ``model.id``), else the ``model`` name/id — sanitized and then
      de-duplicated with ``_2``, ``_3`` …; returns all basenames so callers zip
      when there is >1.

    Returns ``[]`` when there is nothing to fold (missing/unreadable file, or no
    ``User`` root), leaving whatever the generator wrote untouched.
    """
    profile_names = profile_names or {}
    file_name = sanitize_object_model_filename(getattr(object_model, "name", None))
    json_path = safe_path(temp_dir, f"{file_name}.json")
    if not os.path.isfile(json_path):
        return []

    try:
        with open(json_path, "r", encoding="utf-8") as source:
            document = json.load(source)
    except (OSError, json.JSONDecodeError):
        return []

    for obj in document.get("objects") or []:
        attributes = obj.get("attributes") if isinstance(obj, dict) else None
        if not isinstance(attributes, dict):
            continue
        for attribute, operator in (comparators or {}).get(obj.get("id"), {}).items():
            if attribute in attributes:
                attributes[attribute] = f"{operator} {attributes[attribute]}"

    hierarchies = build_user_model_hierarchies(document)
    if not hierarchies:
        return []

    for hierarchy in hierarchies:
        root_id = (hierarchy.get('model') or {}).get('id')
        rules = (personalization_rules or {}).get(root_id)
        if rules:
            hierarchy['personalizationRules'] = deepcopy(rules)

    # Single profile: keep the original filename and rewrite in place so stored
    # single-User diagrams and existing callers see no behavioral change.
    if len(hierarchies) == 1:
        with open(json_path, "w", encoding="utf-8") as target:
            json.dump(hierarchies[0], target, indent=2, ensure_ascii=False)
        return [f"{file_name}.json"]

    # Multiple profiles: drop the combined file and emit one file per profile,
    # named by the profile's own root name/id so downloads are self-describing.
    try:
        os.remove(json_path)
    except OSError:
        pass

    written: List[str] = []
    used_names: Set[str] = set()
    for index, hierarchy in enumerate(hierarchies):
        model = hierarchy.get("model") if isinstance(hierarchy, dict) else None
        raw_name = None
        if isinstance(model, dict):
            # Prefer the profile's `name` attribute (e.g. "Frenchguy"), read
            # from the raw diagram since conversion drops it; then the model's
            # own name/id (the auto-generated box id, e.g. "user_1").
            raw_name = (
                profile_names.get(model.get("id"))
                or model.get("name")
                or model.get("id")
            )
        base = sanitize_object_model_filename(raw_name or f"user_{index + 1}")

        # De-duplicate names so two profiles never overwrite the same file.
        candidate = base
        suffix = 2
        while candidate in used_names:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used_names.add(candidate)

        basename = f"{candidate}.json"
        out_path = safe_path(temp_dir, basename)
        with open(out_path, "w", encoding="utf-8") as target:
            json.dump(hierarchy, target, indent=2, ensure_ascii=False)
        written.append(basename)

    return written


def generate_user_profile_document(user_profile_model: Dict[str, Any]) -> Dict[str, Any]:
    """Generate the normalized JSON document for a stored user profile diagram.

    Raises:
        ValidationError: if the input payload is not a valid UserDiagram or
            cannot be converted from UML JSON.
        GenerationError: if the JSONObject generator is not configured or
            fails to render the user profile document.
    """
    # Local import to avoid a circular import at package load time:
    # ``backend.config`` -> ``BAFGenerator`` -> ``services.converters`` ->
    # ``services.utils``. Importing here keeps this module safe to eagerly
    # re-export from ``services.utils.__init__``.
    from besser.utilities.web_modeling_editor.backend.config import get_generator_info

    if not isinstance(user_profile_model, dict):
        raise ValidationError("userProfileModel must contain a serialized UserDiagram")

    diagram_title = (
        user_profile_model.get("title")
        or user_profile_model.get("name")
        or user_profile_model.get("id")
        or "UserProfile"
    )
    if isinstance(user_profile_model.get("nodes"), list):
        # A bare v4 model carries its own id/title (a v3 model had neither).
        diagram_title = "UserProfile"
    prepared_payload = {
        "title": diagram_title,
        "diagramType": "UserDiagram",
        "model": deepcopy(user_profile_model),
        "generator": "jsonobject",
    }

    model_section = prepared_payload["model"]
    if isinstance(model_section, dict):
        model_section.setdefault("type", "UserDiagram")

    try:
        with tempfile.TemporaryDirectory(prefix=f"{USER_PROFILE_TEMP_DIR_PREFIX}{uuid.uuid4().hex}_") as temp_dir:
            object_model = process_object_diagram(reinject_hidden_containers(prepared_payload), user_reference_domain_model)
            generator_info = get_generator_info("jsonobject")
            if not generator_info:
                raise GenerationError("JSONObject generator is not configured")
            generator_class = generator_info.generator_class
            generator_instance = generator_class(object_model, output_dir=temp_dir)
            generator_instance.generate()

            normalize_user_model_output(
                object_model, temp_dir, user_criteria_comparators(prepared_payload),
                personalization_rules=extract_profile_personalization_rules(prepared_payload),
            )

            file_name = sanitize_object_model_filename(getattr(object_model, "name", None))
            json_path = safe_path(temp_dir, f"{file_name}.json")
            if not os.path.isfile(json_path):
                raise GenerationError("Failed to render user profile JSON document")

            with open(json_path, "r", encoding="utf-8") as handle:
                return json.load(handle)
    except (ValidationError, GenerationError):
        raise
    except Exception as exc:
        logger.exception("Failed to convert user profile model")
        raise ValidationError(
            "Failed to convert user profile model. Please check the input data."
        ) from exc
