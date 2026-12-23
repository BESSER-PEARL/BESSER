"""
Object diagram processing for converting v4 JSON to BUML format.

Reads the v4 wire shape (``{nodes, edges}``) natively. The v4 spec
collapses ``ObjectAttribute`` rows onto the parent ``objectName`` node's
``data.attributes`` array; we walk that directly. ``referenceDiagramData``
arrives in v4 too (and is consumed by walking its ``nodes``/``edges``
likewise).
"""

import logging

from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import (
    EditorIds, is_valid_element_id,
)
from besser.BUML.metamodel.object import ObjectModel

logger = logging.getLogger(__name__)
from besser.BUML.metamodel.object.builder import ObjectBuilder
from besser.BUML.metamodel.object import Link, LinkEnd
from besser.BUML.metamodel.structural import Class, Element, Metadata
from besser.utilities.web_modeling_editor.backend.services.converters.parsers import parse_attribute
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml._node_helpers import (
    node_data,
)
from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.utils import sanitize_name
from datetime import datetime, timedelta
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml._node_helpers import (
    reject_unreadable_model,
)

# The React Flow frontend creates ``comment`` nodes tethered by
# ``CommentLink`` edges; ``Comments`` / ``Link`` are the legacy spellings.
COMMENT_NODE_TYPES = ("comment", "Comments")
COMMENT_LINK_TYPES = ("CommentLink", "Link")

# UserDiagram links behave exactly like ObjectLink (the frontend registers
# ``UserModelLink`` as an ObjectLink alias).
OBJECT_LINK_TYPES = ("ObjectLink", "UserModelLink")


def get_all_attributes(cls, domain_model):
    """Get all attributes including inherited ones via recursive traversal."""
    attrs = set(cls.attributes)
    for gen in domain_model.generalizations:
        if gen.specific == cls:
            parent_attrs = get_all_attributes(gen.general, domain_model)
            attrs.update(parent_attrs)
    return attrs


# The kind of value named in parse_datetime_value's warning, by the type names it parses.
# The warning names a kind from this table, never the caller's string.
_TEMPORAL_KINDS = {
    "datetime": ("datetime", "DateTimeType"),
    "date": ("date", "DateType"),
    "time": ("time", "TimeType"),
    "timedelta": ("timedelta", "TimeDeltaType"),
}


def _temporal_kind(type_name):
    """The kind in ``_TEMPORAL_KINDS`` that ``type_name`` names, ``"temporal"`` for any other."""
    for kind, type_names in _TEMPORAL_KINDS.items():
        if type_name in type_names:
            return kind
    return "temporal"


def parse_datetime_value(value, type_name):
    """Parse datetime values from string format."""
    if not isinstance(value, str):
        return value
    try:
        if type_name in ['datetime', 'DateTimeType']:
            if 'T' in value:
                if len(value) == 16:
                    return datetime.strptime(value, '%Y-%m-%dT%H:%M')
                elif len(value) == 19:
                    return datetime.strptime(value, '%Y-%m-%dT%H:%M:%S')
                else:
                    clean_value = value.split('.')[0].split('+')[0].split('Z')[0]
                    if len(clean_value) == 16:
                        return datetime.strptime(clean_value, '%Y-%m-%dT%H:%M')
                    else:
                        return datetime.strptime(clean_value, '%Y-%m-%dT%H:%M:%S')
            else:
                try:
                    return datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
                except ValueError:
                    return datetime.strptime(value, '%Y-%m-%d %H:%M')
        elif type_name in ['date', 'DateType']:
            return datetime.strptime(value, '%Y-%m-%d').date()
        elif type_name in ['time', 'TimeType']:
            if len(value.split(':')) == 2:
                return datetime.strptime(value, '%H:%M').time()
            else:
                return datetime.strptime(value, '%H:%M:%S').time()
        elif type_name in ['timedelta', 'TimeDeltaType']:
            if 'day' in value:
                parts = value.split(',')
                days = int(parts[0].split()[0])
                time_part = parts[1].strip() if len(parts) > 1 else "0:00:00"
                time_components = time_part.split(':')
                if len(time_components) == 2:
                    hours, minutes = map(int, time_components)
                    return timedelta(days=days, hours=hours, minutes=minutes)
                else:
                    hours, minutes, seconds = map(int, time_components)
                    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
            else:
                time_components = value.split(':')
                if len(time_components) == 2:
                    hours, minutes = map(int, time_components)
                    return timedelta(hours=hours, minutes=minutes)
                else:
                    hours, minutes, seconds = map(int, time_components)
                    return timedelta(hours=hours, minutes=minutes, seconds=seconds)
    except (ValueError, IndexError):
        logger.warning("Could not parse a %s value; keeping it as text", _temporal_kind(type_name))
        return value

    return value


def _reference_class_name(class_node_id: str, reference_data: dict) -> str:
    """Look up a class node's name in v4 reference diagram data."""
    if not isinstance(reference_data, dict):
        return ""
    for node in reference_data.get("nodes") or []:
        if node.get("id") != class_node_id:
            continue
        if node.get("type") == "class":
            return (node.get("data") or {}).get("name", "")
    return ""


def _reference_association_name(assoc_id: str, reference_data: dict) -> str:
    """Look up an association edge's name in v4 reference diagram data."""
    if not isinstance(reference_data, dict):
        return ""
    for edge in reference_data.get("edges") or []:
        if edge.get("id") != assoc_id:
            continue
        return (edge.get("data") or {}).get("name", "")
    return ""


def _is_shared_domain_model(domain_model) -> bool:
    """Return True if *domain_model* is a process-wide model shared across requests.

    The user reference domain model is a module-level global, so per-request
    processing must never mutate it.
    """
    return domain_model is user_reference_domain_model


def _index_elements(elements):
    """Preserve the first match for each identifier and fallback name."""
    by_id, by_name = {}, {}
    for element in elements:
        if element.id:
            by_id.setdefault(element.id, element)
        by_name.setdefault(element.name, element)
    return by_id, by_name


def _append_description(element, text):
    """Append *text* to the metadata description of *element*."""
    if not element.metadata:
        element.metadata = Metadata(description=text)
    elif element.metadata.description:
        element.metadata.description += f"\n{text}"
    else:
        element.metadata.description = text


def _is_kind_of(classifier, end_type) -> bool:
    """True when *classifier* is *end_type* or one of its specializations, at any depth."""
    return classifier == end_type or end_type in classifier.all_parents()


def _link_end_pair(association, source_obj, target_obj, link_name=""):
    """``((end, source_obj), (end, target_obj))`` for a link drawn from *source_obj* to *target_obj*, or None.

    The source's end comes first, so a link keeps the direction it was drawn in. The two objects take two
    different ends, also on a self-association. A link named after an end leads to that end, as B-UML code
    writes it (``ana.child = ben``); otherwise ends are tried by name for a stable choice.
    """
    ends = sorted(association.ends, key=lambda end: (end.name == link_name, end.name or ""))
    if len(ends) != 2:
        return None
    for source_end, target_end in (ends, ends[::-1]):
        if (_is_kind_of(source_obj.classifier, source_end.type)
                and _is_kind_of(target_obj.classifier, target_end.type)):
            return (source_end, source_obj), (target_end, target_obj)
    return None


def process_object_diagram(json_data, domain_model):
    """Process an Object Diagram in the v4 wire shape and return an ObjectModel."""
    reject_unreadable_model(json_data, "ObjectDiagram")
    if domain_model is None:
        raise ConversionError(
            "Object diagram processing requires a reference class diagram (domain model). "
            "Please ensure a ClassDiagram is provided or linked as reference data."
        )

    title = sanitize_name(json_data.get('title', 'Generated_Object_Model'))

    object_model = ObjectModel(title)
    model_data = json_data.get('model', {}) or {}
    nodes = model_data.get('nodes') or []
    edges = model_data.get('edges') or []
    if not isinstance(nodes, list):
        nodes = []
    if not isinstance(edges, list):
        edges = []

    reference_data = model_data.get('referenceDiagramData', {}) or {}

    # If nodes is empty, try the nested structure some exporters use
    if not nodes and isinstance(model_data.get('model'), dict):
        nested_model = model_data.get('model')
        nodes = nested_model.get('nodes') or []
        edges = nested_model.get('edges') or []
        reference_data = nested_model.get('referenceDiagramData', reference_data)

    # Keep lookups local to this import. A reference model can change between requests.
    classes_by_id, classes_by_name = _index_elements(
        t for t in domain_model.types if isinstance(t, Class)
    )
    attribute_indexes = {}
    sorted_associations = None

    # Track objects by node id for link creation.
    objects_by_id = {}
    # Objects and links take the id of the editor element they are built from, so a
    # validation finding can point at it.
    link_ids = EditorIds()

    comment_nodes = {}
    comment_links = {}

    for node in nodes:
        node_type = node.get("type")
        node_id = node.get("id")
        data = node_data(node)

        if node_type in COMMENT_NODE_TYPES:
            comment_nodes[node_id] = (data.get("name") or "").strip()
            continue

        if node_type not in ("objectName", "UserModelName"):
            continue

        object_name = data.get("name", "") or ""
        class_id = data.get("classId")

        # By element id first (survives a rename), then by the class name in
        # the reference data or on the object.
        class_obj = classes_by_id.get(class_id)
        class_name = None
        if not class_obj and class_id and reference_data:
            class_name = _reference_class_name(class_id, reference_data)
        if not class_obj and not class_name:
            class_name = data.get("className")
        if not class_obj and class_name:
            class_obj = classes_by_name.get(class_name)
        if not class_obj:
            class_obj = classes_by_name.get(object_name)
        if not class_obj:
            raise ConversionError(
                f"Could not find class for object '{object_name}' with class ID '{class_id}'. "
                "Ensure either reference diagram data or explicit class names are provided."
            )

        builder = ObjectBuilder(class_obj).name(object_name)

        attributes_dict = {}
        for attr in data.get("attributes") or []:
            attr_string = attr.get("name", "") or ""
            attr_name = None
            value = None
            if node_type == "objectName":
                # v4 inspector rows carry the value in a separate
                # ``value`` field (``ObjectNodeAttribute`` in
                # packages/library/lib/types/nodes/NodeProps.ts); legacy
                # rows bake a combined "name = value" string into ``name``.
                split_value = attr.get("value")
                # Legacy combined format: "name = value".
                if " = " in attr_string:
                    attr_part, value_part = attr_string.split(" = ", 1)
                    if split_value is None:
                        split_value = value_part.strip()
                    attr_string = attr_part.strip()
                value = split_value
                try:
                    _, attr_name, _ = parse_attribute(attr_string, domain_model)
                except Exception as e:
                    logger.warning(
                        "Could not process attribute '%s' for object '%s': %s",
                        attr_string, object_name, e,
                    )
                    continue
            else:  # UserModelName
                # v4 inspector rows carry ``value`` (preferred) /
                # ``defaultValue`` plus an ``attributeOperator`` comparator
                # (``UserModelAttributeRow``). Legacy rows bake
                # "name <op> value" into ``name``.
                operator_str = attr.get("attributeOperator", "==")
                attr_name = attr_string.strip()
                embedded_value = None
                # The name string can embed the operator in two forms: the
                # stored symbol (e.g. "age == 22", from manual edits) or the
                # editor's displayed equality symbol (a single '=', e.g.
                # "age = 22", from the modeling agent). Try the stored
                # operator first so "age == 22" is not split on its first '=';
                # fall back to '=' for equality so agent-generated criteria
                # are still parsed instead of dropped.
                candidate_operators = [operator_str]
                if operator_str == "==":
                    candidate_operators.append("=")
                for candidate in candidate_operators:
                    if candidate and candidate in attr_name:
                        attr_part, value_part = attr_name.split(candidate, 1)
                        attr_name = attr_part.strip()
                        embedded_value = value_part.strip()
                        break
                value = attr.get("value")
                if value is None:
                    value = attr.get("defaultValue")
                if value is None:
                    value = embedded_value if embedded_value else attr.get("attributeValue")

            # Skip values left blank in the editor (e.g. "age = "): an empty
            # value is "no constraint", not a value to type-convert, so it
            # must not raise on int/float parsing.
            if attr_name and value not in (None, ""):
                # The class's (or an ancestor's) attribute: by attributeId
                # first, then by name.
                if class_obj not in attribute_indexes:
                    attribute_indexes[class_obj] = _index_elements(get_all_attributes(class_obj, domain_model))
                attrs_by_id, attrs_by_name = attribute_indexes[class_obj]
                property_obj = attrs_by_id.get(attr.get("attributeId"))
                if property_obj is None:
                    property_obj = attrs_by_name.get(attr_name)

                if property_obj:
                    converted_value = value
                    if hasattr(property_obj.type, 'literals'):
                        try:
                            for literal in property_obj.type.literals:
                                if literal.name == value:
                                    converted_value = literal
                                    break
                            else:
                                converted_value = getattr(property_obj.type, value)
                        except (AttributeError, StopIteration):
                            logger.warning(
                                "Enumeration literal '%s' not found in %s",
                                value, property_obj.type.name,
                            )
                            converted_value = value
                    elif hasattr(property_obj.type, 'name'):
                        type_name = (
                            property_obj.type.name
                            if hasattr(property_obj.type, 'name')
                            else str(property_obj.type)
                        )
                        if type_name in ['int', 'IntegerType']:
                            try:
                                converted_value = int(value)
                            except (TypeError, ValueError) as exc:
                                raise ConversionError(
                                    f"Object '{object_name}' (class '{class_obj.name}'): "
                                    f"attribute '{attr_name}' expects an integer, "
                                    f"but received {value!r}."
                                ) from exc
                        elif type_name in ['float', 'FloatType']:
                            try:
                                converted_value = float(value)
                            except (TypeError, ValueError) as exc:
                                raise ConversionError(
                                    f"Object '{object_name}' (class '{class_obj.name}'): "
                                    f"attribute '{attr_name}' expects a number, "
                                    f"but received {value!r}."
                                ) from exc
                        elif type_name in ['bool', 'BooleanType']:
                            if isinstance(value, str):
                                converted_value = value.lower() in ['true', '1', 'yes']
                            else:
                                converted_value = bool(value)
                        elif type_name in ['datetime', 'DateTimeType', 'date', 'DateType', 'time', 'TimeType', 'timedelta', 'TimeDeltaType']:
                            converted_value = parse_datetime_value(value, type_name)
                    attributes_dict[property_obj.name] = converted_value

        if attributes_dict:
            builder = builder.attributes(**attributes_dict)

        try:
            obj = builder.build()
        except (TypeError, ValueError) as exc:
            raise ConversionError(
                f"Object '{object_name}' (class '{class_obj.name}'): {exc}", element_ids=(node_id,)
            ) from exc
        logger.debug("Created object '%s' of class '%s'", object_name, class_obj.name)

        if is_valid_element_id(node_id):
            # ``obj.id = ...`` would set the value of an attribute named "id"; the setter sets the element id.
            Element.id.fset(obj, node_id)
        object_model.add_object(obj)
        objects_by_id[node_id] = obj

    # Process links (edges).
    for edge in edges:
        edge_type = edge.get("type")
        if edge_type in COMMENT_LINK_TYPES:
            source_id = edge.get("source")
            target_id = edge.get("target")
            comment_id = None
            target = None
            if source_id in comment_nodes:
                comment_id = source_id
                target = target_id
            elif target_id in comment_nodes:
                comment_id = target_id
                target = source_id
            if comment_id and target:
                comment_links.setdefault(comment_id, []).append(target)
            continue

        if edge_type in OBJECT_LINK_TYPES:
            source_id = edge.get("source")
            target_id = edge.get("target")
            edge_data = edge.get("data") or {}
            link_name = edge_data.get("name", "") or ""
            association_id = edge_data.get("associationId")

            source_obj = objects_by_id.get(source_id)
            target_obj = objects_by_id.get(target_id)
            if not source_obj or not target_obj:
                raise ConversionError(
                    f"Could not find objects for link '{link_name}'. Please ensure all objects in the link exist in the diagram.",
                    element_ids=(edge.get("id"),),
                )

            association_obj = None
            if association_id:
                if hasattr(domain_model, 'association_by_id') and domain_model.association_by_id:
                    association_obj = domain_model.association_by_id.get(association_id)
                if not association_obj and reference_data:
                    assoc_name = _reference_association_name(association_id, reference_data)
                    if assoc_name:
                        for assoc in domain_model.associations:
                            if assoc.name == assoc_name:
                                association_obj = assoc
                                break

            if not association_obj:
                # Associations are a set: take them by name, so the same diagram always picks the same one.
                if sorted_associations is None:
                    sorted_associations = sorted(domain_model.associations, key=lambda a: a.name or "")
                pairs = [(assoc, _link_end_pair(assoc, source_obj, target_obj, link_name))
                         for assoc in sorted_associations]
                fitting = [(assoc, pair) for assoc, pair in pairs if pair]
                # A link named after one of them, or after the end it leads to, is a link of that association.
                association_obj = next(
                    (assoc for assoc, _ in fitting if assoc.name == link_name),
                    next((assoc for assoc, (_, (target_end, _)) in fitting if target_end.name == link_name),
                         fitting[0][0] if fitting else None),
                )

            if association_obj:
                pair = _link_end_pair(association_obj, source_obj, target_obj, link_name)
                link_ends = [
                    LinkEnd(name=f"{end.name}_end", association_end=end, object=obj) for end, obj in pair or ()
                ]

                if len(link_ends) == 2:
                    # Object names may be display names with spaces ("Alice Smith"); a link name may not.
                    link_display_name = link_name if link_name else sanitize_name(
                        f"{source_obj.name}_{target_obj.name}_link"
                    )
                    link = Link(name=link_display_name, association=association_obj, connections=link_ends)
                    link_ids.assign(link, edge.get("id"))
                else:
                    raise ConversionError(
                        f"Expected 2 link ends but got {len(link_ends)} for link '{link_name}'. There may be an issue with the association structure.",
                        element_ids=(edge.get("id"),),
                    )
            else:
                raise ConversionError(
                    f"Could not find association for link '{link_name}'. Please ensure all links correspond to valid associations in the class diagram.",
                    element_ids=(edge.get("id"),),
                )

    # Comments linked to objects are recorded on the object's class. A class of a
    # shared domain model (the module-level user reference model behind
    # UserDiagrams) is never annotated: mutating it would leak this request's
    # comments into every later and concurrent request, so such a comment is
    # kept on this request's object model instead. (Objects cannot carry
    # metadata themselves: their attribute access is mapped onto slots/links.)
    annotate_classifiers = not _is_shared_domain_model(domain_model)
    for comment_id, comment_text in comment_nodes.items():
        linked_objects = [
            objects_by_id[element_id]
            for element_id in comment_links.get(comment_id, ())
            if element_id in objects_by_id
        ]
        if linked_objects and annotate_classifiers:
            for obj in linked_objects:
                _append_description(obj.classifier, comment_text)
        elif comment_id not in comment_links or linked_objects:
            # Unlinked, or linked to objects of a shared model: keep it once
            # on the object model.
            _append_description(object_model, comment_text)

    return object_model
