"""
Object diagram processing for converting JSON to BUML format.
"""

import logging

from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.BUML.metamodel.object import ObjectModel

logger = logging.getLogger(__name__)
from besser.BUML.metamodel.object.builder import ObjectBuilder
from besser.BUML.metamodel.object import Link, LinkEnd
from besser.BUML.metamodel.structural import Metadata
from besser.utilities.web_modeling_editor.backend.services.converters.parsers import parse_attribute
from besser.utilities.web_modeling_editor.backend.constants.user_buml_model import (
    domain_model as user_reference_domain_model,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.utils import sanitize_name
from datetime import datetime, timedelta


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
    try:
        if type_name in ['datetime', 'DateTimeType']:
            # Try different datetime formats
            if 'T' in value:
                if len(value) == 16:  # Format: YYYY-MM-DDTHH:MM
                    return datetime.strptime(value, '%Y-%m-%dT%H:%M')
                elif len(value) == 19:  # Format: YYYY-MM-DDTHH:MM:SS
                    return datetime.strptime(value, '%Y-%m-%dT%H:%M:%S')
                else:  # Try with milliseconds or other formats
                    # Remove milliseconds and timezone info for parsing
                    clean_value = value.split('.')[0].split('+')[0].split('Z')[0]
                    if len(clean_value) == 16:  # After cleaning, check if it's YYYY-MM-DDTHH:MM
                        return datetime.strptime(clean_value, '%Y-%m-%dT%H:%M')
                    else:
                        return datetime.strptime(clean_value, '%Y-%m-%dT%H:%M:%S')
            else:
                # Try other common formats
                try:
                    return datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
                except ValueError:
                    # Try without seconds
                    return datetime.strptime(value, '%Y-%m-%d %H:%M')
        elif type_name in ['date', 'DateType']:
            return datetime.strptime(value, '%Y-%m-%d').date()
        elif type_name in ['time', 'TimeType']:
            # Try different time formats
            if len(value.split(':')) == 2:  # Format: HH:MM
                return datetime.strptime(value, '%H:%M').time()
            else:  # Format: HH:MM:SS
                return datetime.strptime(value, '%H:%M:%S').time()
        elif type_name in ['timedelta', 'TimeDeltaType']:
            # Parse timedelta from string (e.g., "1 day, 2:30:00", "2:30:00", or "1:30")
            if 'day' in value:
                parts = value.split(',')
                days = int(parts[0].split()[0])
                time_part = parts[1].strip() if len(parts) > 1 else "0:00:00"
                time_components = time_part.split(':')
                if len(time_components) == 2:  # HH:MM format
                    hours, minutes = map(int, time_components)
                    return timedelta(days=days, hours=hours, minutes=minutes)
                else:  # HH:MM:SS format
                    hours, minutes, seconds = map(int, time_components)
                    return timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
            else:
                time_components = value.split(':')
                if len(time_components) == 2:  # HH:MM format
                    hours, minutes = map(int, time_components)
                    return timedelta(hours=hours, minutes=minutes)
                else:  # HH:MM:SS format
                    hours, minutes, seconds = map(int, time_components)
                    return timedelta(hours=hours, minutes=minutes, seconds=seconds)
    except (ValueError, IndexError):
        logger.warning("Could not parse a %s value; keeping it as text", _temporal_kind(type_name))
        return value

    return value


def _is_shared_domain_model(domain_model) -> bool:
    """Return True if *domain_model* is a process-wide model shared across requests.

    The user reference domain model is a module-level global, so per-request
    processing must never mutate it.
    """
    return domain_model is user_reference_domain_model


def _find_by_id(elements, element_id):
    """The element whose ``id`` (its class-diagram element id) is *element_id*, else None."""
    if not element_id:
        return None
    return next((e for e in elements if getattr(e, "id", None) == element_id), None)


def _append_description(element, text):
    """Append *text* to the metadata description of *element*."""
    if not element.metadata:
        element.metadata = Metadata(description=text)
    elif element.metadata.description:
        element.metadata.description += f"\n{text}"
    else:
        element.metadata.description = text


def process_object_diagram(json_data, domain_model):
    """Process Object Diagram specific elements and return an ObjectModel.

    Args:
        json_data: The JSON payload describing the object diagram.
        domain_model: A ``DomainModel`` instance that provides the class
            definitions referenced by objects in the diagram.  This parameter
            is required; passing ``None`` will raise a ``ConversionError``
            with a clear message.

    Raises:
        ConversionError: If *domain_model* is ``None`` or does not expose the
            expected interface.
    """
    if domain_model is None:
        raise ConversionError(
            "Object diagram processing requires a reference class diagram (domain model). "
            "Please ensure a ClassDiagram is provided or linked as reference data."
        )

    title = sanitize_name(json_data.get('title', 'Generated_Object_Model'))

    object_model = ObjectModel(title)
    # Get elements, relationships, and reference data from the JSON payload
    model_data = json_data.get('model', {})
    elements = model_data.get('elements', {})
    relationships = model_data.get('relationships', {})
    reference_data = model_data.get('referenceDiagramData', {})

    # If elements is empty, try the nested structure some exporters use
    if not elements and isinstance(model_data.get('model'), dict):
        nested_model = model_data.get('model')
        elements = nested_model.get('elements', {})
        relationships = nested_model.get('relationships', {})
        reference_data = nested_model.get('referenceDiagramData', reference_data)

    # Track objects by their ID for link creation
    objects_by_id = {}

    # Build a class name lookup for O(1) attribute property resolution
    # (get_all_attributes already traverses generalizations, so we just need fast class lookups)

    # Store comments for later processing
    comment_elements = {}  # {comment_id: comment_text}
    comment_links = {}  # {comment_id: [linked_element_ids]}

    # First pass: Create objects using fluent API
    for element_id, element in elements.items():
        # Collect comments
        if element.get("type") == "Comments":
            comment_text = element.get("name", "").strip()
            comment_elements[element_id] = comment_text
            continue

        if element.get("type") == "ObjectName" or element.get("type") == "UserModelName":
            # Extract object name and class ID
            object_name = element.get("name", "")
            class_id = element.get("classId")

            # Find the corresponding class in the domain model using classId:
            # by element id first (survives a rename), then by the class name
            # in the reference data or on the object.
            class_obj = _find_by_id(domain_model.get_classes(), class_id)
            class_name = None
            if not class_obj and class_id and reference_data:
                reference_elements = reference_data.get('elements', {})
                class_element = reference_elements.get(class_id)
                if class_element:
                    class_name = class_element.get("name", "")
            if not class_obj and not class_name:
                class_name = element.get("className")

            if not class_obj and class_name:
                class_obj = domain_model.get_class_by_name(class_name)

            if not class_obj:
                # Fall back to searching by object name if class lookup fails
                class_obj = domain_model.get_class_by_name(object_name)

            if not class_obj:
                raise ConversionError(
                    f"Could not find class for object '{object_name}' with class ID '{class_id}'. "
                    "Ensure either reference diagram data or explicit class names are provided."
                )

            # Create object using fluent API
            builder = ObjectBuilder(class_obj).name(object_name)

            # Process object attributes (slots) and add them to builder
            attributes_dict = {}
            for attr_id in element.get("attributes", []):
                attr_element = elements.get(attr_id)
                if not attr_element:
                    continue

                attr_type = attr_element.get("type")
                attr_string = attr_element.get("name", "")
                attr_name = None
                value = None

                if attr_type == "ObjectAttribute":
                    # Format: "+ name: type = value"
                    if " = " in attr_string:
                        attr_part, value_part = attr_string.split(" = ", 1)
                        value = value_part.strip()
                        attr_string = attr_part.strip()
                    try:
                        _, attr_name, _ = parse_attribute(attr_string, domain_model)
                    except Exception as e:
                        logger.warning("Could not process attribute '%s' for object '%s': %s", attr_string, object_name, e)
                        continue
                elif attr_type == "UserModelAttribute":
                    operator = attr_element.get("attributeOperator", "==")
                    # The name string can embed the operator in two forms: the
                    # stored symbol (e.g. "age == 22", produced by manual edits)
                    # or the editor's displayed equality symbol (a single '=',
                    # e.g. "age = 22", produced by the modeling agent). Try the
                    # stored operator first so "age == 22" is not split on its
                    # first '=' (which captured "= 22" as the value and broke
                    # type conversion). Fall back to the displayed '=' for
                    # equality, so agent-generated criteria are still parsed
                    # instead of dropped.
                    candidate_operators = [operator]
                    if operator == "==":
                        candidate_operators.append("=")
                    for candidate in candidate_operators:
                        if candidate and candidate in attr_string:
                            attr_part, value_part = attr_string.split(candidate, 1)
                            attr_name = attr_part.strip()
                            value = value_part.strip()
                            break
                    else:
                        attr_name = attr_string.strip()
                        value = attr_element.get("attributeValue")
                else:
                    continue

                # Skip criteria left blank in the editor (e.g. "age = "): an
                # empty value is "no constraint", not a value to type-convert,
                # so it must not raise on int/float parsing.
                if attr_name and value not in (None, ""):
                    # Find the corresponding property in the class or its
                    # ancestors: by attributeId first, then by name.
                    all_attrs = get_all_attributes(class_obj, domain_model)
                    property_obj = _find_by_id(all_attrs, attr_element.get("attributeId"))
                    if property_obj is None:
                        for prop in all_attrs:
                            if prop.name == attr_name:
                                property_obj = prop
                                break

                    if property_obj:
                        # Convert value to appropriate type
                        converted_value = value

                        # Check if the property type is an enumeration
                        if hasattr(property_obj.type, 'literals'):  # This is an enumeration
                            try:
                                for literal in property_obj.type.literals:
                                    if literal.name == value:
                                        converted_value = literal
                                        break
                                else:
                                    converted_value = getattr(property_obj.type, value)
                            except (AttributeError, StopIteration):
                                logger.warning("Enumeration literal '%s' not found in %s", value, property_obj.type.name)
                                converted_value = value
                        elif hasattr(property_obj.type, 'name'):
                            type_name = property_obj.type.name if hasattr(property_obj.type, 'name') else str(property_obj.type)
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
                                converted_value = value.lower() in ['true', '1', 'yes']
                            elif type_name in ['datetime', 'DateTimeType', 'date', 'DateType', 'time', 'TimeType', 'timedelta', 'TimeDeltaType']:
                                converted_value = parse_datetime_value(value, type_name)

                        attributes_dict[property_obj.name] = converted_value

            # Add attributes to builder if any were found
            if attributes_dict:
                builder = builder.attributes(**attributes_dict)

            # Build the object. Translate metamodel TypeError/ValueError (e.g. a
            # datetime/enum value the upstream conversion let through and the
            # metamodel rejected) into a ConversionError carrying the object
            # context, so the user sees a 400 with a clear message instead of a
            # 500 internal error.
            try:
                obj = builder.build()
            except (TypeError, ValueError) as exc:
                raise ConversionError(
                    f"Object '{object_name}' (class '{class_obj.name}'): {exc}"
                ) from exc
            logger.debug("Created object '%s' of class '%s'", object_name, class_obj.name)

            # Add the object to the model and track it
            object_model.add_object(obj)
            objects_by_id[element_id] = obj
    # Second pass: Create links between objects
    for rel_id, relationship in relationships.items():
        # Handle Link (comment links)
        if relationship.get("type") == "Link":
            source_element_id = relationship.get("source", {}).get("element")
            target_element_id = relationship.get("target", {}).get("element")

            # Determine which is the comment and which is the target
            comment_id = None
            target_id = None

            if source_element_id in comment_elements:
                comment_id = source_element_id
                target_id = target_element_id
            elif target_element_id in comment_elements:
                comment_id = target_element_id
                target_id = source_element_id

            if comment_id and target_id:
                if comment_id not in comment_links:
                    comment_links[comment_id] = []
                comment_links[comment_id].append(target_id)

            continue

        if relationship.get("type") == "ObjectLink":
            source_id = relationship.get("source", {}).get("element")
            target_id = relationship.get("target", {}).get("element")
            link_name = relationship.get("name", "")
            association_id = relationship.get("associationId")

            source_obj = objects_by_id.get(source_id)
            target_obj = objects_by_id.get(target_id)

            if not source_obj or not target_obj:
                raise ConversionError(
                    f"Could not find objects for link '{link_name}'. Please ensure all objects in the link exist in the diagram."
                )
          # Find the corresponding association in the domain model
            association_obj = None
            if association_id:
                # First try to find the association directly by ID from the domain model
                if hasattr(domain_model, 'association_by_id') and domain_model.association_by_id:
                    association_obj = domain_model.association_by_id.get(association_id)

                # If not found by direct ID lookup, try the reference diagram approach
                if not association_obj:
                    # Look for the association by ID in the reference diagram data
                    reference_data = json_data.get('model', {}).get('referenceDiagramData', {})
                    if reference_data:
                        reference_relationships = reference_data.get('relationships', {})
                        assoc_element = reference_relationships.get(association_id)
                        if assoc_element:
                            # Found association in reference data
                            assoc_name = assoc_element.get("name", "")
                            # Only try to find by name if the association name is not empty
                            if assoc_name:
                                # Try to find the association by name
                                for assoc in domain_model.associations:
                                    if assoc.name == assoc_name:
                                        association_obj = assoc
                                        break

            # If still not found, try to find association by matching the connected classes
            if not association_obj:
                for assoc in domain_model.associations:
                    # Check if this association connects the right classes
                    end_types = {end.type for end in assoc.ends}
                    if (source_obj.classifier in end_types and target_obj.classifier in end_types):
                        association_obj = assoc
                        break

            if association_obj:
                # Create link using association ends
                link_ends = []
                for end in association_obj.ends:
                    # Check if end type matches source object (considering inheritance)
                    source_matches = False
                    if end.type == source_obj.classifier:
                        source_matches = True
                    else:
                        # Check if source object's class inherits from end type
                        for gen in domain_model.generalizations:
                            if gen.specific == source_obj.classifier and gen.general == end.type:
                                source_matches = True
                                break

                    # Check if end type matches target object (considering inheritance)
                    target_matches = False
                    if end.type == target_obj.classifier:
                        target_matches = True
                    else:
                        # Check if target object's class inherits from end type
                        for gen in domain_model.generalizations:
                            if gen.specific == target_obj.classifier and gen.general == end.type:
                                target_matches = True
                                break

                    if source_matches:
                        link_end = LinkEnd(name=f"{end.name}_end", association_end=end, object=source_obj)
                        link_ends.append(link_end)
                        logger.debug("Created link end for source: %s_end", end.name)
                    elif target_matches:
                        link_end = LinkEnd(name=f"{end.name}_end", association_end=end, object=target_obj)
                        link_ends.append(link_end)

                if len(link_ends) == 2:
                    # Use link_name if provided, otherwise generate a default name
                    # Object names may be display names with spaces ("Alice Smith"); a link name may not.
                    link_display_name = link_name if link_name else sanitize_name(
                        f"{source_obj.name}_{target_obj.name}_link"
                    )
                    Link(name=link_display_name, association=association_obj, connections=link_ends)
                    # Links are automatically added to objects via the Link constructor
                else:
                    raise ConversionError(
                        f"Expected 2 link ends but got {len(link_ends)} for link '{link_name}'. There may be an issue with the association structure."
                    )
            else:
                raise ConversionError(
                    f"Could not find association for link '{link_name}'. Please ensure all links correspond to valid associations in the class diagram."
                )

    # Comments linked to objects are recorded on the object's class. A class of a
    # shared domain model (the module-level user reference model behind
    # UserDiagrams) is never annotated: mutating it would leak this request's
    # comments into every later and concurrent request, so such a comment is
    # kept on this request's object model instead. (Objects cannot carry
    # metadata themselves: their attribute access is mapped onto slots/links.)
    annotate_classifiers = not _is_shared_domain_model(domain_model)
    for comment_id, comment_text in comment_elements.items():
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
