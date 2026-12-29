"""
Class diagram processing for converting JSON to BUML format.

Reads the v4 wire shape (``{nodes, edges}``) natively. See
``docs/source/migrations/uml-v4-shape.md`` for the spec.
"""

import hashlib
import json
import logging
from typing import Any, Callable, Optional, Union

from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import (
    ConversionProblems, generalization_layout_key, type_layout_key,
)

logger = logging.getLogger(__name__)

from besser.BUML.metamodel.structural import (
    DomainModel, Class, Enumeration, Property, Method, BinaryAssociation,
    Generalization, PrimitiveDataType, EnumerationLiteral, AssociationClass,
    Metadata, Parameter, MethodImplementationType, Type, ValidationIssue,
)
from besser.utilities.web_modeling_editor.backend.services.converters.parsers import (
    parse_attribute_text, parse_method, parse_multiplicity,
    legacy_body_only_to_text, process_ocl_constraints, resolve_type_name,
)
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml._node_helpers import (
    absolute_bounds, node_data,
)
from besser.utilities.web_modeling_editor.backend.constants.constants import VALID_PRIMITIVE_TYPES, VISIBILITY_MAP
from besser.BUML.notations.ocl.api import blank_comments
from besser.BUML.notations.ocl.error_handling import BOCLSyntaxError
from besser.utilities.utils import parse_iso_timestamp
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.utils import sanitize_name
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml._node_helpers import (
    reject_unreadable_model,
)

# The React Flow frontend creates ``comment`` nodes tethered by
# ``CommentLink`` edges; ``Comments`` / ``Link`` are the legacy v3-flavoured
# spellings still produced by older fixtures. Accept both on read.
COMMENT_NODE_TYPES = ("comment", "Comments")
COMMENT_LINK_TYPES = ("CommentLink", "Link")

NODE_STYLE_KEYS = ("fillColor", "strokeColor", "textColor", "highlight")


def _node_layout(node: dict, nodes_by_id: dict) -> dict:
    """Layout stash of a class or enumeration node: absolute bounds (the
    package is not re-emitted) and its colours."""
    layout = absolute_bounds(node, nodes_by_id)
    data = node_data(node)
    layout.update({key: data[key] for key in NODE_STYLE_KEYS if key in data})
    return layout


def parse_method_signature_from_code(
    method_code: str,
    domain_model: DomainModel,
    type_lookup: Optional[dict[str, Type]] = None,
) -> Optional[tuple[str, list[dict[str, str]], Optional[str]]]:
    """Extract method signature from code text when diagram name/signature is malformed."""
    if not isinstance(method_code, str) or not method_code.strip():
        return None

    # String-based parsing to avoid ReDoS on untrusted input
    def_idx = method_code.find("def ")
    if def_idx == -1:
        return None
    after_def = method_code[def_idx + 4:].lstrip()
    paren_open = after_def.find("(")
    if paren_open == -1:
        return None
    method_name = after_def[:paren_open].strip()
    if not method_name or not method_name.replace("_", "").isalnum():
        return None
    paren_close = after_def.find(")", paren_open)
    if paren_close == -1:
        return None
    params_text = after_def[paren_open + 1:paren_close]
    after_paren = after_def[paren_close + 1:].lstrip()
    return_type = None
    if after_paren.startswith("->"):
        ret_text = after_paren[2:]
        end = len(ret_text)
        for ch in (":", "{", "\n"):
            pos = ret_text.find(ch)
            if pos != -1 and pos < end:
                end = pos
        return_type = ret_text[:end].strip() or None
    signature = f"{method_name.strip()}({(params_text or '').strip()})"
    if return_type:
        signature_with_return = f"{signature}: {return_type.strip()}"
    else:
        signature_with_return = signature

    try:
        _, parsed_name, parsed_parameters, parsed_return_type = parse_method(signature_with_return, domain_model, type_lookup=type_lookup)
    except ValueError:
        # Some BAL snippets use return markers that are not BUML type names (e.g., "nothing").
        _, parsed_name, parsed_parameters, parsed_return_type = parse_method(signature, domain_model, type_lookup=type_lookup)

    parsed_parameters = [
        param for param in parsed_parameters if param.get("name") not in {"self", "cls", "this"}
    ]
    return parsed_name, parsed_parameters, parsed_return_type


def _build_type_lookup(domain_model: DomainModel) -> dict[str, Union[Class, Enumeration]]:
    """Build a name-to-type lookup dict for O(1) type resolution."""
    return {
        t.name: t
        for t in domain_model.types
        if isinstance(t, (Enumeration, Class))
    }


def _refused_types(nodes: list[dict]) -> dict[str, Class]:
    """A stand-in for each drawn class and enumeration, by name: the ones in the model are preferred to it."""
    return {
        (node_data(node).get("name") or "").strip(): Class("...")
        for node in nodes
        if node.get("type") == "class" and _class_v4_kind(node) in ("Class", "AbstractClass", "Enumeration")
    }


def _resolve_type(type_name: str, type_lookup: dict[str, Union[Class, Enumeration]], owner: str) -> Type:
    """Resolve the type name ``owner`` (``"attribute 'Book.pages'"``) states to a metamodel type object."""
    if not isinstance(type_name, str):
        raise ConversionError(f"Invalid type {type_name!r} of {owner}: a type must be given as a string.")
    try:
        name = resolve_type_name(type_name, type_lookup)
    except ValueError as e:
        raise ConversionError(f"Unknown type '{type_name}' of {owner}: {e}.") from e
    resolved = type_lookup.get(name)
    return resolved if resolved is not None else PrimitiveDataType(name)


def _parse_range_bound(value: Any, class_name: str, attr_name: str, key: str) -> Optional[Union[int, float]]:
    """Read one optional value-range bound (``minValue`` / ``maxValue``) of a ClassAttribute.

    ``None`` and an empty string mean no bound. A number is kept as is, and a numeric
    string (an older or hand-written save) is parsed. Anything else is a ConversionError.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ConversionError(
            f"Invalid {key} {value!r} for attribute '{attr_name}' in class '{class_name}': it must be a number."
        )
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text)
        except ValueError:
            pass
        try:
            return float(text)
        except ValueError:
            pass
    raise ConversionError(
        f"Invalid {key} {value!r} for attribute '{attr_name}' in class '{class_name}': it must be a number."
    )


def _apply_value_range(property_: Property, attr: dict[str, Any], class_name: str) -> None:
    """Set the optional value range of an attribute from its ``minValue`` / ``maxValue``.

    Raises:
        ConversionError: when a bound is not a number, the attribute is not int or float,
            an int attribute has a fractional bound, or the minimum exceeds the maximum.
    """
    min_value = _parse_range_bound(attr.get("minValue"), class_name, property_.name, "minValue")
    max_value = _parse_range_bound(attr.get("maxValue"), class_name, property_.name, "maxValue")
    try:
        property_.min_value = min_value
        property_.max_value = max_value
    except ValueError as e:
        raise ConversionError(f"Invalid value range in class '{class_name}': {e}") from e


def _parse_max_length(value: Any, class_name: str, attr_name: str) -> Optional[int]:
    """Read the optional ``maxLength`` of a ClassAttribute.

    ``None`` and an empty string mean no length. A whole number is kept, and a numeric
    string (an older or hand-written save) is parsed. Anything else is a ConversionError.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    message = (
        f"Invalid maxLength {value!r} for attribute '{attr_name}' in class '{class_name}': "
        f"it must be a whole number of at least 1."
    )
    if isinstance(value, bool):
        raise ConversionError(message)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            raise ConversionError(message) from None
    if not isinstance(value, int) or value < 1:
        raise ConversionError(message)
    return value


def _apply_max_length(property_: Property, attr: dict[str, Any], class_name: str) -> None:
    """Set the optional maximum length of an attribute from its ``maxLength``.

    Raises:
        ConversionError: when the length is not a whole number of at least 1, or the
            attribute is not of type str.
    """
    max_length = _parse_max_length(attr.get("maxLength"), class_name, property_.name)
    try:
        property_.max_length = max_length
    except ValueError as e:
        raise ConversionError(f"Invalid maximum length in class '{class_name}': {e}") from e


def _parse_decimal(value: Any, field: str, class_name: str, attr_name: str) -> Optional[int]:
    """Read the optional ``precision`` or ``scale`` (``field``) of a ClassAttribute.

    ``None`` and an empty string mean unset. A whole number is kept, and a numeric string (an
    older or hand-written save) is parsed. A bool, a fraction or other text is a ConversionError.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    message = (
        f"Invalid {field} {value!r} for attribute '{attr_name}' in class '{class_name}': "
        f"it must be a whole number."
    )
    if isinstance(value, bool):
        raise ConversionError(message)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            raise ConversionError(message) from None
    if not isinstance(value, int):
        raise ConversionError(message)
    return value


def _apply_decimal(property_: Property, attr: dict[str, Any], class_name: str) -> None:
    """Set the optional (precision, scale) of an attribute from its ``precision`` and ``scale``.

    Raises:
        ConversionError: when a value is not a whole number, the scale is out of range or has no
            precision, or the attribute is not of type float.
    """
    precision = _parse_decimal(attr.get("precision"), "precision", class_name, property_.name)
    scale = _parse_decimal(attr.get("scale"), "scale", class_name, property_.name)
    try:
        property_.precision = precision
        if scale is not None:
            property_.scale = scale
    except ValueError as e:
        raise ConversionError(f"Invalid precision or scale in class '{class_name}': {e}") from e


def _rows(data: dict, key: str, owner: str) -> list[dict]:
    """``data[key]`` as a list of row objects; ``ConversionError`` for any other shape."""
    rows = data.get(key)
    if rows is None:
        return []
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ConversionError(f"'{key}' of '{owner}' must be a list of objects.")
    return rows


def _text_field(row: dict, key: str, owner: str) -> str:
    """``row[key]`` as a string: absent / null is empty, any other non-string is a ``ConversionError``."""
    value = row.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ConversionError(f"'{key}' of a row of '{owner}' must be a string.")
    return value


def _class_v4_kind(node: dict) -> str:
    """Return the v3-flavoured kind for a v4 ``class`` node.

    v4 collapses Class / AbstractClass / Interface / Enumeration to a single
    ``class`` node, with ``data.stereotype`` carrying the discriminator. This
    helper returns one of ``Class`` / ``AbstractClass`` / ``Interface`` /
    ``Enumeration`` so the rest of the processor reads naturally.
    """
    data = node_data(node)
    stereotype = (data.get("stereotype") or "").strip().lower()
    if stereotype == "abstract":
        return "AbstractClass"
    if stereotype == "interface":
        return "Interface"
    if stereotype == "enumeration":
        return "Enumeration"
    if stereotype == "oclconstraint":
        return "ClassOCLConstraint"
    return "Class"


def _process_enumerations(
    nodes: list[dict],
    domain_model: DomainModel,
    layout_positions: dict[str, Any],
    comment_elements: dict[str, str],
    problems: ConversionProblems,
) -> None:
    """Create ``Enumeration`` instances for every enumeration class node and
    record their layout bounds. Also collects ``Comments`` nodes for later
    processing.
    """
    nodes_by_id = {node.get("id"): node for node in nodes}
    for node in nodes:
        node_type = node.get("type") or ""
        node_id = node.get("id")
        data = node_data(node)
        # Comments are top-level ``comment`` nodes in v4 (``Comments`` is
        # the legacy spelling); the body text lives on ``data.name``.
        if node_type in COMMENT_NODE_TYPES:
            comment_text = data.get("name")
            comment_text = comment_text.strip() if isinstance(comment_text, str) else ""
            comment_elements[node_id] = comment_text
            continue

        if node_type != "class":
            continue
        if _class_v4_kind(node) != "Enumeration":
            continue

        with problems.about(node_id):
            element_name = (data.get("name") or "").strip()
            if not element_name or any(char.isspace() for char in element_name):
                raise ConversionError(
                    f"Invalid enumeration name: '{element_name}'. Names cannot contain whitespace or be empty."
                )

            literals = []
            seen_literal_names = set()
            for literal in _rows(data, "attributes", element_name):
                with problems.about(literal.get("id"), node_id):
                    literal_name = (literal.get("name") or "").strip()
                    if not literal_name:
                        raise ConversionError(f"Empty enumeration literal name in '{element_name}'.")
                    if literal_name in seen_literal_names:
                        raise ConversionError(f"Duplicate enumeration literal '{literal_name}' in '{element_name}'.")
                    seen_literal_names.add(literal_name)
                    literals.append(EnumerationLiteral(
                        name=literal_name, timestamp=parse_iso_timestamp(literal.get("timestamp")),
                        id=literal.get("id"),
                    ))

            enum = Enumeration(
                name=element_name, literals=set(literals),
                timestamp=parse_iso_timestamp(data.get("timestamp")),
                id=node_id,
            )
            # Preserve insertion order from the JSON for round-trip fidelity.
            enum._ordered_literals = list(literals)
            domain_model.add_type(enum)

            layout_positions[type_layout_key(enum)] = _node_layout(node, nodes_by_id)


def _process_classes(
    nodes: list[dict],
    domain_model: DomainModel,
    type_lookup: dict[str, Union[Class, Enumeration]],
    layout_positions: dict[str, Any],
    method_diagram_refs: dict[tuple[str, str], dict[str, str]],
    all_warnings: list[str],
    problems: ConversionProblems,
) -> tuple[dict[str, Class], dict[str, Method]]:
    """Create classes with their attributes and methods.

    Two-pass: shells first (so cross-references resolve), then attributes
    and methods.
    """
    class_id_to_class: dict[str, Class] = {}
    method_id_to_method: dict[str, Method] = {}
    nodes_by_id = {node.get("id"): node for node in nodes}

    # Pass 1: class shells.
    pending_classes: set[Class] = set()
    known_names = {t.name for t in domain_model.types if not t.is_placeholder}
    for node in nodes:
        if node.get("type") != "class":
            continue
        kind = _class_v4_kind(node)
        if kind not in ("Class", "AbstractClass"):
            continue

        node_id = node.get("id")
        data = node_data(node)
        class_name = (data.get("name") or "").strip()
        with problems.about(node_id):
            if not class_name or any(char.isspace() for char in class_name):
                raise ConversionError(
                    f"Invalid class name: '{class_name}'. Names cannot contain whitespace or be empty."
                )

            is_abstract = kind == "AbstractClass"
            metadata = None
            description = data.get("description")
            uri = data.get("uri")
            icon = data.get("icon")
            if description or uri or icon:
                metadata = Metadata(description=description, uri=uri, icon=icon)
            cls = Class(
                name=class_name, is_abstract=is_abstract, metadata=metadata,
                timestamp=parse_iso_timestamp(data.get("timestamp")),
                id=node_id,
            )
            if not cls.is_placeholder:
                if cls.name in known_names:
                    raise ValueError(f"The model cannot have types with duplicate names: {cls.name}")
                known_names.add(cls.name)
            pending_classes.add(cls)
            class_id_to_class[node_id] = cls
            layout_positions[type_layout_key(cls)] = _node_layout(node, nodes_by_id)

    # Validate and rebuild model elements once for the whole batch.
    if pending_classes:
        domain_model.types = domain_model.types | pending_classes

    # Rebuild lookup so class-typed cross-references resolve in pass 2. A class or enumeration that was
    # refused resolves too: what refers to it is not a second problem.
    type_lookup = {**_refused_types(nodes), **_build_type_lookup(domain_model)}

    # Pass 2: attributes and methods.
    for node in nodes:
        if node.get("type") != "class":
            continue
        kind = _class_v4_kind(node)
        if kind not in ("Class", "AbstractClass"):
            continue

        data = node_data(node)
        class_name = (data.get("name") or "").strip()
        # By id, not by name: several placeholder classes ("...") share a name. The members of a refused class
        # are read too, for their own problems.
        cls = class_id_to_class.get(node.get("id")) or Class("...")

        attribute_names: set[str] = set()
        for attr in _rows(data, "attributes", class_name):
            row_ids = (attr.get("id"), node.get("id"))
            with problems.about(*row_ids):
                name = _text_field(attr, "name", class_name).strip()
                attr_type = attr.get("attributeType")
                visibility = attr.get("visibility", "public")
                is_optional = attr.get("isOptional", False)
                is_id = attr.get("isId", False)
                is_external_id = attr.get("isExternalId", False)
                is_derived = attr.get("isDerived", False)
                is_read_only = bool(attr.get("isReadOnly", False))
                default_value = attr.get("defaultValue")
                # v4 rows carry the visibility and the type in fields of their own (see uml-v4-shape.md). A
                # name in UML notation ("+ price: float = 3", an old save or a hand-written file) is read as
                # such: a name can hold none of its symbols, and what it says wins over the row's fields.
                if attr_type is None or ":" in name or name[:1] in (*VISIBILITY_MAP, "/"):
                    written = parse_attribute_text(name, type_lookup) if name else None
                    if written is None:
                        logger.warning("Skipping an attribute without a name in class '%s'.", class_name)
                        continue
                    if written.left_out:
                        reason = (f"The attribute '{written.left_out} {written.name}' of '{class_name}' is read as "
                                  f"'{written.name}': a name has no spaces, write '{written.left_out}_{written.name}'")
                        if written.left_out in type_lookup or written.left_out.lower() in VALID_PRIMITIVE_TYPES:
                            reason += f", or '{written.name}: {written.left_out}' if '{written.left_out}' is its type"
                        logger.warning(reason)
                        all_warnings.append(ValidationIssue(reason, *row_ids))
                    if attr_type is None or ":" in name:
                        attr_type = written.type
                    if name[:1] in VISIBILITY_MAP or "visibility" not in attr:
                        visibility = written.visibility
                    name = written.name
                    is_optional = is_optional or written.is_optional
                    is_id = is_id or written.is_id
                    is_derived = is_derived or written.is_derived
                    is_read_only = is_read_only or written.is_read_only
                    default_value = written.default if default_value is None else default_value

                if not name:
                    continue
                if name in attribute_names:
                    raise ConversionError(f"Duplicate attribute name '{name}' found in class '{class_name}'")
                attribute_names.add(name)

                type_obj = _resolve_type(attr_type, type_lookup, f"attribute '{class_name}.{name}'")
                if default_value == "" and type_obj.name != "str":
                    default_value = None  # a default field the user emptied
                property_ = Property(
                    name=name, type=type_obj, visibility=visibility,
                    is_optional=is_optional, is_id=is_id,
                    is_external_id=is_external_id, is_derived=is_derived,
                    is_read_only=is_read_only, default_value=default_value,
                    timestamp=parse_iso_timestamp(attr.get("timestamp")),
                    id=attr.get("id"),
                )
                _apply_value_range(property_, attr, class_name)
                _apply_max_length(property_, attr, class_name)
                _apply_decimal(property_, attr, class_name)
                cls.add_attribute(property_)

        for method in _rows(data, "methods", class_name):
            row_ids = (method.get("id"), node.get("id"))
            with problems.about(*row_ids):
                visibility, name, parameters, return_type = parse_method(
                    _text_field(method, "name", class_name), domain_model, type_lookup=type_lookup,
                )

                # v4 method rows carry structured fields written by the React
                # Flow inspector (``ClassNodeElement`` in
                # packages/library/lib/types/nodes/NodeProps.ts): ``visibility``,
                # ``parameters`` ([{id, name, parameterType, defaultValue}]) and
                # ``returnType``. Prefer those over name-string parsing; the
                # legacy "+ name(p: t): r" signature form stays as the fallback
                # for older fixtures and imports.
                row_visibility = method.get("visibility")
                if isinstance(row_visibility, str) and row_visibility.strip():
                    visibility = row_visibility.strip()

                structured_params = method.get("parameters")
                if isinstance(structured_params, list) and structured_params:
                    parameters = []
                    for param_row in structured_params:
                        if not isinstance(param_row, dict):
                            continue
                        param_name = (param_row.get("name") or "").strip()
                        raw_type = param_row.get("parameterType") or param_row.get("type") or "any"
                        param_dict: dict = {"name": param_name, "type": raw_type}
                        if param_row.get("defaultValue") is not None:
                            param_dict["default"] = param_row["defaultValue"]
                        parameters.append(param_dict)

                # ``returnType`` is the canonical structured field (the
                # inspector mirrors it onto ``attributeType``). v3->v4 migrated
                # rows carry the return type *only* on ``attributeType``
                # (versionConverter's ``parseLegacyNameFormat`` path), so
                # consult it as a last resort — but only when neither
                # ``returnType`` nor the legacy ``: type`` name suffix yielded one.
                structured_return = method.get("returnType")
                if not (isinstance(structured_return, str) and structured_return.strip()):
                    fallback_return = method.get("attributeType")
                    structured_return = fallback_return if not return_type else None
                if isinstance(structured_return, str) and structured_return.strip():
                    normalized_return = structured_return.strip()
                    # ``any`` is the frontend's "no explicit return type"
                    # default — treat it like the absent legacy ``: type``
                    # suffix so generators don't grow spurious annotations.
                    if normalized_return.lower() != "any":
                        # A deleted class or an old signature fragment ("int): any")
                        # must not fail the whole diagram, as on development.
                        try:
                            _resolve_type(normalized_return, type_lookup, f"method '{class_name}.{name}'")
                            return_type = normalized_return
                        except ConversionError as error:
                            reason = f"The return type of method '{class_name}.{name}' is left out: {error}"
                            logger.warning(reason)
                            if ")" not in normalized_return:  # no one wrote the fragment, and the editor does not show it
                                all_warnings.append(ValidationIssue(reason, method.get("id"), node.get("id")))

                method_code = method.get("code", "")
                method_name_is_malformed = (
                    isinstance(name, str) and name.count("(") != name.count(")")
                )
                if method_name_is_malformed or (not parameters and method_code):
                    parsed_from_code = parse_method_signature_from_code(
                        method_code, domain_model, type_lookup=type_lookup,
                    )
                    if parsed_from_code:
                        parsed_name, parsed_parameters, parsed_return_type = parsed_from_code
                        if method_name_is_malformed and parsed_name:
                            name = parsed_name
                        if not parameters and parsed_parameters:
                            parameters = parsed_parameters
                        if not return_type and parsed_return_type:
                            return_type = parsed_return_type

                impl_type_str = method.get("implementationType", "none")
                if isinstance(impl_type_str, str):
                    impl_type_str = impl_type_str.strip().lower()
                state_machine_id = method.get("stateMachineId", "")
                quantum_circuit_id = method.get("quantumCircuitId", "")
                neural_network_id = method.get("neuralNetworkId", "")

                impl_type_map = {
                    "none": MethodImplementationType.NONE,
                    "code": MethodImplementationType.CODE,
                    "bal": MethodImplementationType.BAL,
                    "state_machine": MethodImplementationType.STATE_MACHINE,
                    "quantum_circuit": MethodImplementationType.QUANTUM_CIRCUIT,
                    "neural_network": MethodImplementationType.NEURAL_NETWORK,
                }
                implementation_type = impl_type_map.get(impl_type_str, MethodImplementationType.NONE)
                if implementation_type == MethodImplementationType.NONE and method_code:
                    implementation_type = MethodImplementationType.CODE

                method_params = []
                for param in parameters:
                    param_type_name = param.get('type', 'any')
                    param_name = param.get('name')
                    if not param_name:
                        logger.warning(
                            "Skipping parameter with missing name in method '%s' of class '%s'.",
                            name, class_name,
                        )
                        continue
                    param_type_obj = _resolve_type(
                        param_type_name, type_lookup, f"parameter '{param_name}' of method '{class_name}.{name}'",
                    )
                    param_obj = Parameter(name=param_name, type=param_type_obj)
                    if 'default' in param:
                        param_obj.default_value = param['default']
                    method_params.append(param_obj)

                method_obj = Method(
                    name=name,
                    visibility=visibility,
                    parameters=method_params,
                    code=method_code,
                    implementation_type=implementation_type,
                    timestamp=parse_iso_timestamp(method.get("timestamp")),
                    id=method.get("id"),
                )

                # Diagram references are resolved later by project-level
                # processing (see ``method_nn_linker`` for neural networks).
                if state_machine_id or quantum_circuit_id or neural_network_id:
                    method_diagram_refs[(class_name, name)] = {
                        "stateMachineId": state_machine_id or "",
                        "quantumCircuitId": quantum_circuit_id or "",
                        "neuralNetworkId": neural_network_id or "",
                    }

                if return_type:
                    method_obj.type = _resolve_type(return_type, type_lookup, f"method '{class_name}.{name}'")

                cls.add_method(method_obj)

                method_id = method.get("id")
                if method_id:
                    method_id_to_method[method_id] = method_obj

    return class_id_to_class, method_id_to_method


def _dedupe_end_name(name: str, owner_class, reserved: set[str] = frozenset()) -> str:
    """Return *name* made unique among *owner_class*'s association-end names.

    A class cannot have two association ends with the same name -- the metamodel
    raises a hard ``ValueError`` otherwise. ``owner_class`` is the class that
    navigates *via* the end being named, i.e. the class on the opposite side of
    the end's own type (see :meth:`Class.association_ends`, which drops the end
    whose ``type`` is the class itself). ``reserved`` lets a caller also avoid
    names claimed by a sibling end in the same (self-)association that hasn't been
    attached to the model yet. A subclass has the ends of ``owner_class`` too, so
    the name is unique among everything each subclass reaches. The web editor names
    the ends by the same rule (``getEndRoles`` in ``diagram-helpers.ts``).

    Because ``owner_class.all_association_ends()`` reflects associations already
    added earlier in the processing loop, calling this incrementally as each
    association is built keeps every class's end names unique.
    """
    taken = {end.name for cls in (owner_class, *owner_class.all_specializations())
             for end in cls.all_association_ends()} | set(reserved)
    if name not in taken:
        return name
    counter = 1
    while f"{name}_{counter}" in taken:
        counter += 1
    return f"{name}_{counter}"


def _read_end_navigable(
    edge_data: dict[str, Any], side: str, legacy_default: bool, rel_id: str, all_warnings: list[str]
) -> bool:
    """Return the navigability of one relationship end.

    v4 carries it as ``edge.data.sourceNavigable`` / ``edge.data.targetNavigable``
    (see ``docs/source/migrations/uml-v4-shape.md``). When the key is missing
    (payload saved before per-end navigability existed) the legacy default
    inferred from the relationship type is used. A present but non-boolean
    value (e.g. ``"false"`` or ``null``) is invalid: the legacy default is used
    and a warning is recorded.
    """
    key = f"{side}Navigable"
    if key not in edge_data:
        return legacy_default
    value = edge_data[key]
    if isinstance(value, bool):
        return value
    logger.warning(
        "Relationship %s: %s is not a boolean (%r); using %s.", rel_id, key, value, legacy_default
    )
    all_warnings.append(
        f"Relationship '{rel_id}': {key} must be true or false (got {value!r}); "
        f"defaulted it to {'navigable' if legacy_default else 'non-navigable'}."
    )
    return legacy_default


def _process_relationships(
    nodes: list[dict],
    edges: list[dict],
    domain_model: DomainModel,
    class_id_to_class: dict[str, Class],
    layout_positions: dict[str, Any],
    comment_elements: dict[str, str],
    comment_links: dict[str, list[str]],
    all_warnings: list[str],
    problems: ConversionProblems,
) -> tuple[dict[str, set[str]], dict[str, BinaryAssociation]]:
    """Process associations, generalizations, and link edges."""
    association_class_candidates: dict[str, set[str]] = {}
    association_by_id: dict[str, BinaryAssociation] = {}
    existing_assoc_names = {assoc.name for assoc in domain_model.associations}

    # Index nodes by id once for O(1) lookups.
    nodes_by_id = {n.get("id"): n for n in nodes if n.get("id")}
    edge_ids: set[str] = {e.get("id") for e in edges if e.get("id")}

    # Inheritance first: the name of an association end depends on the ends a class inherits.
    for edge in sorted(edges, key=lambda edge: edge.get("type") != "ClassInheritance"):
        rel_type = edge.get("type")
        source_id = edge.get("source")
        target_id = edge.get("target")
        rel_id = edge.get("id")
        edge_data = edge.get("data") or {}

        if not rel_type or not source_id or not target_id:
            logger.warning("Skipping relationship %s due to missing data.", rel_id)
            all_warnings.append(ValidationIssue(f"Skipped relationship '{rel_id}': missing type, source, or target.", rel_id))
            continue

        # OCL link is visual-only; constraint data lives on the class node.
        if rel_type == "ClassOCLLink":
            continue

        if rel_type in COMMENT_LINK_TYPES:
            comment_id = None
            target = None
            if source_id in comment_elements:
                comment_id = source_id
                target = target_id
            elif target_id in comment_elements:
                comment_id = target_id
                target = source_id
            if comment_id and target:
                comment_links.setdefault(comment_id, []).append(target)
            continue

        if rel_type == "ClassLinkRel":
            # ClassLinkRel connects a class node to an association edge.
            if source_id in nodes_by_id and target_id in edge_ids:
                association_class_candidates.setdefault(source_id, set()).add(target_id)
            elif target_id in nodes_by_id and source_id in edge_ids:
                association_class_candidates.setdefault(target_id, set()).add(source_id)
            continue

        source_node = nodes_by_id.get(source_id)
        target_node = nodes_by_id.get(target_id)
        if not source_node or not target_node:
            logger.warning("Skipping relationship %s due to missing nodes.", rel_id)
            all_warnings.append(ValidationIssue(f"Skipped relationship '{rel_id}': source or target node not found.", rel_id))
            continue

        # By id, not by name: several placeholder classes ("...") share a name.
        source_class = class_id_to_class.get(source_id)
        target_class = class_id_to_class.get(target_id)
        if not source_class or not target_class:
            logger.warning("Skipping relationship %s: classes not found in domain model.", rel_id)
            all_warnings.append(ValidationIssue(f"Skipped relationship '{rel_id}': source or target class not in domain model.", rel_id))
            continue

        if rel_type in ("ClassBidirectional", "ClassUnidirectional", "ClassComposition", "ClassAggregation"):
            is_composite = rel_type == "ClassComposition"
            # Navigability is an explicit per-end boolean
            # (``sourceNavigable`` / ``targetNavigable``); this applies to
            # plain associations, compositions and aggregations alike.
            # Payloads saved before the fields existed only carry the
            # relationship type, so fall back to the legacy inference
            # (legacy ``ClassUnidirectional`` => source non-navigable).
            source_navigable = _read_end_navigable(
                edge_data, "source", rel_type != "ClassUnidirectional", rel_id, all_warnings,
            )
            target_navigable = _read_end_navigable(edge_data, "target", True, rel_id, all_warnings)

            # BinaryAssociation rejects a composition whose part end (source;
            # the composite end is target) is not navigable. Correct such an
            # invalid payload and report it, rather than failing the import.
            if is_composite and not source_navigable:
                logger.warning(
                    "Relationship %s: the part end of a composition must be navigable; made source navigable.",
                    rel_id,
                )
                all_warnings.append(ValidationIssue(
                    f"Relationship '{rel_id}': the part (source) end of a composition must be navigable; "
                    f"it was made navigable.",
                    rel_id,
                ))
                source_navigable = True

            # BinaryAssociation also rejects an association with no navigable
            # end. Correct the payload and report it, rather than failing the import.
            if not source_navigable and not target_navigable:
                logger.warning(
                    "Relationship %s has no navigable end; made target navigable.", rel_id
                )
                all_warnings.append(ValidationIssue(
                    f"Relationship '{rel_id}': at least one end must be navigable but both were not; "
                    f"the target end was made navigable.",
                    rel_id,
                ))
                target_navigable = True

            with problems.about(rel_id, where=f"Relationship between '{source_class.name}' and '{target_class.name}'"):
                source_multiplicity = parse_multiplicity(edge_data.get("sourceMultiplicity", "1"))
                target_multiplicity = parse_multiplicity(edge_data.get("targetMultiplicity", "1"))

                # Association-end names must be unique per *owning* class, else the
                # metamodel raises a hard ValueError. The owner of an end is the class
                # on the opposite side of the end's own type: the source end (typed by
                # source_class) is owned by target_class, and vice versa. Two
                # associations can legitimately give one class an end with the same
                # role name (e.g. two Loan->Member links both rolled "member"), so
                # suffix such collisions deterministically. Covers both explicit
                # roles and the auto-derived (class-name) fallbacks.
                source_role = edge_data.get("sourceRole") or source_class.name.lower()
                target_role = edge_data.get("targetRole") or target_class.name.lower()

                source_role = _dedupe_end_name(source_role, target_class)
                # For a self-association both ends are owned by the same class, so the
                # target end must also avoid the name we just assigned the source end.
                reserved = {source_role} if source_class is target_class else set()
                target_role = _dedupe_end_name(target_role, source_class, reserved)
                for key, drawn, role, owner in (("sourceRole", source_class, source_role, target_class),
                                                ("targetRole", target_class, target_role, source_class)):
                    wanted = edge_data.get(key) or drawn.name.lower()
                    own = {end.name for end in owner.association_ends()} | reserved
                    if role != wanted and wanted not in own:
                        all_warnings.append(ValidationIssue(
                            f"The link from '{owner.name}' to '{drawn.name}' is called '{role}': through "
                            f"inheritance, a class already has another link called '{wanted}'. "
                            f"Give the link a role name of its own.",
                            rel_id,
                        ))

                source_property = Property(
                    name=source_role,
                    type=source_class,
                    multiplicity=source_multiplicity,
                    is_navigable=source_navigable,
                    timestamp=parse_iso_timestamp(edge_data.get("sourceTimestamp")),
                )

                target_property = Property(
                    name=target_role,
                    type=target_class,
                    multiplicity=target_multiplicity,
                    is_navigable=target_navigable,
                    is_composite=is_composite,
                    timestamp=parse_iso_timestamp(edge_data.get("targetTimestamp")),
                )

                association_name = edge_data.get("name") or f"{source_class.name}_{target_class.name}"
                if association_name in existing_assoc_names:
                    counter = 1
                    while f"{association_name}_{counter}" in existing_assoc_names:
                        counter += 1
                    association_name = f"{association_name}_{counter}"

                association = BinaryAssociation(
                    name=association_name,
                    ends={source_property, target_property},
                    timestamp=parse_iso_timestamp(edge_data.get("timestamp")),
                    id=rel_id,
                )
                domain_model.associations.add(association)
                existing_assoc_names.add(association.name)
                association_by_id[rel_id] = association

                # "source_role" records the drawn orientation so BUML -> JSON puts
                # each end (and its saved handles / points) back on the same side.
                rel_layout: dict[str, Any] = {"source_role": source_role}
                if edge_data.get("points"):
                    rel_layout["path"] = edge_data["points"]
                if edge_data.get("isManuallyLayouted") is not None:
                    rel_layout["isManuallyLayouted"] = edge_data["isManuallyLayouted"]
                if edge.get("sourceHandle"):
                    rel_layout["source_direction"] = edge["sourceHandle"]
                if edge.get("targetHandle"):
                    rel_layout["target_direction"] = edge["targetHandle"]
                layout_positions[f"rel_{association_name}"] = rel_layout

        elif rel_type == "ClassInheritance":
            with problems.about(rel_id):
                # The metamodel crashes on a cycle instead of rejecting it.
                if target_class in source_class.all_specializations():
                    raise ConversionError(
                        f"Inheritance cycle: '{source_class.name}' cannot inherit from "
                        f"'{target_class.name}', which already inherits from it."
                    )
                if any(g.general is target_class and g.specific is source_class
                       for g in domain_model.generalizations):
                    continue  # the same inheritance drawn twice is one generalization
                generalization = Generalization(
                    general=target_class, specific=source_class,
                    timestamp=parse_iso_timestamp(edge_data.get("timestamp")),
                    id=rel_id,
                )
                domain_model.generalizations.add(generalization)
                gen_layout: dict[str, Any] = {}
                if edge_data.get("points"):
                    gen_layout["path"] = edge_data["points"]
                if edge.get("sourceHandle"):
                    gen_layout["source_direction"] = edge["sourceHandle"]
                if edge.get("targetHandle"):
                    gen_layout["target_direction"] = edge["targetHandle"]
                if gen_layout:
                    layout_positions[generalization_layout_key(source_class, target_class)] = gen_layout

    return association_class_candidates, association_by_id


def _process_association_classes(
    association_class_candidates: dict[str, set[str]],
    association_by_id: dict[str, BinaryAssociation],
    nodes: list[dict],
    domain_model: DomainModel,
    class_id_to_class: dict[str, Class],
    all_warnings: list[str],
) -> None:
    """Promote regular classes to association classes where linked."""
    nodes_by_id = {n.get("id"): n for n in nodes if n.get("id")}
    for class_id, association_ids in association_class_candidates.items():
        node = nodes_by_id.get(class_id)
        if not node:
            continue
        class_name = node_data(node).get("name", "")
        class_obj = class_id_to_class.get(class_id)
        if not class_obj:
            continue

        if len(association_ids) > 1:
            msg = f"Class '{class_name}' is linked to multiple associations. Only using the first one."
            logger.warning(msg)
            all_warnings.append(msg)

        association_id = next(iter(association_ids))
        association = association_by_id.get(association_id)
        if not association:
            continue

        attributes = set(class_obj.attributes)
        methods = set(class_obj.methods)

        # The promoted class is the same diagram element, so it keeps an
        # explicit timestamp; a defaulted one is not copied (it would become explicit).
        association_class = AssociationClass(
            name=class_name,
            attributes=attributes,
            association=association,
            timestamp=class_obj.timestamp if class_obj.has_explicit_timestamp else None,
            metadata=class_obj.metadata,
            id=class_obj.id,
            methods=methods,
            is_abstract=class_obj.is_abstract,
        )
        class_id_to_class[class_id] = association_class

        domain_model.types.discard(class_obj)
        domain_model.types.add(association_class)

        # Re-point everything that still holds the DISCARDED class. Class
        # compares by identity, so an end left bound to the old object makes
        # validate() report "referencing type 'X' which is not in the domain
        # model" for a class plainly on the canvas.
        for assoc in domain_model.associations:
            for end in assoc.ends:
                if end.type is class_obj:
                    end.type = association_class
                    # Without this association_ends() on the promoted class is
                    # empty and generators omit its side of the association.
                    association_class._add_association(assoc)
        for generalization in domain_model.generalizations:
            if generalization.general is class_obj:
                generalization.general = association_class
            if generalization.specific is class_obj:
                generalization.specific = association_class
        for some_type in domain_model.types:
            some_methods = getattr(some_type, "methods", None) or ()
            for typed in (*(getattr(some_type, "attributes", None) or ()), *some_methods,
                          *(param for method in some_methods for param in method.parameters)):
                if typed.type is class_obj:
                    typed.type = association_class


def _ocl_box_to_full_text(
    ocl_row: dict[str, Any],
    owner_class: Optional[Class],
    method_id_to_method: dict[str, Method],
    warnings: list[str],
    on_rejection: Optional[Callable[[str, str], None]] = None,
) -> Optional[str]:
    """Coerce an OCL constraint row to its canonical full-text form.

    Per the v4 spec, OCL constraints collapse onto the owner class's
    ``data.oclConstraints`` array; each row carries an ``expression``
    field with the canonical full text. Legacy body-only fields are
    accepted for backward compatibility with hand-authored fixtures.

    Rejections are appended to ``warnings`` and, when ``on_rejection`` is
    given, also reported as ``(code, reason)`` so the caller can record a
    structured conversion issue.
    """
    raw = ocl_row.get("expression") or ocl_row.get("constraint")
    if not raw:
        return None
    if not isinstance(raw, str):
        raise ConversionError("An OCL constraint 'expression' must be a string.")

    def reject(code: str, reason: str) -> None:
        warnings.append(ValidationIssue(reason, ocl_row.get("id")))
        if on_rejection is not None:
            on_rejection(code, reason)

    if blank_comments(raw).lstrip().lower().startswith("context"):
        return raw

    legacy_kind = ocl_row.get("kind")
    if not legacy_kind:
        return raw  # the parser says which header is missing
    if legacy_kind not in ("invariant", "precondition", "postcondition"):
        reject(
            "unsupported_shape",
            f"Warning: OCL constraint {ocl_row.get('id')!r} has unknown kind {legacy_kind!r}; skipping."
        )
        return None
    if owner_class is None:
        reject(
            "detached",
            f"Warning: legacy body-only OCL constraint {ocl_row.get('id')!r} has no owner class; skipping."
        )
        return None

    method = None
    if legacy_kind in ("precondition", "postcondition"):
        target_method_id = ocl_row.get("targetMethodId")
        if not target_method_id:
            reject(
                "unknown_method",
                f"Warning: legacy {legacy_kind} constraint {ocl_row.get('id')!r} has no targetMethodId; skipping."
            )
            return None
        method = method_id_to_method.get(target_method_id)
        if method is None:
            reject(
                "unknown_method",
                f"Warning: legacy {legacy_kind} constraint {ocl_row.get('id')!r} targets missing method "
                f"{target_method_id}; skipping."
            )
            return None

    try:
        return legacy_body_only_to_text(
            body=raw,
            kind=legacy_kind,
            name=ocl_row.get("constraintName") or ocl_row.get("name"),
            context_class=owner_class,
            method=method,
        )
    except ValueError as e:
        reject("unsupported_shape", f"Warning: legacy {legacy_kind} constraint {ocl_row.get('id')!r}: {e}")
        return None


def _process_constraints(
    nodes: list[dict],
    edges: list[dict],
    domain_model: DomainModel,
    all_warnings: list[str],
    class_id_to_class: dict[str, Class],
    method_id_to_method: dict[str, Method],
    *,
    diagram_id: Optional[str] = None,
    diagram_title: str = "",
) -> None:
    """Walk every class node's ``data.oclConstraints`` and any free-standing
    ``ClassOCLConstraint`` nodes.

    Free-standing nodes are the shape the frontend's palette and templates
    produce: a ``ClassOCLConstraint`` node carrying ``data.expression``
    (full ``context ...`` text), tethered to its class via a
    ``ClassOCLLink`` edge. The link resolves the owner class for legacy
    body-only rows; full-text rows derive the context from the OCL text
    itself.

    Malformed OCL, unresolved methods, and duplicate names are skipped with a
    warning rather than aborting conversion. Their original text is retained
    as a structured conversion issue on ``domain_model.conversion_issues``,
    never inserted into executable constraints or silently treated as an
    implemented rule."""
    conversion_issues: list[dict[str, Any]] = []
    domain_model.conversion_issues = conversion_issues

    def provenance(row: dict, owner_class: Optional[Class], details: Optional[dict] = None) -> dict:
        details = details or {}
        element_id = row.get("id")
        original_text = row.get("expression") or row.get("constraint") or ""
        context = details.get("context")
        if context is None and owner_class is not None:
            context = owner_class.name
        target_method = method_id_to_method.get(row.get("targetMethodId"))
        source = {
            "diagram_id": diagram_id,
            "diagram_title": diagram_title or domain_model.name,
            "element_id": element_id,
            "block_index": details.get("block_index", 1),
        }
        expression = details.get("expression", original_text)
        identity = json.dumps([source, expression], sort_keys=True, ensure_ascii=False)
        return {
            "id": "ocl-conversion-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20],
            "category": "ocl",
            "source": source,
            "context": context,
            "method": details.get("method") or (target_method.name if target_method else None),
            "name": details.get("name") or row.get("constraintName") or row.get("name"),
            "kind": details.get("kind") or row.get("kind"),
            "expression": expression,
            "original_text": original_text,
        }

    method_by_qualified_name: dict[tuple[str, str], Method] = {}
    duplicates: set[tuple[str, str]] = set()

    def _walk_inherited_methods(start: Class):
        seen: set[Class] = set()
        frontier: list[Class] = [start]
        while frontier:
            next_frontier: list[Class] = []
            for cls in frontier:
                if cls in seen:
                    continue
                seen.add(cls)
                for m in cls.methods:
                    yield m
                next_frontier.extend(cls.parents())
            frontier = next_frontier

    for cls in domain_model.types:
        if not isinstance(cls, Class):
            continue
        for m in _walk_inherited_methods(cls):
            key = (cls.name, m.name)
            if key in method_by_qualified_name:
                if method_by_qualified_name[key] is not m:
                    duplicates.add(key)
                continue
            method_by_qualified_name[key] = m
    for cls_name, m_name in duplicates:
        all_warnings.append(
            f"Warning: class {cls_name!r} has multiple methods named "
            f"{m_name!r} (across inheritance); pre/post lookup may be "
            f"ambiguous. Closest definition wins."
        )

    extra_invariants: list[tuple[Any, dict]] = []
    counter = 0

    # ClassOCLLink edges tether a free-standing constraint node to the
    # class it constrains. Map constraint-node-id -> linked class node id
    # so legacy body-only constraint nodes can resolve their owner.
    ocl_link_targets: dict[str, str] = {}
    for edge in edges:
        if edge.get("type") != "ClassOCLLink":
            continue
        source_id = edge.get("source")
        target_id = edge.get("target")
        if source_id in class_id_to_class and target_id not in class_id_to_class:
            ocl_link_targets.setdefault(target_id, source_id)
        elif target_id in class_id_to_class:
            ocl_link_targets.setdefault(source_id, target_id)

    # Collected OCL rows: (row_dict, owner_class_or_None).
    ocl_rows: list[tuple[dict, Optional[Class]]] = []
    for node in nodes:
        node_type = node.get("type")
        data = node_data(node)
        node_id = node.get("id")
        if node_type == "ClassOCLConstraint":
            # Free-standing constraint node (palette / template shape).
            # Owner class comes from the ClassOCLLink edge when present.
            row = dict(data)
            row.setdefault("id", node_id)
            linked_class_id = ocl_link_targets.get(node_id)
            owner_class = class_id_to_class.get(linked_class_id) if linked_class_id else None
            ocl_rows.append((row, owner_class))
            continue
        if node_type != "class":
            continue
        kind = _class_v4_kind(node)
        owner_class = class_id_to_class.get(node_id)
        if kind == "ClassOCLConstraint":
            # Legacy fallback: a class-typed node with stereotype
            # ``oclConstraint`` (older converter output).
            row = dict(data)
            row.setdefault("id", node_id)
            linked_class_id = ocl_link_targets.get(node_id)
            if owner_class is None and linked_class_id:
                owner_class = class_id_to_class.get(linked_class_id)
            ocl_rows.append((row, owner_class))
            continue
        # Class / Abstract / Interface / Enumeration: walk their oclConstraints.
        for row in data.get("oclConstraints") or []:
            ocl_rows.append((row, owner_class))

    for row, owner_class in ocl_rows:
        text = _ocl_box_to_full_text(
            row, owner_class, method_id_to_method, all_warnings,
            on_rejection=lambda code, reason, row=row, owner_class=owner_class: conversion_issues.append({
                **provenance(row, owner_class), "code": code, "reason": reason,
            }),
        )
        if not text:
            continue
        description = row.get("description")
        counter += 1
        parser_issues: list[dict] = []
        source_blocks: dict[int, dict] = {}
        try:
            routing, warnings = process_ocl_constraints(
                text, domain_model, counter, default_description=description,
                issues=parser_issues, source_blocks=source_blocks,
            )
        except (BOCLSyntaxError, ValueError) as e:
            reason = ValidationIssue(f"Warning: Error processing OCL element {row.get('id')!r}: {e}", row.get("id"))
            all_warnings.append(reason)
            conversion_issues.append({**provenance(row, owner_class), "code": "parse_error", "reason": reason})
            continue
        all_warnings.extend(ValidationIssue(warning, row.get("id")) for warning in warnings)
        # A box holding a single constraint is that constraint, so it carries
        # the box's id and timestamp; split boxes keep their own creation times and no id.
        box_timestamp = parse_iso_timestamp(row.get("timestamp"))
        if len(routing) == 1:
            routing[0][1].id = row.get("id")
            if box_timestamp is not None:
                routing[0][1].timestamp = box_timestamp
        for issue in parser_issues:
            conversion_issues.append({
                **provenance(row, owner_class, issue),
                "code": issue["code"], "reason": issue["reason"],
                **({"missing_element": issue["missing_element"]} if issue.get("missing_element") else {}),
            })

        for kind, constraint, class_name, method_name in routing:
            origin = provenance(row, owner_class, source_blocks.get(id(constraint)))
            try:
                if kind == "invariant":
                    extra_invariants.append((constraint, origin))
                else:
                    method = method_by_qualified_name.get((class_name, method_name)) if method_name else None
                    if method is None:
                        reason = ValidationIssue(
                            f"Warning: {kind} '{constraint.name}' targets unknown method "
                            f"{class_name}::{method_name}; skipping.",
                            row.get("id"),
                        )
                        all_warnings.append(reason)
                        conversion_issues.append({**origin, "code": "unknown_method", "reason": reason})
                        continue
                    if kind == "precondition":
                        method.add_pre(constraint)
                    else:
                        method.add_post(constraint)
            except ValueError as e:
                reason = ValidationIssue(f"Warning: Could not attach {kind} '{constraint.name}': {e}", row.get("id"))
                all_warnings.append(reason)
                conversion_issues.append({**origin, "code": "attachment_error", "reason": reason})

    by_name: dict[str, Any] = {c.name: c for c in domain_model.constraints}
    for c, origin in extra_invariants:
        if c.name in by_name and by_name[c.name] is not c:
            reason = ValidationIssue(
                f"Warning: duplicate constraint name {c.name!r} across OCL boxes; "
                f"keeping the first occurrence.",
                origin["source"]["element_id"],
            )
            all_warnings.append(reason)
            conversion_issues.append({**origin, "code": "duplicate_name", "reason": reason})
            continue
        by_name[c.name] = c
    domain_model.ocl_warnings = all_warnings
    domain_model.constraints = set(by_name.values())


def process_class_diagram(json_data: dict[str, Any]) -> DomainModel:
    """Process a Class Diagram in the v4 wire shape.

    Accepts only the v4 ``{nodes, edges}`` shape. v3-shape input is not
    supported on the backend; the editor migrator at
    ``packages/library/lib/utils/versionConverter.ts`` is the only place
    that lifts v3 to v4 in the system. See
    ``docs/source/migrations/uml-v4-shape.md``.
    """
    reject_unreadable_model(json_data, "ClassDiagram")
    title = sanitize_name(json_data.get('title', ''))

    model_payload = json_data.get('model') or {}
    domain_model = DomainModel(title, timestamp=parse_iso_timestamp(model_payload.get('timestamp')))
    nodes = model_payload.get('nodes') or []
    edges = model_payload.get('edges') or []
    if not isinstance(nodes, list):
        nodes = []
    if not isinstance(edges, list):
        edges = []

    layout_positions: dict[str, Any] = {}
    comment_elements: dict[str, str] = {}
    comment_links: dict[str, list[str]] = {}
    all_warnings: list[str] = []
    method_diagram_refs: dict[tuple[str, str], dict[str, str]] = {}

    problems = ConversionProblems()
    _process_enumerations(nodes, domain_model, layout_positions, comment_elements, problems)

    type_lookup = _build_type_lookup(domain_model)

    class_id_to_class, method_id_to_method = _process_classes(
        nodes, domain_model, type_lookup, layout_positions, method_diagram_refs, all_warnings, problems,
    )

    type_lookup = _build_type_lookup(domain_model)

    association_class_candidates, association_by_id = _process_relationships(
        nodes, edges, domain_model, class_id_to_class, layout_positions,
        comment_elements, comment_links, all_warnings, problems,
    )

    _process_association_classes(
        association_class_candidates, association_by_id,
        nodes, domain_model, class_id_to_class, all_warnings,
    )
    if problems.issues:
        # The names of the elements that were read, too: they would be the next answer.
        problems.issues.extend(domain_model.invalid_identifier_names())
        raise ConversionError.of(problems.issues)

    # The comments below go on the promoted classes, not on the ones they replace.
    type_lookup = _build_type_lookup(domain_model)

    _process_constraints(
        nodes, edges, domain_model, all_warnings,
        class_id_to_class, method_id_to_method,
        diagram_id=json_data.get("id"), diagram_title=json_data.get("title", ""),
    )

    # Apply collected comments.
    nodes_by_id = {n.get("id"): n for n in nodes if n.get("id")}
    for comment_id, comment_text in comment_elements.items():
        if comment_id in comment_links:
            for linked_node_id in comment_links[comment_id]:
                linked_node = nodes_by_id.get(linked_node_id)
                if not linked_node:
                    continue
                linked_name = node_data(linked_node).get("name")
                element_name = linked_name.strip() if isinstance(linked_name, str) else ""
                type_obj = type_lookup.get(element_name)
                if isinstance(type_obj, Class):
                    if not type_obj.metadata:
                        type_obj.metadata = Metadata(description=comment_text)
                    else:
                        if type_obj.metadata.description:
                            type_obj.metadata.description += f"\n{comment_text}"
                        else:
                            type_obj.metadata.description = comment_text
        else:
            if not domain_model.metadata:
                domain_model.metadata = Metadata(description=comment_text)
            else:
                if domain_model.metadata.description:
                    domain_model.metadata.description += f"\n{comment_text}"
                else:
                    domain_model.metadata.description = comment_text

    domain_model.association_by_id = association_by_id
    # Keyed by (class_name, method_name) ->
    # {"stateMachineId": ..., "quantumCircuitId": ..., "neuralNetworkId": ...}
    domain_model.method_diagram_refs = method_diagram_refs

    # WME node-id -> Class side-map so project-level cross-diagram resolution can
    # match Component.realizes against stable WME ids (structural Class has no `layout`).
    domain_model._wme_class_index = dict(class_id_to_class)
    domain_model._layout_positions = layout_positions

    return domain_model
