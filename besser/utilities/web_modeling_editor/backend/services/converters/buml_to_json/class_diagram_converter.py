"""
Domain model conversion from BUML to JSON format.
"""

import logging
import uuid
from besser.BUML.metamodel.structural import (
    Class, Property, Method, Parameter as StructuralParameter, DomainModel,
    PrimitiveDataType, Enumeration,
    EnumerationLiteral, BinaryAssociation, Generalization, Multiplicity,
    UNLIMITED_MAX_MULTIPLICITY, Constraint, AssociationClass, Metadata,
    MethodImplementationType
)

# Layout constants for auto-grid positioning
LAYOUT_GRID_WIDTH = 1200
LAYOUT_GRID_HEIGHT = 800
LAYOUT_X_SPACING = 300
LAYOUT_Y_SPACING = 200
LAYOUT_MAX_COLUMNS = 3

logger = logging.getLogger(__name__)
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    VISIBILITY_MAP, RELATIONSHIP_TYPES
)
from besser.utilities.web_modeling_editor.backend.services.utils import (
    determine_connection_direction, calculate_connection_points,
    calculate_path_points, calculate_relationship_bounds
)
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._safe_buml_loader import (
    SAFE_DATETIME_MODULE,
    safe_load_buml,
)
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.multiplicity_parser import (
    format_multiplicity_label,
)
from besser.utilities.utils import explicit_timestamp_iso, sort_by_timestamp
from besser.utilities.web_modeling_editor.backend.services.converters.element_ids import (
    element_id_taker, generalization_layout_key, type_layout_key,
)


def _set_timestamp(target: dict, element) -> dict:
    """Record ``element.timestamp`` on a JSON dict as an ISO 8601 ``timestamp``.

    Only an explicit timestamp is written (see ``Element.has_explicit_timestamp``);
    one that defaulted to the creation time is left out, so converting the same
    model twice gives the same JSON. ``json_to_buml`` falls back to the creation
    time when the field is absent.
    """
    iso = explicit_timestamp_iso(element)
    if iso is not None:
        target["timestamp"] = iso
    return target


def fresh_primitive_types() -> dict:
    """Per-load copies of the primitive types, so an upload never holds the shared singletons."""
    return {
        "StringType": PrimitiveDataType("str"),
        "IntegerType": PrimitiveDataType("int"),
        "FloatType": PrimitiveDataType("float"),
        "BooleanType": PrimitiveDataType("bool"),
        "TimeType": PrimitiveDataType("time"),
        "DateType": PrimitiveDataType("date"),
        "DateTimeType": PrimitiveDataType("datetime"),
        "TimeDeltaType": PrimitiveDataType("timedelta"),
        "AnyType": PrimitiveDataType("any"),
    }


def structural_allowed_names() -> dict:
    """The names structural B-UML code may use, for ``safe_load_buml``; everything else is refused.

    Shared with the loaders of sections that build on a structural model (a project's trace).
    """
    return {
        "Class": Class,
        "Property": Property,
        "Method": Method,
        "Parameter": StructuralParameter,
        "PrimitiveDataType": PrimitiveDataType,
        "BinaryAssociation": BinaryAssociation,
        "Constraint": Constraint,
        "Multiplicity": Multiplicity,
        "UNLIMITED_MAX_MULTIPLICITY": UNLIMITED_MAX_MULTIPLICITY,
        "Generalization": Generalization,
        "Enumeration": Enumeration,
        "EnumerationLiteral": EnumerationLiteral,
        "DomainModel": DomainModel,
        "AssociationClass": AssociationClass,
        "Metadata": Metadata,
        "MethodImplementationType": MethodImplementationType,
        # Element timestamps: ``timestamp=datetime.datetime.fromisoformat(...)``.
        "datetime": SAFE_DATETIME_MODULE,
        "set": set,
        "list": list,
        "dict": dict,
        "tuple": tuple,
        **fresh_primitive_types(),
        # No-op stub: project-exported files often end with a
        # `project = Project(name=..., models=[domain_model], ...)` tail.
        # The class converter only cares about the DomainModel; swallowing
        # the Project(...) call with a stub keeps the sandbox import-tolerant.
        "Project": lambda *args, **kwargs: None,
    }


def _repairing_binary_association(warnings: list[str]):
    """``BinaryAssociation`` that makes a composition's non-composite end navigable instead of failing.

    Ecore containment usually has no opposite, so files converted from Ecore
    write that end non-navigable. The JSON import repairs the same case.
    """
    def binary_association(name, ends, *args, **kwargs):
        properties = [end for end in ends if isinstance(end, Property)]
        if len(properties) == 2:
            for whole, part in (properties, properties[::-1]):
                if whole.is_composite is True and part.is_navigable is False:
                    part.is_navigable = True
                    message = (
                        f"Association '{name}': the non-composite end '{part.name}' ({part.type.name}) "
                        f"of a composition must be navigable; made it navigable."
                    )
                    logger.warning(message)
                    warnings.append(message)
        return BinaryAssociation(name, ends, *args, **kwargs)

    return binary_association


def parse_buml_content(content: str, warnings: list[str] | None = None) -> DomainModel:
    """Parse B-UML content from a Python file and return a DomainModel and OCL constraints.

    Args:
        content: The BUML source.
        warnings: Receives a message for every repair made to load the model.
    """
    if warnings is None:
        warnings = []
    try:
        # If caller already passed a DomainModel instance, return it directly.
        if isinstance(content, DomainModel):
            return content

        # Allowlist of names that may appear in the BUML source. Everything
        # else is rejected by the safe loader.
        allowed_names = {
            **structural_allowed_names(),
            "BinaryAssociation": _repairing_binary_association(warnings),
        }

        # Ensure we have a string before preprocessing
        if not isinstance(content, str):
            raise TypeError(f"Expected B-UML content as str or DomainModel, got {type(content)!r}")

        # A generator run or a print at the end of the file is skipped by the
        # loader (reported in ``warnings``); only the model is loaded.
        local_vars = safe_load_buml(content, allowed_names, warnings=warnings)

        domain_name = "Imported_Domain_Model"
        domain_timestamp = None
        built_models = [v for v in local_vars.values() if isinstance(v, DomainModel)]
        if len(built_models) > 1:
            # Building it twice (``m = build()`` and again under the main block)
            # makes a second copy of every class.
            warnings.append(
                f"The file builds {len(built_models)} DomainModels; the last one, "
                f"{built_models[-1].name!r}, was imported"
            )
            built_models = built_models[-1:]
        for built in built_models:
            domain_name = built.name
            if built.has_explicit_timestamp:
                domain_timestamp = built.timestamp

        # Elements come from the variables the file set and from the DomainModel
        # it built, which holds them when a helper function built the model.
        elements = list(local_vars.values())
        for built in built_models:
            elements += [*built.types, *built.associations, *built.generalizations, *built.constraints]

        domain_model = DomainModel(domain_name, timestamp=domain_timestamp)
        # First pass: Add all classes and enumerations
        for element in elements:
            if isinstance(element, (Class, Enumeration)):
                domain_model.types.add(element)
            elif isinstance(element, Constraint):
                domain_model.constraints.add(element)

        # Second pass: Add associations and generalizations
        for element in elements:
            if isinstance(element, BinaryAssociation):
                domain_model.associations.add(element)
            elif isinstance(element, Generalization):
                domain_model.generalizations.add(element)

        return domain_model

    except Exception as e:
        logger.error("Error parsing B-UML content: %s", e)
        raise ValueError(f"Failed to parse B-UML content: {str(e)}")


def class_buml_to_json(domain_model):
    """Convert a B-UML DomainModel object to JSON format matching the frontend structure."""
    elements = {}
    relationships = {}
    # Retrieve method diagram reference mapping (populated by json_to_buml round-trip).
    # Keyed by (class_name, method_name) -> {"stateMachineId": ..., "quantumCircuitId": ..., "neuralNetworkId": ...}
    method_diagram_refs = getattr(domain_model, 'method_diagram_refs', {})
    # Retrieve saved layout positions for round-trip fidelity (populated by json_to_buml).
    # Keyed by element name (classes/enums) or composite key (relationships).
    layout_positions = getattr(domain_model, '_layout_positions', {})
    # Default diagram size
    default_size = {
        "width": LAYOUT_GRID_WIDTH,
        "height": LAYOUT_GRID_HEIGHT,
    }

    # Grid layout configuration
    grid_size = {
        "x_spacing": LAYOUT_X_SPACING,
        "y_spacing": LAYOUT_Y_SPACING,
        "max_columns": LAYOUT_MAX_COLUMNS,
    }

    # Track position
    current_column = 0
    current_row = 0

    # Track comments to create
    comments_to_create = []  # [(comment_text, linked_class_id)]

    def get_position():
        nonlocal current_column, current_row
        x = -600 + (current_column * grid_size["x_spacing"])
        y = -300 + (current_row * grid_size["y_spacing"])

        # Move to next position
        current_column += 1
        if current_column >= grid_size["max_columns"]:
            current_column = 0
            current_row += 1

        return x, y

    # First pass: Create all class and enumeration elements
    class_id_map = {}  # Store mapping between Class objects and their IDs
    take_id = element_id_taker()

    # Sort types/constraints by name for deterministic output across runs.
    for type_obj in sorted(
        (t for t in domain_model.types | domain_model.constraints if isinstance(t, (Class, Enumeration, Constraint))),
        key=lambda t: t.name,
    ):
            # Reuse the element's id (from the editor JSON); mint one if absent.
            element_id = take_id(type_obj)
            class_id_map[type_obj] = element_id

            # Use saved layout position if available, otherwise fall back to grid layout
            saved_bounds = layout_positions.get(type_layout_key(type_obj))
            if saved_bounds:
                x = saved_bounds["x"]
                y = saved_bounds["y"]
                saved_width = saved_bounds.get("width", 160)
                saved_height = saved_bounds.get("height", 100)
            else:
                x, y = get_position()
                saved_width = None
                saved_height = None

            # Initialize lists for attributes and methods IDs
            attribute_ids = []
            method_ids = []

            # Header height must mirror the editor's UMLClassifier renderer
            # (stereotypeHeaderHeight=50, nonStereotypeHeaderHeight=40) so ELK
            # auto-layout and the headless SVG renderer agree on box geometry.
            # Enumerations and abstract classes carry a «stereotype» line, so
            # their header is one row taller and members start lower.
            is_stereotyped = isinstance(type_obj, Enumeration) or (
                isinstance(type_obj, Class) and getattr(type_obj, "is_abstract", False)
            )
            header_height = 50 if is_stereotyped else 40

            # Process attributes/literals
            y_offset = y + header_height  # Members start below the header
            if isinstance(type_obj, Class):
                # In the order the generators read them (by timestamp). The JSON -> BUML processor
                # creates them in list order, so the drawn order survives a round trip and the
                # reloaded model generates what this one does (an attribute added since comes last).
                for attr in sort_by_timestamp(type_obj.attributes):
                    attr_id = take_id(attr)
                    attr_type = (
                        attr.type.name if hasattr(attr.type, "name") else str(attr.type)
                    )

                    attr_element = {
                        "id": attr_id,
                        "name": attr.name,
                        "type": "ClassAttribute",
                        "owner": element_id,
                        "bounds": {
                            "x": x + 0.5,
                            "y": y_offset,
                            "width": 159,
                            "height": 30,
                        },
                        "visibility": attr.visibility,
                        "attributeType": attr_type,
                        "isOptional": attr.is_optional,
                        "isId": attr.is_id,
                        "isExternalId": attr.is_external_id,
                        "isDerived": attr.is_derived,
                    }
                    if attr.default_value is not None:
                        # default_value may be an EnumerationLiteral (or other
                        # metamodel object); coerce it to a JSON-serialisable
                        # value — its name, else its string form — so the diagram
                        # JSON can be serialised when sent to the render service.
                        default_value = attr.default_value
                        if not isinstance(default_value, (str, int, float, bool)):
                            default_value = getattr(default_value, "name", None) or str(default_value)
                        attr_element["defaultValue"] = default_value
                    _set_timestamp(attr_element, attr)
                    elements[attr_id] = attr_element
                    attribute_ids.append(attr_id)
                    y_offset += 30

                # Process methods
                for method in sorted(type_obj.methods, key=lambda m: m.name):
                    method_id = take_id(method)
                    visibility_symbol = next(
                        k for k, v in VISIBILITY_MAP.items() if v == method.visibility
                    )

                    # Build method signature with parameters and return type
                    param_str = []
                    for param in method.parameters:
                        param_type = (
                            param.type.name
                            if hasattr(param.type, "name")
                            else str(param.type)
                        )
                        param_signature = f"{param.name}: {param_type}"
                        if (
                            hasattr(param, "default_value")
                            and param.default_value is not None
                        ):
                            param_signature += f" = {param.default_value}"
                        param_str.append(param_signature)

                    # Build complete method signature
                    method_signature = (
                        f"{visibility_symbol} {method.name}({', '.join(param_str)})"
                    )
                    if hasattr(method, "type") and method.type:
                        return_type = (
                            method.type.name
                            if hasattr(method.type, "name")
                            else str(method.type)
                        )
                        method_signature += f": {return_type}"

                    method_element = {
                        "id": method_id,
                        "name": method_signature,
                        "type": "ClassMethod",
                        "owner": element_id,
                        "bounds": {
                            "x": x + 0.5,
                            "y": y_offset,
                            "width": 159,
                            "height": 30,
                        },
                    }

                    # Add code attribute if it exists and is not empty
                    if hasattr(method, "code") and method.code:
                        method_element["code"] = method.code

                    # Add implementation type and diagram references
                    if hasattr(method, "implementation_type") and method.implementation_type:
                        impl_type_map = {
                            MethodImplementationType.NONE: "none",
                            MethodImplementationType.CODE: "code",
                            MethodImplementationType.BAL: "bal",
                            MethodImplementationType.STATE_MACHINE: "state_machine",
                            MethodImplementationType.QUANTUM_CIRCUIT: "quantum_circuit",
                            MethodImplementationType.NEURAL_NETWORK: "neural_network",
                        }
                        impl_type_str_map = {
                            "none": "none",
                            "code": "code",
                            "bal": "bal",
                            "state_machine": "state_machine",
                            "quantum_circuit": "quantum_circuit",
                            "neural_network": "neural_network",
                        }
                        impl_type = method.implementation_type
                        if isinstance(impl_type, str):
                            normalized_impl_type = impl_type.strip()
                            if normalized_impl_type.startswith("MethodImplementationType."):
                                normalized_impl_type = normalized_impl_type.split(".", maxsplit=1)[1]
                            method_element["implementationType"] = impl_type_str_map.get(
                                normalized_impl_type.lower(), "none"
                            )
                        else:
                            method_element["implementationType"] = impl_type_map.get(impl_type, "none")

                    # Add state machine reference if present.
                    # First check the method_diagram_refs mapping (populated during
                    # json_to_buml conversion), then fall back to actual object references.
                    refs = method_diagram_refs.get((type_obj.name, method.name), {})
                    state_machine_id = refs.get("stateMachineId") or None
                    if not state_machine_id and hasattr(method, "state_machine") and method.state_machine:
                        # If we have an actual state machine object, use its name as ID
                        state_machine_id = method.state_machine.name
                    if state_machine_id:
                        method_element["stateMachineId"] = state_machine_id

                    quantum_circuit_id = refs.get("quantumCircuitId") or None
                    if not quantum_circuit_id and hasattr(method, "quantum_circuit") and method.quantum_circuit:
                        # If we have an actual quantum circuit object, use its name as ID
                        quantum_circuit_id = method.quantum_circuit.name
                    if quantum_circuit_id:
                        method_element["quantumCircuitId"] = quantum_circuit_id

                    neural_network_id = refs.get("neuralNetworkId") or None
                    if not neural_network_id and getattr(method, "neural_network", None):
                        # If we have an actual neural network object, use its name as ID
                        neural_network_id = method.neural_network.name
                    if neural_network_id:
                        method_element["neuralNetworkId"] = neural_network_id

                    _set_timestamp(method_element, method)
                    elements[method_id] = method_element
                    method_ids.append(method_id)
                    y_offset += 30

            elif isinstance(type_obj, Enumeration):
                # Use preserved insertion order if available (from JSON round-trip),
                # otherwise fall back to alphabetical sort for deterministic output.
                ordered_literals = getattr(type_obj, '_ordered_literals', None)
                if ordered_literals is not None:
                    # Only those the enumeration still has; one added since (model sync)
                    # follows, in the order the generators read it (by timestamp).
                    current = {lit.name: lit for lit in type_obj.literals}
                    literals_iter = [current.pop(lit.name) for lit in ordered_literals if lit.name in current]
                    literals_iter += sort_by_timestamp(current.values())
                else:
                    literals_iter = sorted(type_obj.literals, key=lambda lit: lit.name)
                for literal in literals_iter:
                    literal_id = take_id(literal)
                    elements[literal_id] = _set_timestamp({
                        "id": literal_id,
                        "name": literal.name,
                        "type": "ClassAttribute",  # We use ClassAttribute type for literals
                        "owner": element_id,
                        "bounds": {
                            "x": x + 0.5,
                            "y": y_offset,
                            "width": 159,
                            "height": 30,
                        },
                    }, literal)
                    attribute_ids.append(literal_id)
                    y_offset += 30

            # Create the element. Box height mirrors the renderer: header plus
            # one 30px row per attribute/method (see UMLClassifier.render). OCL
            # constraint boxes are not classifiers, so keep their legacy sizing.
            member_count = len(attribute_ids) + len(method_ids)
            if isinstance(type_obj, Constraint):
                computed_height = max(100, 30 * (member_count + 1))
            else:
                computed_height = header_height + 30 * member_count
            element_data = {
                "id": element_id,
                "name": type_obj.name,
                "type": (
                    "Enumeration"
                    if isinstance(type_obj, Enumeration)
                    else (
                        "ClassOCLConstraint"
                        if isinstance(type_obj, Constraint)
                        else "AbstractClass" if type_obj.is_abstract else "Class"
                    )
                ),
                "owner": None,
                "bounds": {
                    "x": x,
                    "y": y,
                    "width": saved_width if saved_width is not None else 160,
                    "height": saved_height if saved_height is not None else computed_height,
                },
                **(
                    {
                        "attributes": attribute_ids,
                        "methods": method_ids,
                        "stereotype": (
                            "enumeration" if isinstance(type_obj, Enumeration) else None
                        ),
                    }
                    if not isinstance(type_obj, Constraint)
                    # Class-level constraints are always invariants and their
                    # ``expression`` field already carries the full canonical
                    # ``context X inv name: body`` text (set at JSON-to-BUML
                    # parse time). Emit it verbatim — no reconstruction
                    # needed.
                    else {
                        "constraint": type_obj.expression,
                    }
                ),
            }

            # Surface natural-language constraint descriptions for the editor
            if isinstance(type_obj, Constraint) and getattr(type_obj, 'description', None):
                element_data["description"] = type_obj.description

            # Add metadata fields for classes if they exist
            if isinstance(type_obj, Class) and hasattr(type_obj, 'metadata') and type_obj.metadata:
                if type_obj.metadata.description:
                    element_data["description"] = type_obj.metadata.description
                    # Also create a comment element linked to this class
                    comments_to_create.append((type_obj.metadata.description, element_id))
                if type_obj.metadata.uri:
                    element_data["uri"] = type_obj.metadata.uri
                if type_obj.metadata.icon:
                    element_data["icon"] = type_obj.metadata.icon

            _set_timestamp(element_data, type_obj)
            elements[element_id] = element_data

    # Second pass: Create relationships
    for association in sorted(domain_model.associations, key=lambda a: a.name):
        try:
            rel_id = take_id(association)
            name = association.name if association.name else ""
            # Declaration order is the drawn orientation: the JSON -> BUML processor creates
            # the source end first and an exported script recreates the ends in that order.
            ends = sort_by_timestamp(association.ends)
            if len(ends) == 2:
                source_prop, target_prop = ends
                saved_rel = layout_positions.get(f"rel_{name}")

                # Keep the orientation the diagram was drawn with (recorded by
                # the JSON -> BUML processor), so the saved endpoint layout is
                # applied to the right classes. Navigability does not affect the
                # orientation: it is emitted explicitly per end below.
                if saved_rel and saved_rel.get("source_role") == target_prop.name:
                    source_prop, target_prop = target_prop, source_prop

                # The composite (whole) end of a composition is always the target.
                if source_prop.is_composite and not target_prop.is_composite:
                    source_prop, target_prop = target_prop, source_prop

                source_class = source_prop.type
                target_class = target_prop.type

                if source_class in class_id_map and target_class in class_id_map:
                    # Determine relationship type. Plain associations are always
                    # emitted as ClassBidirectional; which ends are navigable is
                    # carried by the explicit per-end "navigable" flags.
                    # NOTE: ClassAggregation cannot be reconstructed here because the
                    # B-UML metamodel does not carry an aggregation flag on Property.
                    # Aggregation associations are round-tripped as ClassBidirectional.
                    rel_type = (
                        RELATIONSHIP_TYPES["composition"]
                        if target_prop.is_composite
                        else RELATIONSHIP_TYPES["bidirectional"]
                    )

                    # Restore saved layout positions from a previous round-trip
                    # ("source_role" alone is orientation, not layout).
                    if saved_rel and any(key != "source_role" for key in saved_rel):
                        # Restore saved layout
                        rel_bounds = saved_rel.get("bounds", {"x": 0, "y": 0, "width": 0, "height": 0})
                        path_points = saved_rel.get("path", [{"x": 0, "y": 0}, {"x": 0, "y": 0}])
                        is_manually_layouted = saved_rel.get("isManuallyLayouted", False)
                        source_bounds = saved_rel.get("source_bounds", {"x": 0, "y": 0, "width": 0, "height": 0})
                        source_dir = saved_rel.get("source_direction", "Right")
                        target_bounds = saved_rel.get("target_bounds", {"x": 0, "y": 0, "width": 0, "height": 0})
                        target_dir = saved_rel.get("target_direction", "Left")
                    else:
                        # Fall back to computing layout from element positions
                        source_element = elements[class_id_map[source_class]]
                        target_element = elements[class_id_map[target_class]]

                        source_dir, target_dir = determine_connection_direction(
                            source_element["bounds"], target_element["bounds"]
                        )
                        source_point = calculate_connection_points(
                            source_element["bounds"], source_dir
                        )
                        target_point = calculate_connection_points(
                            target_element["bounds"], target_dir
                        )
                        path_points = calculate_path_points(
                            source_point, target_point, source_dir, target_dir
                        )
                        rel_bounds = calculate_relationship_bounds(path_points)
                        is_manually_layouted = False
                        source_bounds = {
                            "x": source_point["x"],
                            "y": source_point["y"],
                            "width": 0,
                            "height": 0,
                        }
                        target_bounds = {
                            "x": target_point["x"],
                            "y": target_point["y"],
                            "width": 0,
                            "height": 0,
                        }

                    relationships[rel_id] = _set_timestamp({
                        "id": rel_id,
                        "name": name,
                        "type": rel_type,
                        "source": _set_timestamp({
                            "element": class_id_map[source_class],
                            "multiplicity": format_multiplicity_label(source_prop.multiplicity),
                            "role": source_prop.name,
                            "navigable": source_prop.is_navigable,
                            "direction": source_dir,
                            "bounds": source_bounds,
                        }, source_prop),
                        "target": _set_timestamp({
                            "element": class_id_map[target_class],
                            "multiplicity": format_multiplicity_label(target_prop.multiplicity),
                            "role": target_prop.name,
                            "navigable": target_prop.is_navigable,
                            "direction": target_dir,
                            "bounds": target_bounds,
                        }, target_prop),
                        "bounds": rel_bounds,
                        "path": path_points,
                        "isManuallyLayouted": is_manually_layouted,
                    }, association)
        except Exception as e:
            logger.error("Error converting relationship to JSON: %s", e, exc_info=True)
            continue

    # Handle generalizations
    for generalization in sorted(domain_model.generalizations, key=lambda g: (g.specific.name, g.general.name)):
        rel_id = take_id(generalization)
        if (
            generalization.general in class_id_map
            and generalization.specific in class_id_map
        ):
            # Check for saved layout positions from a previous round-trip
            gen_key = generalization_layout_key(generalization.specific, generalization.general)
            saved_gen = layout_positions.get(gen_key)
            if saved_gen:
                gen_path = saved_gen.get("path", [
                    {"x": 0, "y": 0}, {"x": 50, "y": 0},
                    {"x": 50, "y": 50}, {"x": 100, "y": 50},
                ])
                gen_source_bounds = saved_gen.get("source_bounds", {"x": 0, "y": 0, "width": 0, "height": 0})
                gen_target_bounds = saved_gen.get("target_bounds", {"x": 0, "y": 0, "width": 0, "height": 0})
            else:
                gen_path = [
                    {"x": 0, "y": 0}, {"x": 50, "y": 0},
                    {"x": 50, "y": 50}, {"x": 100, "y": 50},
                ]
                gen_source_bounds = {"x": 0, "y": 0, "width": 0, "height": 0}
                gen_target_bounds = {"x": 0, "y": 0, "width": 0, "height": 0}

            relationships[rel_id] = _set_timestamp({
                "id": rel_id,
                "type": "ClassInheritance",
                "source": {
                    "element": class_id_map[generalization.specific],
                    "bounds": gen_source_bounds,
                },
                "target": {
                    "element": class_id_map[generalization.general],
                    "bounds": gen_target_bounds,
                },
                "path": gen_path,
            }, generalization)

    # Handle association classes
    for type_obj in sorted(domain_model.types, key=lambda t: t.name):
        if isinstance(type_obj, AssociationClass) and type_obj in class_id_map:
            # Track associations by name for easier lookup
            association_by_name = {}
            for rel_id, rel in relationships.items():
                if rel.get("type") in [
                    "ClassBidirectional",
                    "ClassUnidirectional",
                    "ClassComposition",
                ]:
                    association_by_name[rel.get("name", "")] = rel_id

            # Find the association relationship ID by name
            association_rel_id = association_by_name.get(type_obj.association.name)
            if association_rel_id:
                # Create a ClassLinkRel relationship
                rel_id = str(uuid.uuid4())

                relationships[rel_id] = {
                    "id": rel_id,
                    "name": "",
                    "type": "ClassLinkRel",
                    "owner": None,
                    "source": {"element": association_rel_id, "direction": "Center"},
                    "target": {"element": class_id_map[type_obj], "direction": "Up"},
                    "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                    "path": [{"x": 0, "y": 0}, {"x": 0, "y": 0}],
                    "isManuallyLayouted": False,
                }

    # Handle OCL constraint links (visual-only relationships).
    # NOTE: The constraint DATA is stored in ClassOCLConstraint elements (created above
    # from domain_model.constraints). The ClassOCLLink relationships created here are
    # purely for the frontend to draw a visual link between the constraint box and the
    # class it applies to. On the json_to_buml side, ClassOCLLink relationships are
    # intentionally skipped (the context class is derived from the OCL expression text).
    # Both are needed: the element for data, the link for visual layout.
    for type_obj in sorted(domain_model.constraints, key=lambda c: c.name):
        if isinstance(type_obj, Constraint) and type_obj.context in class_id_map:
            rel_id = str(uuid.uuid4())
            relationships[rel_id] = {
                "id": rel_id,
                "name": "",
                "type": "ClassOCLLink",
                "owner": None,
                "source": {
                    "direction": "Left",
                    "element": class_id_map[type_obj],
                    "multiplicity": "",
                    "role": "",
                },
                "target": {
                    "direction": "Right",
                    "element": class_id_map[type_obj.context],
                    "multiplicity": "",
                    "role": "",
                },
                "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                "path": [{"x": 0, "y": 0}, {"x": 0, "y": 0}],
                "isManuallyLayouted": False,
            }

    # Emit pre/post conditions anchored on Method.pre and Method.post.
    # These are stored on the metamodel as first-class fields (not inside
    # domain_model.constraints), so they need their own emission pass.
    # Each constraint becomes its own ClassOCLConstraint element + a
    # ClassOCLLink to the owning class. The textbox carries the full
    # ``context X::method(params) pre|post: body`` form — same shape the
    # ingest path now expects from a freshly-typed constraint.
    for cls in sorted(
        (t for t in domain_model.types if isinstance(t, Class)),
        key=lambda c: c.name,
    ):
        if cls not in class_id_map:
            continue
        for method in sorted(cls.methods, key=lambda m: m.name):
            for kind, constraints in (("precondition", getattr(method, "pre", []) or []),
                                       ("postcondition", getattr(method, "post", []) or [])):
                for constraint in constraints:
                    box_id = take_id(constraint)
                    elements[box_id] = {
                        "id": box_id,
                        "type": "ClassOCLConstraint",
                        "owner": None,
                        "bounds": {"x": 0, "y": 0, "width": 200, "height": 100},
                        # ``expression`` carries the full canonical
                        # ``context X::method(params) pre|post: body`` text
                        # (set at JSON-to-BUML parse time). No reconstruction
                        # needed.
                        "constraint": constraint.expression,
                    }
                    # Mirror the invariant emit path: surface the
                    # natural-language description so JSON↔BUML round-trips
                    # are symmetric for method contracts too.
                    if getattr(constraint, "description", None):
                        elements[box_id]["description"] = constraint.description
                    _set_timestamp(elements[box_id], constraint)
                    rel_id = str(uuid.uuid4())
                    relationships[rel_id] = {
                        "id": rel_id,
                        "name": "",
                        "type": "ClassOCLLink",
                        "owner": None,
                        "source": {
                            "direction": "Left",
                            "element": box_id,
                            "multiplicity": "",
                            "role": "",
                        },
                        "target": {
                            "direction": "Right",
                            "element": class_id_map[cls],
                            "multiplicity": "",
                            "role": "",
                        },
                        "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
                        "path": [{"x": 0, "y": 0}, {"x": 0, "y": 0}],
                        "isManuallyLayouted": False,
                    }

    # Create comment elements from metadata descriptions
    for comment_text, linked_class_id in comments_to_create:
        comment_id = str(uuid.uuid4())
        x, y = get_position()

        # Create comment element
        elements[comment_id] = {
            "id": comment_id,
            "name": comment_text,
            "type": "Comments",
            "owner": None,
            "bounds": {
                "x": x,
                "y": y,
                "width": 160,
                "height": 100,
            },
        }

        # Create Link relationship from comment to class
        rel_id = str(uuid.uuid4())
        relationships[rel_id] = {
            "id": rel_id,
            "name": "",
            "type": "Link",
            "owner": None,
            "source": {
                "direction": "Right",
                "element": comment_id,
                "multiplicity": "",
                "role": "",
            },
            "target": {
                "direction": "Left",
                "element": linked_class_id,
                "multiplicity": "",
                "role": "",
            },
            "bounds": {"x": 0, "y": 0, "width": 0, "height": 0},
            "path": [{"x": 0, "y": 0}, {"x": 0, "y": 0}],
            "isManuallyLayouted": False,
        }

    # Handle domain model level comments (unlinked comments)
    if hasattr(domain_model, 'metadata') and domain_model.metadata and domain_model.metadata.description:
        comment_id = str(uuid.uuid4())
        x, y = get_position()

        elements[comment_id] = {
            "id": comment_id,
            "name": domain_model.metadata.description,
            "type": "Comments",
            "owner": None,
            "bounds": {
                "x": x,
                "y": y,
                "width": 160,
                "height": 100,
            },
        }

    # Create the final structure
    # Clean up implementation-related keys for attributes and empty values
    for elem in elements.values():
        if elem.get("type") == "ClassAttribute":
            elem.pop("implementationType", None)
            elem.pop("stateMachineId", None)
            elem.pop("quantumCircuitId", None)
            elem.pop("neuralNetworkId", None)
        if elem.get("type") == "ClassMethod":
            if not elem.get("implementationType"):
                elem.pop("implementationType", None)
            if not elem.get("stateMachineId"):
                elem.pop("stateMachineId", None)
            if not elem.get("quantumCircuitId"):
                elem.pop("quantumCircuitId", None)
            if not elem.get("neuralNetworkId"):
                elem.pop("neuralNetworkId", None)

    result = {
        "version": "3.0.0",
        "type": "ClassDiagram",
        "size": default_size,
        "interactive": {"elements": {}, "relationships": {}},
        "elements": elements,
        "relationships": relationships,
        "assessments": {},
    }
    _set_timestamp(result, domain_model)

    return result
