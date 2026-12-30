"""
Domain model conversion from BUML to JSON format.

Emits the v4 wire shape (``{nodes, edges}``) directly — see
``docs/source/migrations/uml-v4-shape.md``. There is no v3-shape
intermediate; every node is built via ``make_node`` and every edge via
``make_edge``.
"""

import logging
import re
import uuid
from types import SimpleNamespace
from besser.utilities.web_modeling_editor.backend.services.converters.minted_values import new_id
from besser.BUML.metamodel.structural import (
    Class, Property, Method, Parameter as StructuralParameter, DomainModel,
    PrimitiveDataType, Enumeration,
    EnumerationLiteral, BinaryAssociation, Generalization, Multiplicity,
    UNLIMITED_MAX_MULTIPLICITY, Constraint, AssociationClass, Metadata,
    MethodImplementationType,
)

from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json._node_builders import (
    make_node, make_edge, grid_layout, snap_up,
)

# Layout constants for auto-grid positioning
LAYOUT_GRID_WIDTH = 1200
LAYOUT_GRID_HEIGHT = 800
LAYOUT_ORIGIN = (-600, -300)
LAYOUT_MAX_COLUMNS = 3
LAYOUT_GAP_Y = 100

# Mirrors the editor's class node metrics (``LAYOUT`` in the library's
# constants.ts and ``calculateMinWidth`` / ``calculateMinHeight``).
CLASS_HEADER_HEIGHT = 40
CLASS_HEADER_HEIGHT_WITH_STEREOTYPE = 50
CLASS_ROW_HEIGHT = 30
CLASS_PADDING = 10
CLASS_MIN_WIDTH = 160
CHAR_WIDTH_PX = 9  # rough average glyph width of the editor's 16px Inter
_VISIBILITY_SYMBOLS = {"public": "+", "private": "-", "protected": "#", "package": "~"}

logger = logging.getLogger(__name__)
from besser.utilities.web_modeling_editor.backend.constants.constants import (
    RELATIONSHIP_TYPES,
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


# Namespace of the ids of elements the editor needs but the model does not hold (a link, a comment box).
_STABLE_ID_NAMESPACE = uuid.UUID("5d2f6a2e-8c1b-4b53-9a52-0a3d4f6b7c11")


def _stable_id(kind: str, *parts: str) -> str:
    """An id from what the element shows, so that converting the same model twice gives the same ids (a re-sync
    matches elements by id)."""
    return str(uuid.uuid5(_STABLE_ID_NAMESPACE, "".join((kind, *parts))))


def _set_timestamp(target: dict, element, key: str = "timestamp") -> dict:
    """Record ``element.timestamp`` on ``target[key]`` as an ISO 8601 string.

    Only an explicit timestamp is written (see ``Element.has_explicit_timestamp``),
    so converting the same model twice gives the same JSON. ``json_to_buml``
    falls back to the creation time when the field is absent.
    """
    iso = explicit_timestamp_iso(element)
    if iso is not None:
        target[key] = iso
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
    if isinstance(content, DomainModel):
        return content
    return load_buml_content(content, warnings)[0]


def load_buml_content(
    content: str, warnings: list[str] | None = None, extra_names: dict | None = None,
) -> tuple[DomainModel, dict]:
    """``parse_buml_content`` with the variables the file set as well.

    ``extra_names`` are further names the file may use, unless it takes them for its own elements.
    """
    if warnings is None:
        warnings = []
    try:
        # Allowlist of names that may appear in the BUML source. Everything
        # else is rejected by the safe AST-based loader (which also skips a
        # trailing ``if __name__ == "__main__":`` block).
        allowed_names = {
            **structural_allowed_names(),
            "BinaryAssociation": _repairing_binary_association(warnings),
        }

        if not isinstance(content, str):
            raise TypeError(f"Expected B-UML content as str or DomainModel, got {type(content)!r}")

        # A class named ``Project`` is bound by the script itself; the stub
        # would make the loader treat it as a shared object it may not modify.
        if re.search(r"^Project\s*(?::[^=\n]*)?=(?!=)", content, re.MULTILINE):
            del allowed_names["Project"]

        # A generator run or a print at the end of the file is skipped by the
        # loader (reported in ``warnings``); only the model is loaded.
        local_vars = safe_load_buml(content, allowed_names, shadowable_names=extra_names, warnings=warnings)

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
        domain_model.unread_constraints = [
            rule for built in built_models for rule in getattr(built, "unread_constraints", [])]
        # Method pre/post contracts are Constraint variables too, but they
        # belong to their method, not to the model's invariants.
        method_contracts = {
            id(c)
            for element in elements if isinstance(element, Class)
            for method in element.methods
            for c in list(method.pre) + list(method.post)
        }
        # First pass: Add all classes and enumerations
        for element in elements:
            if isinstance(element, (Class, Enumeration)):
                domain_model.types.add(element)
            elif isinstance(element, Constraint) and id(element) not in method_contracts:
                domain_model.constraints.add(element)

        # Second pass: Add associations and generalizations
        for element in elements:
            if isinstance(element, BinaryAssociation):
                domain_model.associations.add(element)
            elif isinstance(element, Generalization):
                domain_model.generalizations.add(element)

        several = sorted(f"{cls.name}.{attribute.name}" for cls in domain_model.get_classes()
                         for attribute in cls.attributes if attribute.multiplicity.max > 1)
        if several:
            warnings.append(f"An attribute of a class diagram holds one value, and in the file {', '.join(several)} "
                            f"hold{'s' if len(several) == 1 else ''} several: for each, draw an association with "
                            "multiplicity '0..*' to another class")

        return domain_model, local_vars

    except Exception as e:
        logger.error("Error parsing B-UML content: %s", e)
        raise ValueError(f"Failed to parse B-UML content: {str(e)}") from e


def _multiplicity_str(prop: Property) -> str:
    """Render a property's multiplicity as its UML association-end label."""
    return format_multiplicity_label(prop.multiplicity)


def _json_safe_default(value):
    """Coerce a default value to a JSON-serialisable form.

    ``default_value`` may be an ``EnumerationLiteral`` (or other metamodel
    object); use its ``name`` (else its string form) so the diagram JSON can
    be serialised when sent to the render service. Primitives pass through.
    """
    if isinstance(value, (str, int, float, bool)):
        return value
    return getattr(value, "name", None) or str(value)


def _attr_row(attr: Property, take_id) -> dict:
    """Build a v4 ``ClassifierMember`` row for an attribute."""
    attr_type = attr.type.name if hasattr(attr.type, "name") else str(attr.type)
    row = {
        "id": take_id(attr),
        "name": attr.name,
        "attributeType": attr_type,
        "visibility": attr.visibility,
        "isOptional": attr.is_optional,
        "isId": attr.is_id,
        "isExternalId": attr.is_external_id,
        "isDerived": attr.is_derived,
    }
    if attr.is_read_only:  # written only when set: a file without it reads as not read-only
        row["isReadOnly"] = True
    if attr.default_value is not None:
        row["defaultValue"] = _json_safe_default(attr.default_value)
    # The optional value range is written only when a bound is set.
    if attr.min_value is not None:
        row["minValue"] = attr.min_value
    if attr.max_value is not None:
        row["maxValue"] = attr.max_value
    # The optional maximum length of a str attribute is written only when set.
    if attr.max_length is not None:
        row["maxLength"] = attr.max_length
    # The optional (precision, scale) of a float attribute is written only when set.
    if attr.precision is not None:
        row["precision"] = attr.precision
        row["scale"] = attr.scale
    return _set_timestamp(row, attr)


def _method_row(method: Method, type_obj: Class, method_diagram_refs: dict, take_id) -> dict:
    """Build a v4 ``ClassifierMember`` row for a method.

    Emits the canonical inspector-authored shape (``ClassNodeElement`` in
    ``packages/library/lib/types/nodes/NodeProps.ts``): a *bare* ``name``,
    structured ``parameters`` rows, and the return type on ``returnType``
    mirrored onto ``attributeType`` (``any`` when absent) — exactly what
    the frontend's add-method inspector writes, so the canvas renderer
    (``formatDisplayName``) never double-decorates a fused signature.
    """
    return_type = None
    if hasattr(method, "type") and method.type:
        return_type = method.type.name if hasattr(method.type, "name") else str(method.type)

    structured_parameters: list = []
    for param in method.parameters:
        param_type = param.type.name if hasattr(param.type, "name") else str(param.type)
        param_row: dict = {
            "id": new_id(),
            "name": param.name,
            "parameterType": param_type,
        }
        if hasattr(param, "default_value") and param.default_value is not None:
            param_row["defaultValue"] = _json_safe_default(param.default_value)
        structured_parameters.append(param_row)

    row: dict = {
        "id": take_id(method),
        "name": method.name,
        "visibility": method.visibility,
        "attributeType": return_type or "any",
        "returnType": return_type or "any",
        "parameters": structured_parameters,
    }

    if hasattr(method, "code") and method.code:
        row["code"] = method.code

    if hasattr(method, "implementation_type") and method.implementation_type:
        impl_type_map = {
            MethodImplementationType.NONE: "none",
            MethodImplementationType.CODE: "code",
            MethodImplementationType.BAL: "bal",
            MethodImplementationType.STATE_MACHINE: "state_machine",
            MethodImplementationType.QUANTUM_CIRCUIT: "quantum_circuit",
            MethodImplementationType.NEURAL_NETWORK: "neural_network",
        }
        impl_type = method.implementation_type
        if isinstance(impl_type, str):
            normalized_impl_type = impl_type.strip()
            if normalized_impl_type.startswith("MethodImplementationType."):
                normalized_impl_type = normalized_impl_type.split(".", maxsplit=1)[1]
            mapped = normalized_impl_type.lower()
            if mapped in {"none", "code", "bal", "state_machine", "quantum_circuit", "neural_network"}:
                row["implementationType"] = mapped
            else:
                row["implementationType"] = "none"
        else:
            row["implementationType"] = impl_type_map.get(impl_type, "none")

    refs = method_diagram_refs.get((type_obj.name, method.name), {})
    state_machine_id = refs.get("stateMachineId") or None
    if not state_machine_id and hasattr(method, "state_machine") and method.state_machine:
        state_machine_id = method.state_machine.name
    if state_machine_id:
        row["stateMachineId"] = state_machine_id
    quantum_circuit_id = refs.get("quantumCircuitId") or None
    if not quantum_circuit_id and hasattr(method, "quantum_circuit") and method.quantum_circuit:
        quantum_circuit_id = method.quantum_circuit.name
    if quantum_circuit_id:
        row["quantumCircuitId"] = quantum_circuit_id
    neural_network_id = refs.get("neuralNetworkId") or None
    if not neural_network_id and getattr(method, "neural_network", None):
        # Without a saved diagram id, reference the network by name
        # (``method_nn_linker`` resolves ids and titles alike).
        neural_network_id = method.neural_network.name
    if neural_network_id:
        row["neuralNetworkId"] = neural_network_id

    if not row.get("implementationType"):
        row.pop("implementationType", None)
    if not row.get("stateMachineId"):
        row.pop("stateMachineId", None)
    if not row.get("quantumCircuitId"):
        row.pop("quantumCircuitId", None)
    if not row.get("neuralNetworkId"):
        row.pop("neuralNetworkId", None)
    return _set_timestamp(row, method)


def _member_label(row: dict, is_method: bool, stereotype) -> str:
    """Approximate the canvas label of a member row (``formatDisplayName``)."""
    if stereotype == "Enumeration":
        return row.get("name", "")
    vis = _VISIBILITY_SYMBOLS.get(row.get("visibility") or "public", "+")
    if is_method:
        params = ", ".join(f"{p['name']}: {p.get('parameterType', '')}" for p in row.get("parameters") or [])
        return f"{vis} {row.get('name', '')}({params}): {row.get('returnType', '')}"
    label = f"{vis} {row.get('name', '')}: {row.get('attributeType', '')}"
    if row.get("defaultValue") not in (None, ""):
        label += f" = {row['defaultValue']}"
    if row.get("isId"):
        label += " {id}"
    return label


def _class_node_size(name: str, stereotype, attribute_rows: list, method_rows: list) -> tuple:
    """Content-based (width, height) of a class node, as the editor sizes it."""
    header = CLASS_HEADER_HEIGHT_WITH_STEREOTYPE if stereotype else CLASS_HEADER_HEIGHT
    labels = [name, f"\u00ab{stereotype}\u00bb" if stereotype else ""]
    labels += [_member_label(r, False, stereotype) for r in attribute_rows]
    labels += [_member_label(r, True, stereotype) for r in method_rows]
    text_width = max(len(label) for label in labels) * CHAR_WIDTH_PX
    width = max(CLASS_MIN_WIDTH, snap_up(text_width + 2 * CLASS_PADDING))
    height = snap_up(header + CLASS_ROW_HEIGHT * (len(attribute_rows) + len(method_rows)))
    return width, height


def class_buml_to_json(domain_model):
    """Convert a B-UML DomainModel to the v4 ``{nodes, edges}`` wire shape."""
    nodes: list = []
    edges: list = []
    method_diagram_refs = getattr(domain_model, 'method_diagram_refs', {})
    layout_positions = getattr(domain_model, '_layout_positions', {})

    # Nodes without a saved position; placed on a size-aware grid at the end.
    auto_placed: list = []

    class_id_map: dict = {}  # type_obj -> node id
    # Editor node ids of the classes (from the JSON or a project .py import),
    # so cross-diagram references to them stay valid.
    known_ids = {cls.name: wid for wid, cls in (getattr(domain_model, "_wme_class_index", None) or {}).items()}
    # Element ids: the element's own id while valid and unused, else a fresh uuid.
    take_id = element_id_taker()

    # Emit class / abstract / interface / enumeration nodes.
    for type_obj in sorted(
        (t for t in domain_model.types if isinstance(t, (Class, Enumeration))),
        key=lambda t: t.name,
    ):
        node_id = (
            take_id(type_obj) if getattr(type_obj, "id", None)
            else known_ids.get(type_obj.name) or take_id(type_obj)
        )
        class_id_map[type_obj] = node_id

        saved_bounds = layout_positions.get(type_layout_key(type_obj))

        attribute_rows: list = []
        method_rows: list = []

        if isinstance(type_obj, Class):
            # The frontend compares stereotypes case-sensitively against
            # the capitalized canonical forms ('Abstract' / 'Interface' /
            # 'Enumeration'); the processor lowercases on read, so the
            # capitalized emit is backward-safe.
            stereotype = "Abstract" if type_obj.is_abstract else None
            # In the order the generators read them (by timestamp). The JSON -> BUML processor
            # creates them in list order, so the drawn order survives a round trip and the
            # reloaded model generates what this one does (an attribute added since comes last).
            for attr in sort_by_timestamp(type_obj.attributes):
                attribute_rows.append(_attr_row(attr, take_id))
            for method in sorted(type_obj.methods, key=lambda m: m.name):
                method_rows.append(_method_row(method, type_obj, method_diagram_refs, take_id))
        else:
            stereotype = "Enumeration"
            ordered_literals = getattr(type_obj, '_ordered_literals', None)
            if ordered_literals is not None:
                # Only those the enumeration still has; one added since (model sync)
                # follows, in the order the generators read it (by timestamp).
                current = {lit.name: lit for lit in type_obj.literals}
                literals_iter = [current.pop(lit.name) for lit in ordered_literals if lit.name in current]
                literals_iter += sort_by_timestamp(current.values())
            else:
                literals_iter = sort_by_timestamp(type_obj.literals)
            for literal in literals_iter:
                attribute_rows.append(_set_timestamp({
                    "id": take_id(literal),
                    "name": literal.name,
                    "attributeType": "str",
                    "visibility": "public",
                }, literal))

        data: dict = {"name": type_obj.name, "stereotype": stereotype}
        data["attributes"] = attribute_rows
        data["methods"] = method_rows

        if isinstance(type_obj, Class) and getattr(type_obj, 'metadata', None):
            md = type_obj.metadata
            # Only where the class inspector reads it: a linked comment as
            # well would merge into the description again on re-import.
            if md.description:
                data["description"] = md.description
            if md.uri:
                data["uri"] = md.uri
            if md.icon:
                data["icon"] = md.icon
        _set_timestamp(data, type_obj)

        width, height = _class_node_size(type_obj.name, stereotype, attribute_rows, method_rows)
        if saved_bounds:
            position = {"x": saved_bounds["x"], "y": saved_bounds["y"]}
            width = saved_bounds.get("width", width)
            height = saved_bounds.get("height", height)
            for style_key in ("fillColor", "strokeColor", "textColor", "highlight"):
                if style_key in saved_bounds:
                    data[style_key] = saved_bounds[style_key]
        else:
            position = {"x": 0, "y": 0}
        node = make_node(
            node_id=node_id,
            type_="class",
            data=data,
            position=position,
            width=width,
            height=height,
        )
        nodes.append(node)
        if not saved_bounds:
            auto_placed.append(node)

    # OCL constraints — every constraint is emitted as its own
    # ``ClassOCLConstraint`` node (the sticky-note shape the frontend
    # renders and edits via ``ClassOCLConstraintEditPanel``), tethered to
    # its anchoring class by a visual ``ClassOCLLink`` edge when one
    # resolves. Mirrors the develop baseline, where constraints are always
    # visible boxes; the canonical full ``context ...`` text rides on
    # ``data.expression`` so the ingest side re-derives the context class
    # from the text itself (the link is purely visual).
    def _emit_constraint_node(c, anchor_class) -> None:
        node_id = take_id(c)
        data = {
            "name": c.name,
            "expression": c.expression,
        }
        if getattr(c, "description", None):
            data["description"] = c.description
        _set_timestamp(data, c)
        node = make_node(
            node_id=node_id,
            type_="ClassOCLConstraint",
            data=data,
            position={"x": 0, "y": 0},
            width=210,
            height=90,
        )
        nodes.append(node)
        auto_placed.append(node)
        if anchor_class is not None and anchor_class in class_id_map:
            edges.append(make_edge(
                edge_id=_stable_id("ocl-link", node_id, class_id_map[anchor_class]),
                source=node_id,
                target=class_id_map[anchor_class],
                type_="ClassOCLLink",
                data={"points": []},
            ))

    # Class-level invariants (and ownerless free-standing constraints).
    for c in sorted(domain_model.constraints, key=lambda c: c.name):
        anchor = c.context if isinstance(c, Constraint) else None
        _emit_constraint_node(c, anchor)

    # Rules kept as text, because they could not be read (see domain_model_to_code).
    for rule in getattr(domain_model, "unread_constraints", []):
        context = re.search(r"\bcontext\s+(\w+)", rule["expression"])
        _emit_constraint_node(
            SimpleNamespace(**{"id": None, "name": "", "description": None, "has_explicit_timestamp": False, **rule}),
            domain_model.get_class_by_name(context.group(1)) if context else None,
        )

    # Method-level pre/post conditions, anchored on the owning class.
    # These live on ``Method.pre`` / ``Method.post`` (not in
    # ``domain_model.constraints``), so they need their own pass.
    for type_obj in sorted(
        (t for t in domain_model.types if isinstance(t, Class)),
        key=lambda t: t.name,
    ):
        for method in sorted(type_obj.methods, key=lambda m: m.name):
            for constraints in (getattr(method, "pre", []) or [],
                                getattr(method, "post", []) or []):
                for c in constraints:
                    _emit_constraint_node(c, type_obj)

    # Associations.
    for association in sorted(domain_model.associations, key=lambda a: a.name):
        try:
            name = association.name or ""
            # Declaration order is the drawn orientation: the JSON -> BUML processor creates
            # the source end first and an exported script recreates the ends in that order.
            ends = sort_by_timestamp(association.ends)
            if len(ends) != 2:
                continue
            source_prop, target_prop = ends
            saved_rel = layout_positions.get(f"rel_{name}") or {}

            # Keep the orientation the diagram was drawn with (recorded by
            # the JSON -> BUML processor as ``source_role``), so the saved
            # handles / points are applied to the right classes. Navigability
            # does not affect orientation: it is emitted explicitly per end.
            if saved_rel.get("source_role") == target_prop.name:
                source_prop, target_prop = target_prop, source_prop

            # The composite (whole) end of a composition is always the target.
            if source_prop.is_composite and not target_prop.is_composite:
                source_prop, target_prop = target_prop, source_prop

            source_class = source_prop.type
            target_class = target_prop.type
            if source_class not in class_id_map or target_class not in class_id_map:
                continue

            # Plain associations are always emitted as ClassBidirectional;
            # which ends are navigable rides on the explicit per-end
            # ``sourceNavigable`` / ``targetNavigable`` flags. (The metamodel
            # has no aggregation flag, so aggregations round-trip as
            # ClassBidirectional too.)
            rel_type = (
                RELATIONSHIP_TYPES["composition"]
                if target_prop.is_composite
                else RELATIONSHIP_TYPES["bidirectional"]
            )

            edge_data: dict = {
                "name": name,
                "sourceRole": source_prop.name,
                "sourceMultiplicity": _multiplicity_str(source_prop),
                "sourceNavigable": bool(source_prop.is_navigable),
                "targetRole": target_prop.name,
                "targetMultiplicity": _multiplicity_str(target_prop),
                "targetNavigable": bool(target_prop.is_navigable),
                "points": saved_rel.get("path", []),
            }
            if "isManuallyLayouted" in saved_rel:
                edge_data["isManuallyLayouted"] = saved_rel["isManuallyLayouted"]
            _set_timestamp(edge_data, association)
            _set_timestamp(edge_data, source_prop, "sourceTimestamp")
            _set_timestamp(edge_data, target_prop, "targetTimestamp")

            edge = make_edge(
                edge_id=take_id(association),
                source=class_id_map[source_class],
                target=class_id_map[target_class],
                type_=rel_type,
                data=edge_data,
                source_handle=saved_rel.get("source_direction", "right"),
                target_handle=saved_rel.get("target_direction", "left"),
            )
            edges.append(edge)
        except Exception as e:
            logger.error("Error converting relationship to JSON: %s", e, exc_info=True)
            continue

    # Generalizations.
    for generalization in sorted(
        domain_model.generalizations,
        key=lambda g: (g.specific.name, g.general.name),
    ):
        if (
            generalization.general not in class_id_map
            or generalization.specific not in class_id_map
        ):
            continue
        gen_key = generalization_layout_key(generalization.specific, generalization.general)
        saved_gen = layout_positions.get(gen_key) or {}
        edge = make_edge(
            edge_id=take_id(generalization),
            source=class_id_map[generalization.specific],
            target=class_id_map[generalization.general],
            type_="ClassInheritance",
            data=_set_timestamp({"points": saved_gen.get("path", [])}, generalization),
            source_handle=saved_gen.get("source_direction", "right"),
            target_handle=saved_gen.get("target_direction", "left"),
        )
        edges.append(edge)

    # Association classes -> ClassLinkRel edges.
    # Note: the AssociationClass has an embedded ``association``; find the
    # association edge we just emitted whose name matches and link it.
    edge_by_name: dict = {}
    for edge in edges:
        edge_data = edge.get("data") or {}
        if edge.get("type") in (
            RELATIONSHIP_TYPES["bidirectional"],
            RELATIONSHIP_TYPES["unidirectional"],
            RELATIONSHIP_TYPES["composition"],
        ) and edge_data.get("name"):
            edge_by_name[edge_data["name"]] = edge["id"]
    for type_obj in sorted(domain_model.types, key=lambda t: t.name):
        if isinstance(type_obj, AssociationClass) and type_obj in class_id_map:
            assoc_edge_id = edge_by_name.get(type_obj.association.name)
            if assoc_edge_id:
                edges.append(make_edge(
                    edge_id=_stable_id("class-link", assoc_edge_id, class_id_map[type_obj]),
                    source=assoc_edge_id,
                    target=class_id_map[type_obj],
                    type_="ClassLinkRel",
                    data={"points": []},
                    source_handle="Center",
                    target_handle="Up",
                ))

    if hasattr(domain_model, 'metadata') and domain_model.metadata and domain_model.metadata.description:
        node = make_node(
            node_id=_stable_id("model-comment", domain_model.metadata.description),
            type_="comment",
            data={"name": domain_model.metadata.description},
            position={"x": 0, "y": 0},
            width=160,
            height=100,
        )
        nodes.append(node)
        auto_placed.append(node)

    # Auto-placed nodes go on the grid, below any nodes with a saved position.
    auto_ids = {n["id"] for n in auto_placed}
    placed = [n for n in nodes if n["id"] not in auto_ids]
    origin = LAYOUT_ORIGIN
    if placed:
        origin = (
            min(n["position"]["x"] for n in placed),
            max(n["position"]["y"] + n["height"] for n in placed) + LAYOUT_GAP_Y,
        )
    grid_layout(auto_placed, origin=origin, columns=LAYOUT_MAX_COLUMNS, gap_y=LAYOUT_GAP_Y)

    default_size = {"width": LAYOUT_GRID_WIDTH, "height": LAYOUT_GRID_HEIGHT}
    result = {
        "version": "4.0.0",
        "type": "ClassDiagram",
        "title": getattr(domain_model, "name", "") or "",
        "size": default_size,
        "nodes": nodes,
        "edges": edges,
        "interactive": {"elements": {}, "relationships": {}},
        "assessments": {},
    }
    return _set_timestamp(result, domain_model)
