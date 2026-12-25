"""
Serialize BUML metamodel objects into compact structured dicts for LLM context.

The LLM never sees Python code — it receives a clean JSON representation
of the domain model that's unambiguous, compact, and contains everything
needed to generate correct code.

A typical 10-class model serializes to ~2-3 KB of JSON.
"""

import json
from copy import deepcopy
from enum import Enum
from typing import Any

from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY,
    AssociationClass,
    DomainModel,
)
from besser.spec_driven_agent.planning.model_rules import DROPPED, is_dropped_by_model_change


# No space after ',' or ':'. Indentation and those spaces are tokens the
# model reads on every turn and learns nothing from.
_PROMPT_JSON_SEPARATORS = (",", ":")


def to_prompt_json(value: Any) -> str:
    """Render a serialized model as the JSON text a prompt embeds.

    Still valid JSON with the same content as ``json.dumps(value, indent=2)``,
    in about half the tokens (measured on a 15-class model: 4,448 -> 2,181).
    Each element of a top-level list (a class, an association, a screen, a
    state machine) keeps a line of its own, so one element can still be found
    and quoted. Non-ASCII text stays readable: ``é`` is one token, ``\\u00e9``
    is several, and the model must match names as the user wrote them.
    """
    def one_line(item: Any) -> str:
        return json.dumps(item, separators=_PROMPT_JSON_SEPARATORS, ensure_ascii=False)

    def lines(items: list) -> str:
        return "[\n" + ",\n".join(one_line(item) for item in items) + "\n]"

    def is_element_list(item: Any) -> bool:
        return isinstance(item, list) and bool(item) and all(
            isinstance(element, (dict, list)) for element in item)

    if isinstance(value, dict):
        return "{" + ",\n".join(
            one_line(key) + ":" + (lines(item) if is_element_list(item) else one_line(item))
            for key, item in value.items()
        ) + "}"
    if is_element_list(value):
        return lines(value)
    return one_line(value)


def _multiplicity_str(mult) -> str:
    """Format a Multiplicity as 'min..max' (e.g. '1..1', '0..*')."""
    max_val = "*" if mult.max == UNLIMITED_MAX_MULTIPLICITY else str(mult.max)
    return f"{mult.min}..{max_val}"


def _type_name(t) -> str:
    """Get a human-readable type name."""
    if t is None:
        return "None"
    return t.name


def ordered_literals(enum) -> list:
    """Return an enumeration's literals in the order the user declared them.

    The metamodel stores literals in a ``set``, so the editor's JSON order is
    recorded separately on ``_ordered_literals`` by the json_to_buml
    processor (``buml_to_json`` reads the same attribute). Declaration order
    is a decision the user made when they typed the list — "the first
    literal" is routinely taken as the initial state, and sorting by name
    silently answers CANCELLED where the user wrote SCHEDULED.

    Models built in Python carry no declared order; those fall back to a
    name sort rather than to set iteration order, which differs between
    processes for the same model.
    """
    literals = list(getattr(enum, "literals", None) or [])
    declared = getattr(enum, "_ordered_literals", None)
    if not declared:
        return sorted(literals, key=lambda lit: lit.name)
    remaining = {lit.name: lit for lit in literals}
    result = [remaining.pop(lit.name) for lit in declared if lit.name in remaining]
    # A literal added after the conversion still has to appear.
    result.extend(sorted(remaining.values(), key=lambda lit: lit.name))
    return result


def _metadata_entry(element) -> dict[str, Any]:
    """User-entered description / URI / synonyms for a named element.

    A comment box the user drew in the editor and linked to a class becomes
    that class's description; an unlinked one becomes the domain model's.
    ``buml_to_json`` re-emits both as ``Comments`` elements, so the editor
    keeps them across a save — they are the user's own prose and nothing
    else in the pipeline carries them.
    """
    metadata = getattr(element, "metadata", None)
    if metadata is None:
        return {}
    entry: dict[str, Any] = {}
    if getattr(metadata, "description", None):
        entry["description"] = metadata.description
    if getattr(metadata, "uri", None):
        entry["uri"] = metadata.uri
    if getattr(metadata, "synonyms", None):
        entry["synonyms"] = list(metadata.synonyms)
    return entry


def _attribute_entry(attr) -> dict[str, Any]:
    """Produce the compact dict representation of a single ``Property``."""
    entry: dict[str, Any] = {
        "name": attr.name,
        "type": _type_name(attr.type),
    }
    if getattr(attr, "is_id", False):
        entry["is_id"] = True
    # The natural identifier the user says identifies the object ("every room
    # is identified by its room number"): client-supplied, and unique together
    # with the class's other external ids. Without it the stated uniqueness
    # rule reads as an ordinary string column.
    if getattr(attr, "is_external_id", False):
        entry["is_external_id"] = True
    # The attribute's optional value range (int/float only): a bound the app
    # must enforce, like the invariant self.<attr> >= min and self.<attr> <= max.
    if attr.min_value is not None:
        entry["min_value"] = attr.min_value
    if attr.max_value is not None:
        entry["max_value"] = attr.max_value
    # The attribute's optional maximum length (str only): the app must reject longer values.
    if attr.max_length is not None:
        entry["max_length"] = attr.max_length
    # Computed by the server; without this the agent sees an ordinary field.
    if getattr(attr, "is_derived", False):
        entry["is_derived"] = True
    if getattr(attr, "is_optional", False):
        entry["is_optional"] = True
    mult = getattr(attr, "multiplicity", None)
    if mult and (mult.min != 1 or mult.max != 1):
        entry["multiplicity"] = _multiplicity_str(mult)
    if getattr(attr, "default_value", None) is not None:
        entry["default"] = attr.default_value
    visibility = getattr(attr, "visibility", None)
    if visibility and visibility != "public":
        entry["visibility"] = visibility
    return entry


def _constraint_entry(constraint) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": constraint.name}
    if constraint.context:
        entry["context"] = constraint.context.name
    if constraint.expression:
        entry["expression"] = constraint.expression
    return entry


def _parameter_entry(param) -> dict[str, Any]:
    """Produce the compact dict representation of a single ``Parameter``.

    A declared default is what makes the argument optional. Omitting it
    reads as "required" and the generated handler then rejects a call that
    leaves the parameter out — the zero-argument failure, one argument along.
    """
    entry: dict[str, Any] = {"name": param.name, "type": _type_name(param.type)}
    default = getattr(param, "default_value", None)
    if default is not None:
        entry["default"] = default
    return entry


def _method_entry(method) -> dict[str, Any]:
    """Produce the compact dict representation of a single ``Method``."""
    entry: dict[str, Any] = {"name": method.name}
    if method.type:
        entry["return_type"] = _type_name(method.type)
    # Always stated, empty list included: an omitted key reads as "not shown",
    # and a modelled action's parameter list is the callable contract.
    entry["parameters"] = [_parameter_entry(p) for p in method.parameters or []]
    if getattr(method, "is_abstract", False):
        entry["is_abstract"] = True
    visibility = getattr(method, "visibility", None)
    if visibility and visibility != "public":
        entry["visibility"] = visibility
    impl_type = getattr(method, "implementation_type", None)
    if impl_type:
        entry["implementation"] = str(impl_type.name).lower()
    # Where available, include the raw body — lets the LLM preserve or
    # translate behaviour instead of re-inventing it.
    code = getattr(method, "code", None)
    if isinstance(code, str) and code.strip():
        entry["body"] = code
    for kind in ("pre", "post"):
        constraints = getattr(method, kind, None)
        if constraints:
            entry[kind] = [_constraint_entry(c) for c in constraints]
    return entry


def _find_attribute_owner(attr, cls) -> str:
    """Walk the class's ancestors to find which one declares ``attr``."""
    try:
        ancestors = cls.all_parents()
    except Exception:
        return ""
    for parent in ancestors:
        if attr in getattr(parent, "attributes", set()):
            return parent.name
    return ""


def _collect_inherited_methods(cls) -> list:
    """Return ``[(method, owner_name), …]`` for methods from ancestors.

    A method is considered inherited if an ancestor declares it and the
    class itself does not declare a same-named method (i.e. not
    overridden). Overridden methods are still present in ``cls.methods``
    and will appear under the class's own ``methods`` entry, so we skip
    them here to avoid duplication.
    """
    try:
        ancestors = cls.all_parents()
    except Exception:
        return []
    own_names = {m.name for m in getattr(cls, "methods", [])}
    # Sort ancestors so the output is deterministic.
    sorted_ancestors = sorted(ancestors, key=lambda p: p.name)
    seen: set[str] = set()
    out = []
    for parent in sorted_ancestors:
        for m in sorted(getattr(parent, "methods", set()), key=lambda x: x.name):
            if m.name in own_names or m.name in seen:
                continue
            seen.add(m.name)
            out.append((m, parent.name))
    return out


def serialize_domain_model(model: DomainModel) -> dict[str, Any]:
    """
    Convert a DomainModel into a structured dict for LLM context.

    The output is designed to be:
    - **Compact**: minimizes tokens in the LLM context window
    - **Unambiguous**: clear structure, no parsing needed
    - **Complete**: all info the LLM needs to generate correct code

    Returns:
        Dict ready for ``json.dumps()``.
    """
    classes = []
    association_classes = []

    for cls in sorted(model.get_classes(), key=lambda c: c.name):
        cls_data: dict[str, Any] = {
            "name": cls.name,
        }
        if cls.is_abstract:
            cls_data["is_abstract"] = True

        # Attributes (declared directly on the class)
        attrs = [_attribute_entry(a) for a in sorted(cls.attributes, key=lambda a: a.name)]
        if attrs:
            cls_data["attributes"] = attrs

        # Methods (declared directly on the class)
        methods = [_method_entry(m) for m in sorted(cls.methods, key=lambda m: m.name)]
        if methods:
            cls_data["methods"] = methods

        # Parents (inheritance) — direct parents only.
        parents = list(cls.parents())
        if parents:
            cls_data["parents"] = [p.name for p in sorted(parents, key=lambda p: p.name)]

        # Flattened inherited members — saves the LLM from walking the MRO.
        # Each entry records the name of the parent the member came from so
        # the LLM can decide whether to override or call super().
        try:
            inherited_attrs = cls.inherited_attributes()
        except Exception:
            inherited_attrs = set()
        if inherited_attrs:
            cls_data["inherited_attributes"] = [
                {**_attribute_entry(a), "from": _find_attribute_owner(a, cls)}
                for a in sorted(inherited_attrs, key=lambda a: a.name)
            ]

        inherited_methods = _collect_inherited_methods(cls)
        if inherited_methods:
            cls_data["inherited_methods"] = [
                {**_method_entry(m), "from": owner_name}
                for m, owner_name in inherited_methods
            ]

        # Metadata
        meta = _metadata_entry(cls)
        if meta:
            cls_data["metadata"] = meta

        if isinstance(cls, AssociationClass):
            cls_data["association"] = cls.association.name
            association_classes.append(cls_data)
        else:
            classes.append(cls_data)

    # Enumerations
    enumerations = []
    for enum in sorted(model.get_enumerations(), key=lambda e: e.name):
        enumerations.append({
            "name": enum.name,
            "literals": [lit.name for lit in ordered_literals(enum)],
        })

    # Associations
    associations = []
    for assoc in sorted(model.associations, key=lambda a: a.name):
        # ``Association.ends`` is a set: unsorted, the two ends swap places
        # between processes, so "the first end" means nothing and the prompt
        # is not byte-stable for the same model.
        assoc_ends = sorted(assoc.ends, key=lambda e: (e.name, _type_name(e.type)))
        ends = []
        for end in assoc_ends:
            end_data: dict[str, Any] = {
                "role": end.name,
                "class": _type_name(end.type),
                "multiplicity": _multiplicity_str(end.multiplicity),
            }
            # UML puts an end typed X on the class at the OPPOSITE end, so
            # ``role`` is a property of ``owner``, not of ``class``. Left to
            # inference, the relation can come out the wrong way round; state
            # it. (Binary associations only — an n-ary end has
            # no single opposite.)
            if len(assoc_ends) == 2:
                other = assoc_ends[1] if end is assoc_ends[0] else assoc_ends[0]
                end_data["owner"] = _type_name(other.type)
            if not end.is_navigable:
                end_data["navigable"] = False
            if end.is_composite:
                end_data["composite"] = True
            ends.append(end_data)
        associations.append({
            "name": assoc.name,
            "ends": ends,
        })

    # Generalizations (inheritance)
    generalizations = []
    for gen in sorted(model.generalizations, key=lambda g: f"{g.general.name}-{g.specific.name}"):
        generalizations.append({
            "parent": gen.general.name,
            "child": gen.specific.name,
        })

    # Constraints
    constraints = []
    for c in sorted(model.constraints, key=lambda c: c.name):
        constraints.append(_constraint_entry(c))

    # Build output — only include non-empty sections
    result: dict[str, Any] = {"name": model.name}
    # An unlinked comment box lands on the model itself; it is user prose that
    # survives a save in the editor, so the spec carries it too.
    model_meta = _metadata_entry(model)
    if model_meta:
        result["metadata"] = model_meta
    if classes:
        result["classes"] = classes
    if association_classes:
        result["association_classes"] = association_classes
    if enumerations:
        result["enumerations"] = enumerations
    if associations:
        result["associations"] = associations
    if generalizations:
        result["generalizations"] = generalizations
    if constraints:
        result["constraints"] = constraints
    # Rejected OCL is an unresolved obligation, not an executable constraint.
    # Preserve its source and original text for planners and model tools.
    conversion_issues = getattr(model, "conversion_issues", None) or []
    open_issues = [i for i in conversion_issues if not is_dropped_by_model_change(i)]
    if open_issues:
        result["conversion_issues"] = deepcopy(open_issues)
    dropped = [i for i in conversion_issues if is_dropped_by_model_change(i)]
    if dropped:
        # The user's model change removed what these rules use: not obligations.
        # No expression: quoted, the agent re-implemented it (and the removed attribute).
        result[DROPPED] = [
            {"name": i.get("name"), "context": i.get("context"), "missing": i[DROPPED]}
            for i in dropped
        ]
    return result


def serialize_gui_model(gui_model) -> dict[str, Any] | None:
    """
    Convert a GUIModel into a structured dict for LLM context.

    Returns None if gui_model is None or empty.
    """
    if gui_model is None:
        return None

    modules = []
    for module in gui_model.modules:
        screens = []
        for screen in module.screens:
            # Screen uses view_elements (from ViewContainer parent class)
            elements = getattr(screen, "view_elements", None) or set()
            screen_data: dict[str, Any] = {
                "name": screen.name,
                "components": _serialize_components(elements),
            }
            if hasattr(screen, "is_main_page") and screen.is_main_page:
                screen_data["is_main_page"] = True
            screens.append(screen_data)
        modules.append({
            "name": module.name,
            "screens": screens,
        })

    _write_repeated_containers_once(modules)
    return {"modules": modules} if modules else None


def _container_shape(component: dict) -> str:
    """What a container shows, without the names the editor gave its parts and in no order."""
    return _dumps_shape({
        "type": component["type"], "label": component.get("label"), "placeholder": component.get("placeholder"),
        "data_source": component.get("data_source"),
        "children": sorted(_container_shape(child) for child in component.get("children", [])),
    })


def _dumps_shape(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _write_repeated_containers_once(modules: list[dict]) -> None:
    """A container that several screens hold with the same content (the navigation of every page)
    is written in full in the first screen that has it; in a later screen it keeps its type and
    name and says ``same_as``. Seven screens repeated a 348-character navigation block seven times
    (a real project of 25 December 2026): a third of the GUI section of every turn's prompt.
    Only where that is shorter, and never inside one screen."""
    first: dict[str, tuple[str, str]] = {}      # shape -> (screen, container name)

    def visit(components: list[dict], screen: str, found: dict[str, tuple[str, str]]) -> None:
        for component in components:
            children = component.get("children")
            if not children:
                continue
            shape = _container_shape(component)
            origin = first.get(shape)
            if origin is not None:
                short = {"type": component["type"], "name": component["name"],
                         "same_as": f"{origin[1]} of screen {origin[0]}"}
                if len(_dumps_shape(short)) < len(_dumps_shape(component)):
                    component.clear()
                    component.update(short)
                    continue
            else:
                found.setdefault(shape, (screen, component["name"]))
            visit(children, screen, found)

    for module in modules:
        for screen in module["screens"]:
            found: dict[str, tuple[str, str]] = {}
            visit(screen["components"], screen["name"], found)
            for shape, origin in found.items():
                first.setdefault(shape, origin)


def _serialize_components(components) -> list[dict]:
    """Recursively serialize UI components."""
    result = []
    for comp in components:
        comp_data: dict[str, Any] = {
            "type": type(comp).__name__,
            "name": getattr(comp, "name", ""),
        }
        # Add type-specific fields
        if hasattr(comp, "label") and comp.label:
            comp_data["label"] = comp.label
        if hasattr(comp, "placeholder") and comp.placeholder:
            comp_data["placeholder"] = comp.placeholder
        binding = getattr(comp, "data_binding", None)
        if binding is not None and binding.domain_concept is not None:
            comp_data["data_source"] = {"class": _type_name(binding.domain_concept)}
        # Nested components (containers use view_elements)
        children = getattr(comp, "view_elements", None)
        if children:
            comp_data["children"] = _serialize_components(children)
        result.append(comp_data)
    return result


def serialize_agent_model(agent_model) -> dict[str, Any] | None:
    """
    Convert an Agent model into a structured dict for LLM context.

    Returns None if agent_model is None.
    """
    if agent_model is None:
        return None

    states = []
    for state in agent_model.states:
        state_data: dict[str, Any] = {"name": state.name}
        if hasattr(state, "initial") and state.initial:
            state_data["initial"] = True
        if hasattr(state, "final") and state.final:
            state_data["final"] = True
        states.append(state_data)

    intents = []
    if hasattr(agent_model, "intents"):
        for intent in agent_model.intents:
            intent_data: dict[str, Any] = {"name": intent.name}
            if hasattr(intent, "training_sentences") and intent.training_sentences:
                intent_data["examples"] = list(intent.training_sentences)[:3]
            intents.append(intent_data)

    result: dict[str, Any] = {"name": agent_model.name}
    if states:
        result["states"] = states
    if intents:
        result["intents"] = intents
    return result


def serialize_object_model(object_model) -> dict[str, Any] | None:
    """Convert an ObjectModel into a structured dict for LLM context.

    Each object is dumped with its classifier name, attribute slots, and the
    link ends that connect it to other objects. The LLM can use these as seed
    data, database fixtures, or example request/response payloads.

    Returns None if object_model is None or empty.
    """
    if object_model is None:
        return None

    objects_out: list[dict[str, Any]] = []
    for obj in sorted(object_model.objects, key=lambda o: getattr(o, "name_", getattr(o, "name", ""))):
        obj_name = getattr(obj, "name_", None) or getattr(obj, "name", "")
        classifier = getattr(obj, "classifier", None)
        entry: dict[str, Any] = {
            "name": obj_name,
            "class": _type_name(classifier) if classifier else "Unknown",
        }
        slots_data: list[dict[str, Any]] = []
        for slot in getattr(obj, "slots", []) or []:
            attr = getattr(slot, "attribute", None)
            value = getattr(slot, "value", None)
            raw_value = getattr(value, "value", value) if value is not None else None
            # The downstream prompt builder calls plain ``json.dumps`` without
            # a ``default=`` callback, so anything not natively JSON-serialisable
            # must be stringified here.
            try:
                json.dumps(raw_value)
                safe_value = raw_value
            except TypeError:
                safe_value = str(raw_value)
            slots_data.append({
                "attribute": attr.name if attr else "?",
                "value": safe_value,
            })
        if slots_data:
            entry["slots"] = slots_data
        objects_out.append(entry)

    links_out: list[dict[str, Any]] = []
    seen_link_ids: set[int] = set()
    for link in getattr(object_model, "links", None) or []:
        if id(link) in seen_link_ids:
            continue
        seen_link_ids.add(id(link))
        assoc = getattr(link, "association", None)
        ends = []
        for end in getattr(link, "connections", []) or []:
            end_obj = getattr(end, "object", None)
            end_obj_name = getattr(end_obj, "name_", None) or getattr(end_obj, "name", "") if end_obj else ""
            assoc_end = getattr(end, "association_end", None)
            ends.append({
                "role": assoc_end.name if assoc_end else getattr(end, "name", ""),
                "object": end_obj_name,
            })
        links_out.append({
            "name": getattr(link, "name", ""),
            "association": assoc.name if assoc else "",
            "ends": ends,
        })

    result: dict[str, Any] = {"name": getattr(object_model, "name", "ObjectModel")}
    if objects_out:
        result["objects"] = objects_out
    if links_out:
        result["links"] = links_out

    # Return None rather than an empty shell — the prompt builder uses
    # truthiness to decide whether to include the section.
    if not objects_out and not links_out:
        return None
    return result


def serialize_state_machines(state_machines) -> list[dict[str, Any]] | None:
    """Convert a list (or single instance) of StateMachine into structured dicts.

    Each state machine is serialised with its states (name / initial / final)
    and the outgoing transitions from each state (source → dest, event,
    conditions). The LLM uses this to wire state fields + transition guards
    in the generated code.

    Returns None if the argument is None or empty.
    """
    if state_machines is None:
        return None

    if not isinstance(state_machines, (list, tuple, set)):
        state_machines = [state_machines]

    result: list[dict[str, Any]] = []
    for sm in state_machines:
        if sm is None:
            continue
        states_data: list[dict[str, Any]] = []
        for state in getattr(sm, "states", []) or []:
            state_entry: dict[str, Any] = {"name": state.name}
            if getattr(state, "initial", False):
                state_entry["initial"] = True
            if getattr(state, "final", False):
                state_entry["final"] = True
            transitions_data: list[dict[str, Any]] = []
            for transition in getattr(state, "transitions", []) or []:
                event = getattr(transition, "event", None)
                conditions = getattr(transition, "conditions", []) or []
                transitions_data.append({
                    "to": transition.dest.name if transition.dest else "",
                    "event": event.name if event else None,
                    "conditions": [c.name for c in conditions] if conditions else [],
                })
            if transitions_data:
                state_entry["transitions"] = transitions_data
            states_data.append(state_entry)

        sm_entry: dict[str, Any] = {"name": getattr(sm, "name", "StateMachine")}
        if states_data:
            sm_entry["states"] = states_data
        properties = getattr(sm, "properties", None)
        if properties:
            sm_entry["properties"] = [
                {
                    "section": getattr(p, "section", ""),
                    "name": getattr(p, "name", ""),
                    "value": getattr(p, "value", None),
                }
                for p in properties
            ]
        result.append(sm_entry)

    return result or None


def serialize_quantum_circuit(circuit) -> dict[str, Any] | None:
    """Convert a QuantumCircuit into a structured dict for LLM context.

    Captures register sizes and the ordered operation list. Gate parameters
    are kept shallow — the LLM only needs enough to re-emit Qiskit / Cirq code.

    Returns None if circuit is None.
    """
    if circuit is None:
        return None

    qregs = [
        {"name": getattr(q, "name", ""), "size": getattr(q, "size", 0)}
        for q in getattr(circuit, "qregs", []) or []
    ]
    cregs = [
        {"name": getattr(c, "name", ""), "size": getattr(c, "size", 0)}
        for c in getattr(circuit, "cregs", []) or []
    ]

    operations = []
    for op in getattr(circuit, "operations", []) or []:
        op_entry: dict[str, Any] = {
            "type": type(op).__name__,
            "name": getattr(op, "name", ""),
        }
        targets = getattr(op, "target_qubits", None)
        if targets:
            op_entry["targets"] = list(targets)
        controls = getattr(op, "control_qubits", None)
        if controls:
            op_entry["controls"] = list(controls)
        # Measurement-specific
        if hasattr(op, "output_bit") and op.output_bit is not None:
            op_entry["output_bit"] = op.output_bit
        if hasattr(op, "basis") and op.basis:
            op_entry["basis"] = op.basis
        operations.append(op_entry)

    result: dict[str, Any] = {
        "name": getattr(circuit, "name", "QuantumCircuit"),
        "num_qubits": getattr(circuit, "num_qubits", 0),
        "num_clbits": getattr(circuit, "num_clbits", 0),
    }
    if qregs:
        result["qregs"] = qregs
    if cregs:
        result["cregs"] = cregs
    if operations:
        result["operations"] = operations
    return result


def _compact_json_value(value: Any) -> Any:
    """Return a deterministic JSON-safe representation of a model value."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return value.name.lower()
    if isinstance(value, dict):
        return {
            str(key): _compact_json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_compact_json_value(item) for item in value]
    if isinstance(value, set):
        return sorted(
            (_compact_json_value(item) for item in value),
            key=lambda item: json.dumps(item, sort_keys=True, default=str),
        )
    named_value = getattr(value, "name", None)
    if isinstance(named_value, str):
        return named_value
    return str(value)


def _selected_model_fields(model: Any, names: tuple[str, ...]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in names:
        try:
            value = getattr(model, name)
        except Exception:
            continue
        if value is None or value == "":
            continue
        if isinstance(value, (list, tuple, set, dict)) and not value:
            continue
        result[name] = _compact_json_value(value)
    return result


def _serialize_bpmn_container(container: Any) -> dict[str, Any]:
    nodes = []
    for node in sorted(
        getattr(container, "flow_nodes", []) or [],
        key=lambda item: (getattr(item, "name", ""), type(item).__name__),
    ):
        entry = {
            "type": type(node).__name__,
            "name": getattr(node, "name", ""),
        }
        entry.update(_selected_model_fields(node, (
            "task_type", "gateway_type", "direction", "event_definition",
            "loop_characteristics", "called_element",
        )))
        lane = getattr(node, "lane", None)
        if lane is not None and getattr(lane, "name", None):
            entry["lane"] = lane.name
        if hasattr(node, "flow_nodes"):
            children = _serialize_bpmn_container(node)
            if children.get("nodes") or children.get("sequence_flows"):
                entry["subprocess"] = children
        nodes.append(entry)

    sequence_flows = []
    for flow in sorted(
        getattr(container, "sequence_flows", []) or [],
        key=lambda item: getattr(item, "name", ""),
    ):
        sequence_flows.append({
            "name": getattr(flow, "name", ""),
            "source": getattr(getattr(flow, "source", None), "name", ""),
            "target": getattr(getattr(flow, "target", None), "name", ""),
            "is_default": bool(getattr(flow, "is_default", False)),
        })

    result: dict[str, Any] = {}
    if nodes:
        result["nodes"] = nodes
    if sequence_flows:
        result["sequence_flows"] = sequence_flows
    return result


def serialize_bpmn_model(bpmn_model: Any) -> dict[str, Any] | None:
    """Convert a BPMNModel into compact process, node, and flow context."""
    if bpmn_model is None:
        return None

    processes = []
    for process in sorted(
        getattr(bpmn_model, "processes", []) or [],
        key=lambda item: getattr(item, "name", ""),
    ):
        entry: dict[str, Any] = {"name": getattr(process, "name", "")}
        entry.update(_serialize_bpmn_container(process))
        lanes = []
        for lane in sorted(
            getattr(process, "lanes", []) or [],
            key=lambda item: getattr(item, "name", ""),
        ):
            lanes.append({
                "name": getattr(lane, "name", ""),
                "nodes": sorted(
                    getattr(node, "name", "")
                    for node in (getattr(lane, "flow_nodes", []) or [])
                ),
            })
        if lanes:
            entry["lanes"] = lanes
        processes.append(entry)

    result: dict[str, Any] = {
        "name": getattr(bpmn_model, "name", "BPMNModel"),
    }
    if processes:
        result["processes"] = processes

    collaboration = getattr(bpmn_model, "collaboration", None)
    if collaboration is not None:
        participants = [
            {
                "name": getattr(participant, "name", ""),
                "process": getattr(
                    getattr(participant, "process", None), "name", ""
                ),
            }
            for participant in sorted(
                getattr(collaboration, "participants", []) or [],
                key=lambda item: getattr(item, "name", ""),
            )
        ]
        message_flows = [
            {
                "name": getattr(flow, "name", ""),
                "source": getattr(getattr(flow, "source", None), "name", ""),
                "target": getattr(getattr(flow, "target", None), "name", ""),
            }
            for flow in sorted(
                getattr(collaboration, "message_flows", []) or [],
                key=lambda item: getattr(item, "name", ""),
            )
        ]
        result["collaboration"] = {
            "name": getattr(collaboration, "name", ""),
            "participants": participants,
            "message_flows": message_flows,
        }

    return result if processes or collaboration is not None else None


_NN_MODULE_FIELDS = (
    "actv_func", "name_module_input", "input_reused", "in_features",
    "out_features", "in_channels", "out_channels", "kernel_dim",
    "stride_dim", "padding_amount", "padding_type", "pooling_type",
    "dimension", "rate", "dropout", "input_size", "hidden_size",
    "bidirectional", "batch_first", "return_type", "num_embeddings",
    "embedding_dim", "normalized_shape", "num_features", "start_dim",
    "end_dim", "output_dim", "tns_type", "concatenate_dim",
    "layers_of_tensors", "reshape_dim", "transpose_dim", "permute_dim",
)


def _serialize_nn_dataset(dataset: Any) -> dict[str, Any] | None:
    if dataset is None:
        return None
    result = {"name": getattr(dataset, "name", "")}
    result.update(_selected_model_fields(
        dataset,
        ("path_data", "task_type", "input_format"),
    ))
    labels = sorted(
        getattr(label, "name", str(label))
        for label in (getattr(dataset, "labels", []) or [])
    )
    if labels:
        result["labels"] = labels
    image = getattr(dataset, "image", None)
    if image is not None:
        result["image"] = _selected_model_fields(
            image,
            ("channels", "height", "width", "dimension", "shape"),
        )
    return result


def serialize_nn_model(nn_model: Any, _seen: set[int] | None = None) -> dict[str, Any] | None:
    """Convert a neural-network model into ordered modules and training context."""
    if nn_model is None:
        return None
    if _seen is None:
        _seen = set()
    if id(nn_model) in _seen:
        return {"name": getattr(nn_model, "name", "NN"), "recursive_ref": True}
    _seen.add(id(nn_model))

    result: dict[str, Any] = {"name": getattr(nn_model, "name", "NN")}
    modules = []
    for module in getattr(nn_model, "modules", []) or []:
        if hasattr(module, "modules"):
            nested = serialize_nn_model(module, _seen)
            if nested:
                modules.append({"type": "NN", **nested})
            continue
        entry = {
            "type": type(module).__name__,
            "name": getattr(module, "name", ""),
        }
        entry.update(_selected_model_fields(module, _NN_MODULE_FIELDS))
        modules.append(entry)
    if modules:
        result["modules"] = modules

    configuration = getattr(nn_model, "configuration", None)
    if configuration is not None:
        result["configuration"] = _selected_model_fields(configuration, (
            "batch_size", "epochs", "learning_rate", "optimizer",
            "loss_function", "metrics", "weight_decay", "momentum",
        ))
    train_data = _serialize_nn_dataset(getattr(nn_model, "train_data", None))
    test_data = _serialize_nn_dataset(getattr(nn_model, "test_data", None))
    if train_data:
        result["train_data"] = train_data
    if test_data:
        result["test_data"] = test_data
    return result
