"""Write the class diagram of a B-UML model as PlantUML, in the spelling ``read_plantuml`` reads back."""

from __future__ import annotations

import json
import re
from typing import Any, Iterator

from besser.BUML.metamodel.structural import AssociationClass, BinaryAssociation, Class, DataType, DomainModel, Element, \
    Enumeration, Method, Multiplicity, NamedElement, Parameter, PrimitiveDataType, Property, \
    UNLIMITED_MAX_MULTIPLICITY
from besser.utilities import sort_by_timestamp
from .normalizer import NAME, identifier

__all__ = ["domain_model_to_plantuml"]

_VISIBILITY = {"public": "+", "private": "-", "protected": "#", "package": "~"}


def domain_model_to_plantuml(model: DomainModel) -> tuple[str, list[str]]:
    """Write ``model`` as a PlantUML class diagram.

    Constraints are written as notes, which PlantUML shows and a reader of the diagram leaves out.

    Args:
        model (DomainModel): The model to write.

    Returns:
        The PlantUML text, which depends on the model alone, and a message for each thing of the model
        PlantUML has no place for.

    Raises:
        ValueError: A class, member, literal or role has a name that is not an identifier.
    """
    model = model.without_placeholders()
    classes = sort_by_timestamp(model.get_classes())
    lost = _Lost()

    lines = [f"@startuml {model.name}" if re.fullmatch(NAME, model.name) else "@startuml"]
    if lines[0] == "@startuml":
        lost.add("the name of the model, which is not an identifier", repr(model.name))
    for enumeration in sort_by_timestamp(model.get_enumerations()):
        lines += [f"enum {_name(enumeration)} {{",
                  *(f"  {_name(literal)}" for literal in sort_by_timestamp(enumeration.literals)), "}"]
    own_data_types = [type_ for type_ in model.types
                      if isinstance(type_, DataType) and not isinstance(type_, (PrimitiveDataType, Enumeration))]
    for data_type in sort_by_timestamp(own_data_types):
        lines.append(f"class {_name(data_type)} <<dataType>>")
        lost.add("data types that are not primitive (written as classes)", data_type.name)
    for cls in classes:
        lines += _class_lines(cls)

    links = {cls: cls.association for cls in classes if isinstance(cls, AssociationClass) and cls.association}
    associations = sort_by_timestamp(model.associations | set(links.values()))
    binary = [association for association in associations if isinstance(association, BinaryAssociation)]
    lost.add("associations of more than two classes", *(a.name for a in associations if a not in binary))
    lines += [f"{_name(generalization.general)} <|-- {_name(generalization.specific)}"
              for generalization in sort_by_timestamp(model.generalizations)]
    lines += _association_lines(binary, lost)
    pairs = [_pair(association) for association in binary]
    for cls, association in links.items():
        if association in binary and pairs.count(_pair(association)) == 1:
            left, right = _ends(association)
            lines.append(f"({_name(left.type)}, {_name(right.type)}) .. {_name(cls)}")
        else:
            lost.add("which association an association class belongs to, when it is not the only one between two "
                     "classes", cls.name)

    constraints = sorted(model.constraints, key=lambda constraint: constraint.name)
    lines += [f"note bottom of {_name(constraint.context)} : {_note_text(constraint.expression)}"
              for constraint in constraints]
    _report_lost(model, associations, lost)
    warnings = [f"PlantUML has no place for {what}, left out: {', '.join(names)}" for what, names in lost.items()]
    if constraints:
        warnings.append("constraints are written as notes, which an import of the file leaves out: "
                        + ", ".join(constraint.name for constraint in constraints))
    return "\n".join([*lines, "@enduml", ""]), warnings


class _Lost(dict):
    """What PlantUML has no place for -> the names of the elements that have it."""

    def add(self, what: str, *names: str) -> None:
        if names:
            self.setdefault(what, []).extend(names)


def _name(element: NamedElement) -> str:
    """The element's name; one that is not an identifier would be read as something else."""
    if not re.fullmatch(NAME, element.name):
        raise ValueError(f"{type(element).__name__} {element.name!r} cannot be written to PlantUML: its name is not an "
                         "identifier. Use letters, digits and '_' only, not starting with a digit.")
    return element.name


def _class_lines(cls: Class) -> list[str]:
    header = f"{'abstract ' if cls.is_abstract else ''}class {_name(cls)}"
    members = [*map(_attribute_line, sort_by_timestamp(cls.attributes)),
               *map(_method_line, sort_by_timestamp(cls.methods))]
    return [f"{header} {{", *(f"  {member}" for member in members), "}"] if members else [header]


def _attribute_line(attribute: Property) -> str:
    bounds = attribute.multiplicity
    low = 0 if attribute.is_optional else bounds.min
    multiplicity = "" if (low, bounds.max) == (1, 1) else f" [{_bounds(Multiplicity(low, bounds.max))}]"
    properties = [name for name, holds in (
        ("id", attribute.is_id), ("externalId", attribute.is_external_id), ("readOnly", attribute.is_read_only),
        (f"min={attribute.min_value}", attribute.min_value is not None),
        (f"max={attribute.max_value}", attribute.max_value is not None),
        (f"maxLength={attribute.max_length}", attribute.max_length is not None),
        (f"precision={attribute.precision}", attribute.precision is not None),
        (f"scale={attribute.scale}", attribute.precision is not None),
    ) if holds]
    text = (f"{'/' if attribute.is_derived else ''}{_name(attribute)} : {_type_name(attribute)}{multiplicity}"
            f"{_default(attribute)}{' {' + ', '.join(properties) + '}' if properties else ''}")
    # PlantUML takes a member with a parenthesis for a method, unless it is told.
    return f"{_VISIBILITY[attribute.visibility]} {'{field} ' if '(' in text else ''}{text}"


def _method_line(method: Method) -> str:
    parameters = ", ".join(f"{_name(parameter)} : {_type_name(parameter)}{_default(parameter)}"
                           for parameter in method.parameters)
    modifier = "{abstract} " if method.is_abstract else ""
    returns = f" : {_type_name(method)}" if method.type else ""
    return f"{_VISIBILITY[method.visibility]} {modifier}{_name(method)}({parameters}){returns}"


def _type_name(element: Property | Method | Parameter) -> str:
    if not isinstance(element.type, NamedElement):  # TypedElement keeps the name of a type it cannot resolve
        raise ValueError(f"{type(element).__name__} {element.name!r} cannot be written to PlantUML: its type "
                         f"{element.type!r} is not in the model")
    return _name(element.type)


def _default(element: Property | Parameter) -> str:
    """`` = value``: a number, true or false, the name of an enumeration literal, or quoted text."""
    value = element.default_value
    if value is None:
        return ""
    if isinstance(element.type, Enumeration):
        literal = str(getattr(value, "name", value)).strip().removeprefix(f"{element.type.name}.")
        if re.fullmatch(NAME, literal) and literal not in ("null", "None"):  # these mean no default
            return f" = {literal}"
    text = json.dumps(value if isinstance(value, (bool, int, float, str)) else str(value), ensure_ascii=False)
    return " = " + text.replace("/'", "/\\u0027")  # /' starts a comment, also between quotes


def _bounds(multiplicity: Multiplicity) -> str:
    low, high = multiplicity.min, multiplicity.max
    if low == high:
        return str(low)
    return f"{low}..{'*' if high == UNLIMITED_MAX_MULTIPLICITY else high}"


def _ends(association: BinaryAssociation) -> list[Property]:
    """The two ends, the whole of a composition first."""
    return sorted(sort_by_timestamp(association.ends), key=lambda end: not end.is_composite)


def _pair(association: BinaryAssociation) -> list[str]:
    return sorted(end.type.name for end in association.ends)


def _association_lines(associations: list[BinaryAssociation], lost: _Lost) -> list[str]:
    lines, names = [], {association.name for association in associations}
    for association in associations:
        left, right = _ends(association)
        head_left = "*" if left.is_composite else "<" if left.is_navigable and not right.is_navigable else ""
        head_right = ">" if right.is_navigable and not left.is_navigable else ""
        name = association.name if re.fullmatch(NAME, association.name) else identifier(association.name)
        if name != association.name:
            lost.add("association names that are not identifiers (written without the other characters)",
                     association.name)
            if name in names:
                raise ValueError(f"the associations {name!r} and {association.name!r} would have one name in PlantUML: "
                                 "rename one")
            names.add(name)
        lines.append(f"{_name(left.type)} {_end_label(left)} {head_left}--{head_right} {_end_label(right)} "
                     f"{_name(right.type)}{f' : {name}' if name else ''}")
    return lines


def _end_label(end: Property) -> str:
    visibility = "" if end.visibility == "public" else _VISIBILITY[end.visibility]
    return f'"{_bounds(end.multiplicity)} {visibility}{_name(end)}"'


def _note_text(text: str) -> str:
    """``text`` on one line: in a note of several lines PlantUML would run a line starting with ``!``."""
    return "\\n".join(line.strip() for line in str(text).splitlines() if line.strip()).replace("/'", "/ '")


def _report_lost(model: DomainModel, associations: list, lost: _Lost) -> None:
    """Add what the elements of ``model`` have that the text does not say."""
    lost.add("packages", *sorted(package.name for package in model.packages))
    for label, element in _elements(model, associations):
        metadata = element.metadata
        if metadata and (metadata.description or metadata.uri or metadata.synonyms or metadata.icon):
            lost.add("metadata", label)
        if element.uncertainty:
            lost.add("uncertainty", label)
        if element.is_derived and not (isinstance(element, Property) and isinstance(element.owner, Class)):
            lost.add("derived elements other than attributes", label)
        if element.visibility != "public" and not isinstance(element, (Property, Method)):
            lost.add("the visibility of anything but members and roles", label)
        if isinstance(element, Class) and element.is_read_only:
            lost.add("read-only classes", label)
        if isinstance(element, Class) and element.behaviors:
            lost.add("behaviors", label)
        if isinstance(element, Method):
            if element.code:
                lost.add("the code of a method", label)
            if element.state_machine or element.quantum_circuit or element.neural_network:
                lost.add("the model that implements a method", label)
            if element.pre or element.post:
                lost.add("the conditions of a method", label)


    for association in associations:
        lost.add("what an association end says beside its role, multiplicity, visibility and navigability",
                 *(f"{association.name}.{end.name}" for end in sort_by_timestamp(association.ends)
                   if end.is_id or end.is_external_id or end.is_read_only or end.default_value is not None
                   or (end.is_optional and end.multiplicity.min > 0)))


def _elements(model: DomainModel, associations: list) -> Iterator[tuple[str, Any]]:
    """Every named element of the model with the name a message calls it by, in a stable order."""
    yield model.name, model
    for type_ in sort_by_timestamp(model.types):
        if isinstance(type_, PrimitiveDataType):
            continue
        yield type_.name, type_
        members: list[Element] = []
        if isinstance(type_, Enumeration):
            members = sort_by_timestamp(type_.literals)
        elif isinstance(type_, Class):
            members = sort_by_timestamp(type_.attributes) + sort_by_timestamp(type_.methods)
        for member in members:
            yield f"{type_.name}.{member.name}", member
            for parameter in getattr(member, "parameters", ()):
                yield f"{type_.name}.{member.name}({parameter.name})", parameter
    for association in associations:
        yield association.name, association
        for end in sort_by_timestamp(association.ends):
            yield f"{association.name}.{end.name}", end
