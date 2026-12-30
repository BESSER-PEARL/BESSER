"""A B-UML class diagram as text, one line per element, to compare in a test."""

from besser.BUML.metamodel.structural import AssociationClass, DomainModel
from besser.utilities import sort_by_timestamp


def _end(end) -> str:
    upper = "*" if end.multiplicity.max > 1000 else end.multiplicity.max
    return f"{'<>' if end.is_composite else ''}{end.type.name}.{end.name} {end.multiplicity.min}..{upper}"


def _attribute(attribute) -> str:
    marks = [attribute.type.name + ("?" if attribute.is_optional else "")]
    marks += [name for name in ("is_id", "is_external_id", "is_derived") if getattr(attribute, name)]
    marks += [f"{name}={getattr(attribute, name)!r}" for name in ("max_length", "precision", "scale", "default_value", "min_value",
                                                                 "max_value")
              if getattr(attribute, name) is not None]
    return f"  {attribute.name}: {' '.join(marks)}"


def outline(model: DomainModel) -> str:
    lines = []
    for cls in sorted(model.get_classes(), key=lambda cls: cls.name):
        parents = "".join(f" extends {parent.name}" for parent in cls.parents())
        links = f" on {cls.association.name}" if isinstance(cls, AssociationClass) else ""
        lines += [f"class {cls.name}{parents}{links}", *map(_attribute, sort_by_timestamp(cls.attributes))]
    for enumeration in sorted(model.get_enumerations(), key=lambda enumeration: enumeration.name):
        literals = ", ".join(literal.name for literal in sort_by_timestamp(enumeration.literals))
        lines.append(f"enum {enumeration.name}: {literals}")
    for association in sorted(model.associations, key=lambda association: association.name):
        lines.append(f"link {association.name}: {' -- '.join(map(_end, sort_by_timestamp(association.ends)))}")
    lines += [f"rule {constraint.expression}" for constraint in sorted(model.constraints, key=lambda rule: rule.name)]
    return "\n".join(lines) + "\n"
