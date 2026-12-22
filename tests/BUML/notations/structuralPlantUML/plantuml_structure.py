"""What the PlantUML tests compare: a domain model without the identity and creation time of its elements."""

from besser.BUML.metamodel.structural import AssociationClass, DomainModel


def structure(model: DomainModel) -> dict:
    """The content of ``model`` that PlantUML carries, as plain values."""
    def type_name(element):
        return element.type.name if element.type else None

    def attribute(prop):
        return (prop.name, type_name(prop), prop.visibility, prop.multiplicity.max, prop.is_optional,
                prop.default_value, prop.is_id, prop.is_external_id, prop.is_read_only, prop.is_derived,
                prop.min_value, prop.max_value)

    def method(meth):
        return (meth.name, type_name(meth), meth.visibility, meth.is_abstract,
                [(p.name, type_name(p), p.default_value) for p in meth.parameters])

    def end(prop):
        return (prop.name, type_name(prop), prop.visibility, prop.multiplicity.min, prop.multiplicity.max,
                prop.is_composite, prop.is_navigable)

    return {
        "name": model.name,
        "classes": {cls.name: (
            cls.is_abstract, sorted(map(attribute, cls.attributes), key=repr), sorted(map(method, cls.methods), key=repr),
            cls.association.name if isinstance(cls, AssociationClass) else None,
        ) for cls in model.get_classes()},
        "enumerations": {enum.name: sorted(literal.name for literal in enum.literals)
                         for enum in model.get_enumerations()},
        "associations": {association.name: sorted(map(end, association.ends)) for association in model.associations},
        "generalizations": sorted((g.general.name, g.specific.name) for g in model.generalizations),
    }
