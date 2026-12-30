"""The OCL rule for an attribute that is unique on its own, for the readers of a notation that states it."""

from besser.BUML.metamodel.structural import Class, Constraint, DomainModel, Property
from besser.BUML.notations.ocl import BOCLSyntaxError, parse_ocl


def unique_rule(model: DomainModel, cls: Class, attribute: Property) -> Constraint | None:
    """The ``isUnique`` rule of ``attribute`` as the OCL parser reads it: a word of OCL, such as ``date``, is a name
    only behind a dot. None when OCL cannot read the name of the attribute or its class at all."""
    name = f"{cls.name}_{attribute.name}_unique"
    for key in (attribute.name, f"x | x.{attribute.name}"):
        text = f"context {cls.name} inv {name}: {cls.name}.allInstances()->isUnique({key})"
        try:
            read = parse_ocl(text, model, context_class=cls).ast
        except BOCLSyntaxError:
            continue
        if read.arguments == [attribute]:  # ``self`` is read, as the object
            return Constraint(name, cls, text, "OCL")
    return None
