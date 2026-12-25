"""What a GUI model refers to in a class diagram, for ``GUIModel.validate``."""

from enum import Enum

from besser.BUML.metamodel.structural import (
    Association, Class, DomainModel, Enumeration, EnumerationLiteral, Method, NamedElement, Property,
    ValidationIssue,
)

_DOMAIN_ELEMENTS = (Class, Property, Method, Enumeration, EnumerationLiteral, Association)
_GUI_PACKAGE = __name__.rpartition(".")[0]


def domain_references(gui_model) -> list[tuple[NamedElement | None, NamedElement]]:
    """Every class, attribute, association end, method and enumeration a screen refers to.

    Found by walking the objects of the GUI model, whatever their class, so an element added to the
    GUI metamodel is covered as soon as it holds a reference.

    Returns:
        ``(holder, element)`` pairs in a stable order, ``holder`` being the nearest named GUI element
        around the reference (None for the model itself).
    """
    found = []
    seen = set()
    stack = [(gui_model, None)]
    while stack:
        value, holder = stack.pop()
        # A named element is walked once; what several of them share (a data binding) once for each.
        visit = id(value) if isinstance(value, NamedElement) else (id(value), id(holder))
        if visit in seen:
            continue
        seen.add(visit)
        if isinstance(value, (list, tuple, set, frozenset)):
            values = value
        elif isinstance(value, dict):
            values = value.values()
        elif type(value).__module__.startswith(_GUI_PACKAGE) and not isinstance(value, Enum):
            if isinstance(value, NamedElement) and value is not gui_model:
                holder = value
            # The owner leads back up to the container, which is walked from its own place.
            values = [member for name, member in vars(value).items() if name != "_owner"]
        else:
            continue
        for member in values:
            if isinstance(member, _DOMAIN_ELEMENTS):
                found.append((holder, member))
            else:
                stack.append((member, holder))
    return sorted(found, key=lambda reference: (_where(reference[0]), _what(reference[1])))


def _containers(holder) -> list:
    """``holder`` and the view elements that contain it, the outermost (its screen) first."""
    chain = []
    while holder is not None and holder not in chain:
        chain.insert(0, holder)
        holder = getattr(holder, "owner", None)
    return chain


def _where(holder) -> str:
    """The screen and the component, by type and name: ``Screen 'Books', Table 'book_list'``."""
    chain = _containers(holder)
    named = chain[:1] + chain[-1:] if len(chain) > 1 else chain
    return ", ".join(f"{type(element).__name__} '{element.name}'" for element in named) or "The GUI model"


def _what(element) -> str:
    owner = getattr(element, "owner", None)
    if isinstance(element, Property):
        kind = "association end" if isinstance(owner, Association) else "attribute"
        return f"{kind} '{element.name}' of '{owner.name}'" if owner is not None else f"{kind} '{element.name}'"
    if isinstance(element, (Method, EnumerationLiteral)) and owner is not None:
        return f"{type(element).__name__.lower()} '{element.name}' of '{owner.name}'"
    return f"{type(element).__name__.lower()} '{element.name}'"


def _held(domain_model: DomainModel) -> set:
    """The elements of ``domain_model`` a screen may refer to."""
    classes = domain_model.get_classes()
    enumerations = domain_model.get_enumerations()
    return set().union(
        classes, enumerations, domain_model.associations,
        *(cls.attributes | cls.methods for cls in classes),
        *(association.ends for association in domain_model.associations),
        *(enumeration.literals for enumeration in enumerations),
    )


def references_outside(gui_model, domain_model: DomainModel) -> list[ValidationIssue]:
    """One message per reference of ``gui_model`` to an element that ``domain_model`` does not hold."""
    held = _held(domain_model)
    issues = {}
    for holder, element in domain_references(gui_model):
        if element in held:
            continue
        message = (
            f"Element outside the domain model: {_where(holder)} refers to {_what(element)}, which is not in "
            f"the domain model '{domain_model.name}'. The generated screen shows nothing for it or asks the API "
            f"for something it does not have. Remove it from the screen, or add the element back to the domain "
            f"model."
        )
        issues.setdefault(message, ValidationIssue(message, *reversed(_containers(holder)), element))
    return list(issues.values())
