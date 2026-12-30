"""What changed between two versions of a domain model, matched by element id.

Recovered elements carry ids derived from their source (``db:table:order``), so a re-read of the same
schema matches them one to one: a column that moved from VARCHAR to TEXT is a change, not a delete plus an add.
The delta tells the forward pass what to regenerate (and later what a migration must do); it does not merge.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from besser.BUML.metamodel.structural import DomainModel

__all__ = ["Change", "ModelDelta", "model_delta"]

# Kinds of change; the first word is the element, the second what happened to it.
CLASS_ADDED, CLASS_REMOVED = "class_added", "class_removed"
ATTRIBUTE_ADDED, ATTRIBUTE_REMOVED, ATTRIBUTE_CHANGED = "attribute_added", "attribute_removed", "attribute_changed"
ASSOCIATION_ADDED, ASSOCIATION_REMOVED, ASSOCIATION_CHANGED = (
    "association_added", "association_removed", "association_changed")
ENUMERATION_ADDED, ENUMERATION_REMOVED, ENUMERATION_CHANGED = (
    "enumeration_added", "enumeration_removed", "enumeration_changed")
RENAMED = "renamed"


@dataclass(frozen=True)
class Change:
    """One change of one element.

    Attributes:
        kind: What happened (``attribute_added``, ``class_removed``, ``association_changed``, ...).
        element_id: The id of the element, in the new model (the old one for a removal).
        name: Its name, for the report.
        owner_id: The id of the class or enumeration that holds it, None for a top-level element.
        detail: Old and new value for a change, empty otherwise.
    """
    kind: str
    element_id: str
    name: str
    owner_id: Optional[str] = None
    detail: str = ""


@dataclass
class ModelDelta:
    """The changes from an old model to a new one, in a stable order."""
    changes: List[Change] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.changes)

    @property
    def touched_ids(self) -> set:
        """Every element id a change names, with the id of the class or enumeration that holds it: the elements
        whose generated code (and whose trace links) may be out of date."""
        ids = set()
        for change in self.changes:
            ids.add(change.element_id)
            if change.owner_id:
                ids.add(change.owner_id)
        return ids

    def of_kind(self, *kinds: str) -> List[Change]:
        return [change for change in self.changes if change.kind in kinds]


def _attribute_state(attribute) -> Dict[str, str]:
    return {
        "name": attribute.name,
        "type": attribute.type.name,
        "optional": str(bool(getattr(attribute, "is_optional", False))),
        "id": str(bool(getattr(attribute, "is_id", False))),
        "default": str(getattr(attribute, "default_value", None)),
    }


def _association_state(association) -> Dict[str, str]:
    state = {"name": association.name}
    for end in sorted(association.ends, key=lambda e: e.id or ""):
        state[end.id or end.name] = f"{end.name}:{end.type.name}[{end.multiplicity.min}..{end.multiplicity.max}]"
    return state


def _diff(old: Dict[str, str], new: Dict[str, str]) -> str:
    return "; ".join(f"{key}: {old.get(key)} -> {new.get(key)}" for key in sorted(set(old) | set(new)) if old.get(key) != new.get(key))


def _compare(old: Dict[str, object], new: Dict[str, object], added: str, removed: str, changed: str,
             state, owner_id: Optional[str], out: List[Change]) -> None:
    """Pair two id-keyed collections: ids only in ``new`` are added, only in ``old`` removed, in both and
    different (by ``state``) changed."""
    for element_id in sorted(set(new) - set(old)):
        out.append(Change(added, element_id, new[element_id].name, owner_id))
    for element_id in sorted(set(old) - set(new)):
        out.append(Change(removed, element_id, old[element_id].name, owner_id))
    for element_id in sorted(set(old) & set(new)):
        before, after = state(old[element_id]), state(new[element_id])
        if before != after:
            out.append(Change(changed, element_id, new[element_id].name, owner_id, _diff(before, after)))


def _by_id(elements) -> Dict[str, object]:
    return {element.id: element for element in elements if element.id}


def model_delta(old: DomainModel, new: DomainModel) -> ModelDelta:
    """Compare two models by element id. An element without an id cannot be matched and is ignored."""
    changes: List[Change] = []
    old_classes, new_classes = _by_id(old.get_classes()), _by_id(new.get_classes())
    _compare(old_classes, new_classes, CLASS_ADDED, CLASS_REMOVED, RENAMED, lambda c: {"name": c.name}, None, changes)
    for class_id in sorted(set(old_classes) & set(new_classes)):
        _compare(_by_id(old_classes[class_id].attributes), _by_id(new_classes[class_id].attributes),
                 ATTRIBUTE_ADDED, ATTRIBUTE_REMOVED, ATTRIBUTE_CHANGED, _attribute_state, class_id, changes)
    _compare(_by_id(old.associations), _by_id(new.associations),
             ASSOCIATION_ADDED, ASSOCIATION_REMOVED, ASSOCIATION_CHANGED, _association_state, None, changes)
    _compare(_by_id(old.get_enumerations()), _by_id(new.get_enumerations()),
             ENUMERATION_ADDED, ENUMERATION_REMOVED, ENUMERATION_CHANGED,
             lambda e: {"name": e.name, "literals": ",".join(sorted(lit.name for lit in e.literals))}, None, changes)
    return ModelDelta(changes)
