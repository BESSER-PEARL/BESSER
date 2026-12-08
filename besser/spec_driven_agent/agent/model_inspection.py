"""Progressive inspection of the run's B-UML domain model.

The repair prompt can embed the whole serialized model (``serialize_domain_model``):
at 60 classes that is ~30k characters, re-sent with every repair request. On a
small served window it gets a recap instead (``model_recap``) and the model asks
``read_model`` for the rest. The customization prompt gets the same recap only when,
with the whole model, it would leave the window too little room for history. Both read the same serialization, so everything the
full section holds stays reachable: the recap names every class, enumeration and
association, and one ``read_model`` call per class returns all that touches it.

Deterministic and read-only: answered from the model the run holds, never by an LLM.
"""

from __future__ import annotations

import difflib
from typing import Any

from besser.spec_driven_agent.planning.model_rules import DROPPED

# Names suggested for an unknown one.
_SUGGESTIONS = 5


def _classes(serialized: dict[str, Any]) -> list[dict[str, Any]]:
    return list(serialized.get("classes") or []) + list(serialized.get("association_classes") or [])


def _touches(association: dict[str, Any], name: str) -> bool:
    return any(name in (end.get("class"), end.get("owner")) for end in association.get("ends") or [])


def _context_of(entry: Any) -> Any:
    return entry.get("context") if isinstance(entry, dict) else None


def model_overview(serialized: dict[str, Any]) -> dict[str, Any]:
    """Every class, association class, enumeration and association, by name."""
    overview: dict[str, Any] = {"model": serialized.get("name"),
                                "classes": [c["name"] for c in serialized.get("classes") or []]}
    if serialized.get("association_classes"):
        overview["association_classes"] = [c["name"] for c in serialized["association_classes"]]
    overview["enumerations"] = [e["name"] for e in serialized.get("enumerations") or []]
    overview["associations"] = [a["name"] for a in serialized.get("associations") or []]
    overview["next"] = "read_model with name=<a class or enumeration> returns everything about it."
    return overview


def element_detail(serialized: dict[str, Any], name: str) -> dict[str, Any] | None:
    """All the serialization holds about the class or enumeration ``name``; None when absent.

    A class: its own entry (attributes with types, methods, parents, inherited
    members, metadata), every association with an end on it (roles,
    multiplicities, navigability, composition), the generalizations it is part
    of, and the constraints and conversion issues whose context it is.
    """
    enumeration = next((e for e in serialized.get("enumerations") or [] if e["name"] == name), None)
    if enumeration is not None:
        return {"enumeration": enumeration}
    cls = next((c for c in _classes(serialized) if c["name"] == name), None)
    if cls is None:
        return None
    detail: dict[str, Any] = {"class": cls}
    sections = {
        "associations": [a for a in serialized.get("associations") or [] if _touches(a, name)],
        "generalizations": [g for g in serialized.get("generalizations") or []
                            if name in (g.get("parent"), g.get("child"))],
        "constraints": [c for c in serialized.get("constraints") or [] if _context_of(c) == name],
        "conversion_issues": [i for i in serialized.get("conversion_issues") or [] if _context_of(i) == name],
        DROPPED: [i for i in serialized.get(DROPPED) or [] if _context_of(i) == name],
    }
    detail.update({key: value for key, value in sections.items() if value})
    return detail


def inspect_model(serialized: dict[str, Any], name: str | None) -> dict[str, Any]:
    """``read_model``'s answer: the overview without ``name``, else that element's detail.

    An unknown name is an error naming the closest existing names.
    """
    if not name:
        return model_overview(serialized)
    detail = element_detail(serialized, name)
    if detail is not None:
        return detail
    names = [c["name"] for c in _classes(serialized)] + [e["name"] for e in serialized.get("enumerations") or []]
    suggestions = difflib.get_close_matches(name, names, n=_SUGGESTIONS, cutoff=0.5) or [
        n for n in names if n.lower() == name.lower()]
    return {
        "error": f"The domain model has no class or enumeration named {name!r}.",
        "rejection_kind": "unknown_model_element",
        "suggestions": suggestions,
        "hint": "Call read_model without name to list every class and enumeration.",
    }


def _multiplicities(association: dict[str, Any]) -> str:
    ends = association.get("ends") or []
    return f"{association['name']}: " + " -- ".join(
        f"{end.get('owner', '?')}.{end.get('role')} -> {end.get('class')} [{end.get('multiplicity')}]"
        + ("" if end.get("navigable", True) else " (not navigable)")
        + (" (composite)" if end.get("composite") else "")
        for end in ends)


def model_recap(serialized: dict[str, Any], focus: set[str]) -> dict[str, Any]:
    """What a repair prompt embeds instead of the whole model on a small window.

    Every class and enumeration by name (enumerations with their literals),
    every association with its roles and multiplicities, every generalization,
    the full detail (``element_detail``) of the classes in ``focus``, and the
    model-wide entries no class detail carries: metadata, constraints without
    a class context, and conversion issues.
    """
    class_names = {c["name"] for c in _classes(serialized)}
    recap: dict[str, Any] = {"name": serialized.get("name")}
    if serialized.get("metadata"):
        recap["metadata"] = serialized["metadata"]
    recap["classes"] = [c["name"] for c in serialized.get("classes") or []]
    if serialized.get("association_classes"):
        recap["association_classes"] = [f"{c['name']} (of {c.get('association')})"
                                         for c in serialized["association_classes"]]
    if serialized.get("enumerations"):
        recap["enumerations"] = serialized["enumerations"]
    if serialized.get("associations"):
        recap["associations"] = [_multiplicities(a) for a in serialized["associations"]]
    if serialized.get("generalizations"):
        recap["generalizations"] = [f"{g['child']} -> {g['parent']}" for g in serialized["generalizations"]]
    model_wide = {
        "constraints": [c for c in serialized.get("constraints") or [] if _context_of(c) not in class_names],
        "conversion_issues": [i for i in serialized.get("conversion_issues") or []
                              if _context_of(i) not in class_names],
        DROPPED: [i for i in serialized.get(DROPPED) or [] if _context_of(i) not in class_names],
    }
    recap.update({key: value for key, value in model_wide.items() if value})
    details = [element_detail(serialized, name) for name in sorted(focus & class_names)]
    if details:
        recap["details"] = details
    return recap
