"""The model-query tools: ``query_class``, ``list_classes_with`` and ``get_constraints_for``.

Read-only answers about the run's domain model, so the agent need not hold the whole model in its
context.

Mixed into ``ToolExecutor``. Moved verbatim from ``tool_executor.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from besser.BUML.metamodel.structural import DomainModel


class ModelQueriesMixin:
    """The model-query tool handlers of ``ToolExecutor``."""

    # Set by ToolExecutor.__init__; declared here for the type checker only.
    domain_model: DomainModel | None

    def _find_class_by_name(self, name: str):
        """Case-sensitive class lookup in the domain model.

        Returns the ``Class`` or ``None`` if not found. Used by every
        model-query tool handler below.
        """
        if not self.domain_model or not name:
            return None
        for cls in self.domain_model.get_classes():
            if cls.name == name:
                return cls
        return None

    def _query_class(self, args: dict) -> dict:
        """Return a richer view of one class than the prompt summary."""
        name = args.get("name", "")
        cls = self._find_class_by_name(name)
        if cls is None:
            return {"error": f"Class {name!r} not found in the domain model"}

        from besser.spec_driven_agent.model_serializer import (
            _attribute_entry,
            _method_entry,
            _type_name,
        )

        attrs = [_attribute_entry(a) for a in sorted(cls.attributes, key=lambda a: a.name)]
        methods = [_method_entry(m) for m in sorted(cls.methods, key=lambda m: m.name)]

        try:
            parents = sorted([p.name for p in cls.parents()])
        except Exception:
            parents = []

        try:
            assoc_ends = []
            for end in cls.all_association_ends():
                assoc_ends.append({
                    "role": end.name,
                    "type": _type_name(end.type),
                    "navigable": getattr(end, "is_navigable", True),
                })
        except Exception:
            assoc_ends = []

        return {
            "name": cls.name,
            "is_abstract": bool(getattr(cls, "is_abstract", False)),
            "attributes": attrs,
            "methods": methods,
            "parents": parents,
            "association_ends": assoc_ends,
        }

    def _list_classes_with(self, args: dict) -> dict:
        """Filter the domain model's classes by a simple predicate."""
        predicate = (args.get("predicate") or "").strip()
        if not predicate:
            return {"error": "predicate is required"}
        if not self.domain_model:
            return {"error": "No domain model loaded"}

        classes = list(self.domain_model.get_classes())

        # Predicate parsing — ``prefix:value`` or single keyword.
        if ":" in predicate:
            key, _, value = predicate.partition(":")
            key = key.strip()
            value = value.strip()
        else:
            key, value = predicate, None

        def _has_constraint(cls) -> bool:
            try:
                return any(
                    c for c in self.domain_model.constraints
                    if getattr(c, "context", None) is cls
                )
            except Exception:
                return False

        matchers = {
            "is_abstract": lambda c: bool(getattr(c, "is_abstract", False)),
            "is_root": lambda c: not list(c.parents()),
            "has_constraint": _has_constraint,
            "has_attribute": lambda c: any(a.name == value for a in c.attributes),
            "has_method": lambda c: any(m.name == value for m in c.methods),
            "extends": lambda c: any(p.name == value for p in c.all_parents()),
        }
        if key not in matchers:
            return {
                "error": (
                    f"Unknown predicate {predicate!r}. Supported: "
                    f"{', '.join(sorted(matchers))}"
                )
            }
        if key in {"has_attribute", "has_method", "extends"} and not value:
            return {"error": f"predicate '{key}' requires a value (e.g. '{key}:name')"}

        matched = sorted([c.name for c in classes if matchers[key](c)])
        return {"predicate": predicate, "matches": matched, "count": len(matched)}

    def _get_constraints_for(self, args: dict) -> dict:
        """Return OCL / constraint expressions scoped to a given class."""
        name = args.get("class_name", "")
        cls = self._find_class_by_name(name)
        if cls is None:
            return {"error": f"Class {name!r} not found in the domain model"}
        if not self.domain_model:
            return {"error": "No domain model loaded"}

        out = []
        for c in self.domain_model.constraints:
            context = getattr(c, "context", None)
            if context is not cls:
                continue
            out.append({
                "name": getattr(c, "name", ""),
                "expression": getattr(c, "expression", ""),
                "language": getattr(c, "language", None),
            })
        return {"class": name, "constraints": out, "count": len(out)}
