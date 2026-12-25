"""On-demand chapter-4 pre-analysis for a class diagram sent by the editor."""

from typing import Any

from besser.BUML.notations.ocl.incremental import analyze_invariants
from besser.BUML.notations.ocl.wrapping_visitor import CollectionTypingVisitor
from besser.BUML.metamodel.structural_event import event_payloads
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)


def incremental_preanalysis(json_data: dict[str, Any]) -> dict[str, Any]:
    """Analyze every invariant in a class-diagram payload.

    The returned ``source`` is the text of the OCL box that was analyzed,
    so the editor can tell a later edit apart from this result. Events are
    ``ViolatingEvent`` links on the temporary domain model; the editor
    copies them onto the constraint boxes. They replace the events already
    stored on the boxes, so a second run starts from the current text.

    Raises:
        ConversionError: if ``json_data`` is not a class diagram.
    """
    model = json_data.get("model") or {}
    if model.get("type") != "ClassDiagram":
        raise ConversionError("Incremental pre-analysis only applies to class diagrams.")

    domain = process_class_diagram(json_data, ocl_visitor=CollectionTypingVisitor)
    results = analyze_invariants(domain)
    by_name = {constraint.name: constraint for constraint in domain.constraints}
    warnings = list(domain.ocl_warnings)
    items = []
    for name, result in results.items():
        origin = domain.ocl_sources[name]
        warnings.extend(result.warnings)
        items.append({
            "name": name,
            "elementId": origin["source"]["element_id"],
            "source": origin["original_text"],
            "warnings": list(result.warnings),
            "events": event_payloads(by_name[name]),
        })
    return {"constraints": items, "warnings": warnings}
