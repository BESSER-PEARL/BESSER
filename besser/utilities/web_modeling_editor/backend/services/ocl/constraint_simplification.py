"""On-demand chapter-3 simplification for a class diagram sent by the editor."""

from typing import Any

from besser.BUML.notations.ocl import simplify_constraint
from besser.BUML.notations.ocl.wrapping_visitor import CollectionTypingVisitor
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
)
from besser.utilities.web_modeling_editor.backend.services.converters.parsers.ocl_parser import (
    split_blocks,
)
from besser.utilities.web_modeling_editor.backend.services.exceptions import (
    ConversionError,
)


def constraint_simplification(json_data: dict[str, Any]) -> dict[str, Any]:
    """Simplify every invariant in a class-diagram payload.

    Each OCL box is rewritten only when a chapter-3 rule changes its body.
    The response then carries the normalized text and the original box text,
    so the editor can show the normalized constraint and attach the original
    as a comment. A box that is already in normal form is reported as
    unchanged and gets no comment.

    Raises:
        ConversionError: if ``json_data`` is not a class diagram.
    """
    model = json_data.get("model") or {}
    if model.get("type") != "ClassDiagram":
        raise ConversionError("Constraint simplification only applies to class diagrams.")

    domain = process_class_diagram(json_data, ocl_visitor=CollectionTypingVisitor)
    warnings = list(domain.ocl_warnings)
    # OCL box id -> its text and {position of a block in it: the simplified block}
    boxes: dict[str, tuple[str, dict[int, str]]] = {}
    for constraint in sorted(domain.constraints, key=lambda c: c.name):
        origin = domain.ocl_sources[constraint.name]
        box_text, rewritten = boxes.setdefault(origin["source"]["element_id"], (origin["original_text"], {}))
        try:
            original = simplify_constraint(constraint, domain, source_text=origin["expression"])
        except (RuntimeError, ValueError) as error:
            warnings.append(f"Warning: could not simplify '{constraint.name}': {error}")
            continue
        if original is not None:
            rewritten[origin["source"]["block_index"]] = constraint.expression

    items = []
    for element_id, (box_text, rewritten) in boxes.items():
        item = {"elementId": element_id, "changed": bool(rewritten)}
        if rewritten:
            # A body-only box of an older project has no block; its one constraint is the box.
            blocks = split_blocks(box_text) or [box_text]
            item["expression"] = "\n".join(
                rewritten.get(index, block) for index, block in enumerate(blocks, start=1)
            )
            item["original"] = box_text
        items.append(item)
    return {"constraints": items, "warnings": warnings}
