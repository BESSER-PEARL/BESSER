"""
OCL constraint parsing utilities for converting WME JSON to BUML.

The canonical wire shape is **full OCL text** in the ``ClassOCLConstraint``
element's ``constraint`` field — e.g.

    context Book inv pages_positive: self.pages > 0
    context Book::decrease_stock(qty: int) pre: qty > 0
    context Book::decrease_stock(qty: int) post: self.stock >= 0

This file extracts the routing kind (invariant / precondition / postcondition)
and target method from the parsed OCL header, then defers the actual lex/parse
work to :func:`besser.BUML.notations.ocl.api.parse_ocl`. The caller in
``class_diagram_processor.py`` uses the returned routing tuple to decide
whether the constraint lands on ``domain_model.constraints`` or on a
``Method.pre`` / ``Method.post`` list.

Malformed OCL is skipped with a warning rather than aborting the whole
conversion (matches the project's "skip-with-warning" policy).

A small back-compat helper :func:`legacy_body_only_to_text` is kept for
JSON files that were produced by an earlier intermediate iteration that
stored body-only OCL alongside ``kind`` / ``targetMethodId`` /
``constraintName`` metadata. It synthesises the canonical full-text form
so the rest of the pipeline only ever sees one shape. New code should not
call it.
"""

import re
from typing import Optional

from besser.BUML.metamodel.structural import Class, DomainModel, Method
from besser.BUML.metamodel.ocl.ocl import OCLConstraint
from besser.BUML.notations.ocl.api import (
    blank_comments, likely_slips, parse_ocl, split_invariants, with_comment_lines_above,
)
from besser.BUML.notations.ocl.error_handling import BOCLSyntaxError


_KIND_FROM_KW = {"inv": "invariant", "pre": "precondition", "post": "postcondition"}
_KW_FROM_KIND = {v: k for k, v in _KIND_FROM_KW.items()}


class UnknownClassError(ValueError):
    """The OCL header names a class the domain model does not have."""

    def __init__(self, class_name: str):
        super().__init__(f"OCL header references unknown class {class_name!r}")
        self.missing_element = class_name

# Match the routing prefix of an OCL constraint:
#   context X inv [name]:
#   context X::method(params) [: type] pre|post [name]:
# The method-signature segment is optional (only present for pre/post).
# The constraint name is optional.
_HEADER_RE = re.compile(
    r"\bcontext\s+(?P<class>\w+)"
    r"(?:\s*::\s*(?P<method>\w+)\s*\([^)]*\)(?:\s*:\s*\w+)?)?"
    r"\s+(?P<kw>inv|pre|post)\b"
    r"(?:\s+(?P<name>\w+))?"
    r"\s*:",
    re.IGNORECASE,
)

# Matches the "Property 'X' not found in context 'Y'" message raised by
# besser.BUML.notations.ocl.wrapping_visitor when self.X doesn't resolve.
_MISSING_PROPERTY_RE = re.compile(r"^Property '(?P<name>[^']+)' not found in context\b")


def _suggest_property_fix(
    domain_model: DomainModel, class_name: Optional[str], error_text: str,
) -> Optional[str]:
    """Point a failed ``self.X`` at the property it probably meant.

    Covers the one UML gotcha behind most "not found" failures: an
    association end's role name landed on the wrong end.

    1. ``X`` is the role name on the *other* end of an association that
       also touches this class (e.g. Guest<->Booking rolled "guests" onto
       the Booking end, so ``Guest.guests`` exists but ``Booking.guests``
       doesn't -- ``Booking.guest`` does).
    2. ``X`` is the naive plural of a many-valued property whose role was
       left blank and fell back to a singular class-name default (e.g.
       ``Room.booking`` is 0..* but named singular, so ``self.bookings``
       fails though ``self.booking`` is the collection).

    Returns the real property name, or ``None`` when nothing matches --
    most failures are genuinely wrong names and must stay rejected.
    """
    match = _MISSING_PROPERTY_RE.match(error_text)
    if not match or not class_name:
        return None
    context_class = next(
        (t for t in domain_model.types if isinstance(t, Class) and t.name == class_name),
        None,
    )
    if context_class is None:
        return None
    missing_name = match.group("name")
    for end in context_class.all_association_ends():
        opposite = end.opposite_end()
        if opposite is not None and opposite.name == missing_name:
            return end.name
        if end.multiplicity.max > 1 and missing_name == f"{end.name}s":
            return end.name
    return None


def _suggest_case_fix(domain_model: DomainModel, error_text: str) -> Optional[str]:
    """Point a failed navigation at a property that differs only in case.

    An association end drawn without a role name is named after the
    lower-cased class (``ScheduleSlot`` -> ``scheduleslot``), so the natural
    ``s.scheduleSlot`` fails to resolve (BESSER-PEARL/BESSER#400). The name
    may sit on any class reached by navigation, so every class is searched.

    Returns the real property name when exactly one distinct name matches
    case-insensitively, else ``None``.
    """
    match = _MISSING_PROPERTY_RE.match(error_text)
    if not match:
        return None
    missing_name = match.group("name")
    candidates = {
        prop.name
        for cls in domain_model.types if isinstance(cls, Class)
        for prop in (*cls.attributes, *cls.association_ends())
        if prop.name.lower() == missing_name.lower() and prop.name != missing_name
    }
    return candidates.pop() if len(candidates) == 1 else None


def _parse_failure(error: Exception) -> dict:
    """``parse_error``, plus the element the rule names but the model lacks when that is the cause."""
    missing = getattr(error, "missing_element", None)
    return {"code": "parse_error", **({"missing_element": missing} if missing else {})}


def _typeref_name(t) -> str:
    """Best-effort BOCL type name for a Property/Parameter type."""
    if t is None:
        return "any"
    if hasattr(t, "name") and t.name:
        return t.name
    return str(t)


def _extract_inline_description(block: str) -> tuple[str, str]:
    """Split an OCL block into ``(stripped_for_parser, description)``.

    The rule is stored on one line, where a ``--`` comment ends the
    rule. :func:`process_ocl_constraints` therefore writes the comments
    after it, so ``context X inv: self.x > 0 -- must be positive``
    survives unchanged on every JSON↔BUML round-trip.

    Returns:
        tuple[str, str]: ``(stripped_block, description_or_empty)``.
    """
    description_parts: list[str] = []
    cleaned_lines: list[str] = []
    for raw_line in block.split('\n'):
        code = blank_comments(raw_line).rstrip()
        comment = raw_line[len(code):].strip().removeprefix('--').strip()
        if comment:
            description_parts.append(comment)
            raw_line = code
        cleaned_lines.append(raw_line)
    return '\n'.join(cleaned_lines), ' '.join(description_parts).strip()


#: What OCL can define and B-UML does not take from it, with what to do instead.
_UNSUPPORTED_KINDS = {
    "def": "add a method to the class",
    "init": "give the attribute a default value",
    "derive": "mark the attribute as derived and compute it in a method",
    "body": "add a method to the class",
}


def _is_word(token: str) -> bool:
    return re.match(r"\w", token) is not None


def _header_error(text: str) -> str:
    """What to write instead of ``text``, which has no header this module reads."""
    # Read by its words and signs: a pattern over the text with several optional spaces is slow on a long one.
    tokens = [*re.findall(r"\w+|::|[^\w\s]", text), "", "", "", ""]
    for index, token in enumerate(tokens[:-4]):
        if token in _UNSUPPORTED_KINDS and ":" in tokens[index + 1:index + (3 if _is_word(tokens[index + 1]) else 2)]:
            return f"'{token}' is not supported: {_UNSUPPORTED_KINDS[token]}"
    if tokens[0] == "context" and _is_word(tokens[1]):
        if tokens[2] == ":" and _is_word(tokens[3]):
            return (f"A context has no variable: write 'context {tokens[3]} inv: ...' and use 'self' "
                    f"instead of '{tokens[1]}'")
        name = 1
        while _is_word(tokens[name]) and tokens[name + 1] == "::":
            name += 2
        if name > 1 and _is_word(tokens[name]) and tokens[name + 1] == "inv":
            return f"Write the class without its package: 'context {tokens[name]} inv: ...'"
    if any(token == "inv" and after in ("'", '"') for token, after in zip(tokens, tokens[1:])):
        return "The name of a rule is one word, without quotes: 'context Book inv pages_positive: self.pages > 0'"
    return ("OCL text does not contain a recognisable 'context <Class> inv|pre|post' header; write for example "
            "'context Book inv pages_positive: self.pages > 0' or "
            "'context Book::reserve(days: int) pre: days > 0'")


def parse_constraint_text(
    text: str,
    domain_model: DomainModel,
) -> tuple[str, OCLConstraint, Optional[str], Optional[str]]:
    """Parse one OCL block and report enough routing context to attach it.

    Returns a 4-tuple:

    * ``kind`` — ``"invariant"`` / ``"precondition"`` / ``"postcondition"``.
    * ``constraint`` — the parsed :class:`OCLConstraint`. If the OCL header
      carried a name, it is set on ``constraint.name``; otherwise
      ``constraint.name`` is left at the ``"parsed"`` default for the caller
      to rename.
    * ``class_name`` — the context class name as written in the header.
    * ``method_name`` — for pre/post, the target method name; ``None`` for
      invariants.

    Raises:
        ValueError: when the text doesn't contain a recognisable OCL header.
        BOCLSyntaxError: when the body fails to parse against the BOCL grammar.
    """
    match = _HEADER_RE.search(text)
    if match is None:
        raise ValueError(_header_error(text))
    class_name = match.group("class")
    method_name = match.group("method")
    kw = match.group("kw").lower()
    name = match.group("name")

    kind = _KIND_FROM_KW[kw]

    # Resolve the context class ourselves and pass it to parse_ocl.
    # parse_ocl's auto-detection regex assumes `context X inv|pre|post|init`
    # and does not handle the method-signature segment in
    # `context X::method(params) pre:`, so passing context_class explicitly
    # bypasses the upstream regex entirely.
    context_class = next(
        (t for t in domain_model.types if isinstance(t, Class) and t.name == class_name),
        None,
    )
    if context_class is None:
        raise UnknownClassError(class_name)

    constraint = parse_ocl(text, domain_model, context_class=context_class)
    # Store the full canonical OCL text on ``constraint.expression``.
    # Without this override the value would be the AST pretty-printed to
    # body-only ("self.pages > 10"), which forces every downstream consumer
    # (validator, BUML emit, BUML→JSON converter, BOCL ``OCLWrapper.evaluate``)
    # to reconstruct the canonical header from sibling fields. Storing it
    # once at parse time eliminates that whole reconstruction layer.
    constraint.expression = text
    if name:
        constraint.name = name
    return kind, constraint, class_name, method_name


def process_ocl_constraints(
    ocl_text: str,
    domain_model: DomainModel,
    counter: int,
    default_description: Optional[str] = None,
    *,
    issues: Optional[list[dict]] = None,
    source_blocks: Optional[dict[int, dict]] = None,
) -> tuple[list[tuple[str, OCLConstraint, Optional[str], Optional[str]]], list[str]]:
    """Split a textarea blob on ``context`` boundaries and parse each block.

    The WME's OCL constraint element holds free text that may contain
    several `context X (inv|pre|post) ...` blocks pasted together, and one
    block may hold several ``inv``. Each rule is parsed independently;
    failures are reported as warnings so one bad block does not lose the
    rest of the document.

    Natural-language explanations can be attached to a constraint by either
    passing ``default_description`` (applied to every constraint extracted
    from this block) or by embedding an OCL ``--`` comment inline (per
    constraint). An inline comment always wins over ``default_description``.

    Returns:
        ``(routing_tuples, warnings)`` where each routing tuple has the
        same shape as :func:`parse_constraint_text`'s return value.

    Optional collectors preserve rejected block text and successful block
    provenance for the converter without changing the legacy return shape.
    ``source_blocks`` is indexed by ``id(constraint)`` (not its possibly
    colliding name), so a later attachment failure retains the right source.
    """
    if not ocl_text:
        return [], []

    routing: list[tuple[str, OCLConstraint, Optional[str], Optional[str]]] = []
    warnings: list[str] = []

    starts = [
        with_comment_lines_above(ocl_text, match.start())
        for match in re.finditer(r"(?i)\bcontext\b", blank_comments(ocl_text))
    ]
    # A text before the first header has no class: it is reported like any other block that cannot be read.
    if blank_comments(ocl_text[:starts[0]] if starts else ocl_text).strip():
        starts.insert(0, 0)
    blocks = [
        block for start, end in zip(starts, [*starts[1:], len(ocl_text)])
        for block in split_invariants(ocl_text[start:end])
    ]
    block_idx = 0

    for block in blocks:
        block = block.strip()
        # Before the newlines go: a ``--`` comment ends at its line. On one
        # line it has to follow the rule, or it would comment the rule out.
        cleaned_block, inline_description = _extract_inline_description(block)
        line_for_parse = blank_comments(cleaned_block).replace("\n", " ").strip()
        line_canonical = f"{line_for_parse} -- {inline_description}" if inline_description else line_for_parse
        block_idx += 1
        header = _HEADER_RE.search(blank_comments(block))
        details = {
            "block_index": block_idx,
            "expression": block,
            "context": header.group("class") if header else None,
            "method": header.group("method") if header else None,
            "kind": _KIND_FROM_KW[header.group("kw").lower()] if header else None,
            "name": header.group("name") if header else None,
        }

        try:
            kind, constraint, class_name, method_name = parse_constraint_text(line_for_parse, domain_model)
        except BOCLSyntaxError as e:
            reason = f"Warning: Invalid OCL syntax in '{line_for_parse}': {e}"
            suggestion = _suggest_property_fix(domain_model, details.get("context"), str(e))
            if suggestion:
                reason += f" (did you mean 'self.{suggestion}'?)"
            elif (case_fix := _suggest_case_fix(domain_model, str(e))):
                reason += (
                    f" (did you mean '{case_fix}'? Names are case-sensitive, and an "
                    f"association end without a role name is named after its class "
                    f"in lower case)"
                )
            warnings.append(reason)
            if issues is not None:
                issues.append({**details, **_parse_failure(e), "reason": reason})
            continue
        except ValueError as e:
            reason = f"Warning: Could not parse OCL constraint '{line_for_parse}': {e}"
            warnings.append(reason)
            if issues is not None:
                issues.append({**details, **_parse_failure(e), "reason": reason})
            continue

        # Auto-generate a fallback name only when the user didn't supply one.
        # ``parse_ocl`` initialises constraints with ``name='parsed'``; if it's
        # still that value we know no header name was captured.
        auto_named = constraint.name in (None, "", "parsed")
        if auto_named:
            if kind == "invariant":
                constraint.name = f"{class_name}_inv_{counter}_{block_idx}"
            else:
                base_method = method_name or class_name
                constraint.name = f"{base_method}_{_KW_FROM_KIND[kind]}_{counter}_{block_idx}"

        warnings.extend(
            f"Warning: The rule '{constraint.name}' is kept, but generated code does not check it: {slip}"
            for slip in likely_slips(line_for_parse, domain_model, constraint.context)
        )

        # ``parse_constraint_text`` stored the text it parsed, without comments.
        constraint.expression = line_canonical

        # If we synthesised an invariant name, splice it back into the
        # canonical expression so the next BUML→JSON→BUML cycle parses out
        # the same name (instead of generating a fresh ``counter_blockidx``
        # suffix). Pre/post don't carry names in BOCL syntax, so only do
        # this for invariants.
        if auto_named and kind == "invariant":
            constraint.expression = re.sub(
                r"(\bcontext\s+\w+\s+inv)(\s*:)",
                lambda m: f"{m.group(1)} {constraint.name}{m.group(2)}",
                constraint.expression,
                count=1,
                flags=re.IGNORECASE,
            )

        # Inline ``--`` description always wins over the per-element default.
        description = inline_description or (default_description or None)
        if description:
            constraint.description = description

        if source_blocks is not None:
            source_blocks[id(constraint)] = {**details, "name": constraint.name}
        routing.append((kind, constraint, class_name, method_name))

    return routing, warnings


def legacy_body_only_to_text(
    body: str,
    kind: str,
    name: Optional[str],
    context_class: Class,
    method: Optional[Method] = None,
) -> str:
    """Reconstruct full-text OCL from the body-only intermediate JSON shape.

    .. deprecated:: target removal 2026-Q4
        This shim exists solely to keep loading projects that were saved
        during a brief intermediate iteration (mid-2026) where the WME
        stored constraints body-only with sibling ``kind`` /
        ``targetMethodId`` / ``constraintName`` fields. The first
        ``buml_to_json`` round-trip rewrites those projects to canonical
        full-text, so by 2026-Q4 the surviving population should be
        empty and this whole function (plus the body-only branch in
        ``_ocl_box_to_full_text``) can be deleted.

    The WME briefly stored constraints in a body-only form during an
    earlier iteration (textarea = ``self.pages > 0``, with ``kind`` /
    ``targetMethodId`` / ``constraintName`` siblings). To keep those JSON
    files loadable without a manual migration, the ingest path detects
    them and synthesises the canonical full-text form here. The result
    is then fed through the normal :func:`parse_constraint_text` path.

    New code should not call this; the canonical wire shape is full text.

    Raises:
        ValueError: invalid ``kind``, or pre/post without a ``method``.
    """
    if kind not in _KIND_FROM_KW.values():
        raise ValueError(
            f"legacy_body_only_to_text: unknown kind {kind!r}; "
            f"expected one of {tuple(_KIND_FROM_KW.values())}"
        )
    safe_name = (name or "").strip()
    if kind == "invariant":
        if safe_name:
            return f"context {context_class.name} inv {safe_name}: {body}"
        return f"context {context_class.name} inv: {body}"
    if method is None:
        raise ValueError(
            f"legacy_body_only_to_text: method is required when kind={kind!r}"
        )
    params = ", ".join(
        f"{p.name}: {_typeref_name(p.type)}" for p in method.parameters
    )
    return f"context {context_class.name}::{method.name}({params}) {_KW_FROM_KIND[kind]}: {body}"
