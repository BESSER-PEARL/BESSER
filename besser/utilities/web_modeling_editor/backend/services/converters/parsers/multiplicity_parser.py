"""
Multiplicity parsing utilities for converting JSON to BUML format.
"""

import logging

from besser.BUML.metamodel.structural import Multiplicity, UNLIMITED_MAX_MULTIPLICITY
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

logger = logging.getLogger(__name__)

_MULTIPLICITY_FORMAT_HINT = "expected 'N', 'N..M', 'N..*', or '*' (e.g. '1', '0..1', '1..*', '*')"


def _is_bound(text: str, many: str) -> bool:
    """Whether ``text`` is a number, one of the characters ``many`` or left out."""
    return not text or text.isdecimal() or text.lower() in tuple(many)


def parse_multiplicity(multiplicity_str):
    """Parse a multiplicity string and return a Multiplicity object with defaults.

    ``n`` (or ``m`` as the upper bound) means many, as in ``0..n``; the brackets of ``[0..1]`` may be there.
    """
    if multiplicity_str is None or multiplicity_str == "":
        return Multiplicity(min_multiplicity=1, max_multiplicity=1)

    text = str(multiplicity_str).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    low, dots, high = (part.strip() for part in text.partition(".."))
    if not text or not _is_bound(low, "*n") or not _is_bound(high, "*nm"):
        raise ConversionError(f"Invalid multiplicity '{multiplicity_str}': {_MULTIPLICITY_FORMAT_HINT}")

    min_multiplicity = int(low) if low.isdigit() else 0
    if not dots:
        # Single value: "N" means N..N, "*" means 0..*
        max_multiplicity = min_multiplicity if low.isdigit() else UNLIMITED_MAX_MULTIPLICITY
    else:
        max_multiplicity = int(high) if high.isdigit() else UNLIMITED_MAX_MULTIPLICITY

    if max_multiplicity < 1:
        raise ConversionError(f"Invalid multiplicity '{multiplicity_str}': the upper bound must be at least 1; "
                              f"delete the association if no object may be linked")
    if min_multiplicity > max_multiplicity:
        raise ConversionError(
            f"Invalid multiplicity '{multiplicity_str}': "
            f"min ({min_multiplicity}) cannot be greater than max ({max_multiplicity})"
        )

    return Multiplicity(min_multiplicity=min_multiplicity, max_multiplicity=max_multiplicity)


def format_multiplicity_label(multiplicity: Multiplicity) -> str:
    """Render a ``Multiplicity`` as its UML label.

    Collapses an exact multiplicity (``min == max``) to a single value, matching
    UML convention (``1..1`` -> ``1``, ``5..5`` -> ``5``). An unbounded upper bound
    renders as ``*`` (``0..*``, ``1..*``). The result round-trips through
    ``parse_multiplicity`` (a bare ``N`` is read back as ``N..N``).
    """
    min_val = multiplicity.min
    if multiplicity.max == UNLIMITED_MAX_MULTIPLICITY:
        return f"{min_val}..*"
    if min_val == multiplicity.max:
        return f"{min_val}"
    return f"{min_val}..{multiplicity.max}"
