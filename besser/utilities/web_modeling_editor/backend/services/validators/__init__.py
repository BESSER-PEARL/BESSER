"""
Validators module for OCL checking and model validation.

``ocl_checker`` is imported on first use of its names: it needs ``bocl`` (``besser[ocl]``), and the
converters, which import ``legacy_format``, do not.
"""

from .legacy_format import (
    ensure_diagram_not_legacy,
    ensure_not_legacy_model,
    ensure_not_legacy_payload,
    ensure_project_not_legacy,
    is_legacy_v3_model,
)

__all__ = [
    "ensure_diagram_not_legacy",
    "ensure_not_legacy_model",
    "ensure_not_legacy_payload",
    "ensure_project_not_legacy",
    "is_legacy_v3_model",
]


def __getattr__(name: str):
    if name not in ("check_ocl_constraint", "contract_warnings"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import ocl_checker

    return getattr(ocl_checker, name)
