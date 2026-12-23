"""Services of the web modeling editor backend, one subpackage per concern.

The names below are loaded on first use (PEP 562): the converters are also what the ``besser`` command reads
editor JSON with, on an install without the backend's requirements.
"""
import importlib

_EXPORTS = {
    **dict.fromkeys(("process_class_diagram", "process_state_machine", "process_agent_diagram", "process_object_diagram",
                     "json_to_buml_project"), "converters.json_to_buml"),
    **dict.fromkeys(("class_buml_to_json", "parse_buml_content", "state_machine_to_json", "agent_buml_to_json",
                     "object_buml_to_json", "project_to_json"), "converters.buml_to_json"),
    "check_ocl_constraint": "validators",
    "run_docker_compose": "deployment",
    **dict.fromkeys(("calculate_center_point", "determine_connection_direction"), "utils"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
