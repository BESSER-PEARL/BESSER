"""
JSON to BUML conversion modules.
"""

from .class_diagram_processor import process_class_diagram
# bpmn_diagram_processor must be imported before project_converter (which does
# ``from . import (..., process_bpmn_diagram)``).
from .bpmn_diagram_processor import process_bpmn_diagram
from .object_diagram_processor import process_object_diagram
from .state_machine_processor import process_state_machine
from .agent_diagram_processor import process_agent_diagram
from .a2a_tags import annotate_agent_with_a2a
from .gui_diagram_processor import process_gui_diagram
from .quantum_diagram_processor import circuit_losses, process_quantum_diagram
from .nn_diagram_processor import process_nn_diagram
from .kg_diagram_processor import process_kg_diagram
from .component_diagram_processor import process_component_diagram
from .deployment_diagram_processor import process_deployment_diagram
from .method_nn_linker import link_method_neural_networks
from .trace_processor import process_trace
# Importing project_converter last so it can pick up every processor above
# (BPMN, …) via `from . import (...)` without hitting a partially-initialised package.
from .project_converter import json_to_buml_project


__all__ = [
    'process_class_diagram',
    'process_bpmn_diagram',
    'process_object_diagram',
    'process_state_machine',
    'process_agent_diagram',
    'annotate_agent_with_a2a',
    'json_to_buml_project',
    'process_gui_diagram',
    'process_quantum_diagram',
    'circuit_losses',
    'process_nn_diagram',
    'process_kg_diagram',
    'link_method_neural_networks',
    'process_component_diagram',
    'process_deployment_diagram',
    'process_trace',
]
