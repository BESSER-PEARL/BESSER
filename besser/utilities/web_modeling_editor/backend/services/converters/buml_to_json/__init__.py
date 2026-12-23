"""
BUML to JSON conversion modules.
"""

from .class_diagram_converter import class_buml_to_json, parse_buml_content
from .bpmn_diagram_converter import bpmn_object_to_json, bpmn_buml_to_json
from .state_machine_converter import state_machine_to_json, state_machine_object_to_json
from .agent_diagram_converter import agent_buml_to_json, analyze_function_node
from .object_diagram_converter import object_buml_to_json
from .gui_diagram_converter import gui_buml_to_json, parse_gui_buml_content
from .project_converter import project_to_json, project_trace_to_json, reproducible_project_to_json, empty_model
from .quantum_diagram_converter import quantum_circuit_to_json, quantum_circuit_to_editor_json, quantum_buml_to_json
from .nn_diagram_converter import nn_model_to_json, nn_buml_to_json
from .kg_diagram_converter import kg_to_json, kg_buml_to_json
from .component_diagram_converter import component_object_to_json, component_buml_to_json
from .deployment_diagram_converter import deployment_object_to_json, deployment_buml_to_json
from .single_diagram_converter import (
    PROJECT_CONSTRUCTOR, SINGLE_DIAGRAM_TYPES, detect_diagram_type, model_constructors, single_diagram_to_json,
)
from .trace_converter import parse_trace_code, trace_buml_to_json

__all__ = [
    'class_buml_to_json',
    'parse_buml_content',
    'bpmn_object_to_json',
    'bpmn_buml_to_json',
    'state_machine_to_json',
    'state_machine_object_to_json',
    'agent_buml_to_json',
    'analyze_function_node',
    'object_buml_to_json',
    'gui_buml_to_json',
    'parse_gui_buml_content',
    'project_to_json',
    'reproducible_project_to_json',
    'project_trace_to_json',
    'empty_model',
    'quantum_circuit_to_json',
    'quantum_circuit_to_editor_json',
    'quantum_buml_to_json',
    'nn_model_to_json',
    'nn_buml_to_json',
    'kg_to_json',
    'kg_buml_to_json',
    'component_object_to_json',
    'component_buml_to_json',
    'deployment_object_to_json',
    'deployment_buml_to_json',
    'PROJECT_CONSTRUCTOR',
    'SINGLE_DIAGRAM_TYPES',
    'detect_diagram_type',
    'model_constructors',
    'single_diagram_to_json',
    'parse_trace_code',
    'trace_buml_to_json',
]
