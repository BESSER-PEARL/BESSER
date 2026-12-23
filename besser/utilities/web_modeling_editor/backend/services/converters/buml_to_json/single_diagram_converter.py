"""B-UML files that hold one model, not a project: which diagram it is, and its JSON.

Used by both import endpoints. The type comes from the model constructor the
file calls (``StateMachine(...)``, ``Agent(...)``), read from the syntax tree.
"""

import ast
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from besser.BUML.metamodel.object import ObjectModel
from besser.utilities.buml_code_builder.project_builder import is_user_reference_domain_model
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

from .agent_diagram_converter import agent_buml_to_json
from .bpmn_diagram_converter import bpmn_buml_to_json
from .class_diagram_converter import class_buml_to_json, parse_buml_content
from .component_diagram_converter import component_buml_to_json
from .deployment_diagram_converter import deployment_buml_to_json
from .gui_diagram_converter import gui_buml_to_json
from .kg_diagram_converter import kg_buml_to_json
from .nn_diagram_converter import nn_buml_to_json
from .object_diagram_converter import object_buml_to_json
from .quantum_diagram_converter import quantum_buml_to_json
from .state_machine_converter import state_machine_to_json

PROJECT_CONSTRUCTOR = "Project"

# Model constructor -> diagram type. The first one a file calls decides: an agent may hold a GUI
# model, and an object model comes with the domain model it instantiates. A file may also define
# classes without a DomainModel around them.
_DIAGRAM_TYPE_BY_CONSTRUCTOR = {
    "Agent": "AgentDiagram",
    "StateMachine": "StateMachineDiagram",
    "ObjectModel": "ObjectDiagram",
    "DomainModel": "ClassDiagram",
    "GUIModel": "GUINoCodeDiagram",
    "NN": "NNDiagram",
    "BPMNModel": "BPMNDiagram",
    "KnowledgeGraph": "KnowledgeGraphDiagram",
    "ComponentModel": "ComponentDiagram",
    "AgenticComponentModel": "ComponentDiagram",
    "DeploymentModel": "DeploymentDiagram",
    "QuantumCircuit": "QuantumCircuitDiagram",
    "Class": "ClassDiagram",
}
_CONSTRUCTORS = {PROJECT_CONSTRUCTOR, *_DIAGRAM_TYPE_BY_CONSTRUCTOR}

_READERS = {
    "StateMachineDiagram": state_machine_to_json,
    "GUINoCodeDiagram": gui_buml_to_json,
    "NNDiagram": nn_buml_to_json,
    "BPMNDiagram": bpmn_buml_to_json,
    "KnowledgeGraphDiagram": kg_buml_to_json,
    "DeploymentDiagram": deployment_buml_to_json,
    "QuantumCircuitDiagram": quantum_buml_to_json,
}

SINGLE_DIAGRAM_TYPES = ("ClassDiagram", "ObjectDiagram", "UserDiagram", "AgentDiagram", "ComponentDiagram", *_READERS)


class _ConstructorCalls:
    """The model constructors a file calls, following its names in the order Python binds them.

    A name the file binds itself (a class called ``Agent``) is no constructor until it is
    imported again. A function counts when the file calls it: the body of a state or an
    intent, which a model only refers to, says nothing about the model.
    """

    def __init__(self) -> None:
        self.found: Set[str] = set()
        self._names: Dict[str, str] = {name: name for name in _CONSTRUCTORS}
        self._modules: Set[str] = set()
        self._functions: Dict[str, ast.FunctionDef] = {}
        self._entered: Set[str] = set()

    def read(self, statements: Iterable[ast.stmt]) -> None:
        for stmt in statements:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                for alias in stmt.names:
                    bound = alias.asname or alias.name.partition(".")[0]
                    self._bind(bound)
                    if alias.name in _CONSTRUCTORS:
                        self._names[bound] = alias.name
                    else:
                        self._modules.add(bound)
            elif isinstance(stmt, ast.FunctionDef):
                self._bind(stmt.name)
                self._functions[stmt.name] = stmt
            else:
                blocks = [getattr(stmt, field, []) for field in ("body", "orelse", "finalbody")]
                blocks += [handler.body for handler in getattr(stmt, "handlers", [])]
                if any(blocks):
                    for block in blocks:
                        self.read(block)
                    continue
                nodes = list(ast.walk(stmt))
                for node in nodes:
                    if isinstance(node, ast.Call):
                        self._call(node.func)
                for node in nodes:
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        self._bind(node.id)

    def read_all_functions(self) -> None:
        for name in list(self._functions):
            self._enter(name)

    def _bind(self, name: str) -> None:
        self._names.pop(name, None)
        self._modules.discard(name)
        self._functions.pop(name, None)

    def _enter(self, name: str) -> None:
        if name in self._functions and name not in self._entered:
            self._entered.add(name)
            outer = self._names, self._modules, self._functions
            self._names, self._modules, self._functions = (scope.copy() for scope in outer)
            self.read(outer[2][name].body)
            self._names, self._modules, self._functions = outer

    def _call(self, func: ast.expr) -> None:
        if isinstance(func, ast.Name):
            if func.id in self._names:
                self.found.add(self._names[func.id])
            self._enter(func.id)
        elif isinstance(func, ast.Attribute) and func.attr in _CONSTRUCTORS:
            root = func.value
            while isinstance(root, ast.Attribute):
                root = root.value
            if isinstance(root, ast.Name) and root.id in self._modules:
                self.found.add(func.attr)


def model_constructors(content: str) -> Set[str]:
    """The names of the model constructors (``Project`` included) the B-UML file ``content`` calls."""
    calls = _ConstructorCalls()
    try:
        calls.read(ast.parse(content.removeprefix("\ufeff")).body)
        if not calls.found:
            # A script may only define the function that builds its model.
            calls.read_all_functions()
    except (SyntaxError, ValueError) as exc:
        raise ConversionError(f"The B-UML file is not valid Python: {exc}") from exc
    except (RecursionError, MemoryError) as exc:
        raise ConversionError("The B-UML file is nested too deeply to import.") from exc
    return calls.found


def detect_diagram_type(content: str) -> str:
    """The diagram type of the model a B-UML file builds, or ``''`` when it builds none."""
    constructors = model_constructors(content)
    return next((diagram_type for name, diagram_type in _DIAGRAM_TYPE_BY_CONSTRUCTOR.items()
                 if name in constructors), "")


def single_diagram_to_json(
    content: str, diagram_type: str, repairs: Optional[List[str]] = None, unread: Optional[List[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Convert a one-model B-UML file, detected as ``diagram_type``, to ``(diagram type, model JSON)``.

    The objects of a user profile are an object model too: their file is detected as an
    ObjectDiagram and returned as a UserDiagram. ``repairs`` receives what was changed to load
    the file, ``unread`` the parts of an agent that could not be read.
    """
    if diagram_type == "ClassDiagram":
        return diagram_type, class_buml_to_json(parse_buml_content(content, repairs))
    if diagram_type == "ObjectDiagram":
        domain_model = parse_buml_content(content, repairs, extra_names={"ObjectModel": ObjectModel})
        if is_user_reference_domain_model(domain_model):
            diagram_type = "UserDiagram"
        return diagram_type, object_buml_to_json(content, class_buml_to_json(domain_model), diagram_type)
    if diagram_type == "AgentDiagram":
        return diagram_type, agent_buml_to_json(content, unread)
    if diagram_type == "ComponentDiagram":
        return diagram_type, component_buml_to_json(content, repairs)
    return diagram_type, _READERS[diagram_type](content)
