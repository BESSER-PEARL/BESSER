"""B-UML files that hold one model, not a project: which diagram it is, and its JSON.

Used by both import endpoints. The type comes from the model constructor the
file calls (``StateMachine(...)``, ``Agent(...)``), read from the syntax tree.
"""

import ast
import os
import tempfile
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from besser.BUML.metamodel.object import AttributeLink, DataValue, Link, LinkEnd, Object, ObjectModel, removed_links
from besser.BUML.metamodel.structural import DomainModel
from besser.utilities.buml_code_builder.domain_model_builder import object_model_to_code
from besser.utilities.buml_code_builder.project_builder import is_user_reference_domain_model
from besser.utilities.web_modeling_editor.backend.services.exceptions import ConversionError

from ._safe_buml_loader import BumlLimitError
from .agent_diagram_converter import agent_buml_to_json
from .bpmn_diagram_converter import bpmn_buml_to_json
from .class_diagram_converter import class_buml_to_json, load_buml_content, parse_buml_content
from .component_diagram_converter import component_buml_to_json
from .deployment_diagram_converter import deployment_buml_to_json
from .gui_diagram_converter import gui_buml_to_json
from .kg_diagram_converter import kg_buml_to_json
from .nn_diagram_converter import nn_buml_to_json
from .object_diagram_converter import link_statements, object_buml_to_json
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

_MAX_LISTED_LINKS = 5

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


_OBJECT_NAMES = {cls.__name__: cls for cls in (AttributeLink, DataValue, Link, LinkEnd, Object, ObjectModel)}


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
        # What each binding replaced: (name, constructor, is a module, function).
        self._replaced: List[Tuple[str, Optional[str], bool, Optional[ast.FunctionDef]]] = []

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
        self._replaced.append((name, self._names.get(name), name in self._modules, self._functions.get(name)))
        self._clear(name)

    def _clear(self, name: str) -> None:
        self._names.pop(name, None)
        self._modules.discard(name)
        self._functions.pop(name, None)

    def _undo_bindings(self, start: int) -> None:
        """Take back the bindings made since ``_replaced`` had ``start`` entries, the last one first."""
        while len(self._replaced) > start:
            name, constructor, is_module, function = self._replaced.pop()
            self._clear(name)
            if constructor is not None:
                self._names[name] = constructor
            if is_module:
                self._modules.add(name)
            if function is not None:
                self._functions[name] = function

    def _enter(self, name: str) -> None:
        if name in self._functions and name not in self._entered:
            self._entered.add(name)
            # Undone afterwards rather than made on a copy: a copy per function takes minutes for a large file.
            start = len(self._replaced)
            self.read(self._functions[name].body)
            self._undo_bindings(start)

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


def _restore_links(content: str, variables: Dict[str, Any]) -> None:
    """Add the links the file sets at one end and takes away at the other.

    Before 9.1, links drawn from both sides were exported as ``b.author = x`` and ``x.books = {c}``, and running the
    file kept both; now the second takes ``b`` from ``x``. A file that sets an end twice or empties it changes its
    links on purpose, which no export does: it is left as it ran.
    """
    tree = ast.parse(content.removeprefix("\ufeff"))
    bound = Counter(node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store))
    links = []
    for name, end_name, targets, _ in (link for statement in tree.body if isinstance(statement, ast.Assign)
                                    for link in link_statements(statement)):
        obj = variables.get(name)
        if isinstance(obj, Object) and end_name in {end.name for end in obj.classifier.all_association_ends()}:
            links.append((name, end_name, targets))
    set_once = len({(name, end_name) for name, end_name, _ in links}) == len(links)
    if not set_once or any(not targets or any(bound[name] > 1 or not isinstance(variables.get(name), Object)
                                              for name in (holder, *targets)) for holder, _, targets in links):
        return
    for name, end_name, targets in links:
        linked = {id(end.object) for end in variables[name].link_ends() if end.association_end.name == end_name}
        for target in (variables[target] for target in targets):
            if id(target) not in linked:
                variables[name].add_link(target, end_name)


def _missing_links(removed: List[Link], objects: Set[Object]) -> List[str]:
    """The links the file set, as ``b.author = x``, that ``objects`` do not have: a later line replaced them, or one
    of the two objects is not in ``objects``."""
    def ends(link: Link) -> frozenset:
        return frozenset((id(end.association_end), id(end.object)) for end in link.connections)

    linked = {link for obj in objects for link in obj.links}
    kept = {ends(link) for link in linked if all(end.object in objects for end in link.connections)}
    return sorted({f"{source.object.name_}.{target.name} = {target.object.name_}"
                   for link in linked.union(removed) if ends(link) not in kept
                   for source, target in zip(link.connections, link.connections[1:])
                   if source.object in objects or target.object in objects})


def _load_objects(content: str, warnings: List[str]) -> Tuple[DomainModel, ObjectModel]:
    """The classes and the objects of a B-UML file, however its code builds the objects.

    The objects come from the variables the file set and from its object models, as the classes do.
    """
    with removed_links() as removed:
        domain_model, variables = load_buml_content(content, warnings, extra_names=_OBJECT_NAMES)
    _restore_links(content, variables)
    object_models = [value for value in variables.values() if isinstance(value, ObjectModel)]
    objects = {value for value in variables.values() if isinstance(value, Object)}
    objects = objects.union(*(model.objects for model in object_models))
    classes = {cls.name for cls in domain_model.get_classes()}
    stray = sorted(str(obj.name_) for obj in objects if obj.classifier.name not in classes)
    if stray:
        raise ValueError(f"the class of object '{stray[0]}' is not one of the classes of the file")
    missing = _missing_links(removed, objects)
    if missing:
        more = f" and {len(missing) - _MAX_LISTED_LINKS} more" if len(missing) > _MAX_LISTED_LINKS else ""
        warnings.append(
            f"The file sets links that the imported diagram does not have: {', '.join(missing[:_MAX_LISTED_LINKS])}"
            f"{more}. A later line replaces them, or one of their objects is not in the object model.")
    merged = ObjectModel("object_model", objects)
    merged.metadata = next((model.metadata for model in object_models if model.metadata), None)
    merged.object_notes = {obj: note for model in object_models
                           for obj, note in getattr(model, "object_notes", {}).items()}
    return domain_model, merged


def _object_model_to_json(
    object_model: ObjectModel, domain_json: Dict[str, Any], diagram_type: str = "ObjectDiagram",
) -> Dict[str, Any]:
    """The v4 payload of ``object_model``, whose classes are those of the diagram ``domain_json``."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "objects.py")
        object_model_to_code(object_model, path)
        with open(path, encoding="utf-8") as file:
            return object_buml_to_json(file.read(), domain_json, diagram_type)


def _objects_to_json(content: str, repairs: List[str], unread: List[str]) -> Tuple[str, Dict[str, Any]]:
    """The object diagram, user diagram or, without readable objects, class diagram of a file."""
    loaded: List[str] = []
    try:
        domain_model, object_model = _load_objects(content, loaded)
        if is_user_reference_domain_model(domain_model):
            result = "UserDiagram", _object_model_to_json(object_model, class_buml_to_json(domain_model), "UserDiagram")
        elif object_model.objects or not domain_model.types:
            result = "ObjectDiagram", _object_model_to_json(object_model, class_buml_to_json(domain_model))
        else:
            result = "ClassDiagram", class_buml_to_json(domain_model)
            unread.append("The object model of the file has no objects, so its class diagram was imported.")
        repairs += loaded
        return result
    except (ValueError, TypeError, AttributeError) as error:
        if isinstance(error.__cause__, BumlLimitError):
            raise  # A second load would cost as much again.
        loaded = []
        try:
            domain_model = parse_buml_content(content, loaded)
        except ValueError:
            raise error from None
        if not domain_model.types or is_user_reference_domain_model(domain_model):
            raise
        repairs += loaded
        unread.append(f"The objects of the file could not be read, so only its class diagram was imported: {error}")
        return "ClassDiagram", class_buml_to_json(domain_model)


def single_diagram_to_json(
    content: str, diagram_type: str, repairs: Optional[List[str]] = None, unread: Optional[List[str]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Convert a one-model B-UML file, detected as ``diagram_type``, to ``(diagram type, model JSON)``.

    The objects of a user profile are an object model too: their file is detected as an
    ObjectDiagram and returned as a UserDiagram. A file without objects, or whose objects cannot
    be read, is returned as its ClassDiagram. ``repairs`` receives what was changed to load the
    file, ``unread`` the parts that could not be read (those of an object diagram go to ``repairs`` without it).
    """
    if diagram_type == "ClassDiagram":
        return diagram_type, class_buml_to_json(parse_buml_content(content, repairs))
    if diagram_type == "ObjectDiagram":
        repairs = [] if repairs is None else repairs
        return _objects_to_json(content, repairs, repairs if unread is None else unread)
    if diagram_type == "AgentDiagram":
        return diagram_type, agent_buml_to_json(content, unread)
    if diagram_type == "ComponentDiagram":
        return diagram_type, component_buml_to_json(content, repairs)
    return diagram_type, _READERS[diagram_type](content)
