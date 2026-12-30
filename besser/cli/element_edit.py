"""``besser model`` on the kinds of model without operations of their own: object, bpmn, feature, component,
uml_deployment, deployment, kg, nn and quantum.

One set of operations (``add-element``, ``set-element``, ``connect``, ``rename``, ``remove``), driven by the
metamodel: the options of an element are its constructor's arguments, typed by their annotations, and what an
element can hold is what its ``add_...`` methods and constructor take.

It splices the ``.py`` file as ``besser.cli.model_edit`` does. Many of these elements have no name to find them
by (a gate, a flow), so the file is run with every expression recorded (``_Traced``): which call built an
element, and every place that refers to it, are known and not guessed. An expression that gave several elements
(a loop, a helper function) is refused with its line.

Two kinds are written their own way, in the sections at the end: the links of an object model
(``library.books = {dune, emma}``) and the tree of a feature model (``screen.alternative([e_ink, lcd])``).
"""

from __future__ import annotations

import ast
import builtins
import collections
import datetime
import enum
import functools
import importlib
import inspect
import itertools
import keyword
import math
import operator
import re
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from besser.BUML.metamodel.feature_model import Feature, FeatureModel
from besser.BUML.metamodel.object import Link, Object
from besser.BUML.metamodel.quantum import QuantumCircuit
from besser.BUML.metamodel.structural import Class, Enumeration, Metadata, Model, Multiplicity
from besser.cli.loading import MODEL_KINDS, LoadedModels, ModelLoadError, load_python_text, model_kind
from besser.cli.model_edit import (
    STRUCTURAL_MODULE,
    EditError,
    Edited,
    ModelEditor,
    _a,
    _callee,
    _items,
    _q,
    _references,
    _rename_variable,
    _snake,
    _string_code,
    argument,
    multiplicity_text,
    parse_multiplicity,
    refuse_misfit,
    size_of,
)
from besser.cli.schema import KIND_PACKAGES

ELEMENT_KINDS = ("object", "bpmn", "feature", "component", "uml_deployment", "deployment", "kg", "nn", "quantum")

# Constructor arguments that are not options: what the editor and the converters keep on an element.
_HIDDEN = frozenset({"layout", "metadata", "timestamp"})
# How the attribute an ``add_flow_node`` fills is named after it.
_ATTRIBUTE_FORMS = ("{}", "{}s", "{}es", "nested_{}s", "{}ren")
# Classes that group elements the element around them holds too: a lane's nodes are its process's.
_GROUPS = ("Lane", "Subsystem", "SecurityGroup")
# Classes that hold the edges, and are at the end of none: they are defined below them.
_FRAMES = ("Process", "Collaboration")
# The collections of a neural network that share one order: that of the calls that fill them.
_SHARED_ORDER = ("layers", "tensor_ops", "sub_nns")
# Arguments that name another element by its name, not by reference.
_NAME_REFERENCES = ("name_module_input", "layers_of_tensors", "hx_source")
# Kind -> (source class, target class, the edge ``connect`` makes), the first that fits; several: --as says which.
_EDGES: dict[str, tuple[tuple[str, str, tuple[str, ...]], ...]] = {
    "bpmn": (("FlowNode", "FlowNode", ("SequenceFlow",)),
             ("Participant", "BPMNElement", ("MessageFlow",)), ("BPMNElement", "Participant", ("MessageFlow",)),
             ("DataElement", "FlowNode", ("DataAssociation",)), ("FlowNode", "DataElement", ("DataAssociation",)),
             ("Artifact", "BPMNElement", ("Association",)), ("BPMNElement", "Artifact", ("Association",))),
    "component": (("Component", "Interface", ("InterfaceProvided", "InterfaceRequired")),
                  ("Component", "Component", ("ComponentDependency",))),
    "uml_deployment": (("DeploymentElement", "Interface", ("InterfaceProvided", "InterfaceRequired")),
                       ("Artifact", "Node", ("DeploymentRelation",)), ("Node", "Node", ("CommunicationPath",)),
                       ("DeploymentElement", "DeploymentElement", ("DeploymentDependency",))),
    "kg": (("KGNode", "KGNode", ("KGEdge",)),),
}
_MAX_LISTED = 30


# ── the metamodel ────────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=None)
def _classes(kind: str) -> dict[str, type]:
    """The element classes of a kind's metamodel, by name."""
    package = KIND_PACKAGES[kind]
    return {name: value for name, value in vars(importlib.import_module(package)).items()
            if inspect.isclass(value) and value.__module__.startswith(package) and not issubclass(value, enum.Enum)}


@functools.lru_cache(maxsize=None)
def _parameters(cls: type) -> dict[str, inspect.Parameter]:
    """The constructor's arguments that are options, each with its type as annotation: a class that does not
    annotate an argument takes it from the class it specializes."""
    found = {}
    for name, parameter in list(inspect.signature(cls.__init__).parameters.items())[1:]:
        if name in _HIDDEN or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        hint = next((hints[name] for base in cls.__mro__ if name in (hints := _hints(base.__init__))), None)
        found[name] = parameter.replace(annotation=hint)
    return found


@functools.lru_cache(maxsize=None)
def _hints(function: Callable) -> dict[str, Any]:
    return typing.get_type_hints(function) if inspect.isfunction(function) else {}


def _alternatives(type_: Any) -> list[Any]:
    """The types of a union without ``None``; a type alone is its own."""
    members = typing.get_args(type_) if typing.get_origin(type_) in (typing.Union, types.UnionType) else (type_,)
    return [member for member in members if member is not type(None)]


def _item_type(type_: Any) -> tuple[type, Any] | None:
    """``set[Service]`` -> (set, Service); a bare ``list`` -> (list, None); ``None`` for what is no collection."""
    for member in _alternatives(type_):
        container = typing.get_origin(member) or member
        if container in (set, list):
            return container, next(iter(typing.get_args(member)), None)
    return None


def _identity(cls: type) -> str | None:
    """The constructor argument an element is called by: its name, or its id in a knowledge graph."""
    parameters = _parameters(cls) if inspect.isclass(cls) else {}
    return next((name for name in ("id", "name") if name in parameters), None)


def _is_edge(cls: type) -> bool:
    return {"source", "target"} <= set(_parameters(cls))


def _is_abstract(cls: type) -> bool:
    """Whether a model holds only specializations of ``cls``: its description says so, or it groups NN layers."""
    if cls.__name__ == "ArithmeticGate":  # described as a base class, and the class of the editor's adders
        return False
    return bool(re.match(r"(Abstract base|Base class)", inspect.getdoc(cls) or "")) or (
        cls.__module__.startswith(KIND_PACKAGES["nn"]) and bool(cls.__subclasses__()))


@dataclass(frozen=True)
class _Slot:
    """Where an element holds others: the attribute, the class of what goes there, how it is added."""

    attribute: str
    cls: type
    many: bool
    adder: str | None = None

    @property
    def refers(self) -> bool:
        """Whether it is a reference to an element with a name, not a part: the application of a service."""
        return not self.many and self.adder is None and _identity(self.cls) is not None


def _name(element: Any) -> str | None:
    """What the element is called in a path; ``None`` for one without a name of its own (a gate, a flow)."""
    if isinstance(element, Object):
        return element.name_  # .name is the value of an attribute called name
    if isinstance(element, (Link, Model)):
        return element.name
    identity = _identity(type(element))
    return (getattr(element, identity, None) or None) if identity else None


def class_name_of(element: Any) -> str:
    """The class ``add-element`` makes the element with: for an object, a class of the domain model."""
    return element.classifier.name if isinstance(element, Object) else type(element).__name__


def _ends(element: Any) -> tuple[Any, Any] | None:
    """The two elements an edge connects."""
    if isinstance(element, Link):
        return tuple(end.object for end in element.connections) if len(element.connections) == 2 else None
    return (element.source, element.target) if _is_edge(type(element)) else None


class Inventory:
    """The elements of one model: what holds each, and the path that names it."""

    def __init__(self, model: Any, kind: str, loose: Iterable[Any] = ()):
        self.model = model
        self.kind = kind
        self.classes = tuple(_classes(kind).values())
        self._slots: dict[int, list[_Slot]] = {}
        # Element id -> each (owner, slot) that holds it.
        self.holders: dict[int, list[tuple[Any, _Slot]]] = {id(model): []}
        self.elements: list[Any] = [model]
        # The variables of the file that hold an element nothing refers to yet are named by a path too.
        for element in loose:
            if type(element) in self.classes:
                self._add(element)
        for owner in self.elements:  # grows as it is read
            for slot in self.slots(owner):
                for element in self.held(owner, slot):
                    self._add(element)
                    self.holders[id(element)].append((owner, slot))
        self.loose = [element for element in self.elements[1:] if not self.holders[id(element)]]

    def _add(self, element: Any) -> None:
        if id(element) not in self.holders:
            self.holders[id(element)] = []
            self.elements.append(element)

    # what holds what

    def slots(self, owner: Any) -> list[_Slot]:
        """Where ``owner`` holds other elements: what its ``add_...`` methods and its constructor take."""
        if id(owner) not in self._slots:
            self._slots[id(owner)] = list(self._find_slots(owner))
        return self._slots[id(owner)]

    def _find_slots(self, owner: Any) -> Iterator[_Slot]:
        cls = type(owner)
        if isinstance(owner, Object):
            return
        if isinstance(owner, FeatureModel):
            yield _Slot("root_feature", Feature, False)
            return
        if isinstance(owner, Feature):
            yield _Slot("children_groups", Feature, True)
        found = set()
        for method in dir(cls):
            taken = list(_hints(getattr(cls, method)).items()) if method.startswith("add_") else []
            taken = [type_ for name, type_ in taken if name != "return"]
            if len(taken) != 1 or taken[0] not in self.classes:
                continue
            attribute = next((name for form in _ATTRIBUTE_FORMS
                              if hasattr(owner, name := form.format(method.removeprefix("add_")))), None)
            if attribute is not None:
                found.add(attribute)
                yield _Slot(attribute, taken[0], isinstance(getattr(owner, attribute), (set, list)), method)
        for name, parameter in _parameters(cls).items():
            if name in found or (_is_edge(cls) and name in ("source", "target")) or not hasattr(owner, name):
                continue
            collection = _item_type(parameter.annotation)
            for type_ in [collection[1]] if collection else _alternatives(parameter.annotation):
                if type_ in self.classes:
                    # PublicCluster declares one Region and takes a set of them.
                    yield _Slot(name, type_, bool(collection) or isinstance(getattr(owner, name), (set, list)))

    def held(self, owner: Any, slot: _Slot) -> list[Any]:
        """The elements ``owner`` holds there: a list in its order, a set in the order they were created."""
        value = getattr(owner, slot.attribute)
        if slot.attribute == "children_groups":
            return [feature for group in value for feature in group.features]
        if isinstance(value, set):
            return sorted(value, key=lambda element: (str(getattr(element, "timestamp", "")), _name(element) or ""))
        if isinstance(value, list):
            return value
        return [] if value is None else [value]

    def edges(self) -> list[Any]:
        """The edges of the model: its elements with two ends, and the links between objects."""
        if self.kind == "object":
            return sorted(self.model.links, key=lambda link: link.name)
        return [element for element in self.elements if _ends(element)]

    def holdings(self) -> Iterator[tuple[Any, _Slot, list[Any]]]:
        """Each place of the model that holds elements: its owner, the place (``add-element --in OWNER --as
        ATTRIBUTE``) and what is there."""
        for owner in self.elements:
            for slot in {slot.attribute: slot for slot in self.slots(owner)}.values():
                if slot.attribute != "children_groups":
                    yield owner, slot, self.held(owner, slot)
                    continue
                for kind in _FEATURE_CHILDREN:
                    yield owner, _Slot(kind, Feature, True), [
                        child for group in owner.children_groups if group.kind == kind for child in group.features]
        if self.kind == "object":
            yield self.model, _Slot("links", Link, True), self.edges()

    def everything(self) -> list[Any]:
        """The elements and, in an object model, the links between them."""
        return [*self.elements, *(self.edges() if self.kind == "object" else ())]

    def ancestors(self, element: Any) -> list[Any]:
        """What holds ``element``, nearest first."""
        found: list[Any] = [element]
        for current in found:
            found += [owner for owner, _ in self.holders.get(id(current), ())
                      if not any(owner is known for known in found)]
        return found[1:]

    def subtree(self, element: Any) -> list[Any]:
        """``element`` and everything only it holds, directly or not; not what it only refers to."""
        gone = [element]
        ids = {id(element)}
        for owner in gone:
            for slot in self.slots(owner):
                for held in self.held(owner, slot):
                    if id(held) not in ids and not slot.refers and all(id(holder) in ids for holder, _ in self.holders[id(held)]):
                        ids.add(id(held))
                        gone.append(held)
        return gone

    # paths

    def find(self, path: str, cls: type = object, what: str = "element") -> Any:
        """The element ``path`` names: ``NAME``, ``FROM:TO`` for an edge, ``CLASS`` or ``CLASS.N`` (the Nth) for
        one without a name, ``OWNER.attribute`` for one an element holds alone; ``CLASS.NAME`` or ``OWNER.NAME``
        when several have the name."""
        found = self.matches(path, cls)
        if len(found) == 1:
            return found[0]
        if found:
            raise EditError(f"'{path}' names {len(found)} elements: write {' or '.join(map(self.path_of, found))}")
        known = [self.path_of(element) for element in self.everything()[1:] if isinstance(element, cls)]
        listed = ", ".join(dict.fromkeys(known[:_MAX_LISTED])) or "none"
        more = f" and {len(known) - _MAX_LISTED} more" if len(known) > _MAX_LISTED else ""
        raise EditError(f"{self.model.name} has no {what} '{path}' (it has: {listed}{more})")

    def matches(self, path: str, cls: type = object) -> list[Any]:
        for names in (self._named, self._between, self._qualified, self._labelled):
            found = [element for element in names(path, cls) if isinstance(element, cls)]
            if len(found) > 1:  # the model is asked for only when nothing in it has the name
                found = [element for element in found if element is not self.model]
            if found:
                return found
        return []

    @functools.cached_property
    def _by_name(self) -> dict[str, list[Any]]:
        """The elements by name, looked up for each element of a model that is listed."""
        found: dict[str, list[Any]] = {}
        for element in self.everything():
            if _name(element) is not None:
                found.setdefault(_name(element), []).append(element)
        return found

    @functools.cached_property
    def _by_ends(self) -> dict[str, list[Any]]:
        """The edges by ``FROM:TO``."""
        found: dict[str, list[Any]] = {}
        for edge in self.edges():
            found.setdefault(":".join(str(_name(end)) for end in _ends(edge)), []).append(edge)
        return found

    def _named(self, path: str, cls: type) -> list[Any]:
        return self._by_name.get(path, [])

    def _between(self, path: str, cls: type) -> list[Any]:
        return self._by_ends.get(path, [])

    def _qualified(self, path: str, cls: type) -> list[Any]:
        pool = [element for element in self.everything() if isinstance(element, cls)]
        nameless = [element for element in pool if type(element).__name__ == path and _name(element) is None]
        if nameless:
            return nameless
        for index in (match.start() for match in re.finditer(r"\.", path)):
            qualifier, name = path[:index], path[index + 1:]
            same_class = [element for element in pool if type(element).__name__ == qualifier]
            if name.isdigit() and 0 < int(name) <= len(same_class):
                return [same_class[int(name) - 1]]
            found = [element for element in pool if _name(element) == name and (
                type(element).__name__ == qualifier
                or any(_name(owner) == qualifier for owner, _ in self.holders.get(id(element), ())))]
            found = found or [element for element in pool for owner, slot in self.holders.get(id(element), ())
                              if slot.attribute == name and not slot.many and _name(owner) == qualifier]
            if found:
                return found
        return []

    def _labelled(self, path: str, cls: type) -> list[Any]:
        return [element for element in self.everything()
                if "label" in _parameters(type(element)) and element.label == path]

    def path_of(self, element: Any) -> str:
        """The shortest path that names ``element``."""
        name, cls, ends = _name(element), type(element).__name__, _ends(element)
        paths = [name, f"{cls}.{name}"] if name else []
        if ends:
            paths.append(f"{_name(ends[0])}:{_name(ends[1])}")
        elif name is None:
            paths.append(cls)
        paths += [f"{_name(owner)}.{name if slot.many else slot.attribute}"
                  for owner, slot in self.holders.get(id(element), ()) if name or not slot.many]
        for path in paths:
            if self._is_only(path, element):
                return path
        same_class = [other for other in self.elements if type(other) is type(element)]
        return f"{cls}.{next((n for n, other in enumerate(same_class, 1) if other is element), 1)}"

    def listed_path(self, element: Any) -> str:
        """The path a list of the model shows: an edge by its two ends, which say more than its name."""
        ends = _ends(element)
        path = ":".join(str(_name(end)) for end in ends) if ends else ""
        return path if ends and self._is_only(path, element) else self.path_of(element)

    def _is_only(self, path: str, element: Any) -> bool:
        found = self.matches(path)
        return len(found) == 1 and found[0] is element

    def text(self, element: Any) -> str:
        """The element as messages say it: ``Task 'Ship order'``, ``HadamardGate``, ``SequenceFlow a:b``."""
        path = self.path_of(element)
        cls = class_name_of(element)
        if element is self.model:
            return f"the model '{self.model.name}'"
        return path if path.startswith(cls) else f"{cls} {path}" if _name(element) is None else f"{cls} '{path}'"

    def counted(self) -> list[Any]:
        """The elements a change is checked on: all but the nameless values an element holds alone (its
        resources), which are part of that element."""
        return [element for element in self.everything() if _name(element) or _ends(element) or any(
            slot.many for _, slot in self.holders[id(element)])]

    def content(self) -> collections.Counter:
        """What the model holds, to compare before and after a change."""
        return collections.Counter(map(self.key, self.counted()))

    @staticmethod
    def key(element: Any) -> tuple[str, str | None, tuple[str | None, ...]]:
        return type(element).__name__, _name(element), tuple(map(_name, _ends(element) or ()))


def names_element(model: Any, path: str) -> bool:
    """Whether ``path`` names an element of ``model``, as the operations take it."""
    return bool(Inventory(model, model_kind(model)).matches(path))


def _options(element: Any, defaults: bool = False) -> dict[str, str]:
    """The options of ``element``, as text, those of its metadata too: with ``defaults`` all of them, else those that
    are not the default. Not what refers to other elements."""
    given: dict[str, Any] = {}
    for name, parameter in inspect.signature(type(element).__init__).parameters.items():
        value = getattr(element, name, None)
        if isinstance(value, Metadata):
            given.update({key: getattr(value, key) for key in ("description", "synonyms", "uri", "icon")})
        elif isinstance(value, Multiplicity):
            given[name] = multiplicity_text(value.min, value.max).replace("[1]", "")
        elif name != "timestamp" and isinstance(value, (str, int, float)) and (
                defaults or value != parameter.default):
            given[name] = value
    return {name: str(value) for name, value in given.items() if value not in (None, "", [])}


def lost_values(before: Mapping[Any, Any], after: Mapping[Any, Any]) -> list[str]:
    """The elements of ``before``, by the text that names them, whose options those of ``after`` do not all have:
    ``Book.tags (multiplicity)``."""
    lost = []
    for text, element in before.items():
        if text in after:
            kept = _options(after[text], defaults=True)
            names = [name for name, value in _options(element).items() if kept.get(name) != value]
            lost += [f"{text} ({', '.join(names)})"] if names else []
    return lost


def lost_elements(model: Any, written: Any, options: bool = True) -> list[str]:
    """The named elements and the edges of ``model`` that ``written``, the same model read back from another format,
    has not, and with ``options`` those of the options it has not. A format can rename elements (the editor names a link after its association end) or
    make them another class (a FunctionGate is a CustomGate): lost is a name there are fewer of, of a class there are
    fewer of."""
    elements = [Inventory(held, model_kind(model)).counted()[1:] for held in (model, written)]
    before, after = (collections.Counter(map(Inventory.key, held)) for held in elements)
    classes, names = (collections.Counter(part(key) for key in before.elements())
                      - collections.Counter(part(key) for key in after.elements())
                      for part in (operator.itemgetter(0), operator.itemgetter(1, 2)))
    keys = [key for key in before if (key[1] or key[2]) and key[0] in classes and key[1:] in names]
    lost = [_key_text(key) for key in keys]
    if any(key[0] in ("Lane", "AgenticLane") for key in keys):
        lost.append("a lane is drawn in a pool: add-element Collaboration NAME, then add-element Participant NAME "
                    "process=PROCESS")
    if not options:
        return lost
    # Those that have their name alone, or it would not say which one it is.
    return lost + lost_values(*({_key_text(key): element for element in held if (key := Inventory.key(element))[1]
                                 and counted[key] == 1} for held, counted in zip(elements, (before, after))))


def makes(kind: str, loaded: LoadedModels, class_name: str) -> bool:
    """Whether ``add-element CLASS`` is for the file's model of ``kind``."""
    if kind == "object":
        return any(isinstance(model.model.get_type_by_name(class_name), Class) for model in loaded.of_kind("domain"))
    return class_name in _classes(kind)


# ── the file ─────────────────────────────────────────────────────────────────

_TRACE = "__besser_trace__"


class _Traced(ast.NodeTransformer):
    """Wraps each expression that can give an element in a call that records what it gave.

    Left as they are: annotations, patterns, and the name of what is called (``super()`` needs its own).
    """

    def __init__(self, indexes: dict[int, int]):
        self.indexes = indexes

    def _wrapped(self, node: ast.expr) -> ast.expr:
        index = self.indexes[id(node)]
        self.generic_visit(node)
        call = ast.Call(ast.Name(_TRACE, ast.Load()), [ast.Constant(index), node], [])
        return ast.fix_missing_locations(ast.copy_location(call, node))

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return self._wrapped(node) if isinstance(node.ctx, ast.Load) else node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        return self._wrapped(node) if isinstance(node.ctx, ast.Load) else self.generic_visit(node)

    visit_Subscript = visit_Attribute

    def visit_Call(self, node: ast.Call) -> ast.expr:
        function = node.func
        if isinstance(function, ast.Attribute):
            function.value = self.visit(function.value)
        elif not isinstance(function, ast.Name):
            node.func = self.visit(function)
        index = self.indexes[id(node)]
        node.args = [self.visit(argument) for argument in node.args]
        node.keywords = [self.visit(argument) for argument in node.keywords]
        call = ast.Call(ast.Name(_TRACE, ast.Load()), [ast.Constant(index), node], [])
        return ast.fix_missing_locations(ast.copy_location(call, node))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.stmt:
        node.target = self.visit(node.target)
        node.value = self.visit(node.value) if node.value is not None else None
        return node

    def visit_arg(self, node: ast.arg) -> ast.arg:
        return node

    def visit_match_case(self, node: ast.match_case) -> ast.match_case:
        node.body = [self.visit(statement) for statement in node.body]
        return node


@dataclass
class _Place:
    """Where a new item of a slot goes in the file: into a literal, or as a statement of its own."""

    owner: Any
    slot: _Slot
    # The set or list literal that takes it, or the owner's constructor call that gets a new argument.
    literal: ast.AST | None = None
    call: ast.Call | None = None
    # Without one: the statement it is added after (or before), as ``owner.add_x(item)``.
    after: ast.stmt | None = None
    before: ast.stmt | None = None
    # Whether the items beside it have a variable each; ``None`` when there is none to follow.
    variables: bool | None = None
    # The file leaves a blank line between the items.
    spaced: bool = False

    @property
    def node(self) -> ast.AST | None:
        return self.literal or self.call


@dataclass
class _New:
    """An element to write: its code, its class and name, and the elements the code refers to."""

    cls: type
    name: str | None
    code: str
    refs: list[Any] = field(default_factory=list)
    # What its variable is named after when it has no name.
    base: str = ""


class ElementEditor(ModelEditor):
    """One operation on a model of ``kind`` (see ``ELEMENT_EDITORS``) of a ``.py`` model file's text."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.parents = {child: node for node in ast.walk(self.src.tree) for child in ast.iter_child_nodes(node)}
        self.inventory = Inventory(self.model, self.kind, [self.namespace[name] for name in self.vars.values()])
        self.dropped: dict[int, tuple[ast.AST, set[int]]] = {}

    def _load(self) -> tuple[LoadedModels, dict[str, Any]]:
        """Run the file, recording what each expression of it gave."""
        copy = ast.parse(self.src.text)
        nodes = list(ast.walk(self.src.tree))
        indexes = {id(node): index for index, node in enumerate(ast.walk(copy))}
        # Expression -> the different objects it gave, in order; object id -> the call that built it.
        self.values: dict[ast.AST, list[Any]] = {}
        self.built: dict[int, ast.Call] = {}

        def record(index: int, value: Any) -> Any:
            node = nodes[index]
            given = self.values.setdefault(node, [])  # keeps the object, so that its id is not used again
            if not any(known is value for known in given):
                given.append(value)
            if isinstance(node, ast.Call):
                self.built.setdefault(id(value), node)
            return value

        return load_python_text(self.path, self.src.text, _Traced(indexes).visit(copy), {_TRACE: record})

    # names and imports

    def class_name(self, module: str, cls: type) -> str:
        """How the file calls the metamodel class ``cls`` (of ``module``), imported if it does not have it."""
        return self._metamodel(module, cls.__name__)

    def element_class(self, cls: type) -> str:
        return self.class_name(KIND_PACKAGES[self.kind], cls)

    def _import(self, module: str, names: list[str]) -> None:
        """Import ``names`` of ``module`` before the model: with the names the file imports from it, else after
        its first imports (``besser convert`` writes others at the end of the file)."""
        classes = [name.split()[0] for name in names]
        for statement in self.src.tree.body:
            if isinstance(statement, ast.ImportFrom) and f"{statement.module}.".startswith(f"{module}.") and all(
                    hasattr(importlib.import_module(statement.module), name) for name in classes) \
                    and not any(alias.name == "*" for alias in statement.names):
                self._add_imported(statement, names)
                return
        super()._import(module, names)

    def variable_for(self, new: _New) -> str:
        """The variable of a new element, spelled as those of its neighbours: ``task_pack_order`` beside
        ``task_ship_order``, ``pack_order`` beside ``ship_order``."""
        prefix, spell = "", _snake
        for sibling in sorted(self.inventory.elements, key=lambda element: type(element) is not new.cls):
            var = self.var_of(sibling)
            if var is None or sibling is self.model:
                continue
            own = f"{type(sibling).__name__.lower()}_"
            if var.startswith(own):
                prefix = f"{new.cls.__name__.lower()}_"
                spelled = _spelled(var.removeprefix(own), _name(sibling))
            else:
                spelled = _spelled(var, _name(sibling))
                prefix = spelled[0] if spelled else ""
            if spelled:
                spell = spelled[1]
            if type(sibling) is new.cls or prefix:
                break
        text = re.sub(r"\W+", "_", new.name or "").strip("_") or new.base or _snake(new.cls.__name__)
        return self.free_name(prefix + spell(text))

    def reference(self, element: Any) -> str:
        """The variable that refers to ``element``."""
        var = self.var_of(element)
        if var is None:
            line = getattr(self.built.get(id(element)), "lineno", None)
            raise EditError(f"{self.inventory.text(element)} has no variable in {self.path.name} to refer to it by; "
                            f"give it one{f' (line {line})' if line else ''}")
        return var

    # where things are written

    def line_error(self, node: ast.AST, why: str) -> EditError:
        return EditError(f"line {node.lineno} of {self.path.name} {why}; edit it there")

    def _by_itself(self, node: ast.AST) -> bool:
        """``node`` is written for one element: not in a loop, a function or a block, and it gave one object."""
        current = node
        while not isinstance(self.parents.get(current), ast.Module):
            current = self.parents[current]
            if isinstance(current, (ast.comprehension, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
                                    ast.GeneratorExp)):
                return False
        return isinstance(current, (ast.Assign, ast.AnnAssign, ast.Expr)) and len(self.values.get(node, ())) <= 1

    def source_call(self, element: Any) -> ast.Call:
        """The call of the file that gave ``element`` first."""
        call = self.built.get(id(element))
        if call is None:  # the register of QuantumCircuit(qubits=2)
            owner = next((owner for owner, _ in self.inventory.holders.get(id(element), ())), self.model)
            raise EditError(f"{self.inventory.text(element)} is made by {self.inventory.text(owner)} itself, not by a "
                            f"line of {self.path.name}: change the options of {_shell(self.inventory.path_of(owner))} "
                            "with set-element")
        return call

    def constructor(self, element: Any) -> ast.Call:
        """The call that builds ``element``."""
        call = self.source_call(element)
        if not self._by_itself(call) or (_callee(call) not in {cls.__name__ for cls in type(element).__mro__}
                                         and not isinstance(element, Object)
                                         and self.namespace.get(_callee(call) or "") is not type(element)):
            raise self.line_error(call, f"builds {self.inventory.text(element)} with code of its own (a loop or a "
                                        "function)")
        return call

    def settings(self, element: Any, attribute: str) -> list[ast.stmt]:
        """The statements ``element.attribute = ...``."""
        return [statement for statement in ast.walk(self.src.tree)
                if isinstance(statement, (ast.Assign, ast.AnnAssign))
                for target in (statement.targets if isinstance(statement, ast.Assign) else [statement.target])
                if isinstance(target, ast.Attribute) and target.attr == attribute
                and self._gave(target.value, element)]

    def _gave(self, node: ast.AST, element: Any) -> bool:
        return any(value is element for value in self.values.get(node, ()))

    def _additions(self, owner: Any, slots: Iterable[_Slot]) -> list[ast.Call]:
        """The calls ``owner.add_x(...)`` of the file, in order."""
        adders = {slot.adder for slot in slots if slot.adder}
        calls = [node for node in self.values if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr in adders and self._gave(node.func.value, owner)]
        return sorted(calls, key=self.src.start)

    def _statement_of(self, node: ast.AST) -> ast.stmt:
        """The top-level statement that runs ``node``: for one in a function, the last that names the function."""
        statement = node
        while not isinstance(self.parents[statement], ast.Module):
            statement = self.parents[statement]
        if isinstance(statement, ast.FunctionDef):
            uses = [self.src.top_statement(name) for name in _references(self, {statement.name})]
            return max((use for use in uses if use is not statement), key=lambda use: use.lineno, default=statement)
        return statement

    def _statements_on(self, element: Any) -> list[ast.stmt]:
        """The statement that defines ``element``'s variable and those that start at it (``x.add_y(z)``)."""
        found = [self.src.assignment(self.reference(element))]
        for node in self.values:
            if isinstance(node, ast.Name) and self._gave(node, element) and self._started_by(node) is not None:
                found.append(self._statement_of(node))
        return found

    def _started_by(self, node: ast.AST) -> ast.stmt | None:
        """The statement on the object ``node`` gives: ``x`` of ``x.layout = ...`` or of ``x.a.append(...)``."""
        parent = self.parents.get(node)
        while (isinstance(parent, ast.Attribute) and parent.value is node) or (
                isinstance(parent, ast.Call) and parent.func is node):
            node, parent = parent, self.parents.get(parent)
        started = isinstance(node, (ast.Attribute, ast.Call))
        if started and isinstance(parent, ast.Expr) and isinstance(node, ast.Call):
            return parent
        targets = parent.targets if isinstance(parent, ast.Assign) else \
            [parent.target] if isinstance(parent, ast.AnnAssign) else []
        return parent if started and any(target is node for target in targets) else None

    def _literal_of(self, owner: Any, slot: _Slot) -> ast.AST | None:
        """The set or list literal the file gives ``owner`` as the slot."""
        statements = self.settings(owner, slot.attribute)
        if statements:
            return self._literal(statements[-1].value)
        if slot.attribute not in _parameters(type(owner)) or self.built.get(id(owner)) is None:
            return None
        value = argument(self.built[id(owner)], type(owner).__init__, slot.attribute)
        return self._literal(value) if value is not None else None

    def _refuse_shared(self, owner: Any, literal: ast.AST) -> None:
        """Refuse to change for ``owner`` a literal that the file gives another element too, by its variable."""
        statement = self.parents[literal]
        targets = statement.targets if isinstance(statement, ast.Assign) else [getattr(statement, "target", None)]
        names = {target.id for target in targets if isinstance(target, ast.Name)}
        for node in _references(self, names) if names else ():
            user = self.parents[node]
            if isinstance(user, ast.keyword):
                user = self.parents[user]
            given = [target.value for target in user.targets if isinstance(target, ast.Attribute)] \
                if isinstance(user, ast.Assign) else [user]
            other = next((value for place in given for value in self.values.get(place, ())
                          if value is not owner and id(value) in self.inventory.holders), None)
            if other is not None and isinstance(node.ctx, ast.Load):
                raise self.line_error(node, f"gives '{node.id}' to {self.inventory.text(other)} too")

    def require_defined(self, refs: Iterable[Any], user: ast.stmt) -> None:
        """Refuse a reference in the statement ``user`` to what the file defines below it."""
        late = next((statement for statement in (self.src.assignment(self.reference(ref)) for ref in refs)
                     if statement.lineno >= user.lineno), None)
        if late is not None:
            raise EditError(f"line {user.lineno} of {self.path.name} would refer to what line {late.lineno} defines: "
                            "move that definition up")

    # adding

    def place(self, owner: Any, slot: _Slot, before: Any = None) -> _Place:
        """Where the file writes a new item of ``slot`` of ``owner``: as it writes the others."""
        together = [other for other in self.inventory.slots(owner)
                    if other == slot or {other.attribute, slot.attribute} <= set(_SHARED_ORDER)]
        additions = self._additions(owner, together)
        literal = self._literal_of(owner, slot) if slot.many else None
        if before is not None and not (additions and isinstance(getattr(owner, slot.attribute), list)):
            raise EditError(f"--before is for what is applied in order; the {slot.attribute.replace('_', ' ')} of "
                            f"{self.inventory.text(owner)} have none")
        if literal is not None and not additions:
            self._refuse_shared(owner, literal)
            items = _items(literal)
            return _Place(owner, slot, literal=literal,
                          variables=all(isinstance(item, ast.Name) for item in items) if items else None)
        call = self.built.get(id(owner))
        by_statement = bool(additions) or any(self._additions(owner, self.inventory.slots(owner)))
        if not by_statement and call is not None and slot.attribute in _parameters(type(owner)) \
                and argument(call, type(owner).__init__, slot.attribute) is None:
            return _Place(owner, slot, call=self.constructor(owner))
        if slot.many and slot.adder is None:
            raise self.line_error(call or self.src.tree.body[0],
                                  f"gives {self.inventory.text(owner)} its {slot.attribute} with code of its own")
        self.reference(owner)
        place = _Place(owner, slot, after=max(self._statements_on(owner), key=lambda statement: statement.lineno))
        if additions:
            last = additions[-1]
            if before is not None:
                last = next((call for call in additions if call.args and self._gave(call.args[0], before)), None)
                if last is None:
                    raise EditError(f"{self.inventory.text(before)} is not one of the {slot.attribute} of "
                                    f"{self.inventory.text(owner)}: --before takes one of them")
                if not self._by_itself(last) or not isinstance(self.parents[last], ast.Expr):
                    raise self.line_error(last, f"adds {self.inventory.text(before)} with code of its own")
                place.before = self._first_statement(last)
                start = self.src.start(place.before)
                if self.src.text[self.src.line_start(start):start].strip():
                    raise EditError(f"line {place.before.lineno} holds other code too; edit it by hand")
            place.after = self._statement_of(last)
            place.variables = bool(last.args) and isinstance(last.args[0], ast.Name)
            place.spaced = self._after_blank_line(self._first_statement(last))
        return place

    def _first_statement(self, addition: ast.Call) -> ast.stmt:
        """The statement a block that adds an item starts with: its variable's definition when it is just above."""
        body, statement = self.src.tree.body, self._statement_of(addition)
        defined = self.src.assignment(addition.args[0].id) if addition.args and isinstance(
            addition.args[0], ast.Name) else None
        if defined is None or defined.lineno > statement.lineno:
            return statement
        between = body[body.index(defined) + 1:body.index(statement)]
        element = next(iter(self.values.get(addition.args[0], ())), None)
        return defined if all(any(self._gave(node, element) and self._started_by(node) is other
                                  for node in ast.walk(other)) for other in between) else statement

    def _after_blank_line(self, statement: ast.stmt) -> bool:
        start = self.src.line_start(self.src.start(statement))
        return start > 0 and not self.src.text[self.src.line_start(start - 1):start].strip()

    def write(self, new: _New, places: Sequence[_Place], need_var: bool = False) -> str:
        """Write a new element at each of ``places`` (none: a variable only). Returns how the file refers to it."""
        refs = [self.src.assignment(self.reference(element)) for element in new.refs]
        fixed = [self.src.top_statement(place.node) for place in places if place.node is not None]
        for place in places:
            fixed += [place.before] if place.before is not None else []
        holder = min(fixed, key=lambda statement: statement.lineno, default=None)
        if holder is not None:
            self.require_defined(new.refs, holder)
        has_var = need_var or not places or len(places) > 1 or any(
            place.variables or (place.variables is None and not _is_edge(new.cls)) for place in places)
        item = self.variable_for(new) if has_var else new.code
        lines = f"{item} = {new.code}\n" if has_var else ""
        anchor = None
        if holder is not None and all(place.before is None for place in places):
            anchor = self._define(new, lines, refs, holder) if lines else None
            lines = ""
        elif not places:
            anchor, lines = self._define(new, lines, refs, None), ""
        for place in places:
            if place.node is not None:
                self._fill(place, item)
                continue
            line = f"{self.reference(place.owner)}.{place.slot.adder}({item})\n" if place.slot.adder else \
                f"{self.reference(place.owner)}.{place.slot.attribute} = {item}\n"
            code, lines = lines + line, ""
            if place.before is not None:
                self.src.insert_before(place.before, code + ("\n" if place.spaced else ""), separate=False)
                continue
            anchor = max(filter(None, [place.after, anchor, *refs]), key=lambda statement: statement.lineno)
            self.src.insert_after(anchor, ("\n" if place.spaced else "") + code)
        return item

    def _define(self, new: _New, line: str, refs: Sequence[ast.stmt], holder: ast.stmt | None) -> ast.stmt | None:
        """Insert the definition ``line`` after the last element of its class, or before ``holder`` (or the model),
        and after what it refers to; above the first edge, unless it is none of an edge's ends, so that ``connect``
        can add one there. Returns the statement it follows."""
        end = holder or self.src.assignment(self.model_var)
        if not _is_edge(new.cls) and new.cls.__name__ not in _FRAMES:
            edges = [self.src.top_statement(self.built[id(edge)]) for edge in self.inventory.edges()
                     if id(edge) in self.built]
            end = min([end, *edges], key=lambda statement: statement.lineno)
        siblings = [self.src.assignment(var) for element in self.inventory.elements
                    if type(element) is new.cls and (var := self.var_of(element))]
        siblings = [statement for statement in siblings if holder is None or statement.lineno < end.lineno]
        after = max([*siblings, *refs], key=lambda statement: statement.lineno, default=None)
        if after is not None:
            self.src.insert_after(after, line)
        else:
            self.src.insert_before(end, line, separate=True)
        return after

    def _fill(self, place: _Place, item: str) -> None:
        if place.literal is not None:
            self.add_to_literal(place.literal, item)
            return
        value = item
        if place.slot.many:
            value = f"[{item}]" if isinstance(getattr(place.owner, place.slot.attribute), list) else f"{{{item}}}"
        self.add_argument(place.call, f"{place.slot.attribute}={value}")

    def add_argument(self, call: ast.Call, text: str) -> None:
        arguments = sorted([*call.args, *call.keywords], key=self.src.start)
        if arguments:
            self.src.add_item(arguments, self.src.end(call) - 1, text)
        else:
            self.src.replace(self.src.end(call) - 1, self.src.end(call) - 1, text)

    # removing

    def delete(self, gone: Sequence[Any]) -> None:
        """Delete the elements ``gone``: their definitions, and every place that refers to them."""
        ids = {id(element) for element in gone}
        for node in sorted(self.values, key=self.src.start):
            if any(id(value) in ids for value in self.values[node]):
                self.drop(node, ids)
        self.finish_drops()

    def drop(self, node: ast.AST, gone: set[int]) -> None:
        """Delete the place ``node`` refers to an element of ``gone`` at.

        Raises:
            EditError: Another element needs it there, or the file's own code uses it.
        """
        element = next(value for value in self.values[node] if id(value) in gone)
        what = self.inventory.text(element)
        if not self._by_itself(node):
            raise self.line_error(node, f"uses {what} in code of its own (a loop or a function)")
        parent = self.parents[node]
        started = self._started_by(node)
        if started is not None:
            self.src.delete_statement(started)
        elif isinstance(parent, ast.Expr):
            self.src.delete_statement(parent)
        elif isinstance(parent, (ast.Assign, ast.AnnAssign)):
            target = parent.targets[0] if isinstance(parent, ast.Assign) else parent.target
            owner = next(iter(self.values.get(target.value, ())), None) if isinstance(target, ast.Attribute) else None
            if owner is not None and id(owner) not in gone and not isinstance(owner, Object) \
                    and not self._may_lack(owner, target.attr):
                raise self.still_used(element, owner, target.attr)
            self.src.delete_statement(parent)
        elif isinstance(parent, (ast.Set, ast.List, ast.Tuple)):
            holder = self.parents[parent]
            if isinstance(holder, ast.Assign) and any(isinstance(target, (ast.Tuple, ast.List)) for target in holder.targets):
                raise self.line_error(node, f"builds {what} together with others")  # a, b = Task(...), Task(...)
            self.dropped.setdefault(id(parent), (parent, set()))[1].add(parent.elts.index(node))
        elif isinstance(parent, ast.Call) and isinstance(self.parents[parent], ast.Expr) and parent.args == [node]:
            self.src.delete_statement(self.parents[parent])
        else:
            call = parent if isinstance(parent, ast.Call) else self.parents.get(parent)
            user = next((value for value in self.values.get(call, ()) if self.built.get(id(value)) is call), None)
            if isinstance(parent, ast.keyword) and self._may_lack(user, parent.arg):
                arguments = sorted([*call.args, *call.keywords], key=self.src.start)
                self.src.remove_items(call, arguments, {arguments.index(parent)})
            elif user is None or id(user) not in gone:
                if user is None:
                    raise self.line_error(node, f"uses {what} in code of its own")
                raise self.still_used(element, user, parent.arg if isinstance(parent, ast.keyword) else "")

    def _may_lack(self, owner: Any, option: str) -> bool:
        """The model itself loses an element it holds as an optional argument (its collaboration); any other
        element that needs one is asked for another."""
        parameter = _parameters(type(owner)).get(option)
        return owner is self.model and parameter is not None and parameter.default is None

    def still_used(self, element: Any, user: Any, option: str) -> EditError:
        path = self.inventory.path_of(user)
        parameter, change = _parameters(type(user)).get(option), "change it"
        if parameter is not None:
            command = f"'besser model set-element {_shell(path)} {option}="
            change = f"unset it with {command}none'" if self._value_class(parameter) else \
                f"give it another with {command}...'{' (none unsets it)' if parameter.default is None else ''}"
        return EditError(f"{self.inventory.text(user)} uses {self.inventory.text(element)}"
                         f"{f' ({option})' if option else ''}: {change}, or remove it first")

    def finish_drops(self) -> None:
        """Take the dropped items out of their literals."""
        for literal, drop in self.dropped.values():
            statement = self.src.top_statement(literal)
            if self.src.is_deleted(literal):
                continue
            items = _items(literal)
            left = [item for index, item in enumerate(items) if index not in drop]
            call = self.parents[literal]
            if isinstance(call, ast.Call) and _callee(call) in _FEATURE_GROUPS.values() and len(left) < 2:
                self._shrink_group(call, left)
            elif not left and isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Attribute) \
                    and isinstance(next(iter(self.values.get(statement.targets[0].value, ())), None), Object):
                self.src.delete_statement(statement)  # the last link of an object
            else:
                self.src.remove_items(literal, items, drop)

    def _shrink_group(self, call: ast.Call, left: Sequence[ast.expr]) -> None:
        """A group of alternatives needs two: the one left is what every product has."""
        if not left and isinstance(self.parents[call], ast.Expr):
            self.src.delete_statement(self.parents[call])
            return
        if not left:
            raise self.line_error(call, "groups the features with code of its own")
        self.src.replace(self.src.end(call.func.value), self.src.end(call),
                         f".mandatory({self.src.segment(left[0])})")
        self.warnings.append(f"'{self.src.segment(left[0])}' is the one feature left of its group: it is mandatory now")

    # values

    def options(self, cls: type, words: Sequence[str], skip: Iterable[str] = (),
                current: Any = None) -> dict[str, "_Value"]:
        """The ``OPTION=VALUE`` words as arguments of ``cls``; ``resources.cpu=2`` gives those of a value of its own,
        some of them when the ``current`` element has that value already."""
        parameters = {name: parameter for name, parameter in _parameters(cls).items() if name not in skip}
        given: dict[str, Any] = {}
        for word in words:
            name, separator, text = word.partition("=")
            option, _, part = name.partition(".")
            nested = self._value_class(parameters[option]) if option in parameters else None
            problem = "write OPTION=VALUE" if not separator else \
                f"no option '{name}'" if option not in parameters or (part and nested is None) else \
                "given twice" if name in given or (part and isinstance(given.get(option), _Value)) else ""
            if problem:
                raise EditError(f"'{word}': {problem}; {_a(cls.__name__)} has the options "
                                f"{_listed(self._option_names(parameters))}")
            if part:
                given.setdefault(option, []).append(f"{part}={text}")
            elif nested is not None and text.lower() != "none":
                raise EditError(f"'{word}': write its parts, " + ", ".join(
                    f"{option}.{name}=VALUE" for name in _parameters(nested)))
            else:
                given[option] = self.value(text, parameters[option], name)
        return {name: self._nested(parameters[name], name, value, getattr(current, name, None) is not None)
                if isinstance(value, list) else value for name, value in given.items()}

    def _value_class(self, parameter: inspect.Parameter) -> type | None:
        """The class of a value an element holds alone and that has no name (``Resources``), or ``None``."""
        found = [type_ for type_ in _alternatives(parameter.annotation)
                 if type_ in self.inventory.classes and _identity(type_) is None]
        return found[0] if found else None

    def _option_names(self, parameters: dict[str, inspect.Parameter]) -> list[str]:
        names = []
        for name, parameter in parameters.items():
            nested = self._value_class(parameter)
            names += [f"{name}.{part}" for part in _parameters(nested)] if nested else [name]
        return names

    def _nested(self, parameter: inspect.Parameter, name: str, words: list[str], exists: bool) -> "_Value":
        cls = self._value_class(parameter)
        values = self.options(cls, words)
        return _Value("" if exists else self.call_code(cls, values, f"{name}."), parts=values)

    def value(self, text: str, parameter: inspect.Parameter, name: str) -> "_Value":
        """``text`` as the code of a value of the argument's type."""
        type_, items = parameter.annotation, _item_type(parameter.annotation)
        if text.lower() == "none" and parameter.default is not parameter.empty:
            return _Value(repr(parameter.default), none=True, plain=parameter.default)
        if items is not None:
            container, item_type = items
            if item_type is None and container is set:  # what goes in it is said by the method that adds one
                found = [self._element(item) for item in _split(text)]
            elif item_type is None:  # the values of a feature: numbers or texts
                found = [self._single(item, [int] if re.fullmatch(r"[-+]?\d+", item) else [float] if re.fullmatch(
                    r"[-+]?\d*\.\d+", item) else [str], name) for item in _split(text)]
            else:
                found = [self._single(item, _alternatives(item_type), name) for item in _split(text)]
            code = ", ".join(value.code for value in found)
            return _Value(f"[{code}]" if container is list else f"{{{code}}}" if found else "set()",
                          [ref for value in found for ref in value.refs], items=found)
        return self._element(text) if name in ("source", "target") else self._single(text, _alternatives(type_), name)

    def _element(self, text: str, cls: type = object) -> "_Value":
        element = self.inventory.find(text, cls, "element" if cls is object else cls.__name__)
        return _Value(self.reference(element), [element])

    def _single(self, text: str, types_: Sequence[Any], name: str) -> "_Value":
        """The code of one value: the first of ``types_`` that ``text`` can be, a text last."""
        problem = ""
        for type_ in sorted(types_, key=lambda type_: type_ in (str, None)):
            if type_ in (str, None):
                return _Value(_q(text), plain=text)
            if type_ is bool:
                if text.lower() in ("true", "false"):
                    return _Value(text.title(), plain=text.lower() == "true")
                problem = "true or false"
            elif type_ in (int, float):
                try:
                    number = type_(text)
                except ValueError:
                    number = math.nan
                if math.isfinite(number):
                    return _Value(repr(number), plain=number)
                problem = "a whole number" if type_ is int else "a number"
            elif inspect.isclass(type_) and issubclass(type_, enum.Enum):
                literal = next((member for member in type_ if text.lower() in (
                    member.name.lower(), f"{type_.__name__}.{member.name}".lower())), None)
                if literal is not None:
                    return _Value(f"{self.element_class(type_)}.{literal.name}", plain=literal)
                problem = f"one of {', '.join(member.name for member in type_)}"
            elif type_ is Multiplicity:
                low, high = parse_multiplicity(text)
                high_code = '"*"' if multiplicity_text(low, high).rstrip("]").endswith("*") else high
                return _Value(f"{self.class_name(STRUCTURAL_MODULE, Multiplicity)}({low}, {high_code})")
            elif type_ in self.inventory.classes:
                return self._element(text, type_)
            elif inspect.isclass(type_) and issubclass(type_, Model):
                held = next((model for model in self.loaded.models
                             if isinstance(model.model, type_) and text in model.names), None)
                if held is None:
                    problem = f"a {type_.__name__} of the file"
                else:
                    return _Value(self.reference(held.model), [held.model])
            else:
                raise EditError(f"{name}: a value of this kind is not given on the command line; write it in "
                                f"{self.path.name}")
        raise EditError(f"{name}={text}: write {problem}")

    def call_code(self, cls: type, values: dict[str, "_Value"], prefix: str = "") -> str:
        """The constructor call of ``cls`` with ``values``, its required arguments checked."""
        arguments, missing = [], []
        for name, parameter in _parameters(cls).items():
            if name in values:
                if not values[name].none or parameter.default is parameter.empty:
                    arguments.append(f"{name}={values[name].code}")
                continue
            if parameter.default is not parameter.empty:
                continue
            collection = _item_type(parameter.annotation)
            types_ = _alternatives(parameter.annotation)
            if collection and collection[1] in self.inventory.classes:  # filled by the next add-element
                arguments.append(f"{name}={'[]' if collection[0] is list else 'set()'}")
            elif types_ and all(inspect.isclass(type_) and issubclass(type_, Model) for type_ in types_):
                arguments.append(f"{name}=None")
            else:
                nested = self._value_class(parameter)
                missing += [f"{prefix}{name}.{part}" for part in _parameters(nested)] if nested else [prefix + name]
        if missing:
            raise EditError(f"{_a(cls.__name__)} needs {', '.join(f'{name}=VALUE' for name in missing)}")
        return f"{self.element_class(cls)}({', '.join(arguments)})"

    # after the change

    def edited(self, summary: str, added: Iterable[tuple] = (), removed: Iterable[tuple] = (),
               check: Callable[[Inventory], str | None] | None = None, detached: Iterable[Any] = ()) -> Edited:
        """The outcome of an operation that adds and removes the elements with these ``Inventory.key``: the
        reloaded model holds exactly that, and every other element. A variable that nothing referred to may be in
        the model now, and the ``detached`` elements may no longer be."""
        expected = Inventory(self.model, self.kind).content()
        expected.update(added)
        expected.subtract(removed)
        expected = +expected
        free = {Inventory.key(part) for element in [*self.inventory.loose, *detached]
                for part in self.inventory.subtree(element)}

        def held(model: Any) -> str | None:
            after = Inventory(model, self.kind)
            content = after.content()
            differs = [key for key in [*(expected - content), *(content - expected)] if key not in free]
            if differs:
                return f"it would also change {', '.join(filter(None, map(_key_text, differs[:3])))}"
            return check(after) if check is not None else None

        text = self.finish()
        try:
            namespace = load_python_text(self.path, text)[1]
        except ModelLoadError as exc:
            if isinstance(exc.__cause__, (ValueError, TypeError)):  # a rule of the metamodel's own classes
                raise EditError(f"the metamodel refuses it: {exc.__cause__}") from exc
            raise
        if self.kind == "quantum":
            _check_qubits(self, namespace[self.model_var])
        return Edited(text, summary, held, self.warnings)


@dataclass
class _Value:
    """A value given on the command line: its code, and the elements the code refers to."""

    code: str
    refs: list[Any] = field(default_factory=list)
    # Unset: the argument is left out, and ``code`` and ``plain`` are its default.
    none: bool = False
    # The value itself when it is a plain one, to check the reloaded model has it.
    plain: Any = None
    # The options of a value with parts (``resources.cpu``).
    parts: dict[str, "_Value"] = field(default_factory=dict)
    # The values of a set or a list.
    items: "list[_Value] | None" = None

    def is_in(self, value: Any) -> bool:
        """Whether ``value``, read from the reloaded model, is this one."""
        if self.parts:
            return value is not None and all(part.is_in(getattr(value, name))
                                             for name, part in self.parts.items() if hasattr(value, name))
        if self.items is not None:
            left = list(value or ())
            for item in self.items:
                match = next((index for index, other in enumerate(left) if item.is_in(other)), None)
                if match is None:
                    return False
                left.pop(match)
            return not left
        if self.refs:
            return type(value) is type(self.refs[0]) and _name(value) == _name(self.refs[0])
        return self.none or self.plain is None or value == self.plain


ELEMENT_EDITORS: dict[str, type[ElementEditor]] = {
    kind: type(f"{kind.title().replace('_', '')}Editor", (ElementEditor,), {"kind": kind}) for kind in ELEMENT_KINDS}


def _split(text: str) -> list[str]:
    """``a,b`` or ``["a, b", "c"]`` -> its items."""
    text = text.strip()
    if text[:1] in ("[", "{") and text[-1:] in ("]", "}"):
        try:
            return [str(item) for item in ast.literal_eval(text)]
        except (ValueError, SyntaxError):
            text = text[1:-1]
    return [item.strip() for item in text.split(",") if item.strip()]


def _spelled(var: str, name: str | None) -> tuple[str, Callable[[str], str]] | None:
    """How the variable ``var`` spells ``name``: what is before it, and the spelling."""
    text = re.sub(r"\W+", "_", name or "").strip("_")
    for spell in (_snake, str.lower, str) if text else ():
        prefix = var.removesuffix(spell(text))
        if prefix != var and (not prefix or prefix.endswith("_")):
            return prefix, spell
    return None


def _shell(text: str) -> str:
    """``text`` as one word of a command line, in double quotes when it needs them."""
    return text if re.fullmatch(r"[\w.:/-]+", text) else _q(text)


def _listed(names: Sequence[str]) -> str:
    return ", ".join(names) or "none"


def _key_text(key: tuple) -> str:
    cls, name, ends = key
    return f"{cls} {name or ':'.join(map(str, ends))}".strip()


def _check_qubits(editor: ElementEditor, changed: QuantumCircuit) -> None:
    """Refuse a circuit whose operations would act on other qubits than before, or on none: they are numbered
    across the registers, and ``QuantumCircuit`` checks nothing."""
    def bits(circuit: QuantumCircuit, quantum: bool) -> tuple[dict[int, tuple[str, int]], dict[int, str]]:
        registers = circuit.qregs if quantum else circuit.cregs
        positions = dict(enumerate((register.name, bit) for register in registers for bit in range(register.size)))
        used = {}
        for operation in circuit.operations:
            numbers = [*operation.target_qubits, *operation.control_qubits, *getattr(operation, "input_qubits", [])] \
                if quantum else [getattr(operation, "output_bit", None)]
            used.update({number: type(operation).__name__ for number in numbers if number is not None})
        return positions, used

    for quantum, noun in ((True, "qubit"), (False, "classical bit")):
        (positions, used), (positions_before, used_before) = bits(changed, quantum), bits(editor.model, quantum)
        if len(positions) == len(positions_before) and [bit for _, bit in positions.values()] == [
                bit for _, bit in positions_before.values()]:
            positions_before = positions  # a register has another name, at most
        if not positions and not positions_before:
            continue  # a circuit without classical registers measures into bits it does not declare
        for number, operation in sorted(used.items()):
            if number not in positions and (number in positions_before or number not in used_before):
                raise EditError(f"{operation} would act on {noun} {number}, and the circuit has "
                                f"{f'{noun}s 0 to {len(positions) - 1}' if positions else 'none'}")
            if number in positions and number in used_before and positions_before.get(number, positions[number]) \
                    != positions[number]:
                raise EditError(f"{operation} acts on {noun} {number}, which would be another one: the {noun}s are "
                                "numbered across the registers. Change the operations first")
    before = _circuit_problems(editor.model)
    problem = next((problem for problem in _circuit_problems(changed) if problem not in before), None)
    if problem:
        raise EditError(problem)


def _circuit_problems(circuit: QuantumCircuit) -> list[str]:
    """What no generator can write of a circuit, whatever its registers."""
    found = [f"the register '{register.name}' needs a size of 1 or more" for register in [*circuit.qregs, *circuit.cregs]
             if register.size < 1]
    for operation in circuit.operations:
        cls, targets, controls = type(operation).__name__, operation.target_qubits, operation.control_qubits
        shared = set(targets) & set(controls)
        if shared:
            found.append(f"{cls} would have qubit {min(shared)} as target and control")
        if len(set(targets)) < len(targets) or len(set(controls)) < len(controls):
            found.append(f"{cls} would act on a qubit twice (targets {targets}, controls {controls})")
        if len(operation.control_states) != len(controls):
            found.append(f"{cls} would have {len(operation.control_states)} control_states for {len(controls)} "
                         "control_qubits")
    return found


# ── the operations ───────────────────────────────────────────────────────────


def _class_named(editor: ElementEditor, class_name: str) -> type:
    """The metamodel class ``add-element`` makes one of."""
    kind, classes = editor.kind, _classes(editor.kind)
    cls = classes.get(class_name)
    root = dict(MODEL_KINDS)[kind]
    if cls is not None and _is_edge(cls):
        raise EditError(f"{_a(class_name)} is made with 'besser model connect FROM TO --as {class_name}'")
    if cls is None or _is_abstract(cls) or (issubclass(cls, root) and kind != "nn"):
        slots = [slot for owner in editor.inventory.elements for slot in editor.inventory.slots(owner)]
        known = sorted(name for name, value in classes.items() if not _is_edge(value) and not _is_abstract(value)
                       and any(issubclass(value, slot.cls) for slot in slots))
        what = "is the model" if cls is not None and issubclass(cls, root) else \
            "is abstract" if cls is not None else f"is not a class of a {kind} model"
        raise EditError(f"{class_name} {what}; it takes {_listed(known)} ('besser schema {kind}' describes them)")
    return cls


def _owner_for(editor: ElementEditor, cls: type, within: str | None, role: str | None) -> tuple[Any, _Slot] | None:
    """The element that holds a new ``cls``, and where; ``None`` for one that is only referred to (an application
    of a deployment model)."""
    inventory = editor.inventory

    def slots(owner: Any) -> list[_Slot]:
        return [slot for slot in inventory.slots(owner) if issubclass(cls, slot.cls) and role in (None, slot.attribute)]

    if within is not None:
        owner = inventory.find(within)
        accepted = slots(owner)
        if not accepted:
            held = [f"{slot.attribute} ({slot.cls.__name__})" for slot in inventory.slots(owner)]
            raise EditError(f"{inventory.text(owner)} takes no {cls.__name__}"
                            f"{f' as {role}' if role else ''}; it holds: {_listed(held)}")
        found = [(owner, slot) for slot in accepted]
    else:
        found = []
        depths = {id(element): len(inventory.ancestors(element)) for element in inventory.elements}
        for owner in sorted(inventory.elements, key=lambda element: depths[id(element)]):
            if type(owner).__name__ in _GROUPS or owner in inventory.loose or (
                    found and depths[id(owner)] > depths[id(found[0][0])]):
                continue
            found += [(owner, slot) for slot in slots(owner)
                      if slot.many or slot.adder or owner is inventory.model]
        if not found:
            if _identity(cls) is None or role is not None:
                raise EditError(f"nothing in {inventory.model.name} holds {_a(cls.__name__)}"
                                f"{f' as {role}' if role else ''} by itself: it is set as an option of the element it "
                                f"belongs to ('besser schema {editor.kind}' shows which)")
            return None
    owners = list({id(owner): owner for owner, _ in found}.values())
    if len(owners) > 1:
        raise EditError(f"several elements can hold {_a(cls.__name__)}: name one with --in "
                        f"({_listed([_shell(inventory.path_of(owner)) for owner in owners])})")
    free = [(owner, slot) for owner, slot in found if slot.many or getattr(owner, slot.attribute) is None]
    if not free:
        owner, slot = found[0]
        taken = getattr(owner, slot.attribute)
        raise EditError(f"{inventory.text(owner)} has its {slot.attribute} already: change it with 'besser model "
                        f"set-element {_shell(inventory.path_of(taken))} OPTION=VALUE'")
    if len(free) > 1:
        raise EditError(f"say with --as what it is to {inventory.text(free[0][0])}: "
                        f"{' or '.join(slot.attribute for _, slot in free)}")
    return free[0]


def add_element(editor: ElementEditor, class_name: str, words: Sequence[str], within: str | None = None,
                role: str | None = None, before: str | None = None) -> Edited:
    """Create an element of a class of the metamodel, where the model (or the element ``within``) holds it."""
    if editor.kind == "object":
        return _add_object(editor, class_name, words, within or role or before)
    inventory = editor.inventory
    cls = _class_named(editor, class_name)
    identity = _identity(cls)
    name = words[0] if words and "=" not in words[0] else None
    if identity and not (name or "").strip():
        raise EditError(f"{_a(class_name)} needs a name: add-element {class_name} NAME OPTION=VALUE")
    if name is not None and not identity:
        raise EditError(f"'{name}': {_a(class_name)} has no name; write OPTION=VALUE")
    if editor.kind == "feature":
        return _add_features(editor, cls, words, within, role, before)
    new, values = _new_element(editor, cls, name, words[1:] if name is not None else words)
    held_by = _owner_for(editor, cls, within, role)
    described = f"{class_name} '{name}'" if name else class_name
    if held_by is None:
        editor.write(new, ())
        return editor.edited(f"added {described} (in the model once an element refers to it)")
    owner, slot = held_by
    places = [editor.place(owner, slot, inventory.find(before) if before else None)]
    if type(owner).__name__ in _GROUPS:  # held by the element around the group too
        around = [(holder, other) for holder in inventory.ancestors(owner) if type(holder).__name__ not in _GROUPS
                  for other in inventory.slots(holder) if other.many and issubclass(cls, other.cls)]
        places = [*(editor.place(*holder) for holder in around[:1]), *places]
    needs_var = bool(name) and (editor.kind in _EDGES or any(
        other.adder and other.many for other in inventory.slots(_blank(cls))))
    editor.write(new, places, needs_var)
    where = f" as {slot.attribute}" if not slot.many else ""
    return editor.edited(f"added {described} to {inventory.text(owner)}{where}"
                         f"{f' before {inventory.path_of(inventory.find(before))}' if before else ''}",
                         [(class_name, name, ())] if name or slot.many else [],
                         check=_has_values((class_name, name, ()), values))


def _new_element(editor: ElementEditor, cls: type, name: str | None,
                 options: Sequence[str]) -> tuple[_New, dict[str, _Value]]:
    """The element to write, of a name no other of its class has, and the values it is built with."""
    identity = _identity(cls)
    if name and any(type(element) is cls and _name(element) == name for element in editor.inventory.elements):
        raise EditError(f"{cls.__name__} '{name}' exists already; rename or remove it first")
    values = editor.options(cls, options, skip=(identity,) if identity else ())
    if name is not None:
        values[identity] = _Value(_q(name))
    if "label" in _parameters(cls) and "value" not in _parameters(cls):  # what the editor shows of a graph's node
        values.setdefault("label", _Value(_q(name or "")))
    refs = [ref for value in _flat(values) for ref in value.refs]
    return _New(cls, name, editor.call_code(cls, values), refs), values


def _blank(cls: type) -> Any:
    """An instance to ask what the class holds, when it can be built from a name alone."""
    try:
        return cls("x")
    except (TypeError, ValueError):
        return None


def _flat(values: dict[str, _Value]) -> list[_Value]:
    return [part for value in values.values() for part in (value, *_flat(value.parts))]


def set_element(editor: ElementEditor, path: str, options: Sequence[str]) -> Edited:
    """Change the arguments an element is built with, in place."""
    inventory = editor.inventory
    element = inventory.find(path)
    cls = type(element)
    if isinstance(element, Object):
        return _set_object(editor, element, options)
    if isinstance(element, Link):
        raise EditError("a link has no options: remove it and connect the objects again")
    identity = _identity(cls)
    named = _ends(element) is None or identity == "id"
    if named and any(word.partition("=")[0] == identity for word in options):
        raise EditError(f"'{_name(element)}' is renamed with 'besser model rename {_shell(path)} NEW'")
    call = editor.constructor(element)
    values = editor.options(cls, options, skip=(identity,) if named else (), current=element)
    replaced = [getattr(element, name) for name, value in values.items() if value.none or value.refs]
    if editor.kind == "feature":
        _check_occurrences(element, values)
    for name, value in values.items():
        slot = next((slot for slot in inventory.slots(element) if slot.attribute == name), None)
        if slot is not None and slot.many:
            _set_collection(editor, element, call, slot, value)
        elif value.parts and getattr(element, name, None) is not None:
            part = getattr(element, name)
            part_call = editor.constructor(part)
            for part_name, part_value in value.parts.items():
                _set_argument(editor, part, part_call, part_name, part_value)
        else:
            _set_argument(editor, element, call, name, value)

    before = Inventory(editor.model, editor.kind)
    key = inventory.key(element)
    ends = tuple(_name(values[end].refs[0]) if end in values else name
                 for end, name in zip(("source", "target"), key[2]))
    changed_name = values["name"].plain if not named and "name" in values else key[1]
    new_key = (key[0], changed_name or None, ends)
    counted = key in before.content()
    if id(element) not in before.holders:  # a variable that nothing in the model refers to yet
        check = None
    else:
        same = [other for other in before.elements if before.key(other) == key]
        place = next(index for index, other in enumerate(same) if other is element) if key == new_key else None
        check = _has_values(new_key, values, place)
    return editor.edited(f"{inventory.text(element)}: {', '.join(options)}", [new_key] if counted else (),
                         [key] if counted else (), check,
                         [old for old in replaced if id(old) in inventory.holders and not _ends(element)])


def _has_values(key: tuple, values: dict[str, _Value], place: int | None = None) -> Callable[[Inventory], str | None]:
    """The check that the element with ``key`` (the one at ``place`` when several have it) has the ``values``."""
    def check(after: Inventory) -> str | None:
        found = [element for element in after.elements if after.key(element) == key]
        found = found[place:place + 1] if place is not None else found
        wrong = [[name for name, value in values.items() if hasattr(element, name)
                  and not value.is_in(getattr(element, name))] for element in found]
        return None if [] in wrong else f"{', '.join(wrong[0] if wrong else values)} is not what was asked"

    return check


def _set_argument(editor: ElementEditor, element: Any, call: ast.Call, name: str, value: _Value) -> None:
    """Make the constructor argument ``name`` of ``element`` the value: where the file last gives it."""
    statements = editor.settings(element, name)
    if statements and not editor._by_itself(statements[-1].value):
        raise editor.line_error(statements[-1], f"sets {name} with code of its own")
    for node in editor.values:
        attribute = editor.parents.get(node)
        if isinstance(attribute, ast.Attribute) and attribute.attr == name and isinstance(
                attribute.ctx, ast.Load) and editor._gave(node, element) and editor._started_by(node) is not None:
            raise editor.line_error(node, f"changes {name} of {editor.inventory.text(element)} in place")
    editor.require_defined(value.refs, statements[-1] if statements else editor.src.top_statement(call))
    old = statements[-1].value if statements else argument(call, type(element).__init__, name)
    if old is None:
        if not value.none:
            editor.add_argument(call, f"{name}={value.code}")
    elif value.none and not statements and old not in call.args:
        arguments = sorted([*call.args, *call.keywords], key=editor.src.start)
        index = next(index for index, argument in enumerate(arguments) if getattr(argument, "value", None) is old)
        editor.src.remove_items(call, arguments, {index})
    else:
        text = value.code
        if isinstance(old, ast.Constant) and isinstance(old.value, str) and isinstance(value.plain, str):
            text = _string_code(editor.src.segment(old), old.value, value.plain)
        editor.src.replace(editor.src.start(old), editor.src.end(old), text)


def _set_collection(editor: ElementEditor, element: Any, call: ast.Call, slot: _Slot, value: _Value) -> None:
    """Make the elements the slot refers to those of ``value``, as the file writes them."""
    held = editor.inventory.held(element, slot)
    for ref in value.refs:
        if not isinstance(ref, slot.cls):
            raise EditError(f"{slot.attribute}: {editor.inventory.text(ref)} is not {_a(slot.cls.__name__)}")
    gone = [other for other in held if not any(other is ref for ref in value.refs)]
    new = [ref for ref in value.refs if not any(ref is other for other in held)]
    alone = next((other for other in gone if len(editor.inventory.holders[id(other)]) < 2), None)
    if alone is not None:
        raise EditError(f"{editor.inventory.text(alone)} would be in no element any more: remove it with "
                        f"'besser model remove {_shell(editor.inventory.path_of(alone))}'")
    additions = editor._additions(element, [slot])
    literal = editor._literal_of(element, slot)
    if additions and literal is None:
        for addition in additions:
            if addition.args and any(editor._gave(addition.args[0], other) for other in gone):
                editor.drop(addition.args[0], {id(other) for other in gone})
        for ref in new:
            after = max([editor._statement_of(additions[-1]), editor.src.assignment(editor.reference(ref))],
                        key=lambda statement: statement.lineno)
            editor.src.insert_after(after, f"{editor.reference(element)}.{slot.adder}({editor.reference(ref)})\n")
        return
    if literal is None:
        _set_argument(editor, element, call, slot.attribute, value)
        return
    editor._refuse_shared(element, literal)
    editor.require_defined(new, editor.src.top_statement(literal))
    items = _items(literal)
    kept = [item for item in items if not any(editor._gave(item, other) for other in gone)]
    if gone and new:
        editor.src.rewrite_items(literal, items, [*map(editor.src.segment, kept), *map(editor.reference, new)])
    elif gone:
        editor.src.remove_items(literal, items, {index for index, item in enumerate(items) if item not in kept})
    elif new:
        editor.add_to_literal(literal, ", ".join(map(editor.reference, new)))


def connect(editor: ElementEditor, source: str, target: str, options: Sequence[str] = (),
            role: str | None = None) -> Edited:
    """Add an edge between two elements: a flow, a dependency, a path, a link of objects, a parent of a feature."""
    inventory = editor.inventory
    first, second = inventory.find(source), inventory.find(target)
    if editor.kind == "object":
        return _connect_objects(editor, first, second, options, role)
    if editor.kind == "feature":
        return _connect_features(editor, first, second, options, role)
    if editor.kind not in _EDGES:
        raise EditError(f"{_a(editor.kind)} model has no edges: " + {
            "nn": "the data goes through the layers in their order (add-element --before), or as name_module_input and "
                  "input_var say (set-element)",
            "quantum": "a gate acts on the qubits of its options (set-element)",
            "deployment": "an element refers to another by an option, e.g. set-element SERVICE application=NAME",
        }[editor.kind])
    cls = _edge_class(editor, first, second, role)
    values = editor.options(cls, options, skip=("source", "target"))
    label = values["label" if "label" in _parameters(cls) else "name"].plain if options and (
        "label" in values or "name" in values) else None
    for edge in inventory.edges():
        ends = _ends(edge)
        if type(edge) is cls and ends[0] is first and ends[1] is second and (
                getattr(edge, "label", None) or _name(edge) if cls.__name__ == "KGEdge" else _name(edge)) == (
                label or (_name(edge) if cls.__name__ == "KGEdge" and label is None else None)):
            raise EditError(f"{inventory.text(edge)} connects them already")
    taken = {_name(edge) for edge in inventory.edges()} if _identity(cls) == "id" else set()
    if "id" in values and values["id"].plain in taken:
        raise EditError(f"{cls.__name__} '{values['id'].plain}' exists already; rename or remove it first")
    if _identity(cls) == "id" and "id" not in values:
        base = "_".join(re.sub(r"\W+", "_", part) for part in (source, label or "to", target))
        number = 1
        while (edge_id := base if number == 1 else f"{base}_{number}") in taken:
            number += 1
        values["id"] = _Value(_q(edge_id), plain=edge_id)
    owner, slot = _edge_owner(editor, cls, first, second)
    code = _edge_code(editor, cls, first, second, values, inventory.held(owner, slot))
    name = values[_identity(cls)].plain if _identity(cls) in values else None
    base = "_to_".join(_snake(re.sub(r"\W+", "_", _name(end) or type(end).__name__).strip("_")) for end in (first, second))
    refs = [first, second, *(ref for value in _flat(values) for ref in value.refs)]
    editor.write(_New(cls, name, code, refs, base), [editor.place(owner, slot)])
    key = (cls.__name__, name or None, (_name(first), _name(second)))
    return editor.edited(f"connected {source} to {target} ({cls.__name__}{f' {name}' if name else ''})",
                         [key], check=_has_values(key, values))


def _edge_class(editor: ElementEditor, source: Any, target: Any, role: str | None) -> type:
    """The class of the edge from ``source`` to ``target``: ``--as``, or the one their classes ask for."""
    classes = _classes(editor.kind)
    edges = {name: cls for name, cls in classes.items() if _is_edge(cls) and not _is_abstract(cls)}
    if role is not None:
        found = next((cls for name, cls in edges.items() if name.lower() == role.lower()), None)
        if found is None:
            raise EditError(f"--as {role}: an edge of a {editor.kind} model is one of {', '.join(edges)}")
        return found
    names = next((names for first, second, names in _EDGES[editor.kind]
                  if isinstance(source, classes[first]) and isinstance(target, classes[second])), ())
    if names == ("SequenceFlow",) and _process_of(editor, source) is not _process_of(editor, target):
        names = ("MessageFlow",)  # between two pools
    if len(names) != 1:
        raise EditError(f"say with --as what connects {_a(type(source).__name__)} to {_a(type(target).__name__)}: "
                        f"{' or '.join(names or edges)}")
    return edges[names[0]]


def _process_of(editor: ElementEditor, element: Any) -> Any:
    return next((owner for owner in editor.inventory.ancestors(element) if type(owner).__name__ == "Process"), None)


def _edge_owner(editor: ElementEditor, cls: type, source: Any, target: Any) -> tuple[Any, _Slot]:
    """The element that holds an edge between the two: the nearest around them that takes one."""
    inventory = editor.inventory
    around = [*inventory.ancestors(source), *inventory.ancestors(target), *inventory.elements]
    for owner in around:
        for slot in inventory.slots(owner):
            if slot.many and issubclass(cls, slot.cls):
                return owner, slot
    raise EditError(f"nothing in {inventory.model.name} holds {_a(cls.__name__)}"
                    + ("; it goes between the pools of a collaboration: add-element Collaboration NAME first"
                       if cls.__name__ == "MessageFlow" else ""))


def _edge_code(editor: ElementEditor, cls: type, source: Any, target: Any, values: dict[str, _Value],
               siblings: Sequence[Any]) -> str:
    """The constructor call of an edge, its ends by position when the file writes them so."""
    ends = {"source": _Value(editor.reference(source)), "target": _Value(editor.reference(target))}
    code = editor.call_code(cls, {**ends, **values})
    built = [editor.built.get(id(edge)) for edge in siblings]
    if built and built[-1] is not None and len(built[-1].args) >= 2:
        code = code.replace(f"(source={ends['source'].code}, target={ends['target'].code}",
                            f"({ends['source'].code}, {ends['target'].code}", 1)
    return code


def rename(editor: ElementEditor, path: str, new_name: str) -> Edited:
    """Rename an element, its variable and what refers to it by name."""
    inventory = editor.inventory
    element = inventory.find(path)
    cls, old, identity = type(element), _name(element), _identity(type(element))
    if isinstance(element, Link):
        raise EditError("a link is named after its objects: rename them")
    if element is not editor.model and identity is None and not isinstance(element, Object):
        raise EditError(f"{_a(cls.__name__)} has no name; set-element changes its options")
    if not new_name.strip():
        raise EditError(f"{_a(cls.__name__)} needs a name")
    if any(type(other) is cls and _name(other) == new_name for other in inventory.elements if other is not element):
        raise EditError(f"{cls.__name__} '{new_name}' exists already")
    if isinstance(element, Object):
        text = _object_calls(editor, element)[0].args[0]
    else:
        call = editor.constructor(element)
        text = argument(call, cls.__init__, identity or "name")
    if text is None:
        editor.add_argument(call, f"{identity or 'name'}={_q(new_name)}")
    elif isinstance(text, ast.Constant) and isinstance(text.value, str):
        editor.src.replace(editor.src.start(text), editor.src.end(text),
                           _string_code(editor.src.segment(text), text.value, new_name))
    else:
        raise editor.line_error(text, f"computes the name of {inventory.text(element)}")
    if old:
        _rename_references(editor, element, old, new_name)
        _follow_with_variable(editor, element, old, new_name)
    removed, added = [], []
    for other in Inventory(editor.model, editor.kind).counted():
        ends = tuple(new_name if end is element else _name(end) for end in _ends(other) or ())
        if other is element or any(end is element for end in _ends(other) or ()):
            removed.append(inventory.key(other))
            name = new_name if other is element else _link_name(*ends) if isinstance(other, Link) else _name(other)
            added.append((type(other).__name__, name, ends))
    return editor.edited(f"renamed {cls.__name__} '{old or path}' to '{new_name}'", added, removed)


def _rename_references(editor: ElementEditor, element: Any, old: str, new: str) -> None:
    """What names the element in a text follows: a layer's input module, the ids of a graph's axioms."""
    for other in editor.inventory.elements:
        names = set(getattr(type(other), "NODE_REF_FIELDS", ())) if editor.kind == "kg" else set(_NAME_REFERENCES)
        names &= set(_parameters(type(other)))
        used = [name for name in names if getattr(other, name, None) == old or (
            isinstance(getattr(other, name, None), list) and old in getattr(other, name))]
        for name in used:
            value = argument(editor.constructor(other), type(other).__init__, name)
            for node in (_items(value) or [value]) if value is not None else ():
                if isinstance(node, ast.Constant) and node.value == old:
                    editor.src.replace(editor.src.start(node), editor.src.end(node),
                                       _string_code(editor.src.segment(node), old, new))
    if editor.kind == "kg" and getattr(element, "label", None) == old:
        value = argument(editor.constructor(element), type(element).__init__, "label")
        if isinstance(value, ast.Constant):
            editor.src.replace(editor.src.start(value), editor.src.end(value),
                               _string_code(editor.src.segment(value), old, new))


def _follow_with_variable(editor: ElementEditor, element: Any, old: str, new: str) -> None:
    """Rename the variable that spells the element's name, when it is only ever this element."""
    var = editor.var_of(element)
    spelled = _spelled(var, old) if var else None
    if spelled is None:
        return
    text = re.sub(r"\W+", "_", new).strip("_")
    new_var = spelled[0] + spelled[1](text)
    bindings = [node for node in _references(editor, {var}) if isinstance(node.ctx, ast.Store)]
    if text and new_var.isidentifier() and not keyword.iskeyword(new_var) and new_var not in editor.namespace \
            and not hasattr(builtins, new_var) and len(bindings) == 1:
        _rename_variable(editor, var, new_var)


def remove(editor: ElementEditor, path: str) -> Edited:
    """Remove an element, what only it holds, and the edges at any of them."""
    inventory = editor.inventory
    element = inventory.find(path)
    if element is editor.model:
        raise EditError(f"'{path}' is the model itself; remove what it holds, or the file")
    if isinstance(element, Link):
        return _disconnect_objects(editor, element)
    if isinstance(element, Feature) and element is editor.model.root_feature:
        raise EditError(f"'{path}' is the root of the feature model: rename it, or remove what is below it")
    _refuse_packaged(editor, element)
    editor.source_call(element)
    gone = inventory.subtree(element)
    while True:
        ids = {id(other) for other in gone}
        edges = [edge for edge in inventory.edges() if id(edge) not in ids and any(id(end) in ids for end in _ends(edge))]
        gone += edges
        if not edges:
            break
    removed = list(gone)
    text = inventory.text(element)
    also = [other for other in removed if other is not element and (_name(other) or _ends(other))]
    editor.delete([other for other in gone if not isinstance(other, Link)])
    before = Inventory(editor.model, editor.kind)
    held = before.content()
    counted = [before.key(other) for other in removed if held[before.key(other)] and id(other) in before.holders
               or isinstance(other, Link)]
    described = f" and {', '.join(map(inventory.text, also[:5]))}{f' and {len(also) - 5} more' if len(also) > 5 else ''}" \
        if also else ""
    referred = [other for owner in gone for slot in inventory.slots(owner) if slot.refers
                for other in inventory.held(owner, slot)]
    return editor.edited(f"removed {text}{described}", removed=counted, detached=referred)


def _refuse_packaged(editor: ElementEditor, element: Any) -> None:
    """Refuse to remove a component that an artifact of the file's deployment model packages (by its id)."""
    component_id = (getattr(element, "layout", None) or {}).get("id") if editor.kind == "component" else None
    for loaded in editor.loaded.of_kind("uml_deployment") if component_id else ():
        for artifact in loaded.model.all_artifacts():
            if component_id in artifact.manifests:
                raise EditError(f"the artifact '{artifact.name}' of {loaded.name} packages it: change that first with "
                                f"'besser model set-element {_shell(artifact.name)} manifests=...'")


# ── objects and their links ──────────────────────────────────────────────────


def _domain_class(editor: ElementEditor, name: str) -> Class:
    classes = {cls.name: cls for model in editor.loaded.of_kind("domain") for cls in model.model.get_classes()}
    if name not in classes:
        raise EditError(f"'{name}' is not a class of the domain model (it has: {_listed(sorted(classes))}); an object "
                        "is an instance of one: add-element CLASS NAME ATTRIBUTE=VALUE")
    if classes[name].is_abstract:
        raise EditError(f"{name} is abstract: an object is an instance of a class that specializes it")
    return classes[name]


def _object_values(editor: ElementEditor, cls: Class, words: Sequence[str]) -> tuple[dict[str, _Value], list[tuple]]:
    """``title=Dune library=city`` -> the values of attributes, and the (end, objects) of links."""
    attributes = {attribute.name: attribute for attribute in cls.attributes | cls.inherited_attributes()}
    ends = {end.name: end for end in cls.all_association_ends()}
    values: dict[str, _Value] = {}
    links: list[tuple] = []
    for word in words:
        name, separator, text = word.partition("=")
        if separator and (name in values or any(end.name == name for end, _ in links)):
            raise EditError(f"'{word}': given twice")
        if separator and name in attributes:
            values[name] = _attribute_value(editor, attributes[name], text)
        elif separator and name in ends:
            links.append((ends[name], [editor.inventory.find(item, Object, "object") for item in _split(text)]))
        else:
            problem = f"no attribute '{name}'" if separator else "write ATTRIBUTE=VALUE"
            raise EditError(f"'{word}': {problem}; "
                            f"{_a(cls.name)} has the attributes "
                            f"{_listed(sorted(attributes))} and the links {_listed(sorted(ends))}")
    return values, links


def _attribute_value(editor: ElementEditor, attribute: Any, text: str) -> _Value:
    """The code of an object's value for ``attribute``, of the attribute's type."""
    type_, name = attribute.type, attribute.name
    if text.lower() == "none":
        return _Value("None", none=True)
    if isinstance(type_, Enumeration):
        literals = sorted(literal.name for literal in type_.literals)
        if text not in literals:
            raise EditError(f"{name}={text}: write one of {', '.join(literals)}")
        return _Value(f"{editor.reference(type_)}.{text}", [type_])
    plain = {"int": int, "float": float, "bool": bool, "str": str, "any": str}.get(type_.name)
    if plain is not None:
        value = editor._single(text, [plain], name)
        refuse_misfit(name, value.plain, size_of(attribute))
        return value
    if type_.name in ("date", "datetime", "time"):
        try:
            value = getattr(datetime, type_.name).fromisoformat(text)
        except ValueError:
            example = {"date": "2026-01-31", "datetime": "2026-01-31T09:30", "time": "09:30"}[type_.name]
            raise EditError(f"{name}={text}: write a {type_.name}, e.g. {example}") from None
        if editor.namespace.get("datetime") is not datetime:
            raise EditError(f"{name}: a {type_.name} is written with the datetime module; add 'import datetime' to "
                            f"{editor.path.name}")
        return _Value(repr(value), plain=value)
    raise EditError(f"{name}: a value of type {type_.name} is not given on the command line; write it in "
                    f"{editor.path.name}")


def _object_calls(editor: ElementEditor, element: Object) -> tuple[ast.Call, ast.Call | None, ast.Call]:
    """The parts of ``book("dune").attributes(...).build()``: the call of the class, of ``attributes``, of ``build``."""
    build = editor.constructor(element)
    parts = [build]
    while isinstance(parts[-1].func, ast.Attribute) and isinstance(parts[-1].func.value, ast.Call):
        parts.append(parts[-1].func.value)
    start = parts[-1]
    if _callee(build) != "build" or not start.args or not isinstance(editor.namespace.get(_callee(start)), Class):
        raise editor.line_error(build, f"builds {editor.inventory.text(element)} its own way, not as "
                                       "CLASS(\"NAME\").attributes(...).build()")
    return start, next((part for part in parts if _callee(part) == "attributes"), None), build


def _add_object(editor: ElementEditor, class_name: str, words: Sequence[str], placed: str | None) -> Edited:
    if placed:
        raise EditError("an object goes in the object model: --in, --as and --before are for other kinds of model")
    cls = _domain_class(editor, class_name)
    if not words or "=" in words[0] or not words[0].strip():
        raise EditError(f"an object needs a name: add-element {class_name} NAME ATTRIBUTE=VALUE")
    name = words[0]
    if editor.inventory.matches(name, Object):
        raise EditError(f"object '{name}' exists already; rename or remove it first")
    values, links = _object_values(editor, cls, words[1:])
    arguments = ", ".join(f"{key}={value.code}" for key, value in values.items() if not value.none)
    code = f"{editor.reference(cls)}({_q(name)}){f'.attributes({arguments})' if arguments else ''}.build()"
    slot = next(slot for slot in editor.inventory.slots(editor.model) if slot.cls is Object)
    refs = [cls, *(ref for value in values.values() for ref in value.refs)]
    var = editor.write(_New(Object, name, code, refs), [editor.place(editor.model, slot)], need_var=True)
    added = [("Object", name, ())]
    for end, others in links:
        for other in others:
            source, target = _write_link(editor, (name, var, None), (_name(other), editor.reference(other), other), end)
            added.append(("Link", _link_name(source, target), (source, target)))
    return editor.edited(f"added {class_name} '{name}'" + "".join(
        f", {end.name}: {', '.join(map(_name, others))}" for end, others in links), added)


def _set_object(editor: ElementEditor, element: Object, options: Sequence[str]) -> Edited:
    values, links = _object_values(editor, element.classifier, options)
    if links:
        raise EditError(f"{links[0][0].name} is a link: connect and remove change links")
    if any(value.none for value in values.values()) and any(editor.settings(element, name) for name in values):
        raise editor.line_error(editor.settings(element, next(iter(values)))[0], "sets it in a statement")
    start, attributes, _ = _object_calls(editor, element)
    written = {keyword_.arg: keyword_ for keyword_ in attributes.keywords} if attributes else {}
    new = []
    for name, value in values.items():
        statements = editor.settings(element, name)
        old = statements[-1].value if statements else written[name].value if name in written else None
        if value.none:
            continue
        if old is None:
            new.append(f"{name}={value.code}")
        else:
            editor.src.replace(editor.src.start(old), editor.src.end(old), value.code)
    dropped = {index for index, keyword_ in enumerate(attributes.keywords if attributes else ())
               if keyword_.arg in values and values[keyword_.arg].none}
    if attributes is not None and dropped and len(dropped) == len(attributes.keywords):
        arguments = f"({', '.join(new)})"
        editor.src.replace(editor.src.end(attributes.func.value), editor.src.end(attributes),
                           f".attributes{arguments}" if new else "")
    else:
        if dropped:
            editor.src.remove_items(attributes, attributes.keywords, dropped)
        if new and attributes is not None:
            editor.add_argument(attributes, ", ".join(new))
        elif new:
            editor.src.replace(editor.src.end(start), editor.src.end(start), f".attributes({', '.join(new)})")

    def check(after: Inventory) -> str | None:
        now = {slot.attribute.name: slot.value.value for slot in after.find(_name(element), Object).slots}
        wrong = [name for name, value in values.items()
                 if (name in now if value.none else value.plain is not None and now.get(name) != value.plain)]
        return f"{', '.join(wrong)} of {_name(element)} did not change" if wrong else None

    return editor.edited(f"{editor.inventory.text(element)}: {', '.join(options)}", check=check)


def _connect_objects(editor: ElementEditor, source: Object, target: Object, options: Sequence[str],
                     role: str | None) -> Edited:
    if options:
        raise EditError("a link has no options; --as names the association end when several fit")
    conforming = {target.classifier, *target.classifier.all_parents()}
    ends = [end for end in source.classifier.all_association_ends()
            if end.type in conforming and role in (None, end.name, end.owner.name)]
    if len(ends) != 1:
        known = [f"{end.name} ({end.type.name})" for end in source.classifier.all_association_ends()]
        raise EditError(f"say with --as which link: {' or '.join(end.name for end in ends)}" if ends else
                        f"no association leads from {source.classifier.name} to {target.classifier.name}"
                        f"{f' as {role}' if role else ''} (it has: {_listed(known)})")
    if any(end.object is target and end.association_end is ends[0] for link in source.links
           for end in link.connections):
        raise EditError(f"'{_name(source)}' and '{_name(target)}' are linked already")
    names = _write_link(editor, (_name(source), editor.reference(source), source),
                        (_name(target), editor.reference(target), target), ends[0])
    return editor.edited(f"linked {_name(source)} to {_name(target)} ({ends[0].name})",
                         [("Link", _link_name(*names), names)])


def _link_name(source: str, target: str) -> str:
    return re.sub(r"[\s-]", "_", f"{source}_to_{target}")


def _write_link(editor: ElementEditor, source: tuple, target: tuple, end: Any) -> tuple[str, str]:
    """Write a link of ``source`` to ``target`` (each a name, a variable and the object, ``None`` for a new one),
    ``target`` being the ``end``. Returns the names of its two objects, in the order the model has them.

    Assigning an end replaces the links made there before: a link goes into the assignment of the end that the
    file has, on either side, and a new assignment is only for an object without a link there.
    """
    opposite = next(other for other in end.owner.ends if other is not end)
    sides = ((source, target, end), (target, source, opposite))
    for (name, _, holder), (other_name, var, _), role in sides:
        statements = editor.settings(holder, role.name) if holder is not None else []
        if not statements or role.multiplicity.max <= 1:
            continue
        value = statements[-1].value
        literal = editor._literal(value)
        if not editor._by_itself(value) or (literal is None and not isinstance(value, ast.Name)):
            raise editor.line_error(value, f"links '{name}' with code of its own")
        if literal is not None:
            editor.add_to_literal(literal, var)
        else:
            editor.src.replace(editor.src.start(value), editor.src.end(value),
                               f"{{{editor.src.segment(value)}, {var}}}")
        return name, other_name
    for (name, own_var, holder), (other_name, var, other), role in sides:
        if holder is not None and any(link_end.association_end is role for link in holder.links
                                      for link_end in link.connections if link_end.object is not holder):
            if role.multiplicity.max <= 1:
                raise EditError(f"'{name}' has its {role.name} already: remove that link first")
            continue
        objects = [editor.src.assignment(editor.reference(item)) for item in editor.model.objects]
        links = [statement for statement in editor.src.tree.body if isinstance(statement, ast.Assign)
                 and isinstance(statement.targets[0], ast.Attribute)
                 and isinstance(next(iter(editor.values.get(statement.targets[0].value, ())), None), Object)]
        editor.src.insert_after(max([*objects, *links], key=lambda statement: statement.lineno),
                                f"{own_var}.{role.name} = {var if role.multiplicity.max <= 1 else f'{{{var}}}'}\n")
        return name, other_name
    raise EditError(f"'{source[0]}' and '{target[0]}' are linked to others in code of their own; edit "
                    f"{editor.path.name} by hand")


def _disconnect_objects(editor: ElementEditor, link: Link) -> Edited:
    (first, second) = link.connections
    for holder, other in ((first, second), (second, first)):
        for statement in editor.settings(holder.object, other.association_end.name):
            literal = editor._literal(statement.value)
            nodes = [node for node in (_items(literal) if literal is not None else [statement.value])
                     if editor._gave(node, other.object)]
            if nodes:
                editor.drop(nodes[0], {id(other.object)})
                editor.finish_drops()
                return editor.edited(f"removed the link of {_name(first.object)} to {_name(second.object)}",
                                     removed=[Inventory.key(link)])
    raise EditError(f"cannot find where '{_name(first.object)}' is linked to '{_name(second.object)}' in "
                    f"{editor.path.name}; edit it by hand")


# ── the tree of a feature model ──────────────────────────────────────────────

# What a child is to its parent -> the method that says so.
_FEATURE_GROUPS = {"or": "or_", "alternative": "alternative"}
_FEATURE_CHILDREN = ("mandatory", "optional", *_FEATURE_GROUPS)


def _add_features(editor: ElementEditor, cls: type, words: Sequence[str], within: str | None, role: str | None,
                  before: str | None) -> Edited:
    if cls is not Feature or before or within is None:
        raise EditError("add-element Feature NAME --in PARENT [--as mandatory|optional|or|alternative]: a feature "
                        "model is a tree of features, whose children have no order")
    names = list(itertools.takewhile(lambda word: "=" not in word, words))
    twice = next((name for name in names if names.count(name) > 1), None)
    if twice is not None:
        raise EditError(f"'{twice}': given twice")
    parent, role = editor.inventory.find(within, Feature, "feature"), role or "optional"
    new = [_new_element(editor, cls, name, words[len(names):])[0] for name in names]
    variables = [editor.variable_for(feature) for feature in new]
    _add_children(editor, parent, names, variables, role, "".join(
        f"{var} = {feature.code}\n" for var, feature in zip(variables, new)))
    return editor.edited(f"added Feature {_quoted(names)} to '{_name(parent)}' ({role})",
                         [("Feature", name, ()) for name in names])


def _add_children(editor: ElementEditor, parent: Feature, names: Sequence[str], variables: Sequence[str], role: str,
                  definitions: str = "", children: Sequence[Feature] = ()) -> None:
    """Make the features called ``names``, in the file ``variables``, children of ``parent``: new ones, with their
    ``definitions``, or the ``children`` the file has. Those of a group join the one of its kind; two or more start
    one."""
    if role not in _FEATURE_CHILDREN:
        raise EditError(f"--as {role}: a child is {', '.join(_FEATURE_CHILDREN[:-1])} or {_FEATURE_CHILDREN[-1]}")
    if len(variables) > 1 and role not in _FEATURE_GROUPS:
        raise EditError(f"several features at once are a group, --as or or --as alternative; add each {role} one alone")
    groups = [node for node in editor.values if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and role in _FEATURE_GROUPS and node.func.attr == _FEATURE_GROUPS[role]
              and editor._gave(node.func.value, parent)]
    owner = editor.reference(parent)
    if groups:
        literal = editor._literal(groups[0].args[0]) if len(groups) == 1 and groups[0].args else None
        if literal is None or not editor._by_itself(groups[0]):
            raise EditError(f"'{_name(parent)}' has {'several groups' if len(groups) > 1 else 'a group'} of '{role}' "
                            f"children{'' if len(groups) > 1 else ' in code of its own'}: add to "
                            f"{owner}.{_FEATURE_GROUPS[role]}([...]) in {editor.path.name}")
        statement = editor.src.top_statement(literal)
        editor.require_defined(children, statement)
        editor.add_to_literal(literal, ", ".join(variables))
        if definitions:
            editor._define(_New(Feature, None, ""), definitions, [], statement)
        return
    if role in _FEATURE_GROUPS and len(variables) < 2:
        owner, name = _shell(_name(parent)), _shell(names[0])
        raise EditError(f"'{_name(parent)}' has no '{role}' group yet, and one starts with two features or more: name "
                        "them all, " + (f"connect {owner} {name} OTHER --as {role}" if children else
                                        f"add-element Feature {name} OTHER --in {owner} --as {role}"))
    after = [*editor._statements_on(parent), *(editor.src.assignment(var) for var in variables if children)]
    last = max(after, key=lambda statement: statement.lineno)
    siblings = [editor.src.assignment(name) for element in editor.inventory.elements
                if isinstance(element, Feature) and (name := editor.var_of(element))]
    above = max((statement for statement in siblings if statement.lineno <= last.lineno),
                key=lambda statement: statement.lineno, default=last)
    if definitions and above is not last:
        editor.src.insert_after(above, definitions)
        definitions = ""
    given = (f"{_FEATURE_GROUPS[role]}([{', '.join(variables)}])" if role in _FEATURE_GROUPS
             else f"{role}({variables[0]})")
    editor.src.insert_after(last, f"{definitions}{owner}.{given}\n")


def _connect_features(editor: ElementEditor, parent: Feature, child: Feature, others: Sequence[str],
                      role: str | None) -> Edited:
    """Move ``child`` under ``parent``, or change what it is to it; with the ``others``, as one group."""
    if any("=" in other for other in others):
        raise EditError("a parent and its child have no options: --as says mandatory, optional, or, alternative")
    children = [child, *(editor.inventory.find(other, Feature, "feature") for other in others)]
    role = role or "optional"
    for index, moved in enumerate(children):
        if any(moved is other for other in children[:index]):
            raise EditError(f"'{_name(moved)}': given twice")
        if moved is editor.model.root_feature or parent in editor.inventory.subtree(moved):
            raise EditError(f"'{_name(moved)}' is above '{_name(parent)}' in the tree")
        if any(group.kind == role and any(item is moved for item in group.features) for group in parent.children_groups):
            raise EditError(f"'{_name(moved)}' is {_a(role)} child of '{_name(parent)}' already")
    ids = {id(moved) for moved in children}
    for node in list(editor.values):
        above = editor.parents.get(node)
        call = editor.parents.get(above) if isinstance(above, ast.List) else above
        if any(id(value) in ids for value in editor.values[node]) and isinstance(call, ast.Call) and _callee(call) in (
                "mandatory", "optional", *_FEATURE_GROUPS.values()) and node is not call.func:
            editor.drop(node, ids)
    editor.finish_drops()
    names = [moved.name for moved in children]
    _add_children(editor, parent, names, [editor.reference(moved) for moved in children], role, children=children)

    def check(after: Inventory) -> str | None:
        kinds = [group.kind for group in after.find(_name(parent), Feature).children_groups
                 if any(item.name in names for item in group.features)]
        return None if kinds == [role] else f"{_quoted(names)} not {role}"

    made = f"{_a(role)} child" if len(names) == 1 else f"the '{role}' children"
    return editor.edited(f"made {_quoted(names)} {made} of '{_name(parent)}'", check=check)


def _quoted(names: Sequence[str]) -> str:
    return ", ".join(f"'{name}'" for name in names)


def _check_occurrences(element: Any, values: dict[str, _Value]) -> None:
    if isinstance(element, Feature) and ("min" in values or "max" in values):
        low = values["min"].plain if "min" in values else element.min
        high = values["max"].plain if "max" in values else element.max
        if low is None or high is None or not 1 <= low <= high:
            raise EditError(f"min={low} max={high}: a feature is there 1 time or more, and max is not below min")


# Operation name -> what it does, the arguments it takes (for help and batch lines) and its function.
ELEMENT_OPERATIONS: dict[str, tuple[str, Callable[..., Edited]]] = {
    "add-element": (f"add an element to a model of kind {', '.join(ELEMENT_KINDS)}: CLASS [NAME] [OPTION=VALUE...] "
                    "[--in ELEMENT] [--as ROLE] [--before ELEMENT] ('besser schema KIND' lists the classes; a new group of "
                    "features takes two names or more, with --as or or --as alternative)",
                    add_element),
    "set-element": ("change options of an element of such a model in place: ELEMENT OPTION=VALUE...", set_element),
    "connect": ("add an edge to such a model (flow, link, dependency, child feature): FROM TO [OPTION=VALUE...] "
                "[--as KIND] (a new group of features: PARENT CHILD CHILD... --as or)", connect),
}
# The operations other kinds of model have too.
SHARED_ELEMENT_OPERATIONS: dict[str, Callable[..., Edited]] = {"rename": rename, "remove": remove}
