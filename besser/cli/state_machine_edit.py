"""``besser model`` on a state machine: its states, the functions they run, its events and its transitions.

It edits the ``.py`` file as ``besser.cli.model_edit`` does (found with ``ast``, only the characters of the
change written), on files written another way: a domain model is sets of constructor calls, a state machine is
built by statements, in an order that matters.

- A definition is a top-level statement that calls the machine (``paid = machine.new_state("paid")``): a new one
  goes after the last of its kind, so what it uses is defined before it.
- What a state does is the statements that start at its variable: ``paid.set_body(...)``, and one transition
  each (``paid.when_event(parcel_sent).go_to(shipped)``), in the order of ``state.transitions``.
- The machine does not hold its events: an event is the ``Event`` its transitions name, with a variable
  (``besser new``, ``besser convert``) or written in the transition.

What the file builds with its own code (a loop, a helper function) is refused with the line to edit by hand.

A conversational agent is a state machine: ``besser.cli.agent_edit`` edits one with a subclass of
``StateMachineEditor``.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import keyword
import re
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.state_machine import Condition, Event, State, StateMachine
from besser.cli.agent_text import action_text, trigger_text
from besser.cli.model_edit import (
    EditError,
    Edited,
    ModelEditor,
    _callee,
    _name_argument,
    _q,
    _references,
    _rename_variable,
    _renamed_variable,
    _snake,
    _string_code,
    _Text,
    _top_level_names,
    with_line_breaks,
)

STATE_MACHINE_MODULE = "besser.BUML.metamodel.state_machine"

# Kind of element -> the model's list of them, and the calls that create one.
Kinds = Mapping[str, tuple[str, tuple[str, ...]]]
# The events are those of the transitions (``_elements``): the machine has no list of them.
_KINDS: Kinds = {"state": ("states", ("new_state",)), "event": ("", ("Event",))}
# What a removed statement may leave without a use, and is then removed with it.
_HELPER_CALLS = ("Body", "CustomCodeAction", "Condition", "Event", "RAGVectorStore", "RAGTextSplitter")


class StateMachineEditor(ModelEditor):
    """One operation on the state machine of a ``.py`` model file's text."""

    kind = "state_machine"
    # What messages call the model, and the class the file creates it with.
    noun = "state machine"
    model_class = "StateMachine"
    kinds: Kinds = _KINDS
    # The kinds whose elements cannot have a name of one another.
    sharing_names: tuple[str, ...] = ()
    # What the triggers of its transitions are called, and the options that give one.
    waits_for = "an event or a condition"
    trigger_options = "--event, --condition"
    # The order a file defines the elements in: the first of its kind goes after the kinds before it.
    definition_order: tuple[str, ...] = ("state",)

    def __init__(self, *args: Any, **kwargs: Any):
        # The names the deleted statements defined: free again for what replaces them.
        self._released: set[str] = set()
        super().__init__(*args, **kwargs)

    # what an agent does otherwise

    def refuse_model_name(self, name: str) -> None:
        if not name.isidentifier():
            raise EditError(f"'{name}' cannot name a state machine: use letters, digits and _")

    def refuse_name(self, kind: str, name: str) -> None:
        """Refuse a ``name`` no element of the kind can have."""
        if not name.isidentifier() or keyword.iskeyword(name):
            raise EditError(f"'{name}' cannot name {_a(kind)}: use letters, digits and _, not a word of Python")
        if kind == "event" and name in {code.name for state in self.model.states for code in (
                state.body, state.fallback_body, *itertools.chain(*(t.conditions for t in state.transitions)))
                if code is not None}:
            raise EditError(f"'{name}' is a function the machine runs: give the event another name")

    def renamed(self, kind: str, element: Any, new_name: str) -> None:
        """Rename what is named after a renamed element, or names it, elsewhere in the file. The function a
        state runs keeps its name, and its body with it: the editor finds the function by the body's name."""

    def going_with(self, kind: str, element: Any) -> list[ast.stmt]:
        """The statements to delete with a removed element, besides those that use its variable."""
        return []

    # names

    def free_name(self, base: str) -> str:
        if base in self._released:
            self._released.discard(base)
            return base
        return super().free_name(base)

    def machine_name(self, name: str) -> str:
        """``name`` of the state machine metamodel, imported if the file does not have it."""
        return self._metamodel(STATE_MACHINE_MODULE, name)

    def describe(self, element: Any) -> str:
        return f"'{element.name}'"

    # elements

    def elements(self, kind: str) -> list[Any]:
        return _elements(self.model, self.kinds, kind)

    def named(self, path: str, among: Iterable[str] | None = None) -> list[tuple[str, Any]]:
        return _elements_named(self.model, self.kinds, path, among)

    def find(self, path: str, among: Sequence[str] = ()) -> tuple[str, Any]:
        """The kind and the element ``path`` names, ``among`` some kinds: its name, or ``kind.name`` when two
        kinds share it."""
        found = self.named(path, among or None)
        if len(found) == 1:
            return found[0]
        if found:
            raise EditError(f"'{path}' is {' and '.join(_a(kind) for kind, _ in found)}: "
                            f"write {' or '.join(f'{kind}.{path}' for kind, _ in found)}")
        if len(among) == 1:
            known = ", ".join(element.name for element in self.elements(among[0])) or "none"
            raise EditError(f"no {among[0]} '{path}' in {self.noun} {self.model.name} (it has: {known})")
        raise EditError(f"no '{path}' in {self.noun} {self.model.name} ('besser info' lists what it holds)")

    def refuse_taken(self, kind: str, name: str, renamed: str | None = None) -> None:
        """Refuse a name an element of the kind cannot have, or one has; ``renamed``: the element that gets it, which
        may keep its name in other capitals."""
        self.refuse_name(kind, name)
        for other in self.sharing_names if kind in self.sharing_names else (kind,):
            held = next((element.name for element in self.elements(other)
                         if element.name.casefold() == name.casefold()
                         and (other != kind or name == renamed or element.name != renamed)), None)
            if held is not None:
                raise EditError(f"{_a(other)} '{held}' exists already" + (
                    f"; {' and '.join(map(_a, self.sharing_names))} cannot have the same name" if other != kind else ""))

    def event_var(self, name: str) -> str | None:
        """The variable of the event ``name``: of one that the machine's transitions name, else of any in the file."""
        events = [transition.event for state in self.model.states for transition in state.transitions]
        events += [value for value in self.namespace.values() if type(value) is Event]
        return next((var for event in events if event is not None and event.name == name
                     and (var := self.var_of(event)) is not None), None)

    # code of the file's own

    def own_code(self, calls: Iterable[str], known: Iterable[ast.AST] = ()) -> str:
        """Where the file makes ``calls``, but for the ``known`` ones, for a message: ``line 12 of model.py``."""
        names, skipped = set(calls), {id(node) for node in known}
        lines = [node.lineno for node in ast.walk(self.src.tree)
                 if _callee(node) in names and id(node) not in skipped and not self._on_another_machine(node)]
        return f"line {min(lines)} of {self.path.name}" if lines else self.path.name

    def made_by_code(self, kind: str, element: Any) -> EditError:
        where = self.own_code(self.kinds[kind][1], [call for _, call, _ in self._creations(kind)])
        return EditError(f"{where} makes the {kind} '{element.name}' with code of its own; edit it by hand")

    # statements

    def definition(self, kind: str, element: Any) -> tuple[ast.stmt, ast.Call]:
        """The top-level statement that creates ``element``, and the call in it that does."""
        found = [(statement, call) for statement, call, name in self._creations(kind) if name == element.name]
        if len(found) != 1:
            raise self.made_by_code(kind, element)
        return found[0]

    def _creations(self, kind: str) -> Iterable[tuple[ast.stmt, ast.Call, str]]:
        """The statements of the file that create an element of ``kind`` of this model, with its name."""
        for statement in self.src.tree.body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr)):
                continue
            for node in ast.walk(statement):
                if _callee(node) not in self.kinds[kind][1]:
                    continue
                if self._on_another_machine(node):
                    continue
                name = _name_argument(node)
                if name is not None:
                    yield statement, node, name.value

    def _on_another_machine(self, call: ast.Call) -> bool:
        """Whether ``call`` is a method call on the variable of another machine of the file."""
        receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
        machine = self.namespace.get(receiver.id) if isinstance(receiver, ast.Name) else None
        return isinstance(machine, StateMachine) and machine is not self.model

    def require_var(self, kind: str, element: Any) -> str:
        var = self.var_of(element)
        if var is None:
            line = next((statement.lineno for statement, _, name in self._creations(kind) if name == element.name), None)
            if line is None:
                raise self.made_by_code(kind, element)
            raise EditError(f"line {line} of {self.path.name}: the {kind} '{element.name}' has no variable to refer to "
                            "it by; give it one")
        return var

    def statements_on(self, var: str) -> list[ast.stmt]:
        """The top-level statements that start at ``var``: ``var.f(...)``, ``var.f(...).g(...)``, ``var.x = ...``."""
        return [statement for statement in self.src.tree.body if _root(statement) == var]

    def transitions(self, state: Any) -> list[tuple[ast.stmt, Any]]:
        """Each transition of ``state`` with the statement that makes it."""
        var = self.require_var("state", state)
        own = [statement for statement in self.statements_on(var)
               if isinstance(statement, ast.Expr) and _callee(statement.value) == "go_to"]
        if len(own) != len(state.transitions):
            where = self.own_code(("go_to",), self._plain_calls())
            raise EditError(f"{where} makes transitions of '{state.name}' with code of its own; edit them by hand")
        return list(zip(own, state.transitions))

    def _plain_calls(self) -> list[ast.expr]:
        """The calls of the top-level statements on the variable of a state, which these operations can edit."""
        return [statement.value for statement in self.src.tree.body if isinstance(statement, ast.Expr)
                and isinstance(self.namespace.get(root := _root(statement) or ""), State)
                and self.src.assignment(root) is not None]

    def state_vars(self) -> set[str]:
        return {var for state in self.model.states if (var := self.var_of(state)) is not None}

    def insert_after_all(self, statements: Iterable[ast.stmt | None], code: str) -> None:
        """Insert the lines ``code`` after the last of ``statements``."""
        last = max((statement for statement in statements if statement is not None),
                   key=lambda statement: statement.lineno, default=None)
        if last is None:
            raise EditError(f"cannot find where the {self.noun} {self.model.name} is written in {self.path.name}; "
                            "edit it by hand")
        self.src.insert_after(last, code)

    def define(self, kind: str, code: str) -> None:
        """Insert the definition ``code`` after the last one of its kind, or of the kinds written before it."""
        same = [statement for statement, _, _ in self._creations(kind)]
        if same:
            self.insert_after_all(same, code)
            return
        before = [statement for other in self.definition_order[:self.definition_order.index(kind)]
                  for statement, _, _ in self._creations(other)]
        self.insert_after_all([self.src.assignment(self.model_var), *before], f"\n{code}")

    # removing

    def delete_with_helpers(self, statements: Iterable[ast.stmt]) -> list[str]:
        """Delete ``statements`` and what only they used: a body, the function it runs, a condition.

        Returns the functions, events and conditions deleted, in words.
        """
        deleted = list({id(statement): statement for statement in statements}.values())
        parts = self._helpers_of(deleted)
        while True:
            gone = {id(statement) for statement in [*deleted, *itertools.chain(*parts.values())]}
            used = {name for name in parts if any(
                id(statement) not in gone for statement in self._statements_naming(name))}
            if not used:
                break
            parts = {name: own for name, own in parts.items() if name not in used}
        every = {id(statement): statement for statement in [*deleted, *itertools.chain(*parts.values())]}
        for statement in every.values():
            self.src.delete_statement(statement)
        self._released |= set(parts)
        words = []
        for statement in every.values():
            call = getattr(statement, "value", None)
            if isinstance(statement, ast.FunctionDef):
                words.append(f"function {statement.name}()")
            elif _callee(call) == "Event" or _callee(call) == "Condition" and _constructor_keyword(call, "source"):
                name = _name_argument(call)
                words.append(_callee(call).lower() + (f" '{name.value}'" if name is not None else ""))
        return words

    def _helpers_of(self, statements: Sequence[ast.stmt]) -> dict[str, list[ast.stmt]]:
        """Helper variables and functions ``statements`` name, directly or not -> the statements that build each."""
        parts: dict[str, list[ast.stmt]] = {}
        pending = list(statements)
        while pending:
            for node in _top_level_names(pending.pop()):
                if node.id in parts:
                    continue
                bindings = [statement for statement in self.src.tree.body if _binds(statement, node.id)]
                if bindings and all(isinstance(statement, ast.FunctionDef)
                                    or _callee(getattr(statement, "value", None)) in _HELPER_CALLS
                                    for statement in bindings):
                    parts[node.id] = [*bindings, *self.statements_on(node.id)]
                    pending += parts[node.id]
        return parts

    def _statements_naming(self, name: str) -> list[ast.stmt]:
        return [self.src.top_statement(node) for node in _references(self, {name})]

    def set_heading(self, state: Any, name: str | None) -> None:
        """Rename (None: delete) the ``# <state> state`` line ``besser convert`` writes over a state's statements."""
        match = re.search(rf"^# {re.escape(state.name)} state\n", self.src.text, re.MULTILINE)
        if match:
            self.src.replace(match.start(), match.end(), f"# {name} state\n" if name else "")

    # arguments

    def set_argument(self, call: ast.Call, name: str, code: str, method: Callable) -> None:
        """Make the argument ``name`` of ``call`` (of ``method``) the value ``code``."""
        value = self.argument(call, name, method)
        if value is not None:
            self.src.replace(self.src.start(value), self.src.end(value), code)
            return
        if "\n" in code:  # add_item indents the lines of an item, which would change those of a text
            code = _q(ast.literal_eval(code))
        arguments = sorted([*call.args, *call.keywords], key=self.src.start)
        self.src.add_item(arguments, self.src.end(call) - 1, f"{name}={code}")

    def argument(self, call: ast.Call, name: str, method: Callable) -> ast.expr | None:
        """The value ``call`` gives the argument ``name`` of ``method``, by name or by position."""
        keyword_ = _constructor_keyword(call, name)
        if keyword_ is not None:
            return keyword_.value
        position = list(inspect.signature(method).parameters).index(name) - 1  # without self
        return call.args[position] if position < len(call.args) else None


def _constructor_keyword(call: ast.Call, name: str) -> ast.keyword | None:
    return next((keyword_ for keyword_ in call.keywords if keyword_.arg == name), None)


def _root(statement: ast.stmt) -> str | None:
    """The variable a statement on an object starts at: ``idle`` of ``idle.when_intent_matched(x).go_to(y)``."""
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        node = statement.targets[0]
    elif isinstance(statement, ast.AnnAssign):
        node = statement.target
    elif isinstance(statement, ast.Expr):
        node = statement.value
    else:
        return None
    if isinstance(node, ast.Name):
        return None  # the variable's own definition
    while isinstance(node, (ast.Call, ast.Attribute)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _binds(statement: ast.stmt, name: str) -> bool:
    if isinstance(statement, ast.FunctionDef):
        return statement.name == name
    targets = statement.targets if isinstance(statement, ast.Assign) else \
        [statement.target] if isinstance(statement, ast.AnnAssign) else []
    return any(isinstance(target, ast.Name) and target.id == name for target in targets)


def _a(kind: str) -> str:
    return f"a{'n' if kind[0] in 'aeio' else ''} {kind}"


def _elements(model: StateMachine, kinds: Kinds, kind: str) -> list[Any]:
    if kind == "event":  # held by the transitions; two of the same name are one event
        return list({transition.event.name: transition.event for state in model.states
                     for transition in state.transitions if transition.event is not None}.values())
    return getattr(model, kinds[kind][0])


def _elements_named(model: StateMachine, kinds: Kinds, path: str,
                    among: Iterable[str] | None = None) -> list[tuple[str, Any]]:
    """The elements of ``model`` that ``path`` names, ``among`` some kinds: ``name``, or ``kind.name``."""
    def named(name: str, of: Iterable[str]) -> list[tuple[str, Any]]:
        return [(kind, element) for kind in of for element in _elements(model, kinds, kind) if element.name == name]

    among = kinds if among is None else among
    prefix, _, rest = path.partition(".")
    return named(path, among) or (named(rest, [prefix]) if prefix in among and rest else [])


def names_element(model: StateMachine, path: str, kinds: Kinds = _KINDS) -> bool:
    """Whether ``path`` names ``model`` or something it holds, as ``rename`` and ``remove`` take it."""
    return path == model.name or bool(_elements_named(model, kinds, path))


def unreached(model: StateMachine, reached: list[Any], trigger: str) -> list[str]:
    """The states to lead a transition to so that every state can be reached from those in ``reached``, a problem
    each: not the states that can be reached from one of them."""
    def follow(states: list[Any]) -> list[Any]:
        for state in states:  # grows as it is read
            states += [transition.dest for transition in state.transitions if transition.dest not in states]
        return states

    reached = follow(reached)
    entered = [transition.dest for state in model.states for transition in state.transitions]
    problems = []
    # The one that leads to the most states first: of a cycle nothing leads to, one state is enough.
    for state in sorted(model.states, key=lambda state: -len(follow([state]))):
        if state not in reached:
            problems.append((f"state '{state.name}' cannot be reached from the initial state" if state in entered
                             else f"no transition leads to state '{state.name}'")
                            + f": besser model add-transition FROM {state.name} {trigger}")
            reached = follow([*reached, state])
    return problems


def loose_ends(model: StateMachine) -> list[str]:
    """What keeps a part of the machine from ever running: no initial state, or a state nothing leads to."""
    initial = model.initial_state()
    if initial is None:
        return [f"state machine {model.name} has no initial state: besser model "
                + ("set-initial STATE" if model.states else "add-state NAME (the first state is the initial one)")]
    return unreached(model, [initial], "--event EVENT")


# ── code given on the command line ───────────────────────────────────────────


def _function(code: str, what: str, takes: Sequence[str] = ()) -> tuple[ast.FunctionDef, str]:
    """The one function ``code`` defines, with the parameters it ``takes`` if given, and its text with the body on
    lines of its own.

    A line of a batch holds no line break: there ``\\n`` in the code stands for one.
    """
    text = code.strip("\n").rstrip()
    text = with_line_breaks(text)
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise EditError(f"{what}: not Python code: line {exc.lineno}: {exc.msg}") from exc
    body = tree.body
    functions = [statement for statement in body if isinstance(statement, ast.FunctionDef)]
    if len(functions) != 1 or len(body) != 1:
        raise EditError(f"{what}: write one function (def name({', '.join(takes) or '...'}): ...), "
                        "with the imports it needs inside it")
    parameters = [argument.arg for argument in ast.iter_child_nodes(functions[0].args) if isinstance(argument, ast.arg)]
    if takes and parameters != list(takes):
        raise EditError(f"{what}: the function takes " + (f"one parameter, '{takes[0]}'" if len(takes) == 1 else
                                                          f"the parameters {', '.join(takes)}"))
    return functions[0], ast.unparse(tree) if functions[0].body[0].lineno == functions[0].lineno else text


def _define_function(editor: StateMachineEditor, code: str, what: str,
                     takes: Sequence[str] = ("session",)) -> tuple[str, str]:
    """The text of the function ``code`` as the file gets it, and its name there."""
    function, text = _function(code, what, takes)
    if any(isinstance(node, ast.Name) and node.id == "Session" for node in ast.walk(function.args)):
        editor.machine_name("Session")
    # An event and a function of one name are one variable in the file besser convert writes.
    editor.reserved.update(event.name for event in editor.elements("event"))
    name = editor.free_name(function.name)
    if name != function.name:
        new = _Text(text)
        for node in _top_level_names(new.tree):  # where it calls itself
            if node.id == function.name:
                new.replace(new.start(node), new.end(node), name)
        text = re.sub(rf"^def\s+{function.name}\b", f"def {name}", new.result(), count=1, flags=re.MULTILINE)
    return f"\n\n{text}\n\n\n", name


def _call_code(callee: str, arguments: Sequence[tuple[str, str]]) -> str:
    return f"{callee}({', '.join(f'{name}={code}' for name, code in arguments)})"


# ── the operations ───────────────────────────────────────────────────────────


def add_model(editor: StateMachineEditor, var: str, code: str) -> None:
    """Write the new model ``code``, held by the variable ``var``: at the end of the file, or before its project,
    which lists it."""
    project = next((value for value in editor.namespace.values() if isinstance(value, Project)), None)
    if project is None:
        text = editor.src.text
        end = len(text)
        editor.src.replace(end, end, ("" if text.endswith("\n") or not text else "\n") + f"\n{code}")
        return
    # only the models it lists are read
    statement = editor.src.assignment(editor.var_of(project) or "")
    models = _constructor_keyword(statement.value, "models") if _callee(getattr(statement, "value", None)) else None
    if models is None or not isinstance(models.value, (ast.List, ast.Set)):
        raise EditError(f"cannot find the models of the project in {editor.path.name}; add the {editor.noun} by hand")
    editor.src.insert_before(statement, code, separate=True)
    editor.add_to_literal(models.value, var)


def add_state_machine(editor: StateMachineEditor, name: str) -> Edited:
    """Add a state machine to a file that has none; the first state added is its initial one."""
    if editor.model is not None:
        raise EditError(f"{editor.path.name} has a state machine already ({editor.model.name})")
    editor.refuse_model_name(name)
    var = editor.free_name(_snake(name))
    add_model(editor, var, f"# The state machine {name}: its states, events and transitions\n"
                           f"{var} = {editor.machine_name('StateMachine')}(name={_q(name)})\n")

    def check(machine: StateMachine) -> str | None:
        return None if machine.name == name else f"the file has no state machine {name}"

    return Edited(editor.finish(), f"added state machine {name}", check)


# states


def state_arguments(editor: StateMachineEditor, name: str) -> list[tuple[str, str]]:
    """The first arguments of a new state: the first state of a machine is its initial one."""
    editor.refuse_taken("state", name)
    return [("name", _q(name)), *([] if editor.model.states else [("initial", "True")])]


def has_state(name: str) -> Callable[[StateMachine], str | None]:
    return lambda machine: None if any(state.name == name for state in machine.states) else f"no state {name}"


def add_state(editor: StateMachineEditor, name: str, final: bool = False, code: str | None = None) -> Edited:
    arguments = state_arguments(editor, name)
    if editor.model.states and not any(editor._creations("state")):  # it would go before them, as the first state
        raise editor.made_by_code("state", editor.model.states[0])
    summary = f"added state '{name}'" + (" (the initial one)" if len(arguments) > 1 else "")
    if final:
        arguments.append(("final", "True"))
        summary += ", a final one"
    # besser convert calls the variable of a state <name>_state
    variables = editor.state_vars()
    suffixed = bool(variables) and all(var.endswith("_state") for var in variables)
    var = editor.free_name(_snake(name) + ("_state" if suffixed else ""))
    editor.define("state", f"{var} = {_call_code(f'{editor.model_var}.new_state', arguments)}\n")
    if code is not None:
        body, function = _function_body(editor, var, code, fallback=False)
        place_body(editor, var, body)
        summary += f" running {function}()"
    return Edited(editor.finish(), summary, has_state(name))


def set_initial(editor: StateMachineEditor, state_name: str) -> Edited:
    """Make a state the initial one: a machine takes the first state created as its initial one, so the
    statement that creates it moves before the others."""
    _, state = editor.find(state_name, ("state",))
    if state.initial:
        raise EditError(f"'{state_name}' is the initial state already")
    statement, call = editor.definition("state", state)
    given = _initial_argument(call, state)
    for other in editor.model.states:
        if other.initial:
            _, other_call = editor.definition("state", other)
            keyword_ = _initial_argument(other_call, other)
            arguments = sorted([*other_call.args, *other_call.keywords], key=editor.src.start)
            editor.src.remove_items(other_call, arguments, {arguments.index(keyword_)})
    first = min((editor.definition("state", other)[0] for other in editor.model.states), key=lambda s: s.lineno)
    offset = editor.src.start(statement)
    text = editor.src.text[offset:editor.src.line_end(editor.src.end(statement))].rstrip()  # with the comment at its end
    if given is not None:  # initial=False, as besser convert writes it
        start, end = editor.src.start(given.value) - offset, editor.src.end(given.value) - offset
        moved = f"{text[:start]}True{text[end:]}\n"
    else:
        end = max(map(editor.src.end, [*call.args, *call.keywords])) - offset
        moved = f"{text[:end]}, initial=True{text[end:]}\n"
    editor.src.delete_statement(statement)
    editor.src.insert_before(first, moved, separate=False)

    def check(machine: StateMachine) -> str | None:
        initial = [held.name for held in machine.states if held.initial]
        return None if initial == [state_name] else f"the initial state is {', '.join(initial) or 'none'}"

    return Edited(editor.finish(), f"'{state_name}' is now the initial state", check)


def _initial_argument(call: ast.Call, state: Any) -> ast.keyword | None:
    """The argument ``initial`` of the call that creates ``state``, if it has one."""
    keyword_ = _constructor_keyword(call, "initial")
    if keyword_ is None and (state.initial or _callee(call) == "new_state" and len(call.args) > 1):
        raise EditError(f"line {call.lineno}: '{state.name}' is given initial by position; write "
                        f"initial={state.initial}, then run this again")
    return keyword_


# bodies


def place_body(editor: StateMachineEditor, var: str, code: str, before: ast.stmt | None = None) -> None:
    """Write ``code``, which gives the state of variable ``var`` its body: at ``before``, else after the bodies the
    file has (and its states)."""
    if before is not None:
        blank_lines = len(code) - len(code.lstrip("\n"))
        editor.src.insert_before(before, code[min(blank_lines, editor.src.blank_lines_above(before)):], separate=False)
        return
    own = editor.src.assignment(var)  # None for a state this operation adds
    states = [statement for statement, _, _ in editor._creations("state")]
    bodies = [statement for state in editor.model.states if editor.var_of(state)
              for statement in editor.statements_on(editor.var_of(state))
              if _callee(getattr(statement, "value", None)) in ("set_body", "set_fallback_body")]
    if not states and not bodies:  # the state added is the first: its definition goes to the same place
        others = [statement for kind in editor.definition_order for statement, _, _ in editor._creations(kind)]
        editor.insert_after_all([editor.src.assignment(editor.model_var), *others], code)
        return
    editor.insert_after_all([own, *states, *bodies], code)


def body_statements(editor: StateMachineEditor, state: Any, fallback: bool) -> list[ast.stmt]:
    """The statements that give ``state`` its body (or fallback body)."""
    attribute = "fallback_body" if fallback else "body"
    setters = [statement for statement in editor.statements_on(editor.require_var("state", state))
               if _callee(getattr(statement, "value", None)) == f"set_{attribute}"]
    body = getattr(state, attribute)
    if not setters and body is not None and body.actions:
        setter = [f"set_{attribute}", *(["set_global_fallback_body"] if fallback else [])]
        raise EditError(f"{editor.own_code(setter, editor._plain_calls())} sets the {attribute.replace('_', ' ')} of "
                        f"'{state.name}' with code of its own; edit it by hand")
    return setters


def _function_body(editor: StateMachineEditor, var: str, code: str, fallback: bool) -> tuple[str, str]:
    """The code that makes the state of variable ``var`` run the function ``code``, and the function's name. The body
    has the function's name: by it ``besser convert`` finds the function."""
    text, function = _define_function(editor, code, "--code")
    return (f"{text}{var}.set_{'fallback_body' if fallback else 'body'}("
            f"{editor.machine_name('Body')}(name={_q(function)}, callable={function}))\n"), function


def set_body(editor: StateMachineEditor, state: str, code: str, fallback: bool = False) -> Edited:
    """Make a state run the function ``code``, in place of the one it runs."""
    _, element = editor.find(state, ("state",))
    var = editor.require_var("state", element)
    setters = body_statements(editor, element, fallback)
    lost = editor.delete_with_helpers(setters)
    body, function = _function_body(editor, var, code, fallback)
    place_body(editor, var, body, setters[0] if setters else None)

    def check(machine: StateMachine) -> str | None:
        new = next((_body_of(s, fallback) for s in machine.states if s.name == state), None)
        return None if new is not None and [action_text(action) for action in new.actions] == [f"code {function}()"] \
            else f"state {state} does not run it"

    when = ", when something fails, runs" if fallback else " runs"
    return Edited(editor.finish(), f"state '{state}'{when} {function}()", check,
                  [f"removed the {what}, which only that body ran" for what in lost])


def _body_of(state: Any, fallback: bool) -> Any:
    return state.fallback_body if fallback else state.body


def clear_body(editor: StateMachineEditor, state: Any, fallback: bool, summary: str) -> Edited:
    """Delete the body of ``state`` (or its fallback body) with the function only it ran."""
    setters = body_statements(editor, state, fallback)
    if not setters:
        raise EditError(f"state '{state.name}' has no {'fallback body' if fallback else 'body'}")
    lost = editor.delete_with_helpers(setters)

    def check(machine: StateMachine) -> str | None:
        body = next((_body_of(s, fallback) for s in machine.states if s.name == state.name), None)
        return None if body is None or not body.actions else f"state {state.name} still has it"

    return Edited(editor.finish(), summary, check, [f"removed the {what}, which only that body ran" for what in lost])


def remove_body(editor: StateMachineEditor, state: str, fallback: bool = False) -> Edited:
    _, element = editor.find(state, ("state",))
    return clear_body(editor, element, fallback,
                      f"state '{state}' no longer runs a function" + (" when something fails" if fallback else ""))


# transitions


class Trigger(NamedTuple):
    """How the file starts a transition."""

    # Code to write before its statement, and the start of the statement.
    before: str
    start: str
    # As ``trigger_text`` says it.
    words: str
    # The statements it must come after.
    after: Sequence[ast.stmt | None] = ()


def connect(editor: StateMachineEditor, source_state: Any, dest_state: Any, trigger: Trigger) -> Edited:
    """Add a transition: after the last one of its source, which keeps their order."""
    source, dest, words = source_state.name, dest_state.name, trigger.words
    if source_state.final:
        raise EditError(f"'{source}' is a final state: no transition leaves it")
    existing = {trigger_text(transition): transition for transition in source_state.transitions}
    same = existing.get(words)
    if same is not None:
        raise EditError(f"'{source}' goes to '{same.dest.name}' {words} already: to change where, besser model "
                        f"remove-transition {source} {same.dest.name} first")
    if words != "at once" and "at once" in existing:
        raise EditError(f"'{source}' goes to '{existing['at once'].dest.name}' at once, so nothing else can happen "
                        f"in it: besser model remove-transition {source} {existing['at once'].dest.name} first")
    if words == "at once" and existing:
        raise EditError(f"'{source}' has transitions that wait for {editor.waits_for} ({'; '.join(existing)}): one that "
                        f"does not would leave them out. Give this one a trigger ({editor.trigger_options})")
    states = [statement for statement, _, _ in editor._creations("state")]
    own = [statement for statement, _ in editor.transitions(source_state)]
    on_states = [statement for var in editor.state_vars() for statement in editor.statements_on(var)]
    code = f"{trigger.before}{trigger.start}.go_to({editor.require_var('state', dest_state)})\n"
    editor.insert_after_all([*states, *trigger.after, *(own or on_states)], code)
    expected = len(source_state.transitions) + 1

    def check(machine: StateMachine) -> str | None:
        state = next((s for s in machine.states if s.name == source), None)
        return None if state is not None and len(state.transitions) == expected \
            and state.transitions[-1].dest.name == dest else f"no transition from {source} to {dest}"

    return Edited(editor.finish(), f"added transition {source} -> {dest} {words}", check)


def disconnect(editor: StateMachineEditor, source: str, dest: str, words: str,
               matches: Callable[[Any], bool]) -> Edited:
    """Remove the one transition from ``source`` to ``dest`` that ``matches``; ``words``: the trigger asked for, if any."""
    _, state = editor.find(source, ("state",))
    editor.find(dest, ("state",))
    between = [(statement, transition) for statement, transition in editor.transitions(state)
               if transition.dest.name == dest]
    found = [item for item in between if matches(item[1])]
    if not found:
        held = f" (there is one {' and one '.join(trigger_text(t) for _, t in between)})" if between else ""
        raise EditError(f"no transition from '{source}' to '{dest}'" + (f" {words}" if words else "") + held)
    if len(found) > 1:
        raise EditError(f"'{source}' goes to '{dest}' {' and '.join(trigger_text(t) for _, t in found)}: "
                        "name one by its trigger, as add-transition takes it (--condition by the function's name)")
    statement, transition = found[0]
    lost = editor.delete_with_helpers([statement])
    expected = len(state.transitions) - 1

    def check(machine: StateMachine) -> str | None:
        held = next((s for s in machine.states if s.name == source), None)
        return None if held is not None and len(held.transitions) == expected else "the transition is still there"

    return Edited(editor.finish(), f"removed transition {source} -> {dest} {trigger_text(transition)}"
                  + (f", with the {' and the '.join(lost)}, which nothing else uses" if lost else ""), check)


def condition_code(editor: StateMachineEditor, value: str, takes: Sequence[str]) -> tuple[str, str, str, list[Any]]:
    """The condition ``value``, a function's code or the name of a condition of the file: code to write before its
    use, its variable, its name, and the statements it must come after."""
    if value.isidentifier():
        var = next((var for held in editor.namespace.values() if isinstance(held, Condition) and held.name == value
                    and (var := editor.var_of(held)) is not None), None)
        if var is None and any(held.name == value for state in editor.model.states
                               for transition in state.transitions for held in transition.conditions):
            raise EditError(f"the condition '{value}' has no variable in {editor.path.name} to refer to it by; give it one")
        if var is None:
            raise EditError(f"no condition '{value}' in {editor.path.name}: give its code, "
                            f"def {value}({', '.join(takes)}): ...")
        return "", var, value, [editor.src.assignment(var)]
    text, function = _define_function(editor, value, "--condition", takes)
    var = editor.free_name(f"{function}_condition")
    return (f"{text}{var} = {editor.machine_name('Condition')}(name={_q(function)}, callable={function})\n", var,
            function, [])


def _event_code(editor: StateMachineEditor, name: str) -> tuple[str, str, list[Any]]:
    """The event ``name``, of the file or a new one: code to write before its use, how the file refers to it, and
    the statements it must come after."""
    var = editor.event_var(name)
    if var is not None:
        return "", var, [editor.src.assignment(var)]
    created = list(editor._creations("event"))
    code = f"{editor.machine_name('Event')}(name={_q(name)})"
    if any(held == name for _, _, held in created):  # written in a transition: an event is known by its name
        return "", code, []
    existing = next((event for event in editor.elements("event") if event.name == name), None)
    if existing is not None:
        raise editor.made_by_code("event", existing)
    editor.refuse_taken("event", name)
    var = editor.free_name(_snake(name))
    definitions = [statement for statement, call, _ in created if getattr(statement, "value", None) is call]
    if not definitions:
        return f"{var} = {code}\n", var, []
    editor.insert_after_all(definitions, f"{var} = {code}\n")
    return "", var, definitions


def _trigger_words(event: str | None, condition: str | None) -> str:
    return " ".join([*([f"on event {event}"] if event else []), *([f"when {condition}()"] if condition else [])])


def add_transition(editor: StateMachineEditor, source: str, dest: str, event: str | None = None,
                   condition: str | None = None) -> Edited:
    """Add a transition on an event, on a condition, on an event if a condition holds, or an automatic one."""
    _, source_state = editor.find(source, ("state",))
    _, dest_state = editor.find(dest, ("state",))
    new = event is not None and editor.event_var(event) is None \
        and event not in [held.name for held in editor.elements("event")]
    start, before, after, function = editor.require_var("state", source_state), "", [], None
    if event is not None:
        before, code, after = _event_code(editor, event)
        start += f".when_event({code})"
    if condition is not None:
        text, var, function, defined = condition_code(editor, condition, ("session", "params"))
        before, after = before + text, [*after, *defined]
        start += f".{'with' if event is not None else 'when'}_condition({var})"
    edited = connect(editor, source_state, dest_state,
                     Trigger(before, start, _trigger_words(event, function) or "at once", after))
    if new:
        edited.summary += " (a new event)"
    return edited


def remove_transition(editor: StateMachineEditor, source: str, dest: str, event: str | None = None,
                      condition: str | None = None) -> Edited:
    def matches(transition: Any) -> bool:
        return (event is None or transition.event is not None and transition.event.name == event) and (
            condition is None or condition in [held.name for held in transition.conditions])

    return disconnect(editor, source, dest, _trigger_words(event, condition), matches)


# any element


def rename(editor: StateMachineEditor, path: str, new_name: str) -> Edited:
    if path == editor.model.name and not editor.named(path):
        return _rename_model(editor, new_name)
    kind, element = editor.find(path)
    old = element.name
    editor.refuse_taken(kind, new_name, old)
    var = editor.event_var(old) if kind == "event" else editor.var_of(element)
    calls = _event_calls(editor, element) if kind == "event" else [editor.definition(kind, element)[1]]
    for call in calls:
        _replace_string(editor, _name_argument(call), new_name)
    new_var = (_renamed_variable(editor, var, old, new_name)
               or _renamed_variable(editor, var, f"{old}_{kind}", f"{new_name}_{kind}")) if var else None
    if new_var:
        _rename_variable(editor, var, new_var)
    if kind == "state":
        editor.set_heading(element, new_name)
    editor.renamed(kind, element, new_name)

    def check(model: StateMachine) -> str | None:
        names = [held.name for held in _elements(model, editor.kinds, kind)]
        return None if new_name in names and old not in names else f"{old} is not renamed"

    return Edited(editor.finish(), f"renamed {kind} '{old}' to '{new_name}'", check)


def _event_calls(editor: StateMachineEditor, event: Event) -> list[ast.Call]:
    """The calls that create the event the machine's transitions name: where its variable is defined, and in the
    transitions themselves."""
    states = editor.state_vars()
    variables = {editor.var_of(transition.event) for state in editor.model.states for transition in state.transitions
                 if transition.event is not None and transition.event.name == event.name} - {None}
    calls = [call for statement, call, name in editor._creations("event") if name == event.name
             and (_root(statement) in states or any(_binds(statement, var) for var in variables))]
    if not calls:
        raise editor.made_by_code("event", event)
    return calls


def _replace_string(editor: StateMachineEditor, node: ast.Constant, value: str) -> None:
    editor.src.replace(editor.src.start(node), editor.src.end(node),
                       _string_code(editor.src.segment(node), node.value, value))


def _rename_model(editor: StateMachineEditor, new_name: str) -> Edited:
    editor.refuse_model_name(new_name)
    old = editor.model.name
    statement = editor.src.assignment(editor.model_var)
    value = getattr(statement, "value", None)
    name = _name_argument(value) if _callee(value) == editor.model_class else None
    if name is None:
        raise EditError(f"{editor.own_code((editor.model_class,))} makes the {editor.noun} '{old}' with code of its "
                        "own; edit it by hand")
    _replace_string(editor, name, new_name)
    new_var = _renamed_variable(editor, editor.model_var, old, new_name)
    if new_var:
        _rename_variable(editor, editor.model_var, new_var)

    def check(model: StateMachine) -> str | None:
        return None if model.name == new_name else f"the {editor.noun} is still {model.name}"

    return Edited(editor.finish(), f"renamed {editor.noun} '{old}' to '{new_name}'", check)


def remove(editor: StateMachineEditor, path: str) -> Edited:
    if path == editor.model.name and not editor.named(path):
        raise EditError(f"'{path}' is the {editor.noun} itself: delete it from {editor.path.name} by hand")
    kind, element = editor.find(path)
    name = element.name
    if kind == "state" and element.initial:
        raise EditError(f"'{name}' is the initial state: make another one initial first (besser model set-initial STATE)")
    if kind == "event":  # its definition goes with the transitions, unless other code uses it
        doomed = [statement for state in editor.model.states
                  if any(_on_event(transition, name) for transition in state.transitions)
                  for statement, transition in editor.transitions(state) if _on_event(transition, name)]
    else:
        statement, _ = editor.definition(kind, element)
        doomed = [statement, *_users_of(editor, element, statement)]
    gone: list[str] = []
    roots = set(map(_root, doomed)) - {None}
    for state in editor.model.states:
        if state is not element and editor.var_of(state) in roots:
            gone += [f"{state.name} -> {transition.dest.name}" for transition_statement, transition
                     in editor.transitions(state) if any(transition_statement is user for user in doomed)]
    if kind == "state":
        editor.set_heading(element, None)
    lost = editor.delete_with_helpers([*doomed, *editor.going_with(kind, element)])
    others = [held.name for held in editor.elements(kind) if held.name != name]
    ways = [way for way in _ways(editor.model) if kind != "state" or name not in way]

    def check(model: StateMachine) -> str | None:
        held = [e.name for e in _elements(model, editor.kinds, kind)]
        if name in held:
            return f"{name} is still there"
        if held != others:  # one statement created several
            return f"{', '.join(other for other in others if other not in held)} would go too"
        return "other transitions would change" if kind == "state" and _ways(model) != ways else None

    return Edited(editor.finish(), f"removed {kind} '{name}'"
                  + (f" and the transitions {', '.join(gone)}" if gone else ""), check,
                  [f"removed the {what}, which only '{name}' used" for what in lost
                   if what not in (f"function {name}()", f"event '{name}'")])


def _ways(machine: StateMachine) -> list[tuple[str, str]]:
    return [(state.name, transition.dest.name) for state in machine.states for transition in state.transitions]


def _on_event(transition: Any, name: str) -> bool:
    return transition.event is not None and transition.event.name == name


def _users_of(editor: StateMachineEditor, element: Any, definition: ast.stmt) -> list[ast.stmt]:
    """The statements on the machine's states that use the variable of ``element``, which go with it."""
    var = editor.var_of(element)
    states = editor.state_vars()
    users = []
    for node in _references(editor, {var}) if var is not None else ():
        user = editor.src.top_statement(node)
        if user is definition:
            continue
        if _root(user) not in states:
            raise EditError(f"line {user.lineno} of {editor.path.name} uses '{element.name}' too; edit it by hand")
        users.append(user)
    return users


# Operation name -> what it does, the arguments it takes (for help and batch lines) and its function.
STATE_MACHINE_OPERATIONS: dict[str, tuple[str, Callable[..., Edited]]] = {
    "add-state-machine": ("add a state machine to a file that has none: NAME", add_state_machine),
    "set-body": ("set the function a state of a state machine runs: STATE --code CODE [--fallback]", set_body),
    "remove-body": ("remove the function a state of a state machine runs: STATE [--fallback]", remove_body),
}
# The operations of another kind of model that also work on a state machine.
SHARED_OPERATIONS: dict[str, Callable[..., Edited]] = {
    "add-state": add_state, "set-initial": set_initial, "add-transition": add_transition,
    "remove-transition": remove_transition, "rename": rename, "remove": remove,
}
