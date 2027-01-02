"""The names of a generated agent module: one file in which states, intents, LLMs, RAGs, the functions of the
bodies and BAF's own names are all variables."""

import ast
import builtins
import contextlib
import json
import operator
import textwrap
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from besser.BUML.metamodel.state_machine.agent import Agent, VariableOperationMatcher
from besser.BUML.metamodel.state_machine.state_machine import Condition, CustomCodeAction
from besser.utilities.buml_code_builder.common import safe_var_name

# Variables the template itself defines.
_TEMPLATE_VARIABLES = frozenset({"agent", "platform", "default_llm", "ic_config", "operator", "json", "logging", "os"})
# What the module uses of a state or an intent, and the calls it passes one to.
_SETUP_ATTRIBUTES = frozenset({
    "set_body", "set_fallback_body", "set_global", "go_to", "parameter", "when_intent_matched", "when_no_intent_matched",
    "when_variable_matches_operation", "when_file_received", "when_form_submitted", "when_event", "when_condition",
    "transitions",
})
_SETUP_CALLS = frozenset({"go_to", "when_intent_matched", "set_global"})
# With the other public attributes of BAF's State and Intent, which code may read: any other is of something else with
# the name.
_ELEMENT_ATTRIBUTES = _SETUP_ATTRIBUTES | {
    "agent", "name", "initial", "ic_config", "intents", "body", "check_transitions", "run", "description",
    "training_sentences", "processed_training_sentences", "parameters", "process_training_sentences", "to_json",
}
_BUILTINS = frozenset(dir(builtins))
# What every object has, ``__class__`` for instance: read of a state, it is the state's.
_OBJECT_ATTRIBUTES = frozenset(dir(type("State", (), {})()))
_ELEMENT_CALLS = frozenset({"new_state", "new_reasoning_state", "new_intent"})
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)


def resource_variables(agent: Agent) -> Dict[str, Dict[str, str]]:
    """The variable of each LLM (``"llm"``) and RAG (``"rag"``) of ``agent``, by its name: ``safe_var_name`` of it,
    with a suffix when something else has that variable (``hours_llm`` next to a state ``hours``)."""
    taken = set(_TEMPLATE_VARIABLES) | {element.name for element in [*agent.states, *agent.intents]}
    for state in agent.states:
        for body in (state.body, state.fallback_body):
            if body is not None:
                taken.add(body.name)
                taken |= {defined_function(action.code) for action in body.actions
                          if isinstance(action, CustomCodeAction)}
    variables: Dict[str, Dict[str, str]] = {}
    for kind, resources in (("llm", agent.llms), ("rag", agent.rags)):
        variables[kind] = {}
        for resource in resources:
            base = candidate = safe_var_name(resource.name)
            number = 1
            while candidate in taken:
                candidate = f"{base}_{kind}" + (f"_{number}" if number > 1 else "")
                number += 1
            taken.add(candidate)
            variables[kind][resource.name] = candidate
    return variables


def defined_function(code: str) -> str:
    """The name of the first function ``code`` defines, ``""`` when there is none."""
    try:
        functions = [node.name for node in ast.walk(ast.parse(code or "")) if isinstance(node, ast.FunctionDef)]
    except (SyntaxError, ValueError):
        functions = []
    return functions[0] if functions else ""


def names_read(code: str) -> Set[str]:
    """The names ``code`` reads, none when it does not parse: the check of the generated file reports that."""
    try:
        return {node.id for node in ast.walk(ast.parse(code or "")) if isinstance(node, ast.Name)}
    except (SyntaxError, ValueError):
        return set()


def _condition_function(condition: Condition) -> Tuple[str, bool]:
    """The function of ``condition``, not always named like it, and whether it takes ``params`` after the session.

    Raises:
        ValueError: There is no function, or its signature is neither ``(session)`` nor ``(session, params)``.
    """
    try:
        tree = ast.parse(textwrap.dedent(condition.code or ""))
    except SyntaxError:
        return condition.name, False  # the check of the generated file reports it
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assigned = {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Name)}
    name = next((name for name in (condition.name, *functions) if name in functions or name in assigned), None)
    if name is None:
        raise ValueError(f"Condition '{condition.name}' does not define a function of that name, "
                         "so the generated agent cannot call it.")
    function = functions.get(name, assigned.get(name))
    if not isinstance(function, (ast.FunctionDef, ast.Lambda)):
        return name, False
    arguments = function.args
    names = [argument.arg for argument in (*arguments.posonlyargs, *arguments.args, arguments.vararg,
                                           *arguments.kwonlyargs, arguments.kwarg) if argument]
    if len(names) == 1:
        return name, False
    if len(names) == 2 and names[1] == "params":
        return name, True
    raise ValueError(f"Condition '{condition.name}' takes ({', '.join(names)}). "
                     "A condition takes (session) or (session, params).")


def takes_params(condition: Condition) -> bool:
    """Whether ``condition`` is a ``(session, params)`` function. Raises ValueError as :func:`condition_argument`."""
    return _condition_function(condition)[1]


def _condition_name(condition: Condition, suffix: str) -> str:
    """The name the module gives the function: the suffix of a profile is put on the condition's own name only."""
    name = _condition_function(condition)[0]
    return name + suffix if name == condition.name else name


def condition_argument(conditions: List[Condition], suffix: str = "") -> str:
    """The argument that registers ``conditions`` on one BAF transition, a function of the session alone.

    Several conditions become one function: BAF's own way of chaining them raises a ``NameError`` before
    Python 3.14. A ``(session, params)`` one is wrapped too: BAF registers it as a ``partial``, and a condition
    that raises then stops the session.

    Raises:
        ValueError: A condition has no function, or one BAF does not accept.
    """
    if len(conditions) == 1 and not takes_params(conditions[0]):
        return _condition_name(conditions[0], suffix)
    return "lambda session: " + " and ".join(
        f"{_condition_name(condition, suffix)}(session{', {}' if takes_params(condition) else ''})"
        for condition in conditions)


def needs_set_variable(condition: Condition) -> bool:
    """Whether ``condition`` orders a session variable (``<``, ``<=``, ``>``, ``>=``), which must not see an unset one:
    BAF passes None for it, ``None >= 18`` raises, and BAF then checks no other transition of the state. ``==`` and
    ``!=`` never raise: an unset variable equals no target, so ``!=`` is true while it is unset."""
    return isinstance(condition, VariableOperationMatcher) and condition.target is not None \
        and condition.operation in (operator.lt, operator.le, operator.gt, operator.ge)


def equals_a_value(condition: Condition) -> bool:
    """Whether ``condition`` tests ``==`` or ``!=`` with a number or True/False, or a text that reads as one: the web
    editor keeps every target as text, and an answer of the user is text too, so 3 has to equal '3'."""
    if not isinstance(condition, VariableOperationMatcher) or condition.operation not in (operator.eq, operator.ne):
        return False
    try:
        return isinstance(json.loads(str(condition.target).lower()), (int, float))
    except ValueError:
        return False


def any_condition(agent: Agent, test: Callable[[Condition], bool]) -> bool:
    """Whether a transition of ``agent`` has a condition for which ``test`` is true."""
    return any(test(condition) for state in agent.states for transition in state.transitions
               for condition in (transition.conditions if isinstance(transition.conditions, list)
                                 else [transition.conditions]))


def module_problems(code: str, agent: Agent) -> List[str]:
    """Why the generated module ``code`` of ``agent`` cannot run: a state or intent took a name the module uses for
    something else (a BAF class, a body function, a builtin). Empty when it can."""
    tree = ast.parse(code)
    kinds = {intent.name: "intent" for intent in agent.intents}
    kinds.update({state.name: "state" for state in agent.states})
    lines = code.splitlines()
    return [f"the {kinds[name]} '{name}' has the name of something else in the generated agent (line {line}: "
            f"{lines[line - 1].strip()[:80]}): rename it" for name, line in _clashes(tree, kinds).items()]


def _clashes(tree: ast.Module, names: Iterable[str]) -> Dict[str, int]:
    """Each of ``names`` the module also uses for something else -> the first line that does."""
    defined: Dict[str, int] = {}
    clashes: Dict[str, int] = {}
    rebound: Dict[str, int] = {}
    names = set(names)
    others: Set[str] = set()  # the names the module gives another meaning too
    for position, statement in enumerate(tree.body):
        for name in _scope_names(ast.Module([statement], []))[0] & names:
            if not _creates_element(statement):
                others.add(name)
            if _creates_element(statement):
                defined[name] = statement.lineno
            elif name in defined:
                rebound.setdefault(name, position)
    for name, position in rebound.items():
        # One the module has not used yet is not done with: connecting it later would use the other thing.
        if name in _bound(tree.body[position]) and (
                _set_up(name, tree.body[position + 1:]) or not _set_up(name, tree.body[:position])):
            clashes[name] = tree.body[position].lineno
        else:
            del defined[name]  # the module is done with the element: from here on the name is the code's
    _Uses(defined, clashes, others).visit(tree)
    return {name: clashes[name] for name in sorted(clashes)}


def _set_up(name: str, statements: Iterable[ast.stmt]) -> bool:
    """Whether ``statements`` of the module, its functions left out, still use ``name`` as a state or an intent."""
    for statement in statements:
        for node in ast.walk(statement) if not isinstance(statement, (*_FUNCTIONS, ast.ClassDef)) else ():
            if isinstance(node, ast.Attribute) and node.attr in _SETUP_ATTRIBUTES:
                used = [node.value]
            elif isinstance(node, ast.Call) and getattr(node.func, "attr", None) in _SETUP_CALLS:
                used = node.args
            else:
                continue
            if any(isinstance(value, ast.Name) and value.id == name for value in used):
                return True
    return False


def _bound(statement: ast.stmt) -> Set[str]:
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {statement.name}
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return {(alias.asname or alias.name).split(".")[0] for alias in statement.names}
    targets = statement.targets if isinstance(statement, ast.Assign) else \
        [statement.target] if isinstance(statement, ast.AnnAssign) else []
    return {target.id for target in targets if isinstance(target, ast.Name)}


def _creates_element(statement: ast.stmt) -> bool:
    call = getattr(statement, "value", None)
    if not isinstance(call, ast.Call):
        return False
    called = call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", None)
    return called in _ELEMENT_CALLS


def _scope_names(scope: ast.AST) -> Tuple[Set[str], Set[str]]:
    """The names ``scope`` (a function, lambda, class or comprehension) binds, in any way Python has, and those it
    declares ``global``. The scopes inside it are left out, and so is a ``nonlocal`` name: it is of the function around.
    """
    if isinstance(scope, _COMPREHENSIONS):
        return {node.id for generator in scope.generators for node in ast.walk(generator.target)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}, set()
    bound: Set[str] = set()
    global_names: Set[str] = set()
    nonlocal_names: Set[str] = set()
    pending = [scope.args] if isinstance(scope, (*_FUNCTIONS, ast.Lambda)) else []
    pending += [scope.body] if isinstance(scope, ast.Lambda) else scope.body
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Global):
            global_names.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            nonlocal_names.update(node.names)
        elif isinstance(node, (ast.Import, ast.ImportFrom, *_FUNCTIONS, ast.ClassDef)):
            bound |= _bound(node)
        elif isinstance(node, ast.comprehension):  # its target is the comprehension's, a walrus in it is not
            pending += [node.iter, *node.ifs]
        elif not isinstance(node, ast.Lambda):
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)
            elif isinstance(node, ast.arg):
                bound.add(node.arg)
            elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
                bound.add(node.name)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                bound.add(node.rest)
            pending += ast.iter_child_nodes(node)
    return bound - nonlocal_names, global_names


class _Uses(ast.NodeVisitor):
    """Finds where a name of ``defined`` is called, annotates or gives an attribute no state or intent has, once it
    is the element's: after its definition, or in a function, which runs later.

    An attribute the code gives the element itself (``error.visits = 1``) is no clash, unless the name is one of
    ``others``, which mean something else in the module: the code can mean that one's attribute. Nobody stores one on
    a builtin (``help.visits = 1``), so of a builtin's name only what every object has can be the builtin's."""

    def __init__(self, defined: Dict[str, int], clashes: Dict[str, int], others: Set[str]):
        self.defined, self.clashes, self.others = defined, clashes, others
        # Each use, in the order of the visit: the name, the attribute (None for another use) and the line.
        self.uses: List[Tuple[str, Optional[str], int]] = []
        self.stored: Set[Tuple[str, str]] = set()
        self.not_stored: Set[ast.AST] = set()  # targets that need a value before (+=), or get none
        self.scopes: List[ast.AST] = []
        self.names: Dict[ast.AST, Tuple[Set[str], Set[str]]] = {}
        self.assigned_globals: Set[str] = set()

    def visit_Module(self, node: ast.Module) -> None:
        for child in ast.walk(node):
            if isinstance(child, (*_FUNCTIONS, ast.ClassDef, ast.Lambda, *_COMPREHENSIONS)):
                self.names[child] = _scope_names(child)
            if isinstance(child, _FUNCTIONS):
                # A function that assigns a global gives the name its own value while the agent runs.
                bound, global_names = self.names[child]
                self.assigned_globals |= bound & global_names
            if getattr(child, "type_params", None):  # Python 3.12: the T of ``def first[T]``, a scope around it
                self.names[child.type_params[0]] = {param.name for param in child.type_params}, set()
            if isinstance(child, ast.AugAssign) or (isinstance(child, ast.AnnAssign) and child.value is None):
                self.not_stored.add(child.target)
        self.generic_visit(node)
        for name, attribute, line in self.uses:
            own = (name, attribute) in self.stored or (attribute in _OBJECT_ATTRIBUTES and name not in _BUILTINS)
            if not own or name in self.others:
                self.clashes.setdefault(name, line)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        with self._type_parameters(node):
            arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            for argument in arguments:
                self._used(argument.annotation, node.lineno, later=False)
            self._used(node.returns, node.lineno, later=False)
            self._visit_scope(node, node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for outside in node.decorator_list:
            self.visit(outside)
        with self._type_parameters(node):
            for outside in (*node.bases, *node.keywords):
                self.visit(outside)
            self._visit_scope(node, node.body)

    @contextlib.contextmanager
    def _type_parameters(self, node: ast.AST) -> Iterator[None]:
        """The scope of the type parameters of a function or class, when it has any."""
        scopes = getattr(node, "type_params", [])[:1]
        self.scopes += scopes
        yield
        del self.scopes[len(self.scopes) - len(scopes):]

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)
        self._visit_scope(node, [node.body])

    def _visit_comprehension(self, node: ast.AST) -> None:
        self.visit(node.generators[0].iter)  # evaluated outside the comprehension
        first, *others = node.generators
        self._visit_scope(node, [first.target, *first.ifs, *others, *(
            [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt])])

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension

    def _visit_scope(self, scope: ast.AST, inside: Iterable[ast.AST]) -> None:
        self.scopes.append(scope)
        for node in inside:
            self.visit(node)
        self.scopes.pop()

    def visit_Call(self, node: ast.Call) -> None:
        self._used(node.func, node.lineno)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr not in _ELEMENT_ATTRIBUTES and self._used(node.value, node.lineno, attribute=node.attr) \
                and isinstance(node.ctx, ast.Store) and node not in self.not_stored:
            self.stored.add((node.value.id, node.attr))
        self.generic_visit(node)

    def _is_local(self, name: str) -> bool:
        """Whether ``name`` is, where the visit is now, a name of the scopes around it and not the module's."""
        directly = True  # in the scope, or only in type parameters inside it
        for scope in reversed(self.scopes):
            bound, global_names = self.names[scope]
            if name in global_names:
                return False
            if name in bound and (directly or not isinstance(scope, ast.ClassDef)):
                return True  # the functions inside a class do not see its names
            directly = directly and not isinstance(scope, (*_FUNCTIONS, ast.ClassDef, ast.Lambda, *_COMPREHENSIONS))
        return False

    def _used(self, node, line: int, later: bool = True, attribute: Optional[str] = None) -> bool:
        """Note the use of ``node`` when it is the name of an element there; whether it is."""
        if not isinstance(node, ast.Name) or node.id not in self.defined or self._is_local(node.id):
            return False
        in_function = any(isinstance(scope, _FUNCTIONS) for scope in self.scopes)
        if in_function and node.id in self.assigned_globals:
            return False
        if line > self.defined[node.id] or (later and in_function):
            self.uses.append((node.id, attribute, line))
            return True
        return False
