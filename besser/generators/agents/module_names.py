"""The names of a generated agent module: one file in which states, intents, LLMs, RAGs, the functions of the
bodies and BAF's own names are all variables."""

import ast
import operator
from typing import Dict, Iterable, List, Set, Tuple

from besser.BUML.metamodel.state_machine.agent import Agent, VariableOperationMatcher
from besser.BUML.metamodel.state_machine.state_machine import Condition, CustomCodeAction
from besser.utilities.buml_code_builder.common import safe_var_name

# Variables the template itself defines.
_TEMPLATE_VARIABLES = frozenset({"agent", "platform", "default_llm", "ic_config", "operator", "json", "logging", "os"})
# What the module uses of a state or an intent: any other attribute is of something else with its name.
_ELEMENT_ATTRIBUTES = frozenset({
    "set_body", "set_fallback_body", "set_global", "go_to", "parameter", "when_intent_matched", "when_no_intent_matched",
    "when_variable_matches_operation", "when_file_received", "when_form_submitted", "when_event", "when_condition",
    "transitions",
})
_ELEMENT_CALLS = frozenset({"new_state", "new_reasoning_state", "new_intent"})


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


def _condition_function(condition: Condition, suffix: str) -> Tuple[str, bool]:
    """The function of ``condition``, not always named like it, and whether it takes ``params`` after the session."""
    name = condition.name + suffix
    try:
        function = next(node for node in ast.walk(ast.parse(condition.code or "")) if isinstance(node, ast.FunctionDef))
    except (SyntaxError, StopIteration):
        return name, False
    return (name if function.name == condition.name else function.name), len(function.args.args) == 2


def condition_arguments(condition: Condition, suffix: str = "") -> str:
    """What a transition passes BAF for ``condition``: its function, and the ``params`` BAF asks for when the
    function takes them."""
    name, takes_params = _condition_function(condition, suffix)
    return f"{name}, params={{}}" if takes_params else name


def condition_guard(condition: Condition, suffix: str = "") -> str:
    """``condition`` as an expression the module calls with the session alone."""
    name, takes_params = _condition_function(condition, suffix)
    return f"lambda session: {name}(session, {{}})" if takes_params else name


def needs_set_variable(condition: Condition) -> bool:
    """Whether ``condition`` orders a session variable (``<``, ``<=``, ``>``, ``>=``), which must not see an unset one:
    BAF passes None for it, ``None >= 18`` raises, and BAF then checks no other transition of the state. ``==`` and
    ``!=`` never raise: an unset variable equals no target, so ``!=`` is true while it is unset."""
    return isinstance(condition, VariableOperationMatcher) and condition.target is not None \
        and condition.operation in (operator.lt, operator.le, operator.gt, operator.ge)


def compares_variables(agent: Agent) -> bool:
    """Whether a transition of ``agent`` has such a condition."""
    return any(needs_set_variable(condition) for state in agent.states for transition in state.transitions
               for condition in (transition.conditions if isinstance(transition.conditions, list)
                                 else [transition.conditions]))


def module_problems(code: str, agent: Agent) -> List[str]:
    """Why the generated module ``code`` of ``agent`` cannot run: it is no Python, or a state or intent took a name
    the module uses for something else (a BAF class, a body function, a builtin). Empty when it can."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        line = (exc.text or "").strip()
        return [f"the code of agent '{agent.name}' is not Python (line {exc.lineno}: {exc.msg}: {line}): check the "
                "Python code given in its states, conditions and tools"]
    kinds = {intent.name: "intent" for intent in agent.intents}
    kinds.update({state.name: "state" for state in agent.states})
    lines = code.splitlines()
    return [f"the {kinds[name]} '{name}' has the name of something else in the generated agent (line {line}: "
            f"{lines[line - 1].strip()[:80]}): rename it" for name, line in _clashes(tree, kinds).items()]


def _clashes(tree: ast.Module, names: Iterable[str]) -> Dict[str, int]:
    """Each of ``names`` the module also uses for something else -> the first line that does."""
    defined: Dict[str, int] = {}
    clashes: Dict[str, int] = {}
    names = set(names)
    for statement in tree.body:
        for name in _bound(statement) & names:
            if _creates_element(statement):
                defined[name] = statement.lineno
            elif name in defined:
                clashes.setdefault(name, statement.lineno)
    visitor = _Uses(defined, clashes)
    visitor.visit(tree)
    return {name: clashes[name] for name in sorted(clashes)}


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


class _Uses(ast.NodeVisitor):
    """Finds where a name of ``defined`` is called, annotates or gives an attribute no state or intent has, once it
    is the element's: after its definition, or in a function, which runs later."""

    def __init__(self, defined: Dict[str, int], clashes: Dict[str, int]):
        self.defined, self.clashes = defined, clashes
        self.local_names: List[Set[str]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        for argument in arguments:
            self._used(argument.annotation, node.lineno, later=False)
        self._used(node.returns, node.lineno, later=False)
        stored = {child.id for child in ast.walk(node) if isinstance(child, ast.Name)
                  and isinstance(child.ctx, (ast.Store, ast.Del))}
        stored |= {argument.arg for child in ast.walk(node) if isinstance(child, ast.arg) for argument in [child]}
        stored |= {name for child in ast.walk(node) if isinstance(child, ast.stmt) and child is not node
                   for name in _bound(child)}
        self.local_names.append(stored)
        for statement in node.body:
            self.visit(statement)
        self.local_names.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Call(self, node: ast.Call) -> None:
        self._used(node.func, node.lineno)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr not in _ELEMENT_ATTRIBUTES:
            self._used(node.value, node.lineno)
        self.generic_visit(node)

    def _used(self, node, line: int, later: bool = True) -> None:
        if not isinstance(node, ast.Name) or node.id not in self.defined \
                or any(node.id in names for names in self.local_names):
            return
        if line > self.defined[node.id] or (later and self.local_names):
            self.clashes.setdefault(node.id, line)
