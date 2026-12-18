"""``besser model`` on a conversational agent: its intents, states, replies, transitions, LLMs and tools.

It edits the ``.py`` file as ``besser.cli.model_edit`` does (found with ``ast``, only the characters of the
change written), on files written another way: a domain model is sets of constructor calls, an agent is built
by statements, in an order that matters.

- A definition is a top-level statement that calls the agent (``idle = agent.new_state("idle")``): a new one
  goes after the last of its kind, so what it uses is defined before it.
- What a state does is the statements that start at its variable: ``idle.set_body(...)``, and one transition
  each (``idle.when_intent_matched(greeting).go_to(welcome)``), in the order of ``state.transitions``.
- A state's body is ``Body(name, actions=[...])`` (``besser new``) or ``Body(name)`` then ``add_action``
  (``besser convert``), or runs a function.

What the file builds with its own code (a loop, a helper function) is refused with the line to edit by hand.
"""

from __future__ import annotations

import ast
import inspect
import itertools
import keyword
import operator
import re
import typing
from typing import Any, Callable, Iterable, Sequence

from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.state_machine.agent import Agent, ReasoningState
from besser.cli.agent_text import WORDS_FOR_FALLBACK, trigger_text, variable_condition
from besser.cli.model_edit import (
    EditError,
    Edited,
    ModelEditor,
    _callee,
    _items,
    _name_argument,
    _q,
    _references,
    _rename_variable,
    _renamed_variable,
    _snake,
    _string_code,
    with_line_breaks,
)

AGENT_MODULE = "besser.BUML.metamodel.state_machine.agent"
STATE_MACHINE_MODULE = "besser.BUML.metamodel.state_machine"

# Kind of element -> the agent's list of them, and the calls that create one (a method of the agent, or the
# class given to its add_... method).
_KINDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "state": ("states", ("new_state", "new_reasoning_state", "AgentState", "ReasoningState")),
    "intent": ("intents", ("new_intent", "Intent")),
    "llm": ("llms", ("new_llm", *(cls.__name__ for cls in Agent._LLM_PROVIDERS.values()))),
    "tool": ("tools", ("new_tool", "Tool")),
    "skill": ("skills", ("new_skill", "Skill")),
    "workspace": ("workspaces", ("new_workspace", "Workspace")),
    "rag": ("rags", ("new_rag", "RAG")),
}
# The order a file defines them in: the first of its kind goes after the kinds before it.
_DEFINITION_ORDER = ("intent", "tool", "skill", "workspace", "llm", "rag", "state")
# What set-option changes: the arguments of the method that creates the element, but for those another
# operation changes or that are no single value.
_OPTION_METHODS: dict[str, Callable] = {
    "intent": Agent.new_intent, "llm": Agent.new_llm, "tool": Agent.new_tool, "skill": Agent.new_skill,
    "workspace": Agent.new_workspace, "rag": Agent.new_rag, "state": Agent.new_reasoning_state,
}
_NOT_OPTIONS = frozenset({"self", "name", "initial", "training_sentences", "parameters", "vector_store", "splitter"})

# Kind of reply -> its action class, the argument the text is, and the one that fills {name} from the session.
_REPLIES: dict[str, tuple[str, str, str | None]] = {
    "text": ("AgentReply", "message", "use_session_vars"),
    "markdown": ("WebSocketReplyMarkdown", "message", "use_session_vars"),
    "html": ("WebSocketReplyHTML", "message", "use_session_vars"),
    "speech": ("WebSocketReplySpeech", "message", "use_session_vars"),
    "options": ("WebSocketReplyOptions", "label", None),
    "llm": ("LLMReply", "prompt", "system_prompt_use_session_vars"),
    "chat": ("LLMChatReply", "prompt", "system_prompt_use_session_vars"),
    "rag": ("RAGReply", "prompt", "prompt_use_session_vars"),
    "db": ("DBReply", "custom_input_prompt", "custom_input_prompt_use_session_vars"),
    "web": ("WebCrawlLLMReply", "initial_url", None),
}
REPLY_KINDS = tuple(_REPLIES)
_NEEDS_TEXT = ("text", "markdown", "html", "speech", "web")
_ASKS_LLM = ("llm", "chat", "db", "web")
# The replies whose answer can be kept in the session (--save-as).
_SAVED = ("llm", "chat", "rag", "db", "web")

_WHEN = re.compile(r"^\s*(?P<name>[A-Za-z_]\w*)\s*(?P<op>==|!=|>=|<=|=|>|<)\s*(?P<value>.+?)\s*$")
_OPERATORS = {"==": "eq", "=": "eq", "!=": "ne", ">": "gt", ">=": "ge", "<": "lt", "<=": "le"}
# What a removed statement may leave without a use, and is then removed with it.
_HELPER_CALLS = ("Body", "CustomCodeAction", "Condition", "RAGVectorStore", "RAGTextSplitter")
PROVIDERS = tuple(Agent._LLM_PROVIDERS)


class AgentEditor(ModelEditor):
    """One operation on the agent of a ``.py`` model file's text."""

    kind = "agent"

    def __init__(self, *args: Any, **kwargs: Any):
        self._needs_operator = False
        # The names the deleted statements defined: free again for what replaces them.
        self._released: set[str] = set()
        super().__init__(*args, **kwargs)

    # names

    def free_name(self, base: str) -> str:
        if base in self._released:
            self._released.discard(base)
            return base
        return super().free_name(base)

    def agent_name(self, name: str) -> str:
        """``name`` of the agent metamodel, imported if the file does not have it."""
        return self._metamodel(AGENT_MODULE, name)

    def machine_name(self, name: str) -> str:
        """``name`` of the state machine metamodel, imported if the file does not have it."""
        return self._metamodel(STATE_MACHINE_MODULE, name)

    def operator_code(self, symbol: str) -> str:
        if self.namespace.get("operator") is not operator:
            self._needs_operator = True
        return f"operator.{_OPERATORS[symbol]}"

    def describe(self, element: Any) -> str:
        return f"'{element.name}'"

    def finish(self) -> str:
        if self._needs_operator:
            imports = [statement for statement in self.src.tree.body
                       if isinstance(statement, (ast.Import, ast.ImportFrom))]
            self.src.insert_before(imports[0], "import operator\n", separate=False)
        return super().finish()

    # elements

    def elements(self, kind: str) -> list[Any]:
        return getattr(self.model, _KINDS[kind][0])

    def find(self, path: str, kinds: Sequence[str] = tuple(_KINDS)) -> tuple[str, Any]:
        """The kind and the element ``path`` names: its name, or ``kind.name`` when two kinds share it."""
        found = _elements_named(self.model, path, kinds)
        if len(found) == 1:
            return found[0]
        if found:
            raise EditError(f"'{path}' is {' and '.join(f'a {kind}' for kind, _ in found)}: "
                            f"write {' or '.join(f'{kind}.{path}' for kind, _ in found)}")
        if len(kinds) == 1:
            known = ", ".join(element.name for element in self.elements(kinds[0])) or "none"
            raise EditError(f"no {kinds[0]} '{path}' in agent {self.model.name} (it has: {known})")
        raise EditError(f"no '{path}' in agent {self.model.name} ('besser info' lists what it holds)")

    def refuse_taken(self, kind: str, name: str) -> None:
        """Refuse a name an element of the kind has; a state and an intent cannot share one either."""
        if not name.strip():
            raise EditError(f"a {kind} needs a name")
        if kind in ("state", "intent") and (not name.isidentifier() or keyword.iskeyword(name)):
            raise EditError(f"'{name}' cannot name a{'n' if kind == 'intent' else ''} {kind}: the generated agent has a "
                            "variable of this name; use letters, digits and _, not a word of Python")
        for other in ("state", "intent") if kind in ("state", "intent") else (kind,):
            held = next((element.name for element in self.elements(other)
                         if element.name.casefold() == name.casefold()), None)
            if held is not None:
                raise EditError(f"a{'n' if other == 'intent' else ''} {other} '{held}' exists already"
                                + ("; a state and an intent cannot have the same name" if other != kind else ""))

    # statements

    def definition(self, kind: str, element: Any) -> tuple[ast.stmt, ast.Call]:
        """The top-level statement that creates ``element``, and the call in it that does."""
        found = [(statement, call) for statement, call, name in self._creations(kind) if name == element.name]
        if len(found) != 1:
            raise EditError(f"cannot find where the {kind} '{element.name}' is written in {self.path.name}; "
                            "edit it by hand")
        return found[0]

    def _creations(self, kind: str) -> Iterable[tuple[ast.stmt, ast.Call, str]]:
        """The statements of the file that create an element of ``kind`` of this agent, with its name."""
        for statement in self.src.tree.body:
            if not isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr)):
                continue
            for node in ast.walk(statement):
                if _callee(node) not in _KINDS[kind][1]:
                    continue
                receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
                if isinstance(receiver, ast.Name) and isinstance(self.namespace.get(receiver.id), Agent) \
                        and self.namespace[receiver.id] is not self.model:
                    continue  # another agent of the file
                name = _name_argument(node)
                if name is not None:
                    yield statement, node, name.value

    def require_var(self, kind: str, element: Any) -> str:
        var = self.var_of(element)
        if var is None:
            raise EditError(f"the {kind} '{element.name}' has no variable in {self.path.name} to refer to it by; "
                            "give it one")
        return var

    def statements_on(self, var: str) -> list[ast.stmt]:
        """The top-level statements that start at ``var``: ``var.f(...)``, ``var.f(...).g(...)``, ``var.x = ...``."""
        return [statement for statement in self.src.tree.body if _root(statement) == var]

    def transitions(self, state: Any) -> list[tuple[ast.stmt, Any]]:
        """Each transition of ``state`` with the statement that makes it."""
        statements = [statement for statement in self.statements_on(self.require_var("state", state))
                      if isinstance(statement, ast.Expr) and _callee(statement.value) == "go_to"]
        if len(statements) != len(state.transitions):
            raise EditError(f"{self.path.name} makes transitions of '{state.name}' with code of its own; "
                            "edit them by hand")
        return list(zip(statements, state.transitions))

    def insert_after_all(self, statements: Iterable[ast.stmt | None], code: str) -> None:
        """Insert the lines ``code`` after the last of ``statements``."""
        last = max((statement for statement in statements if statement is not None),
                   key=lambda statement: statement.lineno)
        self.src.insert_after(last, code)

    def define(self, kind: str, code: str) -> None:
        """Insert the definition ``code`` after the last one of its kind, or of the kinds written before it."""
        same = [statement for statement, _, _ in self._creations(kind)]
        if same:
            self.insert_after_all(same, code)
            return
        before = [statement for other in _DEFINITION_ORDER[:_DEFINITION_ORDER.index(kind)]
                  for statement, _, _ in self._creations(other)]
        self.insert_after_all([self.src.assignment(self.model_var), *before], f"\n{code}")

    # removing

    def delete_with_helpers(self, statements: Iterable[ast.stmt]) -> list[str]:
        """Delete ``statements`` and what only they used: a body, the function it runs, a condition.

        Returns the names of the functions deleted.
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
        return [statement.name for statement in every.values() if isinstance(statement, ast.FunctionDef)]

    def _helpers_of(self, statements: Sequence[ast.stmt]) -> dict[str, list[ast.stmt]]:
        """Helper variables and functions ``statements`` name, directly or not -> the statements that build each."""
        parts: dict[str, list[ast.stmt]] = {}
        pending = list(statements)
        while pending:
            for node in ast.walk(pending.pop()):
                if not isinstance(node, ast.Name) or node.id in parts:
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


def _elements_named(agent: Agent, path: str, kinds: Sequence[str] = tuple(_KINDS)) -> list[tuple[str, Any]]:
    """The elements of ``agent`` that ``path`` names: ``name``, or ``kind.name``."""
    def named(name: str, among: Iterable[str]) -> list[tuple[str, Any]]:
        return [(kind, element) for kind in among for element in getattr(agent, _KINDS[kind][0])
                if element.name == name]

    prefix, _, rest = path.partition(".")
    return named(path, kinds) or (named(rest, [prefix]) if prefix in kinds and rest else [])


def names_element(agent: Agent, path: str) -> bool:
    """Whether ``path`` names ``agent`` or something it holds, as ``rename`` and ``remove`` take it."""
    return path == agent.name or bool(_elements_named(agent, path))


def loose_ends(agent: Agent) -> list[str]:
    """What the agent holds and can never use: a state nothing leads to, tools without a state that calls them."""
    reached = [state for state in agent.states if state.initial] + [state for state, _ in agent.global_initial_states]
    for state in reached:  # grows as it is read
        reached += [transition.dest for transition in state.transitions if transition.dest not in reached]
    problems = [f"no transition leads to state '{state.name}': besser model add-transition FROM {state.name} "
                "--intent INTENT" for state in agent.states if state not in reached]
    problems += [f"the fallback of state '{state.name}' never runs: its transition {WORDS_FOR_FALLBACK} comes first"
                 for state in agent.states if state.fallback_body is not None and state.fallback_body.actions
                 and WORDS_FOR_FALLBACK in map(trigger_text, state.transitions)]
    cycle = _cycle_without_user(agent)
    if cycle:
        problems.append(f"{' -> '.join(cycle)} goes round without waiting for the user, for as long as its conditions "
                        "hold: let one of these states wait for an intent")
    if not any(isinstance(state, ReasoningState) for state in agent.states):
        unused = [f"{kind} '{element.name}'" for kind in ("tool", "skill", "workspace")
                  for element in getattr(agent, _KINDS[kind][0])]
        if unused:
            problems.append(f"only a reasoning state uses {', '.join(unused)}, and the agent has none: besser model "
                            "add-reasoning-state NAME")
    return problems


def _cycle_without_user(agent: Agent) -> list[str]:
    """The states of a cycle whose transitions all go without an event of the user, the first one twice; empty
    when there is none. BAF checks such a transition all the time."""
    ways = {state.name: [transition.dest.name for transition in state.transitions if transition.event is None]
            for state in agent.states}
    for start in ways:
        paths = [[start]]
        seen = set()
        while paths:
            path = paths.pop()
            for dest in ways.get(path[-1], ()):
                if dest == start:
                    return [*path, start]
                if dest not in seen:
                    seen.add(dest)
                    paths.append([*path, dest])
    return []


def _quoted(names: Iterable[str]) -> str:
    return ", ".join(f"'{name}'" for name in names)


# ── code given on the command line ───────────────────────────────────────────


def _function(code: str, what: str, first_parameter: str | None = None) -> tuple[ast.FunctionDef, str]:
    """The one function ``code`` defines, and its text with the body on lines of its own.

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
        raise EditError(f"{what}: write one function (def name({first_parameter or '...'}): ...), "
                        "with the imports it needs inside it")
    parameters = [argument.arg for argument in functions[0].args.args]
    if first_parameter and parameters != [first_parameter]:
        raise EditError(f"{what}: the function takes one parameter, '{first_parameter}'")
    return functions[0], ast.unparse(tree) if functions[0].body[0].lineno == functions[0].lineno else text


def _define_function(editor: AgentEditor, code: str, what: str) -> tuple[str, str]:
    """The text of the function ``code`` (of the session) as the file gets it, and its name there."""
    function, text = _function(code, what, "session")
    name = editor.free_name(function.name)
    if name != function.name:
        text = re.sub(rf"\bdef\s+{function.name}\b", f"def {name}", text, count=1)
    return f"\n\n{text}\n\n\n", name


def _lines(text: str) -> str:
    """A text of the command line: in one without a line break, ``\\n`` stands for one (a batch line holds none)
    and ``\\\\n`` for the two characters."""
    return text if "\n" in text else re.sub(r"\\\\n|\\n", lambda found: "\n" if len(found[0]) == 2 else "\\n", text)


def _text_code(text: str) -> str:
    """``text`` as a Python string: in triple quotes when it has several lines, so that the file stays readable."""
    if "\n" in text and "\\" not in text and '"""' not in text and not text.endswith('"'):
        return f'"""{text}"""'
    return _q(text)


def _call_code(callee: str, arguments: Sequence[tuple[str, str]]) -> str:
    return f"{callee}({', '.join(f'{name}={code}' for name, code in arguments)})"


# ── the operations ───────────────────────────────────────────────────────────


def add_agent(editor: AgentEditor, name: str) -> Edited:
    """Add an agent with one state, the initial one, to a file that has no agent."""
    if editor.model is not None:
        raise EditError(f"{editor.path.name} has an agent already ({editor.model.name})")
    if not name.isidentifier():
        raise EditError(f"'{name}' cannot name an agent: its code is written to {name}.py; use letters, digits and _")
    var, state = editor.free_name(_snake(name)), editor.free_name("idle")
    code = (f"# The agent {name}: its intents, states and transitions\n"
            f"{var} = {editor.agent_name('Agent')}(name={_q(name)})\n"
            f'{state} = {var}.new_state(name="idle", initial=True)\n')
    project = next((value for value in editor.namespace.values() if isinstance(value, Project)), None)
    if project is not None:  # only the models it lists are read
        statement = editor.src.assignment(editor.var_of(project) or "")
        models = _constructor_keyword(statement.value, "models") if _callee(getattr(statement, "value", None)) else None
        if models is None or not isinstance(models.value, (ast.List, ast.Set)):
            raise EditError(f"cannot find the models of the project in {editor.path.name}; add the agent by hand")
        editor.src.insert_before(statement, code, separate=True)
        editor.add_to_literal(models.value, var)
    else:
        text = editor.src.text
        end = len(text)
        editor.src.replace(end, end, ("" if text.endswith("\n") or not text else "\n") + f"\n{code}")

    def check(agent: Agent) -> str | None:
        return None if agent.name == name else f"the file has no agent {name}"

    return Edited(editor.finish(), f"added agent {name} with its initial state 'idle'", check)


def add_intent(editor: AgentEditor, name: str, sentences: Sequence[str], description: str | None) -> Edited:
    editor.refuse_taken("intent", name)
    code = f"{editor.free_name(_snake(name))} = {editor.model_var}.new_intent(name={_q(name)}"
    if sentences:
        code += ", training_sentences=[\n" + "".join(f"    {_q(sentence)},\n" for sentence in sentences) + "]"
    if description:
        code += f", description={_q(description)}"
    editor.define("intent", f"{code})\n")
    warnings = [] if sentences or description else \
        [f"intent '{name}' has no training sentences and no description: nothing tells it apart (add-sentences)"]

    def check(agent: Agent) -> str | None:
        intent = next((i for i in agent.intents if i.name == name), None)
        return None if intent is not None and intent.training_sentences == list(sentences) else f"no intent {name}"

    count = f"{len(sentences)} training sentence{'' if len(sentences) == 1 else 's'}"
    return Edited(editor.finish(), f"added intent '{name}' ({count})", check, warnings)


def _sentences(editor: AgentEditor, intent_name: str) -> tuple[Any, ast.Call, ast.expr | None]:
    """An intent, the call that creates it and the list of its training sentences there."""
    _, intent = editor.find(intent_name, ("intent",))
    _, call = editor.definition("intent", intent)
    value = editor.argument(call, "training_sentences", Agent.new_intent)
    if isinstance(value, ast.Constant) and value.value is None:
        return intent, call, None
    if value is not None and not isinstance(value, ast.List):
        raise EditError(f"the training sentences of '{intent_name}' are not written as a list; edit them by hand")
    return intent, call, value


def _set_sentences(editor: AgentEditor, intent: Any, call: ast.Call, literal: ast.expr | None,
                   sentences: Sequence[str], summary: str, added: Sequence[str] = ()) -> Edited:
    """Make ``sentences`` the training sentences of ``intent``; ``added``: those that join the ones written."""
    codes = [_q(sentence) for sentence in sentences]
    if literal is not None and _items(literal) and added:
        for sentence in added:
            editor.add_to_literal(literal, _q(sentence))
    elif literal is not None and _items(literal):
        editor.src.rewrite_items(literal, _items(literal), codes)
    else:
        editor.set_argument(call, "training_sentences", f"[{', '.join(codes)}]", Agent.new_intent)

    def check(agent: Agent) -> str | None:
        held = next((i.training_sentences for i in agent.intents if i.name == intent.name), None)
        return None if held == list(sentences) else f"the training sentences of {intent.name} are not those given"

    return Edited(editor.finish(), summary, check)


def add_sentences(editor: AgentEditor, intent_name: str, sentences: Sequence[str]) -> Edited:
    intent, call, literal = _sentences(editor, intent_name)
    new = [sentence for sentence in dict.fromkeys(sentences) if sentence not in intent.training_sentences]
    if not new:
        raise EditError(f"intent '{intent_name}' has {'this sentence' if len(sentences) == 1 else 'these sentences'} "
                        "already")
    every = [*intent.training_sentences, *new]
    return _set_sentences(editor, intent, call, literal, every,
                          f"added {_quoted(new)} to intent '{intent_name}' ({len(every)} training sentences)", new)


def set_sentences(editor: AgentEditor, intent_name: str, sentences: Sequence[str]) -> Edited:
    intent, call, literal = _sentences(editor, intent_name)
    return _set_sentences(editor, intent, call, literal, list(sentences),
                          f"intent '{intent_name}' now has {len(sentences)} training "
                          f"sentence{'' if len(sentences) == 1 else 's'}")


def _state_arguments(editor: AgentEditor, name: str) -> list[tuple[str, str]]:
    """The first arguments of a new state: the first state of an agent is its initial one."""
    editor.refuse_taken("state", name)
    return [("name", _q(name)), *([] if editor.model.states else [("initial", "True")])]


def _has_state(name: str) -> Callable[[Agent], str | None]:
    return lambda agent: None if any(state.name == name for state in agent.states) else f"no state {name}"


def add_state(editor: AgentEditor, name: str, reply: str | None, session_vars: bool) -> Edited:
    arguments = _state_arguments(editor, name)
    var = editor.free_name(_snake(name))
    editor.define("state", f"{var} = {_call_code(f'{editor.model_var}.new_state', arguments)}\n")
    summary = f"added state '{name}'" + (" (the initial one)" if len(arguments) > 1 else "")
    warnings: list[str] = []
    if session_vars and reply is None:
        raise EditError("--session-vars is for the text of --reply")
    if reply is not None:
        action = _action_code(editor, "text", reply, {"session_vars": session_vars}, warnings)
        _insert_body(editor, var, var, [action], fallback=False)
        summary += f" replying {_lines(reply)!r}"
    return Edited(editor.finish(), summary, _has_state(name), warnings)


def add_reasoning_state(editor: AgentEditor, name: str, llm: str | None, prompt: str | None,
                        max_steps: int | None) -> Edited:
    _require_llm(editor, llm, "a reasoning state")
    arguments = _state_arguments(editor, name)
    arguments += [(key, code) for key, value, code in (
        ("llm", llm, _q(llm or "")), ("system_prompt", prompt, _text_code(_lines(prompt or ""))),
        ("max_steps", max_steps, str(max_steps))) if value is not None]
    var = editor.free_name(_snake(name))
    editor.define("state", f"{var} = {_call_code(f'{editor.model_var}.new_reasoning_state', arguments)}\n")
    tools = len(editor.model.tools)
    summary = (f"added reasoning state '{name}' (LLM {llm or editor.model.default_llm_name}, "
               f"{tools} tool{'' if tools == 1 else 's'})")
    return Edited(editor.finish(), summary, _has_state(name))


def set_initial(editor: AgentEditor, state_name: str) -> Edited:
    """Make a state the initial one: the agent takes the first state created as its initial one, so the
    statement that creates it moves before the others."""
    _, state = editor.find(state_name, ("state",))
    if state.initial:
        raise EditError(f"'{state_name}' is the initial state already")
    statement, call = editor.definition("state", state)
    for other in editor.model.states:
        if other.initial:
            _, other_call = editor.definition("state", other)
            arguments = sorted([*other_call.args, *other_call.keywords], key=editor.src.start)
            keyword_ = _constructor_keyword(other_call, "initial")
            if keyword_ is None:
                raise EditError(f"'{other.name}' is made initial by position; write initial=True, then run this again")
            editor.src.remove_items(other_call, arguments, {arguments.index(keyword_)})
    first = min((editor.definition("state", other)[0] for other in editor.model.states), key=lambda s: s.lineno)
    text, offset = editor.src.segment(statement), editor.src.start(statement)
    close = editor.src.end(call) - 1 - offset
    head = text[:close].rstrip()
    moved = f"{head}{'' if head.endswith(',') else ','} initial=True{text[len(head):]}\n"
    editor.src.delete_statement(statement)
    editor.src.insert_before(first, moved, separate=False)

    def check(agent: Agent) -> str | None:
        initial = [held.name for held in agent.states if held.initial]
        return None if initial == [state_name] else f"the initial state is {', '.join(initial) or 'none'}"

    return Edited(editor.finish(), f"'{state_name}' is now the initial state", check)


# replies


def _require_llm(editor: AgentEditor, llm: str | None, what: str) -> None:
    if llm is not None:
        editor.find(llm, ("llm",))
    elif not editor.model.llms:
        raise EditError(f"{what} needs an LLM and the agent has none: besser model add-llm gpt-4o-mini "
                        "--provider openai")


def _action_code(editor: AgentEditor, kind: str, text: str | None, options: dict[str, Any],
                 warnings: list[str]) -> str:
    """The action of a reply of ``kind`` as the file gets it."""
    class_name, text_argument, session_argument = _REPLIES[kind]
    if text is None and kind in _NEEDS_TEXT:
        raise EditError(f"a {kind} reply needs {'the URL to read' if kind == 'web' else 'its text'}")
    llm, rag, sql = options.get("llm"), options.get("rag"), options.get("sql")
    if kind in _ASKS_LLM and sql is None:
        _require_llm(editor, llm, f"a {kind} reply")
    elif llm is not None:
        raise EditError(f"a {kind} reply asks no LLM: drop --llm")
    arguments: list[tuple[str, str]] = []
    if kind == "rag":
        editor.find(rag or "", ("rag",))
        arguments.append(("rag_db_name", _q(rag)))
    if kind == "options":
        arguments.append(("options", f"[{', '.join(map(_q, options['options']))}]"))
    if kind == "db" and sql is not None:
        if text is not None:
            raise EditError("a db reply with --sql takes no text: the query is all it runs")
        arguments += [("db_query_mode", '"sql"'), ("db_sql_query", _q(sql))]
    if kind == "db" and text is not None:
        arguments.append(("input_prompt_mode", '"custom"'))
    if text is not None:
        arguments.append((text_argument, _text_code(_lines(text))))
    if llm is not None:
        arguments.append(("llm_name", _q(llm)))
    placeholders = re.findall(r"\{[A-Za-z_]\w*\}", text or "")
    if options.get("session_vars"):
        if session_argument is None or text is None:
            raise EditError(f"a {kind} reply has no text to fill from the session: drop --session-vars")
        arguments.append((session_argument, "True"))
    elif placeholders and session_argument is not None:
        warnings.append(f"{', '.join(dict.fromkeys(placeholders))} is sent as written: with --session-vars it is "
                        "filled from the session")
    if options.get("save_as") is not None:
        if kind not in _SAVED:
            raise EditError(f"--save-as keeps the answer of an {', '.join(_SAVED)} reply, not of a {kind} one")
        arguments.append(("store_in_session", _q(options["save_as"])))
    return _call_code(editor.agent_name(class_name), arguments)


def _reply_kind(given: str | None, options: dict[str, Any]) -> str:
    """The kind of reply: ``--as``, else the one an option belongs to."""
    implied = [kind for option, kind in (("options", "options"), ("rag", "rag"), ("sql", "db")) if options.get(option)]
    if given is None:
        kind = implied[0] if implied else "llm" if options.get("llm") else "text"
    else:
        kind = given
    if [other for other in implied if other != kind]:
        raise EditError(f"--{'sql' if implied[-1] == 'db' else implied[-1]} is for a {implied[-1]} reply, not a "
                        f"{kind} one")
    for option in ("options", "rag"):
        if kind == option and not options.get(option):
            raise EditError(f"--as {kind} needs --{option}")
    return kind


def _insert_body(editor: AgentEditor, var: str, body_base: str, actions: Sequence[str], fallback: bool,
                 function: tuple[str, str] | None = None, before: ast.stmt | None = None) -> None:
    """Write a body for the state of variable ``var``: at ``before``, else after the bodies the file has (and
    its states)."""
    suffix = "fallback_body" if fallback else "body"
    body_var = editor.free_name(f"{body_base}_{suffix}")
    given = f"callable={function[1]}" if function else f"actions=[{', '.join(actions)}]"
    code = (f"{function[0] if function else ''}"
            f"{body_var} = {editor.machine_name('Body')}(name={_q(body_var)}, {given})\n"
            f"{var}.set_{suffix}({body_var})\n")
    if before is not None:
        editor.src.insert_before(before, code, separate=False)
        return
    own = editor.src.assignment(var)  # None for a state this operation adds
    states = [statement for statement, _, _ in editor._creations("state")]
    bodies = [statement for state in editor.model.states if editor.var_of(state)
              for statement in editor.statements_on(editor.var_of(state))
              if _callee(getattr(statement, "value", None)) in ("set_body", "set_fallback_body")]
    if not states and not bodies:  # the state added is the first: its definition goes to the same place
        others = [statement for kind in _DEFINITION_ORDER for statement, _, _ in editor._creations(kind)]
        editor.insert_after_all([editor.src.assignment(editor.model_var), *others], code)
        return
    editor.insert_after_all([own, *states, *bodies], code)


def _body_statements(editor: AgentEditor, state: Any, fallback: bool) -> list[ast.stmt]:
    """The statements that give ``state`` its body (or fallback body)."""
    setter = "set_fallback_body" if fallback else "set_body"
    return [statement for statement in editor.statements_on(editor.require_var("state", state))
            if _callee(getattr(statement, "value", None)) == setter]


def _reply_state(editor: AgentEditor, state_name: str) -> Any:
    _, state = editor.find(state_name, ("state",))
    if isinstance(state, ReasoningState):
        raise EditError(f"'{state_name}' is a reasoning state: its LLM answers (besser model set-option {state_name} "
                        "system_prompt=... changes how)")
    return state


def _reply(editor: AgentEditor, state_name: str, text: str | None, as_kind: str | None, code: str | None,
           fallback: bool, replace: bool, options: dict[str, Any]) -> Edited:
    state = _reply_state(editor, state_name)
    var = editor.require_var("state", state)
    attribute = "fallback_body" if fallback else "body"
    body = getattr(state, attribute)
    held = len(body.actions) if body is not None else 0
    warnings: list[str] = []
    function = None
    if code is not None:
        if text is not None or as_kind is not None or any(options.values()):
            raise EditError("--code is the whole reply: give it no text and no other option")
        function = _define_function(editor, code, "--code")
        action, described = "", f"run {function[1]}()"
    else:
        kind = _reply_kind(as_kind, options)
        action = _action_code(editor, kind, text, options, warnings)
        described = {"text": "reply", "options": "offer"}.get(kind, f"reply ({kind})")
        described += f" {', '.join(options['options'])}" if kind == "options" else f" {_lines(text)!r}" if text else ""
    setters = _body_statements(editor, state, fallback)
    if held and len(setters) != 1:
        raise EditError(f"cannot find where the {attribute.replace('_', ' ')} of '{state_name}' is set; "
                        "edit it by hand")
    if held and not replace:
        _append_action(editor, var, attribute, setters[0], action, function)
    else:
        lost = editor.delete_with_helpers(setters)
        warnings += [f"removed the function {name}(), which only that body ran" for name in lost]
        _insert_body(editor, var, _snake(state_name), [action], fallback, function, setters[0] if setters else None)
    expected = 1 if replace else held + 1

    def check(agent: Agent) -> str | None:
        new = next((getattr(s, attribute) for s in agent.states if s.name == state_name), None)
        return None if new is not None and len(new.actions) == expected else \
            f"the {attribute.replace('_', ' ')} of {state_name} does not hold it"

    then = "when no transition matches, " if fallback else ""
    verb = "now only" if replace and held else "also" if held else "will"
    return Edited(editor.finish(), f"state '{state_name}': {then}{verb} {described}", check, warnings)


def _append_action(editor: AgentEditor, var: str, attribute: str, setter: ast.stmt, action: str,
                   function: tuple[str, str] | None) -> None:
    """Add an action to the body ``setter`` sets: in its ``actions`` list, else with ``add_action`` after it."""
    if function:
        action = f"{editor.machine_name('CustomCodeAction')}(callable={function[1]})"
    given = setter.value.args[0] if setter.value.args else None
    definition = editor.src.assignment(given.id) if isinstance(given, ast.Name) else None
    call = definition.value if definition is not None else given
    actions = _constructor_keyword(call, "actions") if _callee(call) == "Body" else None
    added = [statement for statement in editor.statements_on(given.id)] if isinstance(given, ast.Name) else []
    # Not an action whose text has several lines: an item of a list is indented, its text with it.
    if actions is not None and isinstance(actions.value, ast.List) and not function and not added \
            and "\n" not in action:
        editor.add_to_literal(actions.value, action)
        return
    target = given.id if isinstance(given, ast.Name) else f"{var}.{attribute}"
    last = max([statement for statement in [definition, *added] if statement is not None] or [setter],
               key=lambda statement: statement.lineno)
    editor.src.insert_after(last, f"{function[0] if function else ''}{target}.add_action({action})\n")


def add_reply(editor: AgentEditor, state: str, text: str | None, as_kind: str | None, code: str | None,
              fallback: bool, **options: Any) -> Edited:
    return _reply(editor, state, text, as_kind, code, fallback, False, options)


def set_reply(editor: AgentEditor, state: str, text: str | None, as_kind: str | None, code: str | None,
              fallback: bool, **options: Any) -> Edited:
    return _reply(editor, state, text, as_kind, code, fallback, True, options)


def remove_reply(editor: AgentEditor, state: str, fallback: bool) -> Edited:
    element = _reply_state(editor, state)
    attribute = "fallback_body" if fallback else "body"
    setters = _body_statements(editor, element, fallback)
    if not setters:
        raise EditError(f"state '{state}' has no {attribute.replace('_', ' ')}")
    lost = editor.delete_with_helpers(setters)

    def check(agent: Agent) -> str | None:
        body = next((getattr(s, attribute) for s in agent.states if s.name == state), None)
        return None if body is None or not body.actions else f"state {state} still has it"

    return Edited(editor.finish(), f"state '{state}' no longer replies"
                                   + (" when no transition matches" if fallback else ""), check,
                  [f"removed the function {name}(), which only that body ran" for name in lost])


# transitions


def _given_trigger(trigger: dict[str, Any]) -> tuple[str | None, Any]:
    """The one trigger option given and its value, ``None`` when there is none."""
    given = [name for name, value in trigger.items() if value not in (None, False)]
    if len(given) > 1:
        raise EditError(f"a transition has one trigger: {' or '.join('--' + name.replace('_', '-') for name in given)}")
    return (given[0], trigger[given[0]]) if given else (None, None)


def _comparison(text: str) -> tuple[str, str, Any]:
    """``age >= 18`` -> the variable, the operator and the value."""
    match = _WHEN.match(text)
    if not match:
        raise EditError(f"--when '{text}': write NAME OPERATOR VALUE (== != > >= < <=) on a session variable, "
                        "e.g. 'age >= 18'")
    try:
        target = ast.literal_eval(match["value"])
    except (ValueError, SyntaxError):
        target = {"true": True, "false": False}.get(match["value"].lower(), match["value"])
    return match["name"], match["op"], target


def _trigger_words(name: str | None, value: Any) -> str:
    """A trigger option in the words ``trigger_text`` has for its transition; ``condition``: the function's name."""
    if name == "intent":
        return f"on {value}"
    if name == "no_match":
        return WORDS_FOR_FALLBACK
    if name == "on_file":
        return f"on a file{' of type ' + ', '.join(value) if value else ''}"
    if name == "when":
        variable, symbol, target = _comparison(value)
        return f"when {variable_condition(variable, _OPERATORS[symbol], target)}"
    return f"when {value}()" if name == "condition" else "at once"


def _trigger(editor: AgentEditor, source_var: str, trigger: dict[str, Any]) -> tuple[str, str, str, list[ast.stmt]]:
    """How the file starts a transition on ``trigger``: code to put before it, the start of the statement, the
    trigger in words, and the statements it must come after."""
    name, value = _given_trigger(trigger)
    words = _trigger_words(name, value)
    if name is None:
        return "", source_var, words, []
    if name == "intent":
        _, intent = editor.find(value, ("intent",))
        statement, _ = editor.definition("intent", intent)
        return "", f"{source_var}.when_intent_matched({editor.require_var('intent', intent)})", words, [statement]
    if name == "no_match":
        return "", f"{source_var}.when_no_intent_matched()", words, []
    if name == "on_file":
        types = f"[{', '.join(map(_q, value))}]" if value else ""
        return "", f"{source_var}.when_file_received({types})", words, []
    if name == "when":
        variable, symbol, target = _comparison(value)
        code = _q(target) if isinstance(target, str) else repr(target)
        start = _call_code(f"{source_var}.when_variable_matches_operation", [
            ("var_name", _q(variable)), ("operation", editor.operator_code(symbol)), ("target", code)])
        return "", start, words, []
    text, function = _define_function(editor, value, "--condition")
    var = editor.free_name(f"{function}_condition")
    before = f"{text}{var} = {editor.machine_name('Condition')}(name={_q(function)}, callable={function})\n"
    return before, f"{source_var}.when_condition({var})", _trigger_words("condition", function), []


def add_transition(editor: AgentEditor, source: str, dest: str, **trigger: Any) -> Edited:
    _, source_state = editor.find(source, ("state",))
    _, dest_state = editor.find(dest, ("state",))
    existing = {trigger_text(transition): transition for transition in source_state.transitions}
    before, start, words, after = _trigger(editor, editor.require_var("state", source_state), trigger)
    same = existing.get(words)
    if same is not None:
        raise EditError(f"'{source}' goes to '{same.dest.name}' {words} already: to change where, besser model "
                        f"remove-transition {source} {same.dest.name} first")
    if words != "at once" and "at once" in existing:
        raise EditError(f"'{source}' goes to '{existing['at once'].dest.name}' at once, so nothing else can happen "
                        f"in it: besser model remove-transition {source} {existing['at once'].dest.name} first")
    if words == "at once" and existing:
        raise EditError(f"'{source}' has transitions that wait for the user ({'; '.join(existing)}): one that does "
                        "not would leave them out. Give this one a trigger (--intent, --no-match, --when, ...)")
    states = [statement for statement, _, _ in editor._creations("state")]
    own = [statement for statement, _ in editor.transitions(source_state)]
    on_states = [statement for state in editor.model.states if editor.var_of(state)
                 for statement in editor.statements_on(editor.var_of(state))]
    code = f"{before}{start}.go_to({editor.require_var('state', dest_state)})\n"
    editor.insert_after_all([*states, *after, *(own or on_states)], code)
    expected = len(source_state.transitions) + 1

    def check(agent: Agent) -> str | None:
        state = next((s for s in agent.states if s.name == source), None)
        return None if state is not None and len(state.transitions) == expected \
            and state.transitions[-1].dest.name == dest else f"no transition from {source} to {dest}"

    return Edited(editor.finish(), f"added transition {source} -> {dest} {words}", check)


def remove_transition(editor: AgentEditor, source: str, dest: str, **trigger: Any) -> Edited:
    _, state = editor.find(source, ("state",))
    editor.find(dest, ("state",))
    between = [(statement, transition) for statement, transition in editor.transitions(state)
               if transition.dest.name == dest]
    name, value = _given_trigger(trigger)
    found = [item for item in between if name is None or trigger_text(item[1]) == _trigger_words(name, value)]
    if not found:
        held = f" (there is one {' and one '.join(trigger_text(t) for _, t in between)})" if between else ""
        raise EditError(f"no transition from '{source}' to '{dest}'"
                        + (f" {_trigger_words(name, value)}" if name else "") + held)
    if len(found) > 1:
        raise EditError(f"'{source}' goes to '{dest}' {' and '.join(trigger_text(t) for _, t in found)}: "
                        "name one by its trigger, as add-transition takes it (--condition by the function's name)")
    statement, transition = found[0]
    words = trigger_text(transition)
    editor.delete_with_helpers([statement])
    expected = len(state.transitions) - 1

    def check(agent: Agent) -> str | None:
        held = next((s for s in agent.states if s.name == source), None)
        return None if held is not None and len(held.transitions) == expected else "the transition is still there"

    return Edited(editor.finish(), f"removed transition {source} -> {dest} {words}", check)


# LLMs, tools, skills, workspaces, RAG


def add_llm(editor: AgentEditor, name: str, provider: str, parameters: Sequence[str], default: bool) -> Edited:
    editor.refuse_taken("llm", name)
    code = f"{editor.free_name(_snake(name))} = {editor.model_var}.new_llm(name={_q(name)}, provider={_q(provider)}"
    values = dict(_key_value(parameter) for parameter in parameters)
    if values:
        code += ", parameters={" + ", ".join(f"{_q(key)}: {value!r}" for key, value in values.items()) + "}"
    code += ")\n"
    becomes_default = default or editor.model.default_llm_name is None
    if default and editor.model.default_llm_name is not None:
        for statement in _default_llm_statements(editor):
            editor.src.delete_statement(statement)
        code += f"{editor.model_var}.set_default_llm({_q(name)})\n"
    editor.define("llm", code)
    if not editor.model.llms:
        _drop_placeholder_default(editor)

    def check(agent: Agent) -> str | None:
        held = any(llm.name == name for llm in agent.llms)
        return None if held and (agent.default_llm_name == name) is becomes_default else f"LLM {name} is not set up"

    return Edited(editor.finish(), f"added LLM {name} ({provider}{', the default' if becomes_default else ''}); "
                                   f"its key goes in the generated config.yaml (keep it out of git)", check)


def _drop_placeholder_default(editor: AgentEditor) -> None:
    """Delete the ``default_llm = None`` that ``besser convert`` writes for an agent without an LLM."""
    statement = editor.src.assignment("default_llm")
    if statement is not None and isinstance(statement.value, ast.Constant) and statement.value.value is None \
            and not _references_outside(editor, "default_llm", statement):
        editor.src.delete_statement(statement)


def _references_outside(editor: AgentEditor, name: str, statement: ast.stmt) -> bool:
    return any(editor.src.top_statement(node) is not statement for node in _references(editor, {name}))


def _default_llm_statements(editor: AgentEditor) -> list[ast.stmt]:
    return [statement for statement in editor.statements_on(editor.model_var)
            if _callee(getattr(statement, "value", None)) == "set_default_llm"]


def set_default_llm(editor: AgentEditor, name: str) -> Edited:
    editor.find(name, ("llm",))
    if editor.model.default_llm_name == name:
        raise EditError(f"{name} is the default LLM already")
    for statement in _default_llm_statements(editor):
        editor.src.delete_statement(statement)
    editor.insert_after_all([statement for statement, _, _ in editor._creations("llm")],
                            f"{editor.model_var}.set_default_llm({_q(name)})\n")

    def check(agent: Agent) -> str | None:
        return None if agent.default_llm_name == name else f"the default LLM is {agent.default_llm_name}"

    return Edited(editor.finish(), f"{name} is now the default LLM", check)


def _has(kind: str, name: str) -> Callable[[Agent], str | None]:
    return lambda agent: None if any(e.name == name for e in getattr(agent, _KINDS[kind][0])) else f"no {kind} {name}"


def add_tool(editor: AgentEditor, code: str, description: str | None) -> Edited:
    function, text = _function(code, "--code")
    name = function.name
    editor.refuse_taken("tool", name)
    description = description or (ast.get_docstring(function) or "").split("\n")[0]
    if not description:
        raise EditError(f"tool '{name}' needs a description, which tells the LLM when to call it: --description, or "
                        "a docstring")
    editor.define("tool", _call_code(f"{editor.model_var}.new_tool", [
        ("name", _q(name)), ("description", _q(description)), ("code", _text_code(text + "\n"))])
        + "\n")
    return Edited(editor.finish(), f"added tool {name}(): {description}", _has("tool", name))


def add_skill(editor: AgentEditor, name: str, content: str, description: str | None) -> Edited:
    editor.refuse_taken("skill", name)
    arguments = [("name", _q(name)), ("content", _text_code(_lines(content)))]
    arguments += [("description", _q(description))] if description else []
    editor.define("skill", _call_code(f"{editor.model_var}.new_skill", arguments) + "\n")
    return Edited(editor.finish(), f"added skill '{name}'", _has("skill", name))


def add_workspace(editor: AgentEditor, name: str, path: str, description: str | None, read_only: bool) -> Edited:
    editor.refuse_taken("workspace", name)
    arguments = [("name", _q(name)), ("path", _q(path))]
    arguments += [("description", _q(description))] if description else []
    arguments += [("writable", "False")] if read_only else []
    editor.define("workspace", _call_code(f"{editor.model_var}.new_workspace", arguments) + "\n")
    summary = f"added workspace '{name}' on {path} ({'read only' if read_only else 'the agent can change its files'})"
    return Edited(editor.finish(), summary, _has("workspace", name))


def add_rag(editor: AgentEditor, name: str, llm: str | None, embedding: str, prompt: str | None) -> Edited:
    # Imported here: only this operation needs the generator.
    from besser.generators.agents.baf_generator import rag_folder

    editor.refuse_taken("rag", name)
    _require_llm(editor, llm, "a RAG")
    slug = re.sub(r"\W+", "_", _snake(name)).strip("_") or "rag"
    store, splitter = editor.free_name(f"{slug}_store"), editor.free_name(f"{slug}_splitter")
    arguments = [("name", _q(name)), ("vector_store", store), ("splitter", splitter),
                 ("llm_name", _q(llm or editor.model.default_llm_name))]
    arguments += [("llm_prompt", _text_code(_lines(prompt)))] if prompt else []
    editor.define("rag", (
        f"{store} = {editor.agent_name('RAGVectorStore')}(embedding_provider={_q(embedding)})\n"
        f"{splitter} = {editor.agent_name('RAGTextSplitter')}(splitter_type=\"recursive_character\", chunk_size=1000, "
        "chunk_overlap=100)\n"
        f"{editor.free_name(slug)} = {_call_code(f'{editor.model_var}.new_rag', arguments)}\n"))
    return Edited(editor.finish(), f"added RAG '{name}': its PDF files go in the generated folder {rag_folder(name)}/",
                  _has("rag", name))


# any element


def _key_value(text: str) -> tuple[str, Any]:
    """``key=value`` -> the key and the value as Python reads it (a number, true, none), else as text."""
    key, separator, value = text.partition("=")
    if not separator or not key.strip():
        raise EditError(f"'{text}': write NAME=VALUE")
    try:
        return key.strip(), ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return key.strip(), {"true": True, "false": False, "none": None}.get(value.lower(), value)


def _typed(key: str, text: str, annotation: Any) -> Any:
    """The value ``text`` of an option whose argument is annotated ``annotation``."""
    types = set(typing.get_args(annotation) or (annotation,))
    if text.lower() == "none" and type(None) in types:
        return None
    if bool in types:
        if text.lower() in ("true", "false"):
            return text.lower() == "true"
        raise EditError(f"{key} is true or false, not '{text}'")
    for number in (int, float):
        if number in types:
            try:
                return number(text)
            except ValueError:
                raise EditError(f"{key} is a number, not '{text}'") from None
    return text


def set_option(editor: AgentEditor, path: str, options: Sequence[str]) -> Edited:
    """Change arguments of the call that creates an element: an LLM's provider, a reasoning state's prompt."""
    kind, element = editor.find(path)
    if kind == "state" and not isinstance(element, ReasoningState):
        raise EditError(f"state '{element.name}' has no options: set-reply changes what it says, add-transition and "
                        "remove-transition where it goes, set-initial makes it the first")
    method = _OPTION_METHODS[kind]
    parameters = {name: parameter for name, parameter in inspect.signature(method).parameters.items()
                  if name not in _NOT_OPTIONS}
    _, call = editor.definition(kind, element)
    values: dict[str, Any] = {}
    nested: dict[str, Any] = {}
    for option in options:
        key, separator, text = option.partition("=")
        if kind == "llm" and key.startswith("parameters.") and separator:
            nested.update([_key_value(option.removeprefix("parameters."))])
            continue
        if not separator or key not in parameters:
            known = [*parameters, *(["parameters.NAME"] if kind == "llm" else [])]
            raise EditError(f"'{option}': write OPTION=VALUE; a {'reasoning state' if kind == 'state' else kind} has "
                            f"the options {', '.join(known)}")
        value = _typed(key, text, parameters[key].annotation)
        values[key] = _lines(value) if isinstance(value, str) else value
        if key == "llm" or key == "llm_name":
            editor.find(text, ("llm",))
        if key == "provider" and text not in PROVIDERS:
            raise EditError(f"'{text}' is not a provider: {', '.join(PROVIDERS)}")
    for key, value in values.items():
        editor.set_argument(call, key, _text_code(value) if isinstance(value, str) else repr(value), method)
    if nested:
        held = {**element.parameters, **nested}
        written = editor.argument(call, "parameters", method)
        if written is not None and not isinstance(written, ast.Dict):
            raise EditError(f"the parameters of '{path}' are not written as a dict; edit them by hand")
        editor.set_argument(call, "parameters",
                            "{" + ", ".join(f"{_q(key)}: {value!r}" for key, value in held.items()) + "}", method)

    def check(agent: Agent) -> str | None:
        _, new = next(iter(_elements_named(agent, path)), (None, None))
        wrong = [key for key, value in values.items() if key != "provider" and getattr(new, key, None) != value]
        wrong += [key for key, value in nested.items() if getattr(new, "parameters", {}).get(key) != value]
        return f"{', '.join(wrong)} of {path} did not change" if wrong else None

    return Edited(editor.finish(), f"{kind} '{element.name}': {', '.join(options)}", check)


def rename(editor: AgentEditor, path: str, new_name: str, keep_pages: bool = False) -> Edited:
    if keep_pages:
        raise EditError("--keep-pages is for a class, not for an agent")
    if path == editor.model.name and not _elements_named(editor.model, path):
        return _rename_agent(editor, new_name)
    kind, element = editor.find(path)
    old = element.name
    if kind == "tool":
        raise EditError(f"a tool is named after its function: remove '{old}' and add it with the new name")
    editor.refuse_taken(kind, new_name)
    _, call = editor.definition(kind, element)
    _replace_string(editor, _name_argument(call), new_name)
    var = editor.var_of(element)
    new_var = _renamed_variable(editor, var, old, new_name) if var else None
    if new_var:
        _rename_variable(editor, var, new_var)
    if kind == "state":
        _rename_bodies(editor, old, new_name)
        editor.set_heading(element, new_name)
    if kind in ("llm", "rag"):
        _rename_uses(editor, kind, old, new_name)

    def check(agent: Agent) -> str | None:
        names = [held.name for held in getattr(agent, _KINDS[kind][0])]
        return None if new_name in names and old not in names else f"{old} is not renamed"

    return Edited(editor.finish(), f"renamed {kind} '{old}' to '{new_name}'", check)


def _replace_string(editor: AgentEditor, node: ast.Constant, value: str) -> None:
    editor.src.replace(editor.src.start(node), editor.src.end(node),
                       _string_code(editor.src.segment(node), node.value, value))


def _rename_agent(editor: AgentEditor, new_name: str) -> Edited:
    if not new_name.isidentifier():
        raise EditError(f"'{new_name}' cannot name an agent: its code is written to {new_name}.py; use letters, "
                        "digits and _")
    old = editor.model.name
    statement = editor.src.assignment(editor.model_var)
    name = _name_argument(statement.value) if _callee(getattr(statement, "value", None)) == "Agent" else None
    if name is None:
        raise EditError(f"cannot find where the agent '{old}' is written in {editor.path.name}; edit it by hand")
    _replace_string(editor, name, new_name)
    new_var = _renamed_variable(editor, editor.model_var, old, new_name)
    if new_var:
        _rename_variable(editor, editor.model_var, new_var)

    def check(agent: Agent) -> str | None:
        return None if agent.name == new_name else f"the agent is still {agent.name}"

    return Edited(editor.finish(), f"renamed agent '{old}' to '{new_name}' (its code is written to {new_name}.py)",
                  check)


def _rename_bodies(editor: AgentEditor, old: str, new: str) -> None:
    """The bodies named after a renamed state follow it, with their variables."""
    for suffix in ("_body", "_fallback_body"):
        for node in ast.walk(editor.src.tree):
            name = _name_argument(node) if _callee(node) == "Body" else None
            if name is not None and name.value == old + suffix:
                _replace_string(editor, name, new + suffix)
        var, new_var = _snake(old) + suffix, _snake(new) + suffix
        bindings = [statement for statement in editor.src.tree.body if _binds(statement, var)]
        if bindings and new_var.isidentifier() and new_var not in editor.namespace \
                and not any(isinstance(statement, ast.FunctionDef) for statement in bindings):
            _rename_variable(editor, var, new_var)


def _rename_uses(editor: AgentEditor, kind: str, old: str, new: str) -> None:
    """Replies, states and RAGs name an LLM or a RAG by its name: they follow a rename."""
    keywords = ("llm_name", "llm") if kind == "llm" else ("rag_db_name",)
    for node in ast.walk(editor.src.tree):
        if not isinstance(node, ast.Call):
            continue
        values = [keyword_.value for keyword_ in node.keywords if keyword_.arg in keywords]
        if _callee(node) == ("set_default_llm" if kind == "llm" else "RAGReply"):
            values += node.args[:1]
        for value in values:
            if isinstance(value, ast.Constant) and value.value == old:
                _replace_string(editor, value, new)


def remove(editor: AgentEditor, path: str) -> Edited:
    if path == editor.model.name and not _elements_named(editor.model, path):
        raise EditError(f"'{path}' is the agent itself: delete it from {editor.path.name} by hand")
    kind, element = editor.find(path)
    if kind == "state" and element.initial:
        raise EditError(f"'{element.name}' is the initial state: make another one initial first (besser model "
                        "set-initial STATE)")
    statement, _ = editor.definition(kind, element)
    doomed = [statement]
    var = editor.var_of(element)
    state_vars = {editor.var_of(state) for state in editor.model.states} - {None}
    gone: list[str] = []
    if var is not None:
        for node in _references(editor, {var}):
            user = editor.src.top_statement(node)
            if user is statement:
                continue
            if _root(user) not in state_vars:
                raise EditError(f"line {user.lineno} of {editor.path.name} uses '{element.name}' too; edit it by hand")
            doomed.append(user)
    if kind in ("state", "intent"):
        for state in editor.model.states:
            if state is element:
                continue
            gone += [f"{state.name} -> {transition.dest.name}" for transition_statement, transition
                     in (editor.transitions(state) if editor.var_of(state) else ())
                     if any(transition_statement is user for user in doomed)]
    if kind == "state":
        editor.set_heading(element, None)
    if kind == "llm":
        doomed += [s for s in _default_llm_statements(editor)
                   if s.value.args and isinstance(s.value.args[0], ast.Constant)
                   and s.value.args[0].value == element.name]
    if kind == "tool":  # besser convert writes the tool's function beside it
        doomed += [s for s in editor.src.tree.body if isinstance(s, ast.FunctionDef) and s.name == element.name
                   and not editor._statements_naming(s.name)]
    if kind == "rag":
        used = [state.name for state in editor.model.states for body in (state.body, state.fallback_body)
                if body is not None and any(getattr(action, "rag_db_name", None) == element.name
                                            for action in body.actions)]
        if used:
            raise EditError(f"state {_quoted(dict.fromkeys(used))} replies from '{element.name}': change its reply "
                            "first (besser model set-reply)")
    lost = editor.delete_with_helpers(doomed)
    name = element.name

    def check(agent: Agent) -> str | None:
        return f"{name} is still there" if any(e.name == name for e in getattr(agent, _KINDS[kind][0])) else None

    return Edited(editor.finish(), f"removed {kind} '{name}'"
                  + (f" and the transitions {', '.join(gone)}" if gone else ""), check,
                  [f"removed the function {function}(), which only '{name}' ran" for function in lost
                   if function != name])


# Operation name -> what it does, the arguments it takes (for help and batch lines) and its function.
_REPLY_ARGUMENTS = ("STATE [TEXT] [--as KIND] [--llm NAME] [--rag NAME] [--options A B] [--sql QUERY] "
                    "[--code CODE] [--fallback] [--session-vars] [--save-as KEY]")
AGENT_OPERATIONS: dict[str, tuple[str, Callable[..., Edited]]] = {
    "add-agent": ("add a conversational agent to a file that has none: NAME", add_agent),
    "add-intent": ("add an intent: NAME [SENTENCE...] [--description TEXT]", add_intent),
    "add-sentences": ("add training sentences to an intent: INTENT SENTENCE...", add_sentences),
    "set-sentences": ("set the training sentences of an intent, all of them: INTENT SENTENCE...", set_sentences),
    "add-state": ("add a state: NAME [--reply TEXT [--session-vars]]", add_state),
    "add-reasoning-state": ("add a state where an LLM plans and calls the agent's tools: NAME [--llm NAME] "
                            "[--prompt TEXT] [--max-steps N]", add_reasoning_state),
    "set-initial": ("make a state the one a conversation starts in: STATE", set_initial),
    "add-reply": (f"add a reply to what a state does: {_REPLY_ARGUMENTS}", add_reply),
    "set-reply": ("replace what a state does by one reply (arguments of add-reply)", set_reply),
    "remove-reply": ("remove what a state does: STATE [--fallback]", remove_reply),
    "add-transition": ("add a transition: FROM TO [--intent INTENT | --no-match | --when CONDITION | --on-file "
                       "[TYPE...] | --condition CODE] (none: at once)", add_transition),
    "remove-transition": ("remove a transition: FROM TO, with its trigger as add-transition takes it when several "
                          "lead there (--condition NAME)", remove_transition),
    "add-llm": ("add an LLM, named as its provider names it: NAME [--provider PROVIDER] [--parameter NAME=VALUE...] "
                "[--default]", add_llm),
    "set-default-llm": ("set the LLM used where none is named: NAME", set_default_llm),
    "add-tool": ("add a Python function reasoning states can call: --code CODE [--description TEXT]", add_tool),
    "add-skill": ("add instructions (Markdown) for reasoning states: NAME CONTENT [--description TEXT]", add_skill),
    "add-workspace": ("give reasoning states a folder to work in: NAME PATH [--description TEXT] [--read-only]",
                      add_workspace),
    "add-rag": ("add a question-answering index over PDF files: NAME [--llm NAME] [--embedding PROVIDER] "
                "[--prompt TEXT]", add_rag),
    "set-option": ("change options of an LLM, reasoning state, tool, skill, workspace, RAG or intent: NAME "
                   "OPTION=VALUE...", set_option),
}
# The operations of a domain model that also work on an agent's elements.
SHARED_OPERATIONS: dict[str, Callable[..., Edited]] = {"rename": rename, "remove": remove}
