"""A generated method button against the handler of the method it calls.

The generated ``MethodButton`` posts ``{"params": {name: value}}`` and every
value is a scalar: a lookup sends the id of the selected record (a parameter
typed by a class in the model), an enum its value, any other parameter the text
of its form field. The generated handler reads those keys from its
``params: dict = Body(embed=True)``. A handler rewritten to require an object
for one of them (``if not isinstance(entry, dict): raise ...``, or
``entry["date"]``) refuses or crashes on every call the button makes.

Statically, nothing imported, and precision over recall: buttons are read only
while the app's MethodButton component still sends what the generated one does
(the raw value of each input), a handler only when it takes the ``Body()`` dict
the generator emits, and a key only when its value is refused unless it is a
dict or list, or used as a mapping, in code that runs on every call (not inside
a branch), with no type test on it anywhere in the handler and no earlier
``return`` or ``raise`` branch that examines it. A handler with a typed
(Pydantic) body is not read.
"""
from __future__ import annotations

import ast
import os
import re

from besser.spec_driven_agent.parsed_source import parse_source
from besser.spec_driven_agent.planning.action_inventory import collect_action_endpoints
from besser.spec_driven_agent.validation.frontend_bindings import literal_component_props
from besser.spec_driven_agent.validation.python_source import walk_app_tree

PREFIX = "api call: "
_FRONTEND_SUFFIXES = (".tsx", ".jsx", ".ts", ".js")
# MethodButton's own list (isLookupParameter): any other type is a lookup.
_PRIMITIVE_TYPES = frozenset({
    "number", "int", "integer", "float", "double", "decimal", "boolean", "bool", "date", "datetime",
    "datetime-local", "time", "string", "str", "text", "any",
})
_CONTAINER_TYPES = frozenset({"dict", "Dict", "Mapping", "MutableMapping", "list", "List"})
_TYPE_TESTS = frozenset({"isinstance", "type", "hasattr"})
_MAPPING_METHODS = frozenset({"get", "items", "keys", "values"})
# What a mapping read raises on a scalar: a try catching one of these, without raising again, handles it.
_SCALAR_READ_ERRORS = frozenset({"TypeError", "AttributeError", "KeyError", "LookupError", "Exception",
                                 "BaseException"})
# What the generated MethodButton passes to handleParamChange, one per input kind: a raw input value.
_RAW_INPUT_VALUES = frozenset({
    "e.target.value", "e.target.checked", "parseInt(e.target.value) || 0", "parseFloat(e.target.value) || 0",
    'e.target.value === "" ? "" : coerceLookupValue(e.target.value)',
})
_PARAM_CHANGE = re.compile(r"handleParamChange\((.*)$", re.MULTILINE)
_PARAM_CHANGE_CALL = re.compile(r"param\.name,\s*(?P<value>.+?)\)\}?\s*$")


def _route_key(route: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", route).strip("/")


def _sent(parameter: dict) -> str:
    """What the button sends for one parameter, in words."""
    kind = parameter.get("inputKind")
    type_name = str(parameter.get("type") or "")
    if kind == "enum" or parameter.get("options"):
        return "one of its values as a string"
    if kind == "lookup" or parameter.get("entity") or type_name.lower() not in _PRIMITIVE_TYPES:
        return f"the id of a selected {parameter.get('entity') or type_name} (a lookup of existing records)"
    return f"a {type_name or 'text'} value from a form field"


def _buttons(output_dir: str) -> list[tuple[str, int, dict]]:
    """``(file, line, props)`` of each MethodButton with a literal endpoint and parameters."""
    found = []
    for root, files in walk_app_tree(output_dir):
        for name in files:
            if not name.endswith(_FRONTEND_SUFFIXES):
                continue
            path = os.path.join(root, name)
            try:
                with open(path, encoding="utf-8", errors="ignore") as handle:
                    content = handle.read()
            except OSError:
                continue
            rel = os.path.relpath(path, output_dir).replace("\\", "/")
            for start, component, props in literal_component_props(content):
                if (component == "MethodButton" and isinstance(props.get("endpoint"), str)
                        and isinstance(props.get("parameters"), list)):
                    found.append((rel, content.count("\n", 0, start) + 1, props))
    return found


def _sends_raw_input_values(output_dir: str) -> bool:
    """The app's MethodButton component posts ``{ params: paramValues }`` filled only with raw input
    values, as the generated one does. False when there is none or one was changed otherwise."""
    sources = []
    for root, files in walk_app_tree(output_dir):
        for name in files:
            if name in {f"MethodButton{suffix}" for suffix in _FRONTEND_SUFFIXES}:
                try:
                    with open(os.path.join(root, name), encoding="utf-8", errors="ignore") as handle:
                        sources.append(handle.read())
                except OSError:
                    return False
    return bool(sources) and all(
        "{ params: paramValues }" in source and source.count("setParamValues(") == 1
        and all((call := _PARAM_CHANGE_CALL.match(rest)) and call["value"] in _RAW_INPUT_VALUES
                for rest in _PARAM_CHANGE.findall(source))
        for source in sources)


def _name(node) -> str:
    return node.id if isinstance(node, ast.Name) else ""


def _body_params(function) -> set[str]:
    """Parameters FastAPI fills from the JSON body with ``Body(...)``."""
    arguments = function.args
    positional = arguments.posonlyargs + arguments.args
    defaults = [None] * (len(positional) - len(arguments.defaults)) + list(arguments.defaults)
    return {arg.arg for arg, default in [*zip(positional, defaults), *zip(arguments.kwonlyargs, arguments.kw_defaults)]
            if isinstance(default, ast.Call) and _name(default.func) == "Body"}


def _unconditional(statements):
    """Statements that run on every call that gets that far: not inside a branch or loop."""
    for statement in statements:
        yield statement
        if isinstance(statement, ast.Try) and not any(
                _catches_scalar_read(handler) and not _always_raises(handler.body) for handler in statement.handlers):
            yield from _unconditional(statement.body)
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            yield from _unconditional(statement.body)


def _catches_scalar_read(handler) -> bool:
    """A bare ``except`` or one naming an error a mapping read raises on a scalar."""
    caught = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return handler.type is None or any(
        (item.id if isinstance(item, ast.Name) else getattr(item, "attr", "")) in _SCALAR_READ_ERRORS
        for item in caught)


def _always_raises(statements) -> bool:
    """Every path through ``statements`` ends in ``raise``: none returns first."""
    for statement in statements:
        if any(isinstance(node, ast.Return) for node in ast.walk(statement)):
            return False
        if isinstance(statement, ast.Raise) or (
                isinstance(statement, ast.If) and _always_raises(statement.body) and _always_raises(statement.orelse)):
            return True
    return False


def _key_read(node, aliases: set[str]) -> str | None:
    """The key in ``params.get("k")``, ``params["k"]`` or ``params.get("k") or ...``, else None."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        node = node.values[0]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"get", "pop"}
            and _name(node.func.value) in aliases and node.args):
        key = node.args[0]
    elif isinstance(node, ast.Subscript) and _name(node.value) in aliases:
        key = node.slice
    else:
        return None
    return key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None


def _containers(node) -> bool:
    """The type argument of an ``isinstance`` names only dicts or lists."""
    types = node.elts if isinstance(node, ast.Tuple) else [node]
    return bool(types) and all(
        (item.id if isinstance(item, ast.Name) else getattr(item, "attr", "")) in _CONTAINER_TYPES for item in types)


def _refuses_scalar(test, name: str) -> bool:
    """``not isinstance(name, dict)``, alone or as one operand of ``or``."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return any(_refuses_scalar(value, name) for value in test.values)
    return (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
            and isinstance(test.operand, ast.Call) and _name(test.operand.func) == "isinstance"
            and len(test.operand.args) == 2 and _name(test.operand.args[0]) == name
            and _containers(test.operand.args[1]))


def _evaluated(statement) -> list:
    """What a statement evaluates on every call: a compound statement only its header."""
    if isinstance(statement, (ast.If, ast.While)):
        return [statement.test]
    if isinstance(statement, (ast.For, ast.AsyncFor)):
        return [statement.iter]
    if isinstance(statement, (ast.With, ast.AsyncWith)):
        return [item.context_expr for item in statement.items]
    if isinstance(statement, (ast.Try, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Match)):
        return []
    return [statement]


def _mapping_use(node, name: str) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr in _MAPPING_METHODS and _name(node.func.value) == name
    if isinstance(node, ast.Subscript) and _name(node.value) == name:
        return isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
    if isinstance(node, ast.keyword):
        return node.arg is None and _name(node.value) == name
    return False


def _examines(test, name: str) -> bool:
    """``test`` reads ``name`` beyond a None or truth test or a mapping use, as in
    ``str(entry).isdigit()``: a branch it guards handles some of its values."""
    as_mapping = {id(node.func.value if isinstance(node, ast.Call) else node.value)
                  for node in ast.walk(test) if _mapping_use(node, name)}
    parents = {id(child): node for node in ast.walk(test) for child in ast.iter_child_nodes(node)}
    for node in ast.walk(test):
        if _name(node) != name or id(node) in as_mapping:
            continue
        parent = parents.get(id(node))
        if parent is None or isinstance(parent, (ast.BoolOp, ast.UnaryOp)):
            continue
        if isinstance(parent, ast.Compare) and all(
                isinstance(other, ast.Constant) and other.value is None
                for other in (parent.left, *parent.comparators) if other is not node):
            continue
        return True
    return False


def _exits_early(statement, name: str) -> bool:
    """An ``if`` that examines ``name`` and ends its branch with ``return`` or ``raise``."""
    return (isinstance(statement, ast.If) and bool(statement.body)
            and isinstance(statement.body[-1], (ast.Return, ast.Raise)) and _examines(statement.test, name))


def _object_required(function) -> dict[str, tuple[int, str]]:
    """Per body key, the line and the reason the handler needs an object there."""
    aliases = _body_params(function)
    if not aliases:
        return {}
    assigned: dict[str, int] = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned[target.id] = assigned.get(target.id, 0) + 1
                    value = node.value.values[0] if (isinstance(node.value, ast.BoolOp)
                                                    and isinstance(node.value.op, ast.Or)) else node.value
                    if _name(value) in aliases:
                        aliases.add(target.id)  # body = params or {}
    tested = {_name(node.args[0]) for node in ast.walk(function)
              if isinstance(node, ast.Call) and _name(node.func) in _TYPE_TESTS and node.args}
    bound: dict[str, str] = {}  # variable -> the body key it holds
    handled: set[str] = set()  # variables an earlier return/raise branch examines
    found: dict[str, tuple[int, str]] = {}
    for statement in _unconditional(function.body):
        if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)):
            key = _key_read(statement.value, aliases)
            if key is not None:
                if assigned.get(statement.targets[0].id) == 1:
                    bound[statement.targets[0].id] = key
                continue
        for name, key in bound.items():
            if key in found or name in handled:
                continue
            if (isinstance(statement, ast.If) and _refuses_scalar(statement.test, name)
                    and statement.body and isinstance(statement.body[-1], ast.Raise)):
                found[key] = (statement.lineno, f"refuses params['{key}'] unless it is a dict or list")
            elif _exits_early(statement, name):
                handled.add(name)
            elif name not in tested:
                use = next((node for part in _evaluated(statement) for node in ast.walk(part)
                            if _mapping_use(node, name)), None)
                if use is not None:
                    found[key] = (getattr(use, "lineno", statement.lineno),
                                  f"reads params['{key}'] as a mapping ({ast.unparse(use)[:60]})")
    return found


def _handlers(output_dir: str) -> dict[str, tuple[str, ast.AST]]:
    """Route key -> (file, function) for each modeled method's handler; ambiguous routes left out."""
    found: dict[str, list] = {}
    trees: dict[str, ast.AST | None] = {}
    for endpoint in collect_action_endpoints(output_dir):
        if endpoint.path not in trees:
            try:
                with open(os.path.join(output_dir, endpoint.path), encoding="utf-8-sig") as handle:
                    trees[endpoint.path] = parse_source(handle.read(), filename=endpoint.path)
            except (OSError, UnicodeError, ValueError, SyntaxError):
                trees[endpoint.path] = None
        tree = trees[endpoint.path]
        function = next((node for node in (ast.walk(tree) if tree is not None else ())
                         if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                         and node.name == endpoint.function and node.lineno == endpoint.line), None)
        if function is not None:
            found.setdefault(_route_key((endpoint.router_prefix or "") + endpoint.route), []).append(
                (endpoint.path, function))
    return {key: items[0] for key, items in found.items() if len(items) == 1}


def collect_method_parameter_issues(output_dir: str) -> list[str]:
    """One ``api call:`` blocker per button parameter its method's handler cannot accept."""
    buttons = _buttons(output_dir)
    if not buttons or not _sends_raw_input_values(output_dir):
        return []
    handlers = _handlers(output_dir)
    issues = []
    for rel, line, props in buttons:
        handler = handlers.get(_route_key(props["endpoint"]))
        if handler is None:
            continue
        path, function = handler
        required = _object_required(function)
        label = props.get("label") or props["endpoint"]
        for parameter in props["parameters"]:
            name = parameter.get("name") if isinstance(parameter, dict) else None
            if name not in required:
                continue
            at, reason = required[name]
            issues.append(
                f"{PREFIX}{path} line {at}: {function.name} {reason}, but the method button '{label}' in "
                f"{rel} line {line} sends {_sent(parameter)} there, so every call from that button fails. "
                "Make the handler accept that value (for a lookup, load the record by the id). The generated "
                "MethodButton sends only such values, whatever type a parameter declares."
            )
    return issues
