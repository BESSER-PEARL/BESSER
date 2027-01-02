"""Leave out what the top of a generated Python file imports, or defines as a helper, and the file does not use.

The templates import whatever some model needs. :func:`without_unused` takes out what the code of this model does not
mention, so that no template has to tell when each name is needed. Only the head of a file is looked at, down to its
first class, function or variable: what a user wrote into a model comes later and stays as it is.
"""

from __future__ import annotations

import ast
import re
import textwrap
from collections.abc import Collection, Iterator

_LINE_WIDTH = 110
#: Code that calls one of these may use a name without mentioning it.
_READS_ANY_NAME = {"eval", "exec", "globals"}


def without_unused(code: str, keep: Collection[str] = (), helpers: Collection[str] = (),
                   parsed: str | None = None) -> str:
    """``code`` without the names its head imports and does not use, and without the unused ``helpers``.

    ``import *`` and ``from __future__`` stay, and so does everything in code that does not parse.

    Args:
        code: The text of a Python file.
        keep: Names that stay, used or not.
        helpers: Names of functions and variables of the file that go, with the comment on them, when nothing uses them,
            or only helpers that go do.
        parsed: ``code`` as Python reads it, when ``code`` has marks in it that take no line of their own.
    """
    try:
        tree = ast.parse(code if parsed is None else parsed)
    except (SyntaxError, ValueError):
        return code
    unused_helpers = []
    while found := [node for node in tree.body if (name := _defined_name(node)) in helpers
                    and name not in keep and name not in _names_used(tree, without=node)]:
        unused_helpers += found
        tree.body = [node for node in tree.body if node not in found]
    used = _names_used(tree)
    if used & _READS_ANY_NAME:
        return code
    used.update(keep)
    lines = code.split("\n")
    edits = []
    for node in unused_helpers:
        end = node.end_lineno
        while end < len(lines) and not lines[end].strip():
            end += 1
        start = node.lineno
        while start > 1 and lines[start - 2].startswith("#"):
            start -= 1
        edits.append((start, end, []))
    for node in _head_imports(tree):
        left = [alias for alias in node.names if alias.name == "*" or _bound_name(alias) in used]
        if len(left) < len(node.names):
            edits.append((node.lineno, node.end_lineno, _import_lines(node, left)))
    for start, end, new in sorted(edits, reverse=True, key=lambda edit: edit[0]):
        lines[start - 1:end] = new
    return "\n".join(lines).lstrip("\n") if edits else code


def defined_names(code: str) -> set[str]:
    """The functions and variables that ``code`` defines at its top level; every word when it does not parse."""
    try:
        return {name for node in ast.parse(code).body if (name := _defined_name(node))}
    except (SyntaxError, ValueError):
        return set(re.findall(r"\w+", code))


def head_names(code: str) -> set[str]:
    """The names that the head of ``code`` imports, and those of its functions; every word when it does not parse."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return set(re.findall(r"\w+", code))
    return {_bound_name(alias) for node in _head_imports(tree) for alias in node.names} | {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)}


def with_names_of(merged: str, edited: str, generated: str) -> str:
    """``merged`` with the imports and functions that ``generated`` had at its top, ``edited`` still has and ``merged``
    uses but lost: an edit can use a name that the generator, for its own code, stopped writing."""
    try:
        source = ast.parse(edited)
        given = head_names(edited) & head_names(generated)
        while True:
            tree = ast.parse(merged)
            bound = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
            bound |= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
            bound |= {node.name for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
            bound |= {_bound_name(alias) for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
                      for alias in node.names}
            lost = (_names_used(tree) & given) - bound
            added = [line for node in _head_imports(source)
                     for alias in node.names if _bound_name(alias) in lost for line in _import_lines(node, [alias], 0)]
            edited_lines = edited.split("\n")
            for node in source.body:
                if isinstance(node, ast.FunctionDef) and node.name in lost:
                    added += ["", "", *edited_lines[node.lineno - 1:node.end_lineno]]
            if not added:
                return merged
            head = [node.end_lineno for node in tree.body if any(True for _ in _head_imports(ast.Module([node], [])))]
            lines = merged.split("\n")
            at = head[-1] if head else 0
            merged = "\n".join([*lines[:at], *added, *lines[at:]])
    except (SyntaxError, ValueError):
        return merged


def _head_imports(tree: ast.Module) -> Iterator[ast.Import | ast.ImportFrom]:
    """The imports at the top of the file, also those in a ``try`` that says what is not installed."""
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if getattr(node, "module", None) != "__future__":
                yield node
        elif isinstance(node, ast.Try):
            yield from (child for child in node.body if isinstance(child, (ast.Import, ast.ImportFrom)))
        elif not isinstance(node, ast.Expr) and not (
                isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)):  # sys.path = ...
            return


def _defined_name(node: ast.stmt) -> str | None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    return None


def _bound_name(alias: ast.alias) -> str:
    return alias.asname or alias.name.split(".")[0]


def _names_used(tree: ast.Module, without: ast.AST | None = None) -> set[str]:
    """The names ``tree`` mentions as code, also in an annotation in quotes."""
    names = set()
    pending = [tree]
    while pending:
        node = pending.pop()
        if node is without:
            continue
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Store):
            names.add(node.id)
        for annotation in (getattr(node, "annotation", None), getattr(node, "returns", None)):
            if isinstance(annotation, ast.AST):
                names.update(word for text in ast.walk(annotation)
                             if isinstance(text, ast.Constant) and isinstance(text.value, str)
                             for word in re.findall(r"\w+", text.value))
        pending.extend(ast.iter_child_nodes(node))
    return names


def _import_lines(node: ast.Import | ast.ImportFrom, names: list[ast.alias], indent: int | None = None) -> list[str]:
    """The statement ``node`` with ``names`` only; no line without any."""
    if not names:
        return []
    margin = " " * (node.col_offset if indent is None else indent)
    listed = ", ".join(f"{alias.name} as {alias.asname}" if alias.asname else alias.name for alias in names)
    start = f"from {'.' * node.level}{node.module or ''} import " if isinstance(node, ast.ImportFrom) else "import "
    if isinstance(node, ast.Import) or len(margin + start + listed) <= _LINE_WIDTH:
        return [margin + start + listed]
    # " as " is not broken: a name and its alias stay on one line.
    wrapped = textwrap.wrap(listed.replace(" as ", "\0as\0"), _LINE_WIDTH - len(margin) - 4, break_long_words=False)
    return [f"{margin}{start}(", *(f"{margin}    {line}".replace("\0", " ") for line in wrapped), f"{margin})"]
