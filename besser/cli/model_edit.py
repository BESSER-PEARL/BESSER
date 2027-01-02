"""``besser model``: change a domain model in its B-UML ``.py`` file, one command per change.

Without these commands a coding agent reads the model file and writes a script that patches it.
Here each change finds where the element is written and splices the change into the text:

- The file is executed (as every command that reads it does), so the model and the top-level
  variable holding each element are known; ``ast`` gives where each one is written.
- Only the characters of the change are replaced or inserted. Everything else in the file, comments,
  blank lines and layout included, is kept byte for byte.
- A new element follows its neighbours: a variable per element when they have one (as ``besser
  convert`` writes), written inline in its set otherwise (as ``besser new`` writes); a new item in a
  set written one per line goes on a line of its own.
- An element built by the file's own code (a helper function) cannot be edited in place: the change
  is one statement after the line that defines its variable (``Deal.add_attribute(...)``), or, when
  it has none, it is refused with a message that says so. Nothing is ever written from a partial edit.

When the file holds a GUI model too, its tables bound to a class (one ``FieldColumn`` per attribute)
follow the class: see "the GUI model" below; ``add-screen`` adds a screen showing one.

``besser.cli.commands.model`` runs the operations, checks that the new text loads, holds the change
and has no validation error the old one did not have, and only then writes the file.
"""

from __future__ import annotations

import ast
import builtins
import datetime
import importlib
import io
import inspect
import itertools
import json
import keyword
import re
import tokenize
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from antlr4 import InputStream

from besser.BUML.metamodel import structural as structural_metamodel
from besser.BUML.metamodel.gui import (
    Button,
    Chart,
    DataBinding,
    Link,
    LookupColumn,
    Menu,
    MetricCard,
    RecordDetails,
    Screen,
    Table,
    Text,
    ViewContainer,
)
from besser.BUML.metamodel.object.builder import ObjectBuilder
from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY,
    Association,
    AssociationClass,
    Class,
    Constraint,
    DomainModel,
    Enumeration,
    EnumerationLiteral,
    Generalization,
    Method,
    Property,
    Type,
)
from besser.BUML.notations.ocl.api import parse_ocl
from besser.BUML.notations.ocl.BOCLLexer import BOCLLexer
from besser.cli.loading import LoadedModels, ModelLoadError, load_python_text
from besser.cli.ocl_check import invariant_text, mistaken
from besser.utilities import sort_by_timestamp

STRUCTURAL_MODULE = "besser.BUML.metamodel.structural"
GUI_MODULE = "besser.BUML.metamodel.gui"
# The type names ``besser info`` prints -> the constants of the structural metamodel.
PRIMITIVE_TYPES = {
    "str": "StringType", "int": "IntegerType", "float": "FloatType", "bool": "BooleanType", "date": "DateType",
    "datetime": "DateTimeType", "time": "TimeType", "timedelta": "TimeDeltaType", "any": "AnyType",
}
_TYPE_ALIASES = {"string": "str", "integer": "int", "boolean": "bool", "double": "float"}
# A set written on one line is wrapped before it grows past this many characters.
_MAX_LINE = 110
# A renamed member's name in a constraint: tell which mentions are of the member by trying every choice
# of them, up to this many mentions in one constraint (2**n parses); with more, the user updates it.
_MAX_OCL_OCCURRENCES = 6
# The name a renamed member takes while the constraints are parsed: nothing else in a model has it.
_OCL_PROBE = "besser_renamed_member_"
# The method that adds an element to each collection, for an owner the file builds with its own code.
_ADDERS = {
    "attributes": "add_attribute", "methods": "add_method", "literals": "add_literal", "types": "add_type",
    "associations": "add_association", "generalizations": "add_generalization", "constraints": "add_constraint",
    "columns": "columns.append", "view_elements": "view_elements.add",
}

# A name, as Python and the metamodel take it: a letter of any alphabet or _, then also digits.
_NAME = r"[^\W\d]\w*"
# ``str(50)``: a text of at most 50 characters. ``float(10,2)``: a number of 10 digits, 2 of them after the point.
_ATTRIBUTE_TYPE = (rf"(?P<type>{_NAME})(?:\(\s*(?P<size>-?\d+)\s*(?:,\s*(?P<scale>-?\d+)\s*)?\))?"
                   r"(?P<optional>\?)?")
_ATTRIBUTE = re.compile(rf"^(?P<name>{_NAME})\s*:\s*{_ATTRIBUTE_TYPE}(?:\s*=\s*(?P<default>.*))?$")
# What set-attribute changes: the attribute notation without its name, ``:type``, ``:type?``, ``=default``
# (``=`` alone drops it), in any combination.
_ATTRIBUTE_CHANGE = re.compile(
    rf"^(?:(?P<name>{_NAME})\s*)?(?::\s*{_ATTRIBUTE_TYPE})?\s*(?:=(?P<default>.*))?$")
# What the brackets of a type set: the fields of Property, in the order they are written.
_SIZE_FIELDS = ("max_length", "precision", "scale")
_END = re.compile(
    rf"^(?P<name>{_NAME})\s*:\s*(?P<type>{_NAME})\s*\[(?P<low>\d+|\*)(?:\.\.(?P<high>\d+|\*))?\]$")
_MULTIPLICITY = re.compile(r"^\[?\s*(?P<low>\d+|\*)\s*(?:\.\.\s*(?P<high>\d+|\*)\s*)?\]?$")
# The types whose default is an ISO text, with an example of one.
_ISO_EXAMPLES = {"date": "2024-01-31", "datetime": "2024-01-31T10:00", "time": "10:00"}
# A line as ``ast`` counts lines: "\r\n", "\r" or "\n" ends it; a form feed or U+2028 does not (they do for
# str.splitlines).
_LINE = re.compile(r"[^\r\n]*(?:\r\n?|\n)|[^\r\n]+\Z")
_SIGNATURE = re.compile(rf"^(?P<name>{_NAME})\s*\((?P<params>[^)]*)\)\s*(?:->\s*(?P<type>{_NAME}))?$")


class EditError(Exception):
    """The change cannot be made: the message says why and, when it can, what to do instead."""


@dataclass(frozen=True)
class Operation:
    """One change: an operation name (``add-attribute``) and its arguments as parsed from the command line."""

    name: str
    args: dict[str, Any]
    # The change as ``besser model`` takes it, for messages.
    line: str


@dataclass
class Edited:
    """The text after one operation, what it did in a few words, and how to check the reloaded model holds it."""

    text: str
    summary: str
    # The model the operation changed, reloaded: a domain model, or an agent.
    check: Callable[[Any], str | None]
    warnings: list[str] = field(default_factory=list)
    # How to check that the reloaded GUI models (all of the file's) hold the change, when it touches them.
    gui_check: Callable[[list[Any]], str | None] | None = None


def _followed_by(editor: ModelEditor, edited: Edited, operation: Callable[..., Edited], *arguments: Any) -> Edited:
    """``edited``, then ``operation`` on the text it left: one change, checked for both."""
    after = operation(ModelEditor(editor.path, edited.text, editor.use), *arguments)

    def gui_check(guis: list[Any]) -> str | None:
        checks = [check for check in (edited.gui_check, after.gui_check) if check is not None]
        return next((missed for check in checks if (missed := check(guis))), None)

    return replace(edited, text=after.text, summary=f"{edited.summary}; {after.summary}",
                   warnings=[*edited.warnings, *after.warnings], gui_check=gui_check)


def _q(text: str) -> str:
    """``text`` as a Python string literal, in double quotes."""
    return json.dumps(text, ensure_ascii=False)


def _is_text(statement: ast.stmt) -> bool:
    """Whether ``statement`` is a docstring."""
    return isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def _callee(node: ast.AST) -> str | None:
    """The name a call calls: ``Property`` for ``Property(...)`` and ``structural.Property(...)``, and ``Table`` for
    ``GuiTable(...)`` in a file that imports it as such (``_name_aliased_calls``)."""
    if not isinstance(node, ast.Call):
        return None
    if hasattr(node, "imported_name"):
        return node.imported_name
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def _name_aliased_calls(tree: ast.Module) -> None:
    """Note on each call of a metamodel class that ``tree`` imports under another name which class it is."""
    names = {alias.asname: alias.name for statement in tree.body if isinstance(statement, ast.ImportFrom)
             and (statement.module or "").startswith("besser.BUML.metamodel") for alias in statement.names if alias.asname}
    for node in ast.walk(tree) if names else ():
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names:
            node.imported_name = names[node.func.id]


def _name_argument(call: ast.Call) -> ast.Constant | None:
    """The string constant a constructor call gives as ``name``."""
    for keyword_ in call.keywords:
        if keyword_.arg == "name":
            value = keyword_.value
            return value if isinstance(value, ast.Constant) and isinstance(value.value, str) else None
    if call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str):
        return call.args[0]
    return None


def _constructor_keyword(call: ast.Call, name: str) -> ast.keyword | None:
    return next((keyword_ for keyword_ in call.keywords if keyword_.arg == name), None)


def argument(call: ast.Call, method: Callable, name: str) -> ast.expr | None:
    """The value ``call`` gives the argument ``name`` of ``method``, by name or by position."""
    given = _constructor_keyword(call, name)
    if given is not None:
        return given.value
    position = list(inspect.signature(method).parameters).index(name) - 1  # without self
    return call.args[position] if position < len(call.args) else None


def _a(noun: str) -> str:
    return f"a{'n' if noun[0] in 'AEIOaeio' else ''} {noun}"


def _builds(node: ast.AST, element: Any) -> bool:
    """``node`` is the constructor call of ``element``: its class (or a base) called with the element's name."""
    if _callee(node) not in {cls.__name__ for cls in type(element).__mro__}:
        return False
    name = _name_argument(node)
    return name is not None and name.value == element.name


class _Text:
    """The model file's text, its syntax tree, and the edits planned on it (applied together by ``result``)."""

    def __init__(self, text: str):
        self.text = text
        self.tree = ast.parse(text)
        _name_aliased_calls(self.tree)
        self._lines = _LINE.findall(text)
        self._line_starts = [0]
        for line in self._lines:
            self._line_starts.append(self._line_starts[-1] + len(line))
        self.edits: list[tuple[int, int, str, int]] = []

    # positions

    def offset(self, line: int, byte_col: int) -> int:
        """The character offset of an ``ast`` position (its column counts UTF-8 bytes)."""
        if line - 1 >= len(self._lines):
            return len(self.text)
        prefix = self._lines[line - 1].encode("utf-8")[:byte_col]
        return self._line_starts[line - 1] + len(prefix.decode("utf-8", errors="ignore"))

    def start(self, node: ast.AST) -> int:
        return self.offset(node.lineno, node.col_offset)

    def end(self, node: ast.AST) -> int:
        return self.offset(node.end_lineno, node.end_col_offset)

    def line_start(self, offset: int) -> int:
        return self.text.rfind("\n", 0, offset) + 1

    def line_end(self, offset: int) -> int:
        """The offset just after the newline of the line holding ``offset``."""
        index = self.text.find("\n", offset)
        return len(self.text) if index < 0 else index + 1

    def blank_lines_above(self, statement: ast.stmt) -> int:
        """How many blank lines there are just above ``statement``."""
        return _blank_lines(reversed(self._lines[:self.line_of(self.statement_start(statement)) - 1]))

    def line_offset(self, line: int) -> int:
        """The character offset where ``line`` (1-based) starts."""
        return self._line_starts[min(line - 1, len(self._line_starts) - 1)]

    def line_of(self, offset: int) -> int:
        return self.text.count("\n", 0, offset) + 1

    def indent(self, offset: int) -> str:
        start = self.line_start(offset)
        return re.match(r"[ \t]*", self.text[start:]).group()

    def segment(self, node: ast.AST) -> str:
        return self.text[self.start(node):self.end(node)]

    # statements

    def statement_start(self, statement: ast.stmt) -> int:
        """Where ``statement`` starts, the decorators of a function or class included (``ast`` leaves them out)."""
        decorators = getattr(statement, "decorator_list", None)
        return self.line_offset(decorators[0].lineno) if decorators else self.start(statement)

    def top_statement(self, node: ast.AST) -> ast.stmt:
        """The top-level statement ``node`` is part of."""
        start, end = self.start(node), self.end(node)
        for statement in self.tree.body:
            if self.statement_start(statement) <= start and end <= self.end(statement):
                return statement
        raise EditError(f"line {node.lineno}: not part of a top-level statement")

    def assignment(self, name: str) -> ast.stmt | None:
        """The last top-level statement that binds ``name`` (``name = ...`` or ``name: T = ...``)."""
        found = None
        for statement in self.tree.body:
            if isinstance(statement, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == name for target in statement.targets):
                found = statement
            elif (isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)
                  and statement.target.id == name and statement.value is not None):
                found = statement
        return found

    def attribute_statements(self, name: str, attribute: str | None = None) -> list[ast.stmt]:
        """The top-level statements that set (``name.x = ...``) or call (``name.f(...)``) on ``name``."""
        found = []
        for statement in self.tree.body:
            if isinstance(statement, ast.Assign):
                targets = statement.targets
            elif isinstance(statement, ast.AnnAssign):
                targets = [statement.target]
            elif isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                targets = [statement.value.func]
            else:
                continue
            if any(isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                   and target.value.id == name and attribute in (None, target.attr) for target in targets):
                found.append(statement)
        return found

    # edits

    def replace(self, start: int, end: int, text: str) -> None:
        self.edits.append((start, end, text, len(self.edits)))

    def insert_before(self, statement: ast.stmt, code: str, separate: bool) -> None:
        """Insert the lines ``code`` before ``statement``; ``separate``: before the comment lines just above
        it too, followed by a blank line, as a block of its own."""
        position = self.line_start(self.statement_start(statement))
        if separate:
            while position > 0:
                previous = self.line_start(position - 1)
                if not self.text[previous:position].lstrip().startswith("#"):
                    break
                position = previous
            code += "\n"
        self.replace(position, position, code)

    def insert_after(self, statement: ast.stmt, code: str) -> None:
        position = self.line_end(self.end(statement))
        if position == len(self.text) and not self.text.endswith("\n"):
            code = "\n" + code
        self.replace(position, position, code)

    def delete_statement(self, statement: ast.stmt) -> None:
        start, end = self.statement_start(statement), self.end(statement)
        line_start, line_end = self.line_start(start), self.line_end(end)
        after = self.text[end:line_end].strip()
        if self.text[line_start:start].strip() or (after and not after.startswith("#")):
            raise EditError(f"line {statement.lineno} holds other code too; edit it by hand")
        # A block between blank lines takes as many of them along as it has on both sides, so no gap is left behind.
        # The statements deleted just above are of the same block.
        top = line_start
        while (deleted_above := next((low for low, high in self.deleted() if high == top), None)) is not None:
            top = deleted_above
        above = _blank_lines(reversed(self._lines[:self.line_of(top) - 1])) if top else 1
        taken = min(above, _blank_lines(self._lines[statement.end_lineno:]))
        if taken:
            line_end = self.line_offset(statement.end_lineno + taken + 1)
        self.replace(line_start, line_end, "")

    def deleted(self) -> list[tuple[int, int]]:
        return [(start, end) for start, end, text, _ in self.edits if not text and end > start]

    def replaced(self) -> list[tuple[int, int]]:
        """The ranges of the text that an edit deletes or replaces."""
        return [(start, end) for start, end, _, _ in self.edits if end > start]

    def is_deleted(self, node: ast.AST) -> bool:
        start, end = self.start(node), self.end(node)
        return any(low <= start and end <= high for low, high in self.deleted())

    def result(self) -> str:
        """The text with every planned edit. An edit inside a deleted range is dropped (its text goes
        anyway); an insertion goes before a replacement that starts where it does."""
        unique = {edit[:3]: edit for edit in reversed(self.edits)}.values()
        edits = sorted(unique, key=lambda edit: (edit[0], edit[1] > edit[0], edit[3]))
        deletions = [(start, end) for start, end, text, _ in edits if not text and end > start]
        kept: list[tuple[int, int, str, int]] = []
        for start, end, text, order in edits:
            if any(low <= start and end <= high and (start, end) != (low, high) and not (
                    start == end and start in (low, high)) for low, high in deletions):
                continue
            if kept and start < max(edit[1] for edit in kept):
                raise EditError("two parts of the change overlap; make it in two commands")
            kept.append((start, end, text, order))
        pieces, position = [], 0
        for start, end, text, _ in kept:
            pieces.append(self.text[position:start])
            pieces.append(text)
            position = end
        pieces.append(self.text[position:])
        return "".join(pieces)

    # items of a set, list or argument list

    def _item_indent(self, items: Sequence[ast.AST]) -> str:
        """The indentation of a new item on a line of its own: that of the first item on the last item's line."""
        last_line = items[-1].lineno
        first_on_line = next(item for item in items if item.lineno == last_line)
        start = self.start(first_on_line)
        line_start = self.line_start(start)
        if not self.text[line_start:start].strip():
            return self.text[line_start:start]
        return " " * (start - line_start)

    def add_item(self, items: Sequence[ast.AST], close: int, item: str) -> None:
        """Insert ``item`` after the last of ``items``, which end before the closing bracket at ``close``."""
        last_end = self.end(items[-1])
        between = self.text[last_end:close]
        comma = re.match(r"[ \t]*,", between)
        own_lines = "\n" in between
        indent = self._item_indent(items)
        item = item.replace("\n", "\n" + indent)  # an item of several lines keeps its shape
        commented = re.match(r"[ \t]*,?[ \t]*#[^\r\n]*(\r\n|\r|\n)", between)
        if commented:  # the last item's comment stays on its line
            if not comma:
                self.replace(last_end, last_end, ",")
            self.replace(last_end + commented.end(), last_end + commented.end(),
                         f"{indent}{item},{commented.group(1)}")
        elif comma and own_lines:
            self.replace(last_end + comma.end(), last_end + comma.end(), f"\n{indent}{item},")
        elif comma:
            self.replace(last_end + comma.end(), last_end + comma.end(), f" {item},")
        elif own_lines:
            self.replace(last_end, last_end, f",\n{indent}{item}")
        else:
            line_length = self.line_end(last_end) - self.line_start(last_end)
            if line_length + len(item) + 2 > _MAX_LINE:
                self.replace(last_end, last_end, f",\n{indent}{item}")
            else:
                self.replace(last_end, last_end, f", {item}")

    def rewrite_items(self, container: ast.AST, items: Sequence[ast.AST], texts: Sequence[str]) -> None:
        """Replace the items of the set literal ``container`` with ``texts``, laid out as the items were. An item
        whose text stays keeps its comments, and a comment above an item that goes stays."""
        open_end, close = self.start(container) + 1, self.end(container) - 1
        if items and self.has_comments(container, items):
            self.replace(open_end, close, self._commented_items(open_end, close, items, texts))
            return
        if not items or isinstance(container, ast.Call):
            self.replace(self.start(container), self.end(container), "{" + ", ".join(texts) + "}")
            return
        if "\n" not in self.text[open_end:self.start(items[0])]:
            self.replace(open_end, close, ", ".join(texts))
            return
        indent = self._item_indent(items)
        trailing = bool(re.match(r"\s*,", self.text[self.end(items[-1]):close]))
        closing = self.text[self.line_start(close):close] if not self.text[self.line_start(close):close].strip() else ""
        body = ",\n".join(f"{indent}{text}" for text in texts) + ("," if trailing else "")
        self.replace(open_end, close, f"\n{body}\n{closing}")

    def has_comments(self, container: ast.AST, items: Sequence[ast.AST]) -> bool:
        """Whether ``container`` holds a comment between its ``items``."""
        starts = [*map(self.start, items), self.end(container) - 1]
        ends = [self.start(container) + 1, *map(self.end, items)]
        return any("#" in self.text[end:start] for end, start in zip(ends, starts))

    def _commented_items(self, open_end: int, close: int, items: Sequence[ast.AST], texts: Sequence[str]) -> str:
        """What goes between the brackets for ``rewrite_items``, one item a line: each with the lines above it and the
        comment that ends its line."""
        above: list[list[str]] = []  # for each item, and for the closing bracket, the whole lines before it
        after: list[str] = []  # for the opening bracket, and for each item, the comment on its line
        for end, start in zip([open_end, *map(self.end, items)], [*map(self.start, items), close]):
            first, *others = self.text[end:start].split("\n")
            after.append(first[first.index("#"):].rstrip() if "#" in first else "")
            above.append([line.rstrip("\r") for line in others[:-1]])
        indent = self._item_indent(items)
        left = {index: self.segment(item) for index, item in enumerate(items)}
        kept = [next((index for index, text in left.items() if text == new and left.pop(index)), None) for new in texts]
        lines = [f"  {after[0]}" if after[0] else ""]
        for index in left:  # what stands above an item that goes stays, above the one after it
            above[index + 1][:0] = above[index]
        for index, new in zip(kept, texts):
            lines += above[index] if index is not None else []
            comment = after[index + 1] if index is not None else ""
            lines.append(f"{indent}{new},{f'  {comment}' if comment else ''}")
        line = self.text[self.line_start(close):close]
        closing = line if not line.strip() else self.indent(open_end)
        return "\n".join([*lines, *above[-1], closing])

    def remove_items(self, container: ast.AST, items: Sequence[ast.AST], drop: set[int]) -> None:
        """Remove the items at the indices ``drop`` from the set or list literal ``container``."""
        if len(drop) == len(items):
            empty = "set()" if isinstance(container, ast.Set) else ("()" if isinstance(container, ast.Tuple) else "[]")
            self.replace(self.start(container), self.end(container), empty)
            return
        for index in sorted(drop, reverse=True):
            node = items[index]
            start, end = self.start(node), self.end(node)
            line_start, line_end = self.line_start(start), self.line_end(end)
            rest = self.text[end:line_end]
            following = next((item for i, item in enumerate(items) if i > index and i not in drop), None)
            if not self.text[line_start:start].strip() and re.fullmatch(r"[ \t]*,?[ \t]*(#.*)?\n?", rest):
                self.replace(line_start, line_end, "")
            elif following is not None and following.lineno == node.end_lineno:
                self.replace(start, self.start(following), "")
            else:
                previous = max(i for i in range(len(items)) if i not in drop and i < index) \
                    if any(i not in drop and i < index for i in range(len(items))) else None
                if previous is None:
                    # Up to the next item; with comments between them, its own only, on its line.
                    until = self.start(items[index + 1])
                    if "#" in self.text[end:until]:
                        until = end + re.match(r"\s*,?(?:[ \t]*#[^\r\n]*)?", self.text[end:until]).end()
                    self.replace(start, until, "")
                elif "#" in self.text[self.end(items[previous]):start]:  # the comma before stays, with its comment
                    self.replace(line_start if not self.text[line_start:start].strip() else start, end, "")
                else:
                    self.replace(self.end(items[previous]), end, "")


def _blank_lines(lines: Iterable[str]) -> int:
    """How many blank lines ``lines`` start with."""
    return sum(1 for _ in itertools.takewhile(lambda line: not line.strip(), lines))


def _within(node: ast.AST, other: ast.AST) -> bool:
    """Whether ``node`` is written inside ``other``."""
    return ((other.lineno, other.col_offset) <= (node.lineno, node.col_offset)
            and (node.end_lineno, node.end_col_offset) <= (other.end_lineno, other.end_col_offset))


def _items(container: ast.AST) -> list[ast.expr]:
    return list(container.elts) if isinstance(container, (ast.Set, ast.List, ast.Tuple)) else []


def _size(match: re.Match, name: str) -> dict[str, int]:
    """What the brackets of ``str(50)`` or ``float(10,2)`` set of the attribute ``name``: the fields of its
    Property, none without brackets."""
    if match["size"] is None:
        return {}
    type_name, size, scale = _TYPE_ALIASES.get(match["type"], match["type"]), int(match["size"]), match["scale"]
    if type_name == "float":
        fields = {"precision": size, "scale": int(scale or 0)}
        try:
            Property(name=name, type=structural_metamodel.FloatType, **fields)
        except ValueError as exc:
            raise EditError(str(exc)) from None
        return fields
    if type_name != "str" or scale is not None:
        raise EditError(f"'{match['type']}({match['size']}{f',{scale}' if scale else ''})' is not a type: only a str "
                        "has a length, as in str(50), and only a float has digits, as in float(10,2)")
    if size < 1:
        raise EditError("the length of a str is at least 1")
    return {"max_length": size}


def size_of(attribute: Property) -> dict[str, int]:
    """``_size`` of an attribute of the model."""
    return {field_name: value for field_name in _SIZE_FIELDS
            if (value := getattr(attribute, field_name)) is not None}


def refuse_misfit(path: str, value: Any, size: dict[str, int]) -> None:
    """Refuse a text with more characters, or a number with more digits, than ``size`` (see ``_size``) lets ``path``
    have."""
    length, precision, scale = (size.get(field_name) for field_name in _SIZE_FIELDS)
    if length is not None and isinstance(value, str) and len(value) > length:
        raise EditError(f"{path}: {value!r} has {len(value)} characters, and the attribute takes at most {length} "
                        f"(str({length}))")
    if precision is not None and value is not None:
        try:
            number = float(value) if isinstance(value, str) else value
            fits = structural_metamodel.fits_decimal(number, precision, scale)
        except (TypeError, ValueError):  # no number, which validate() reports
            return
        if not fits:
            raise EditError(f"{path}: {value} has too many digits, and the attribute takes at most {precision - scale} "
                            f"before the decimal point and {scale} after it (float({precision},{scale}))")


def parse_attribute(spec: str) -> tuple[str, str, bool, str | None, dict[str, int]]:
    """``name:type``, ``name:type?`` (optional), ``name:str(50)``, ``name:float(10,2)`` or ``name:type = default``
    -> its parts, the last what the brackets set."""
    match = _ATTRIBUTE.match(spec.strip())
    if not match:
        raise EditError(f"'{spec}' is not an attribute: write name:type, name:type? (optional) or name:type=default "
                        f"(types: {', '.join(PRIMITIVE_TYPES)}, or an enumeration of the model)")
    return match["name"], match["type"], bool(match["optional"]), match["default"], _size(match, match["name"])


def parse_end(spec: str) -> tuple[str, str, int, int]:
    """``name:Type[1]``, ``name:Type[0..1]``, ``name:Type[*]``, ``name:Type[1..*]`` -> name, type, bounds."""
    match = _END.match(spec.strip())
    if not match:
        raise EditError(f"'{spec}' is not an association end: write role:Class[multiplicity], "
                        "e.g. books:Book[*] or owner:User[0..1]")
    return (match["name"], match["type"], *_bounds(spec, match["low"], match["high"]))


def parse_multiplicity(spec: str) -> tuple[int, int]:
    """``[1]``, ``[0..1]``, ``[*]``, ``[1..*]`` (brackets optional) -> the bounds."""
    match = _MULTIPLICITY.match(spec.strip())
    if not match:
        raise EditError(f"'{spec}' is not a multiplicity: write [1], [0..1], [*], [1..*] or [n..m]")
    return _bounds(spec, match["low"], match["high"])


def _bounds(spec: str, low_text: str, high_text: str | None) -> tuple[int, int]:
    if high_text is None:
        low, high = (0, UNLIMITED_MAX_MULTIPLICITY) if low_text == "*" else (int(low_text), int(low_text))
    else:
        if low_text == "*":
            raise EditError(f"'{spec}': the lower bound of a multiplicity is a number")
        low = int(low_text)
        high = UNLIMITED_MAX_MULTIPLICITY if high_text == "*" else int(high_text)
    if high < low or high == 0:
        raise EditError(f"'{spec}': not a multiplicity")
    return low, high


def multiplicity_text(low: int, high: int) -> str:
    """Bounds as ``besser info`` prints them: ``[1]``, ``[0..1]``, ``[*]``, ``[1..*]``."""
    high_text = "*" if high >= UNLIMITED_MAX_MULTIPLICITY else str(high)
    if low == 0 and high_text == "*":
        return "[*]"
    return f"[{low}]" if str(low) == high_text else f"[{low}..{high_text}]"


class ModelEditor:
    """One operation on the domain model of a ``.py`` model file's text."""

    # The kind of model edited; ``besser.cli.state_machine_edit`` and ``agent_edit`` edit the others.
    kind = "domain"

    def __init__(self, path: Path, text: str, use: Sequence[str] = (), required: bool = True):
        self.path = path
        self.use = use
        self.src = _Text(text)
        try:
            loaded, namespace = self._load()
        except ModelLoadError as exc:
            raise EditError(str(exc)) from exc
        self.loaded = loaded
        self.namespace = namespace
        # None, for an operation that adds it, when the file has no such model and it is not ``required``.
        loaded_model = pick_model(loaded, use, self.kind) if required or loaded.of_kind(self.kind) else None
        self.model: Any = loaded_model.model if loaded_model else None
        self.model_var = loaded_model.name if loaded_model else ""
        self.vars: dict[int, str] = {}
        for name, value in namespace.items():
            if not name.startswith("__") and id(value) not in self.vars and self.src.assignment(name) is not None:
                self.vars[id(value)] = name
        self.reserved: set[str] = set()
        # Metamodel module -> the names of it the new text uses and the file does not import.
        self.needed: dict[str, set[str]] = {}
        # (module, name) -> what the change calls that name of a metamodel.
        self._aliases: dict[tuple[str, str], str] = {}
        self.warnings: list[str] = []

    def _load(self) -> tuple[LoadedModels, dict[str, Any]]:
        return load_python_text(self.path, self.src.text)

    # names

    def var_of(self, element: Any) -> str | None:
        return self.vars.get(id(element))

    def free_name(self, base: str) -> str:
        base = re.sub(r"\W", "_", base) or "element"
        if base[0].isdigit() or keyword.iskeyword(base):
            base = f"_{base}"
        taken = set(self.namespace) | self.reserved | {
            token.string for token in _tokens(self.src.text) if token.type == tokenize.NAME}
        name, number = base, 2
        while name in taken:
            name, number = f"{base}_{number}", number + 1
        self.reserved.add(name)
        return name

    def _structural(self, name: str) -> str:
        """``name`` of the structural metamodel, imported if the file does not have it."""
        return self._metamodel(STRUCTURAL_MODULE, name)

    def _gui(self, name: str) -> str:
        """``name`` of the GUI metamodel, imported if the file does not have it."""
        return self._metamodel(GUI_MODULE, name)

    def _metamodel(self, module: str, name: str) -> str:
        """How the file calls ``name`` of the metamodel ``module``, imported if it does not have it. A class of the
        model can have the name (Table, Menu), and so can one of another metamodel (Locality, Interface)."""
        element = getattr(importlib.import_module(module), name)
        if self.namespace.get(name) is element:
            return name
        own = next((var for var, value in self.namespace.items() if value is element), None)
        if own is not None:
            return own
        if (module, name) not in self._aliases:
            kind = "gui" if module == GUI_MODULE else self.kind
            self._aliases[module, name] = name if name not in self.namespace else self.free_name(
                kind.title().replace("_", "") + name)
        used = self._aliases[module, name]
        self.needed.setdefault(module, set()).add(name if used == name else f"{name} as {used}")
        return used

    def _type_var_style(self, name: str) -> str:
        """The variable for a new class or enumeration, spelled as the file spells those it has."""
        types = list(self.model.types)
        same = sum(self.var_of(element) == element.name for element in types)
        lower = sum(self.var_of(element) == _snake(element.name) for element in types)
        return self.free_name(_snake(name) if lower > same else name)

    # elements

    def find_type(self, name: str, kind: type | tuple[type, ...] = (Class, Enumeration)) -> Any:
        return find_type(self.model, name, kind)

    def resolve(self, path: str) -> Any:
        return resolve(self.model, path)

    def association_of(self, end: Property) -> Association | None:
        return next((association for association in self.model.associations if end in association.ends), None)

    def container_of(self, element: Any) -> tuple[Any, str]:
        """The element's owner and the collection of it that holds the element."""
        if isinstance(element, (Class, Enumeration)):
            return self.model, "types"
        if isinstance(element, Association):
            return self.model, "associations"
        if isinstance(element, Generalization):
            return self.model, "generalizations"
        if isinstance(element, Constraint):
            return self.model, "constraints"
        if isinstance(element, Method):
            return element.owner, "methods"
        if isinstance(element, EnumerationLiteral):
            return element.owner, "literals"
        association = self.association_of(element)
        if association is not None:
            return association, "ends"
        return element.owner, "attributes"

    def call_of(self, element: Any) -> ast.Call | None:
        """The constructor call that builds ``element``: its variable's value, or an item of its owner's set."""
        var = self.var_of(element)
        if var is not None:
            statement = self.src.assignment(var)
            value = getattr(statement, "value", None)
            return value if _builds(value, element) else None
        if isinstance(element, DomainModel):
            return None
        if not isinstance(element, (Type, Association, Generalization, Constraint, Method, EnumerationLiteral,
                                    Property)):
            # A GUI element without a variable is written inside another one: its call is the one building it.
            calls = [node for node in ast.walk(self.src.tree) if _builds(node, element)]
            if len(calls) > 1:  # two pages of a class each have a heading of that name: the one on its own page
                literal = next((self.collection(holder, "view_elements") for gui in self.gui_models()
                                for screen in _screens(gui) for holder in (screen, *_contents(screen))
                                if any(item is element for item in getattr(holder, "view_elements", None) or ())), None)
                calls = [node for node in calls if literal is not None and node in _items(literal)]
            return calls[0] if len(calls) == 1 else None
        owner, attribute = self.container_of(element)
        literal = self.collection(owner, attribute)
        for item in _items(literal) if literal is not None else ():
            # A generalization has no name: it is the one between its two classes.
            if _builds(item, element) if not isinstance(element, Generalization) \
                    else _generalizes(self, item, element.specific, element.general):
                return item
        return None

    def collection(self, owner: Any, attribute: str) -> ast.AST | None:
        """The set or list literal (or empty ``set()``) the file gives ``owner`` as its ``attribute``."""
        var = self.var_of(owner)
        if var is not None:
            statements = [statement for statement in self.src.attribute_statements(var, attribute)
                          if isinstance(statement, (ast.Assign, ast.AnnAssign))]
            if statements:
                return self._literal(statements[-1].value)
        call = self.call_of(owner)
        if call is not None:
            for keyword_ in call.keywords:
                if keyword_.arg == attribute:
                    return self._literal(keyword_.value)
        return None

    def _literal(self, node: ast.AST, follow: bool = True) -> ast.AST | None:
        if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
            return node
        if _callee(node) in ("set", "list") and not node.args and not node.keywords:
            return node
        if follow and isinstance(node, ast.Name):
            statement = self.src.assignment(node.id)
            if statement is not None:
                return self._literal(statement.value, follow=False)
        return None

    def describe(self, element: Any) -> str:
        if isinstance(element, (Property, Method)) and isinstance(getattr(element, "owner", None), Class):
            return f"{element.owner.name}.{element.name}"
        if isinstance(element, EnumerationLiteral) and element.owner is not None:
            return f"{element.owner.name}.{element.name}"
        association = self.association_of(element) if isinstance(element, Property) else None
        if association is not None:  # an end is a member of the class at the other end
            holder = next((end.type for end in association.ends if end is not element), element.type)
            return f"{holder.name}.{element.name}"
        if isinstance(element, DomainModel):
            return f"the model {self.model_var}"
        return f"'{getattr(element, 'name', element)}'"

    # adding

    def _define(self, var: str, code: str, anchor: ast.stmt, separate: bool) -> str:
        self.src.insert_before(anchor, f"{var} = {code}\n", separate)
        return var

    def add(self, owner: Any, attribute: str, code: str, var: Callable[[], str], need_var: bool,
            separate: bool, before: ast.stmt | None = None) -> str:
        """Add the element ``code`` builds to the ``attribute`` set of ``owner``, where the file writes it.

        ``need_var``: the element must get a variable (other code refers to it). ``var`` names it, and
        its definition goes before the statement that holds the set, or before ``before``.
        Returns how the file now refers to it: its variable or its code.
        """
        literal = self.collection(owner, attribute)
        if literal is not None:
            items = _items(literal)
            use_var = need_var or (bool(items) and all(isinstance(item, ast.Name) for item in items))
            anchor = before or self.src.top_statement(literal)
            item = self._define(var(), code, anchor, separate) if use_var else code
            self.add_to_literal(literal, item)
            return item
        call = self.call_of(owner)
        # A call that passes the collection as an expression (``columns=a + b``) cannot take it again.
        if call is not None and not any(keyword_.arg == attribute for keyword_ in call.keywords):
            anchor = before or self.src.top_statement(call)
            item = self._define(var(), code, anchor, separate) if need_var else code
            arguments = sorted([*call.args, *call.keywords], key=self.src.start)
            # A table's columns are a list: their order is the page's.
            brackets = "[]" if isinstance(getattr(owner, attribute, None), list) else "{}"
            self.src.add_item(arguments, self.src.end(call) - 1, f"{attribute}={brackets[0]}{item}{brackets[1]}")
            return item
        owner_var = self.var_of(owner)
        statement = self.src.assignment(owner_var) if owner_var else None
        if statement is None:
            raise EditError(f"cannot find where {self.describe(owner)} is written in {self.path.name}; edit it by hand")
        if need_var:
            item = var()
            self.src.insert_after(statement, f"{item} = {code}\n{owner_var}.{_ADDERS[attribute]}({item})\n")
            return item
        self.src.insert_after(statement, f"{owner_var}.{_ADDERS[attribute]}({code})\n")
        return code

    def add_to_literal(self, literal: ast.AST, item: str) -> None:
        """Add the item ``item`` (code or a variable) to the set or list literal (or empty ``set()``) ``literal``."""
        items = _items(literal)
        if items:
            self.src.add_item(items, self.src.end(literal) - 1, item)
            return
        brackets = "[]" if isinstance(literal, ast.List) or _callee(literal) == "list" else "{}"
        self.src.replace(self.src.start(literal), self.src.end(literal), f"{brackets[0]}{item}{brackets[1]}")

    def model_parts(self) -> ast.stmt | None:
        """The first statement that writes the model or its types, associations, generalizations or constraints:
        a new class goes before it, so that they can refer to it."""
        statements = [self.src.top_statement(literal) for literal in (
            self.collection(self.model, attribute)
            for attribute in ("types", "associations", "generalizations", "constraints"))
            if literal is not None]
        model = self.src.assignment(self.model_var)
        if model is not None:
            statements.append(model)
        # And before the screens of a GUI model, so that a screen added for it can refer to it.
        for gui in self.gui_models():
            for module in gui.modules:
                literal = self.collection(module, "screens")
                if literal is not None:
                    statements.append(self.src.top_statement(literal))
        return min(statements, key=lambda statement: statement.lineno, default=None)

    # the GUI models

    def gui_models(self) -> list[Any]:
        return [loaded.model for loaded in self.loaded.of_kind("gui")]

    def tables(self) -> list[Table]:
        """The tables of the file: on the screens of its GUI models, or held by a variable."""
        found: dict[int, Table] = {}
        candidates = [element for gui in self.gui_models() for screen in _screens(gui) for element in _contents(screen)]
        for element in [*candidates, *self.namespace.values()]:
            if isinstance(element, Table):
                found.setdefault(id(element), element)
        return sorted(found.values(), key=lambda table: table.name)

    def tables_of(self, cls: Class) -> list[Table]:
        """The tables of the file bound to ``cls``."""
        return [table for table in self.tables() if _bound_class(table) is cls]

    def type_code(self, name: str, kinds: tuple[type, ...] = (Class, Enumeration)) -> str:
        """How the file refers to the type ``name``: a primitive's constant or the variable of a class or
        enumeration (of ``kinds``: an attribute's type is never a class)."""
        name = _TYPE_ALIASES.get(name, name)
        if name in PRIMITIVE_TYPES:
            return self._structural(PRIMITIVE_TYPES[name])
        element = self.model.get_type_by_name(name)
        if not isinstance(element, kinds):
            primitive = _TYPE_ALIASES.get(name.lower(), name.lower())
            hint = f"did you mean {primitive}? " if primitive in PRIMITIVE_TYPES else ""
            known = ", ".join(sorted(t.name for t in self.model.types if isinstance(t, kinds))) or "none"
            described = "a class or enumeration" if Class in kinds else "an enumeration"
            raise EditError(f"'{name}' is not a type: {hint}write {', '.join(PRIMITIVE_TYPES)}, or {described} "
                            f"of {self.model.name} ({known})")
        var = self.var_of(element)
        if var is None:
            raise EditError(f"'{name}' has no variable in {self.path.name} to refer to it by; give it one")
        return var

    def property_code(self, owner: str, spec: str, existing: Iterable[str], derived: bool = False,
                      read_only: bool = False, unique: bool = False) -> tuple[str, str, str]:
        """The ``Property(...)`` of an attribute spec of the class ``owner``, its name, and the spec as
        ``besser info`` prints it. ``derived``: the server computes it, so clients never send it.
        ``read_only``: only the server sets it (its default, then your code), a sent value is ignored.
        ``unique``: it is part of the class's key (``Property.is_external_id``)."""
        name, type_name, optional, default, size = parse_attribute(spec)
        if name in existing:
            raise EditError(f"'{name}' exists already; rename or remove it first")
        type_name = _TYPE_ALIASES.get(type_name, type_name)
        self.refuse_class_type(owner, name, type_name, optional)
        if unique and optional:
            raise EditError(_optional_unique(owner, name))
        code = f"{self._structural('Property')}(name={_q(name)}, type={self.type_code(type_name, (Enumeration,))}"
        code += "".join(f", {field_name}={value}" for field_name, value in size.items())
        if optional:
            code += ", is_optional=True"
        if default is not None:
            default_code = self.default_code(type_name, default.strip())
            refuse_misfit(f"{owner}.{name}", ast.literal_eval(default_code), size)
            code += f", default_value={default_code}"
        if derived:
            code += ", is_derived=True"
        if read_only:
            code += ", is_read_only=True"
        if unique:
            code += ", is_external_id=True"
        shown = f"{name}:{_attribute_text(type_name, size, optional, None if default is None else default.strip())}"
        return code + ")", name, shown + _marks({"derived": derived, "read_only": read_only, "unique": unique})

    def refuse_class_type(self, owner: str, name: str, type_name: str, optional: bool, first: str = "") -> None:
        """Refuse a class as the type of the attribute ``name`` of ``owner``, with the association to add
        instead (after ``first``, a command to run before it)."""
        target = self.model.get_type_by_name(type_name)
        if not isinstance(target, Class):
            return
        # The backends cannot store one (validate warns), and the class may be defined after the owner.
        role = _snake(owner)
        if role in {a.name for a in target.all_attributes()} | {e.name for e in target.association_ends()}:
            role = f"{role}_{name}"
        raise EditError(f"'{type_name}' is a class: an attribute cannot hold a class, an association links "
                        f"them: {first}besser model add-association {_snake(owner)}_{name} {role}:{owner}[*] "
                        f"{name}:{type_name}[{'0..1' if optional else '1'}]")

    def default_code(self, type_name: str, text: str) -> str:
        """The Python value of a default written on the command line, checked against the attribute's type."""
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            value = {"true": True, "false": False}.get(text.lower(), text)
        if type_name not in PRIMITIVE_TYPES:
            enumeration = self.find_type(type_name)
            names = sorted(lit.name for lit in getattr(enumeration, "literals", ()))
            if not isinstance(enumeration, Enumeration) or str(value) not in names:
                raise EditError(f"default '{text}' is not a literal of {type_name} ({', '.join(names)})")
            return _q(str(value))
        if type_name in _ISO_EXAMPLES:
            from besser.generators.default_literals import temporal_default

            moment = temporal_default(text.strip("'\""), type_name)
            if moment is None:
                stamped = ". For 'now', name it created_at or updated_at (no default): the backend stamps those itself" \
                    if type_name != "time" else ""
                raise EditError(f"default '{text}' is not a {type_name} (e.g. {_ISO_EXAMPLES[type_name]}){stamped}")
            return _q(moment.isoformat())
        if type_name == "timedelta":
            raise EditError(f"default '{text}': a timedelta attribute takes no default. The generated database code "
                            f"writes it as text, which the column refuses. Leave it without one or make it optional "
                            f"(timedelta?)")
        if type_name == "int" and (isinstance(value, bool) or not isinstance(value, int)):
            raise EditError(f"default '{text}' is not an int (a whole number, e.g. 0)")
        if type_name == "float" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise EditError(f"default '{text}' is not a number (e.g. 0.5)")
        if type_name == "bool" and not isinstance(value, bool):
            raise EditError(f"default '{text}' is not true or false")
        if type_name in ("int", "float", "bool"):
            return repr(value)
        return _q(value if isinstance(value, str) else text)  # a text as typed: 1.50 is not 1.5

    def class_code(self, name: str, attributes: Sequence[str], abstract: bool, unique: Sequence[str] = (),
                   association: str | None = None) -> str:
        """The code of a new class, or of the association class of the association in variable ``association``."""
        properties = []
        names: list[str] = []
        for spec in attributes:
            code, attribute, _ = self.property_code(name, spec, names, unique=parse_attribute(spec)[0] in unique)
            names.append(attribute)
            properties.append(code)
        missing = [attribute for attribute in unique if attribute not in names]
        if missing:
            raise EditError(f"--unique names {', '.join(missing)}, which {name} is not given: it takes names of the "
                            f"attributes before it ({', '.join(names) or 'none'})")
        code = f"{self._structural('AssociationClass' if association else 'Class')}(name={_q(name)}"
        if abstract:
            code += ", is_abstract=True"
        if properties:
            code += ", attributes={\n" + "".join(f"    {item},\n" for item in properties) + "}"
        elif association:  # a required argument
            code += ", attributes=set()"
        return code + (f", association={association})" if association else ")")

    def finish(self) -> str:
        """The new text: the planned edits, and an import of the metamodel names it uses."""
        for module in sorted(self.needed):
            self._import(module, sorted(self.needed[module]))
        return _without_unused_imports(self.src.text, self.src.result())

    def _import(self, module: str, names: list[str]) -> None:
        for statement in self.src.tree.body:
            if isinstance(statement, ast.ImportFrom) and statement.module == module \
                    and not any(alias.name == "*" for alias in statement.names):
                self._add_imported(statement, names)
                return
        # At the head of the file: an import further down may come after the code that needs it.
        imports = [statement for statement in itertools.takewhile(
            lambda s: isinstance(s, (ast.Import, ast.ImportFrom)) or _is_text(s), self.src.tree.body)
            if not _is_text(statement)]
        line = f"from {module} import {', '.join(names)}\n"
        if imports:
            self.src.insert_after(imports[-1], line)
        elif self.src.tree.body:
            first = self.src.tree.body[0]
            if _is_text(first):
                self.src.insert_after(first, "\n" + line)
            else:
                self.src.insert_before(first, line, separate=False)
        else:  # a file of comments, or empty: after them, and before the code the change adds there
            end = len(self.src.text)
            self.src.edits.append((end, end, line if self.src.text.endswith("\n") or not end else f"\n{line}", -1))

    def _add_imported(self, statement: ast.ImportFrom, names: list[str]) -> None:
        """Add ``names`` to the import ``statement``: in order when its names are sorted, after them
        otherwise; an import on one line that would grow past ``_MAX_IMPORT_LINE`` becomes one name a line."""
        aliases = list(statement.names)
        existing = [alias.name for alias in aliases]
        in_order = existing == sorted(existing)
        text = self.src.segment(statement)
        if not text.rstrip().endswith(")"):  # from module import A, B
            items = [self.src.segment(alias) for alias in aliases]
            items = sorted([*items, *names], key=lambda item: item.split()[0]) if in_order else [*items, *names]
            line = f"from {statement.module} import {', '.join(items)}"
            indent = self.src.indent(self.src.start(statement))
            if len(indent) + len(line) > _MAX_IMPORT_LINE:
                line = f"from {statement.module} import (\n" + "".join(f"{indent}    {item},\n" for item in items) \
                    + f"{indent})"
            self.src.replace(self.src.start(statement), self.src.end(statement), line)
            return
        close = self.src.end(statement) - 1
        for name in names:
            following = next((alias for alias in aliases if alias.name > name), None) if in_order else None
            if following is None:
                self.src.add_item(aliases, close, name)
                continue
            start = self.src.start(following)
            line_start = self.src.line_start(start)
            if self.src.text[line_start:start].strip():  # on a line with others: before it, on that line
                self.src.replace(start, start, f"{name}, ")
            else:
                self.src.replace(line_start, line_start, f"{self.src.text[line_start:start]}{name},\n")


# An import on one line is wrapped, one name a line, before it grows past this many characters (the code style's
# line target).
_MAX_IMPORT_LINE = 120


def _used_names(text: str, tree: ast.Module) -> dict[str, int]:
    """How many times each name is used in ``text`` outside its top-level imports (as a name, or a word of a
    string, which a name can be looked up by)."""
    imported_lines = {line for statement in tree.body if isinstance(statement, (ast.Import, ast.ImportFrom))
                      for line in range(statement.lineno, statement.end_lineno + 1)}
    counts: dict[str, int] = {}
    for token in _tokens(text):
        if token.start[0] in imported_lines:
            continue
        words = [token.string] if token.type == tokenize.NAME else \
            re.findall(r"\w+", token.string) if token.type == tokenize.STRING else []
        for word in words:
            counts[word] = counts.get(word, 0) + 1
    return counts


def _without_unused_imports(before: str, after: str) -> str:
    """``after`` without the metamodel names it imports and no longer uses, which ``before`` used: the
    change left them unused. A name used anywhere (a ``__main__`` block, another model, a string) stays."""
    if "\r" in after or "\r" in before:  # tokenize and ast count lines alike only on "\n"
        return after
    try:
        tree = ast.parse(after)
        used_before, used_after = _used_names(before, ast.parse(before)), _used_names(after, tree)
    except SyntaxError:
        return after
    text = _Text(after)
    for statement in tree.body:
        if not (isinstance(statement, ast.ImportFrom) and (statement.module or "").startswith("besser.BUML.metamodel")):
            continue
        aliases = list(statement.names)
        drop = {index for index, alias in enumerate(aliases) if alias.name != "*"
                and used_before.get(alias.asname or alias.name) and not used_after.get(alias.asname or alias.name)}
        try:
            if len(drop) == len(aliases):
                text.delete_statement(statement)
            elif drop:
                text.remove_items(statement, aliases, drop)
        except EditError:  # the import shares its line with other code: it stays, unused but harmless
            continue
    return text.result()


def find_type(model: DomainModel, name: str, kind: type | tuple[type, ...] = (Class, Enumeration)) -> Any:
    """The class or enumeration of ``model`` named ``name``."""
    element = model.get_type_by_name(name)
    if element is None or not isinstance(element, kind):
        what = "class" if kind is Class else "enumeration" if kind is Enumeration else "class or enumeration"
        known = sorted(t.name for t in model.types if isinstance(t, kind))
        raise EditError(f"{model.name} has no {what} named '{name}' (it has: {', '.join(known) or 'none'})")
    return element


def resolve(model: DomainModel, path: str) -> Any:
    """The element ``path`` names: ``Class``, ``Enumeration``, ``association``, ``constraint``,
    ``Class.attribute``, ``Class.method``, ``Class.end`` or ``association.end`` (an association end) or
    ``Enumeration.LITERAL``."""
    parts = path.split(".")
    if len(parts) == 1:
        for collection in (model.types, model.associations, model.constraints):
            found = next((element for element in collection if element.name == path), None)
            if found is not None:
                return found
        raise EditError(f"{model.name} has no class, enumeration, association or constraint named '{path}'")
    if len(parts) != 2:
        raise EditError(f"'{path}': name an element as Name or Owner.member")
    association = next((a for a in model.associations if a.name == parts[0]), None)
    if association is not None and model.get_type_by_name(parts[0]) is None:
        members = list(association.ends)
    else:
        try:
            owner = find_type(model, parts[0])
        except EditError as exc:
            associations = ", ".join(sorted(a.name for a in model.associations)) or "none"
            raise EditError(f"{exc}; nor an association (it has: {associations})") from exc
        members = list(owner.literals) if isinstance(owner, Enumeration) else [
            *owner.attributes, *owner.methods, *owner.association_ends()]
    found = next((member for member in members if member.name == parts[1]), None)
    if found is None:
        raise EditError(f"{parts[0]} has no member named '{parts[1]}' "
                        f"(it has: {', '.join(sorted(m.name for m in members)) or 'none'})")
    return found


def _tokens(text: str) -> list[tokenize.TokenInfo]:
    try:
        return list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        return []


def pick_model(loaded: LoadedModels, use: Sequence[str], kind: str = "domain") -> Any:
    """The model of ``kind`` to edit: the one ``use`` names, or the file's only one (``use`` may name only a
    model of another kind, such as the GUI model ``add-screen`` adds to)."""
    models = loaded.of_kind(kind)
    named = [model for model in models if model.names & set(use)]
    names_other = any(model.names & set(use) for model in loaded.models if model.kind != kind)
    if use and (named or not names_other):
        models = named
    if len(models) == 1:
        return models[0]
    noun = kind.replace("_", " ") + ("" if kind in ("agent", "state_machine") else " model")
    if not models:
        held = ", ".join(dict.fromkeys(model.kind for model in loaded.models if model.kind != kind))
        raise EditError(f"{loaded.path} has no {noun}{' named ' + ', '.join(use) if use else ''}"
                        + (f" (it holds: {held})" if held else ""))
    raise EditError(f"{loaded.path} holds {len(models)} {noun}s; name one with --use "
                    f"({', '.join(model.name for model in models)})")


# ── the operations ───────────────────────────────────────────────────────────


def _attribute_var_base(editor: ModelEditor, cls: Class, name: str) -> str:
    """The variable of a new attribute: the prefix the class's attribute variables share, then its name."""
    names = [var for var in (editor.var_of(attribute) for attribute in cls.attributes) if var]
    prefix = ""
    if names:
        common = names[0]
        for other in names[1:]:
            while not other.startswith(common):
                common = common[:-1]
        prefix = common[:common.rfind("_") + 1] if "_" in common else ""
    if not prefix:
        prefix = f"{editor.var_of(cls) or _snake(cls.name)}_"
    return f"{prefix}{name}"


def _optional_unique(owner: str, name: str) -> str:
    """Why an optional attribute is not made unique, and what makes it so."""
    return (f"{owner}.{name} is optional, and part of the class's key is required: leave out '?', or keep it optional "
            f"and unique where it is given with besser model add-constraint {owner} "
            f"\"{owner}.allInstances()->isUnique({name})\"")


def unique_key(cls: Class) -> list[str]:
    """The attributes ``cls`` declares unique: one alone is unique, several are unique together (see
    ``Property.is_external_id``). The identifier is unique on its own."""
    return sorted(attribute.name for attribute in cls.attributes if attribute.is_external_id and not attribute.is_id)


def _key_note(cls_name: str, before: Sequence[str], after: Sequence[str]) -> str:
    """What the key of a class is once a change made it ``after``, when that says more than the change does:
    marking a second attribute makes the first one unique only together with it."""
    if set(before) == set(after) or not after or (len(after) == 1 and not before):
        return ""
    names = sorted(after)
    if len(names) == 1:
        return f"; {cls_name}.{names[0]} is unique on its own now"
    return (f"; {cls_name}: {', '.join(names)} are unique together, not each alone (for one alone: add-constraint "
            f"{cls_name} \"{cls_name}.allInstances()->isUnique({names[0]})\")")


def add_attribute(editor: ModelEditor, class_name: str, attributes: Sequence[str], derived: bool = False,
                  read_only: bool = False, unique: bool = False) -> Edited:
    cls = editor.find_type(class_name, Class)
    existing = [attribute.name for attribute in cls.all_attributes()] + [end.name for end in cls.association_ends()]
    shown = []
    # A table bound to the class (or to a subclass, see _tables_following) gets a column per new attribute,
    # which refers to its variable: the variable is defined before the class and before those tables.
    tables = _tables_following(editor, cls)
    literal = editor.collection(cls, "attributes")
    anchors = [editor.src.top_statement(node) for node in (
        literal, *(editor.collection(table, "columns") for table in tables)) if node is not None]
    before = min(anchors, key=lambda statement: statement.lineno) if tables and anchors else None
    added = []
    for spec in attributes:
        code, name, text = editor.property_code(class_name, spec, existing, derived, read_only, unique)
        existing.append(name)
        shown.append(text)
        added.append((name, editor.add(
            cls, "attributes", code, lambda name=name: editor.free_name(_attribute_var_base(editor, cls, name)),
            need_var=bool(tables), separate=False, before=before)))
    columns = _add_columns(editor, tables, added) if tables else []

    def check(model: DomainModel) -> str | None:
        found = model.get_class_by_name(class_name)
        missing = [spec for spec in attributes if found is None or
                   parse_attribute(spec)[0] not in {attribute.name for attribute in found.attributes}]
        return f"{class_name} has no {', '.join(missing)}" if missing else None

    summary = f"added {class_name}.{', '.join(shown)}"
    if columns:
        summary += f"; column{'s' if len(added) > 1 else ''} added to table {', '.join(columns)}"
    if unique:
        key = unique_key(cls)
        summary += _key_note(class_name, key, [*key, *(name for name, _ in added)])
    return Edited(editor.finish(), summary, check, editor.warnings)


def add_class(editor: ModelEditor, name: str, attributes: Sequence[str], parent: str | None,
              abstract: bool, screen: bool, title: str | None = None, route: str | None = None,
              rows: int | None = None, unique: Sequence[str] | None = None, no_button: bool = False,
              no_menu: bool = False, no_related: bool = False) -> Edited:
    # An option of the screen asks for the screen: a refusal would undo the whole batch this line is part of.
    screen = screen or title is not None or route is not None or rows is not None or no_button or no_menu \
        or no_related
    if editor.model.get_type_by_name(name) is not None:
        raise EditError(f"{editor.model.name} has a type named '{name}' already")
    parent_class = editor.find_type(parent, Class) if parent else None
    var = editor._type_var_style(name)
    code = editor.class_code(name, attributes, abstract, unique or ())
    editor.add(editor.model, "types", code, lambda: var, need_var=True, separate=True, before=editor.model_parts())
    if parent_class is not None:
        parent_var = editor.type_code(parent)
        generalization = f"{editor._structural('Generalization')}(general={parent_var}, specific={var})"
        editor.add(editor.model, "generalizations", generalization,
                   lambda: editor.free_name(f"{var}_is_{parent_var}"), need_var=False, separate=True)

    def check(model: DomainModel) -> str | None:
        found = model.get_class_by_name(name)
        if found is None:
            return f"no class {name}"
        if parent and parent not in {p.name for p in found.parents()}:
            return f"{name} is not a {parent}"
        return None

    extra = f"({parent})" if parent else ""
    with_attributes = f" with {len(attributes)} attribute{'s' if len(attributes) > 1 else ''}" if attributes else ""
    if unique:
        with_attributes += f" ({', '.join(unique)} unique{' together' if len(unique) > 1 else ''})"
    edited = Edited(editor.finish(), f"added class {name}{extra}{with_attributes}", check)
    if not screen:
        return edited
    # The screen is added to the text with the class, as 'add-screen' would add it next.
    return _followed_by(editor, edited, add_screen, name, title, route, rows, no_button, no_menu, no_related)


def add_parent(editor: ModelEditor, class_name: str, parent: str) -> Edited:
    cls = editor.find_type(class_name, Class)
    parent_class = editor.find_type(parent, Class)
    if parent_class is cls or cls in parent_class.all_parents():
        raise EditError(f"{parent} is {class_name} or one of its subclasses: a class cannot specialize itself")
    if parent_class in cls.all_parents():
        raise EditError(f"{class_name} is a {parent} already")
    var, parent_var = editor.type_code(class_name), editor.type_code(parent)
    generalization = f"{editor._structural('Generalization')}(general={parent_var}, specific={var})"
    editor.add(editor.model, "generalizations", generalization,
               lambda: editor.free_name(f"{var}_is_{parent_var}"), need_var=False, separate=True)
    columns = _inherited_columns(editor, cls, parent_class)

    def check(model: DomainModel) -> str | None:
        found = model.get_class_by_name(class_name)
        return None if found and parent in {p.name for p in found.parents()} else f"{class_name} is not a {parent}"

    return Edited(editor.finish(), f"made {class_name} a {parent}{columns}", check, editor.warnings)


def set_enum(editor: ModelEditor, name: str, literals: Sequence[str]) -> Edited:
    if len(set(literals)) != len(literals) or not literals:
        raise EditError("give each literal once, at least one")
    for literal in literals:
        if not re.fullmatch(_NAME, literal):
            raise EditError(f"'{literal}' is not a literal name (letters, digits, _)")
    enumeration = editor.model.get_type_by_name(name)
    literal_class = editor._structural("EnumerationLiteral")
    literal_code = {literal: f"{literal_class}(name={_q(literal)})" for literal in literals}
    if enumeration is None:
        var = editor._type_var_style(name)
        code = (f"{editor._structural('Enumeration')}(name={_q(name)}, literals={{"
                + ", ".join(literal_code.values()) + "})")
        # Before the classes and their attributes defined on their own (as the GUI starter writes them),
        # which may take it as their type: set-attribute retypes such an attribute in place.
        elements = [element for cls in editor.model.get_classes() for element in (cls, *cls.attributes)]
        definitions = [editor.src.assignment(v) for v in map(editor.var_of, elements) if v]
        first = min((statement for statement in definitions if statement is not None),
                    key=lambda statement: statement.lineno, default=None)
        editor.add(editor.model, "types", code, lambda: var, need_var=True, separate=True, before=first)
        summary = f"added enumeration {name}: {', '.join(literals)}"
    else:
        if not isinstance(enumeration, Enumeration):
            raise EditError(f"'{name}' is a class, not an enumeration")
        current = {literal.name for literal in enumeration.literals}
        stranded = sorted(f"{cls.name}.{attribute.name}" for cls in editor.model.get_classes()
                          for attribute in cls.attributes if attribute.type is enumeration
                          and attribute.default_value is not None
                          and getattr(attribute.default_value, "name", attribute.default_value) not in literals)
        if stranded:
            raise EditError(f"the default of {', '.join(stranded)} is a literal this removes: change it first")
        if current == set(literals):
            raise EditError(f"{name} has these literals already")
        removed = [literal for literal in enumeration.literals if literal.name not in literals]
        _refuse_literal_in_constraints(editor, removed)
        _refuse_literal_in_filters(editor, removed)
        literal_set = editor.collection(enumeration, "literals")
        items = _items(literal_set) if literal_set is not None else []
        located = {_item_name(editor, item): item for item in items}
        if literal_set is not None and current <= set(located):
            by_var = bool(items) and all(isinstance(item, ast.Name) for item in items)
            texts = []
            for literal in literals:
                if literal in located:
                    texts.append(editor.src.segment(located[literal]))
                elif by_var:
                    texts.append(editor._define(editor.free_name(f"{editor.var_of(enumeration)}_{literal}"),
                                                literal_code[literal], editor.src.top_statement(literal_set), False))
                else:
                    texts.append(literal_code[literal])
            for literal, item in located.items():
                if literal not in literals and isinstance(item, ast.Name):
                    _forget_var(editor, item.id)
            editor.src.rewrite_items(literal_set, items, texts)
        else:
            var = editor.var_of(enumeration)
            statement = editor.src.assignment(var) if var else None
            if statement is None:
                raise EditError(f"cannot find where enumeration {name} is written; edit it by hand")
            editor.src.insert_after(statement, f"{var}.literals = {{{', '.join(literal_code.values())}}}\n")
        summary = f"set {name}: {', '.join(literals)}"

    def check(model: DomainModel) -> str | None:
        found = model.get_type_by_name(name)
        names = {literal.name for literal in getattr(found, "literals", ())}
        return None if names == set(literals) else f"{name} has {', '.join(sorted(names))}"

    return Edited(editor.finish(), summary, check, editor.warnings)


def _item_name(editor: ModelEditor, item: ast.AST) -> str | None:
    """The name of the element an item of a set builds or refers to."""
    if isinstance(item, ast.Name):
        statement = editor.src.assignment(item.id)
        value = getattr(statement, "value", None)
        item = value if isinstance(value, ast.Call) else item
        if isinstance(item, ast.Name):
            element = editor.namespace.get(item.id)
            return getattr(element, "name", None)
    if isinstance(item, ast.Call):
        name = _name_argument(item)
        return name.value if name is not None else None
    return None


def _association_code(editor: ModelEditor, name: str, first: str, second: str, composite: bool = False) -> str:
    """The code of a new binary association ``name`` between two ends, each ``role:Class[multiplicity]``."""
    if any(association.name == name for association in editor.model.associations):
        raise EditError(f"{editor.model.name} has an association named '{name}' already")
    ends = []
    for index, spec in enumerate((first, second)):
        end_name, type_name, low, high = parse_end(spec)
        target = editor.find_type(type_name, Class)
        other_type = parse_end((second, first)[index])[1]
        owner = editor.model.get_type_by_name(other_type)
        if owner is not None and end_name in {e.name for e in owner.association_ends()} | \
                {a.name for a in owner.attributes}:
            raise EditError(f"{other_type} has a member named '{end_name}' already")
        high_code = '"*"' if high == UNLIMITED_MAX_MULTIPLICITY else str(high)
        code = (f"{editor._structural('Property')}(name={_q(end_name)}, type={editor.type_code(target.name)}, "
                f"multiplicity={editor._structural('Multiplicity')}({low}, {high_code})")
        if composite and index == 0:  # the first end is the whole
            code += ", is_composite=True"
        ends.append(code + ")")
    return f"{editor._structural('BinaryAssociation')}(name={_q(name)}, ends={{\n    {ends[0]},\n    {ends[1]},\n}})"


def add_association(editor: ModelEditor, name: str, first: str, second: str, composite: bool,
                    no_related: bool = False) -> Edited:
    code = _association_code(editor, name, first, second, composite)
    editor.add(editor.model, "associations", code, lambda: editor.free_name(name), need_var=False, separate=True)

    def check(model: DomainModel) -> str | None:
        return None if any(a.name == name for a in model.associations) else f"no association {name}"

    edited = Edited(editor.finish(), f"added association {name}: {first} {second}", check)
    if no_related or not editor.gui_models():
        return edited
    after = ModelEditor(editor.path, edited.text, editor.use)
    association = next(item for item in after.model.associations if item.name == name)
    shown_in = [(_bound_class(table), end) for end in sort_by_timestamp(association.ends)
                for table in _tables_following(after, end.opposite_end().type)]
    return _with_related_columns(editor, edited, shown_in)


def _link_name(class_name: str) -> str:
    """The name of the association of a new association class: its own in lower case (Enrollment: enrollment)."""
    name = _snake(class_name)
    return name if name != class_name else f"{name}_link"


def _rename_link(editor: ModelEditor, cls: AssociationClass, new: str) -> str:
    """The association of a renamed association class, named after it, follows (see ``_link_name``);
    returns that, for the summary."""
    link = cls.association
    call = editor.call_of(link)
    name_node = _name_argument(call) if call is not None else None
    if link.name != _link_name(cls.name) or name_node is None \
            or any(association.name == _link_name(new) for association in editor.model.associations):
        return ""
    editor.src.replace(editor.src.start(name_node), editor.src.end(name_node), _q(_link_name(new)))
    var = editor.var_of(link)
    if var == f"{_snake(cls.name)}_link":
        _rename_variable(editor, var, editor.free_name(f"{_snake(new)}_link"))
    return f"; association {link.name} -> {_link_name(new)}"


def add_association_class(editor: ModelEditor, name: str, first: str, second: str,
                          attributes: Sequence[str]) -> Edited:
    if editor.model.get_type_by_name(name) is not None:
        raise EditError(f"{editor.model.name} has a type named '{name}' already")
    association = _link_name(name)
    (first_end, linked, *_), (second_end, other, *_) = parse_end(first), parse_end(second)
    if linked == other:
        role = _plural(_snake(name))
        raise EditError(
            f"{name} would link {linked} to itself, which a generated backend cannot serve: make it a class with two "
            f"links, besser model add-class {name}, then add-association {_snake(name)}_{first_end} "
            f"\"{role}_{first_end}:{name}[*]\" \"{first_end}:{linked}[1]\" and add-association "
            f"{_snake(name)}_{second_end} \"{role}_{second_end}:{name}[*]\" \"{second_end}:{linked}[1]\"")
    code = _association_code(editor, association, first, second)
    before = editor.model_parts()
    var = editor._type_var_style(name)
    link = editor.add(editor.model, "associations", code, lambda: editor.free_name(f"{_snake(name)}_link"),
                      need_var=True, separate=True, before=before)
    editor.add(editor.model, "types", editor.class_code(name, attributes, False, association=link), lambda: var,
               need_var=True, separate=True, before=before)

    def check(model: DomainModel) -> str | None:
        found = model.get_class_by_name(name)
        return None if isinstance(found, AssociationClass) and found.association in model.associations \
            else f"no association class {name}"

    with_attributes = f" with {len(attributes)} attribute{'s' if len(attributes) > 1 else ''}" if attributes else ""
    return Edited(editor.finish(), f"added association class {name}{with_attributes} (association {association}: "
                                   f"{first} {second})", check)


def with_line_breaks(code: str) -> str:
    """Python code given on one line where ``\\n`` stands for a line break, as in a line of a batch."""
    code = code.replace("\r\n", "\n")  # as read from a file of Windows
    try:
        ast.parse(code)
    except SyntaxError:
        return escaped_lines(code)
    return code


def escaped_lines(text: str) -> str:
    """A text of the command line: in one without a line break, ``\\n`` stands for one (a batch line holds none)
    and ``\\\\n`` for the two characters."""
    return text if "\n" in text else re.sub(r"\\\\n|\\n", lambda found: "\n" if len(found[0]) == 2 else "\\n", text)


def _method_code(name: str, code: str) -> str:
    """The code of a method as the backend generators read it: one function, its body on lines of its
    own. ``def f(self): self.x = 1`` on one line generated a route with no body, a syntax error that
    failed every test of the backend, so that form is written out on two lines."""
    text = with_line_breaks(code.strip())
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise EditError(f"--code is not Python ({exc.msg}, line {exc.lineno}): write 'def {name}(self, ...): ...'") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise EditError(f"--code must be one function: 'def {name}(self, ...): ...'")
    function = tree.body[0]
    return ast.unparse(tree) if function.body[0].lineno == function.lineno else text


def add_method(editor: ModelEditor, class_name: str, signature: str, code: str | None) -> Edited:
    cls = editor.find_type(class_name, Class)
    match = _SIGNATURE.match(signature.strip())
    if not match:
        raise EditError(f"'{signature}' is not a signature: write name(param:type, ...) -> type")
    name = match["name"]
    if name in {method.name for method in cls.methods}:
        raise EditError(f"{class_name} has a method '{name}' already")
    parameters = []
    for spec in filter(None, (part.strip() for part in match["params"].split(","))):
        parameter, type_name, _, default, _ = parse_attribute(spec)
        parameter_code = (f"{editor._structural('Parameter')}(name={_q(parameter)}, "
                          f"type={editor.type_code(type_name)}")
        if default is not None:
            parameter_code += f", default_value={editor.default_code(_TYPE_ALIASES.get(type_name, type_name), default)}"
        parameters.append(parameter_code + ")")
    method = f"{editor._structural('Method')}(name={_q(name)}"
    if parameters:
        method += f", parameters=[{', '.join(parameters)}]"
    if match["type"]:
        method += f", type={editor.type_code(match['type'])}"
    if code:
        method += f", code={_q(_method_code(name, code))}"
    method += ")"
    editor.add(cls, "methods", method, lambda: editor.free_name(f"{editor.var_of(cls) or _snake(class_name)}_{name}"),
               need_var=False, separate=False)

    def check(model: DomainModel) -> str | None:
        found = model.get_class_by_name(class_name)
        return None if found and name in {m.name for m in found.methods} else f"{class_name} has no method {name}"

    # Without code the generated route answers 501: say so here, not only in the generated router.
    key = class_name.lower()
    bare = ("" if code else f" without code: a generated backend answers 501 on POST /{key}/{{{key}_id}}/methods/{name}/ "
            f"until it has some (--code 'def {name}(self, ...): ...', run on the object and saved)")
    return Edited(editor.finish(), f"added {class_name}.{name}(){bare}", check)


def add_constraint(editor: ModelEditor, class_name: str, expression: str, name: str | None) -> Edited:
    cls = editor.find_type(class_name, Class)
    existing = {constraint.name for constraint in editor.model.constraints}
    if name is None:
        number = 1
        while f"{_snake(class_name)}_rule_{number}" in existing:
            number += 1
        name = f"{_snake(class_name)}_rule_{number}"
    elif name in existing:
        raise EditError(f"{editor.model.name} has a constraint named '{name}' already")
    expression = expression.strip()
    if not expression.startswith("context "):
        expression = f"context {class_name} inv {name}: {expression}"
    try:
        given, slip = mistaken(expression, editor.model, cls)
    except Exception:  # does not parse: the check of the changed model says why
        given = slip = None
    if slip:  # no backend enforces such a rule
        raise EditError(slip)
    if given:
        raise EditError(f"'{expression.split(':', 1)[1].strip()}' is not a condition: it uses {given} where true or "
                        "false is expected. Quote the whole expression, a shell reads < and > itself: "
                        f"add-constraint {class_name} \"self.pages > 0\"")
    code = (f"{editor._structural('Constraint')}(name={_q(name)}, context={editor.type_code(cls.name)}, "
            f"expression={_q(expression)}, language=\"OCL\")")
    editor.add(editor.model, "constraints", code, lambda: editor.free_name(name), need_var=False, separate=True)

    def check(model: DomainModel) -> str | None:
        return None if any(c.name == name for c in model.constraints) else f"no constraint {name}"

    enforced = _backend_enforces(editor.model, cls, name, expression)
    said = {"schema": "; a generated backend enforces it (422 on create and update)",
            "commit": "; a generated backend enforces it when a change is committed",
            "column": "; a generated backend enforces it with a unique column (409 on a duplicate)",
            "computed": "; a generated backend computes the attribute from it, on every change of what it reads",
            "no": "; a generated backend does not enforce this one: write the rule in extensions.py"}.get(enforced, "")
    return Edited(editor.finish(), f"added constraint {name} on {class_name}{said}", check)


def _backend_enforces(model: DomainModel, cls: Class, name: str, expression: str) -> str | None:
    """Where the backend generators check the invariant, by their own rules: ``"schema"`` (the request
    schemas), ``"commit"`` (database.py, when a change is committed), ``"column"`` (a unique column),
    ``"computed"`` (it says what a derived attribute is) or ``"no"``; None when that cannot be told."""
    try:
        from besser.generators.backend.ocl_invariants import collect_computed, translate_invariant
        from besser.generators.pydantic_classes.ocl_utils import parse_ocl_constraint, rule_attributes
        from besser.generators.sql_alchemy import SQLAlchemyGenerator
        from besser.generators.structural_utils import is_server_owned_attribute
        constraint = Constraint(name=name, context=cls, expression=expression, language="OCL")
        alone = DomainModel(name=model.name, types=model.types, associations=model.associations,
                            generalizations=model.generalizations, constraints={constraint})
        if SQLAlchemyGenerator(alone).get_unique_invariants():
            return "column"
        if collect_computed(alone):
            return "computed"
        parsed = parse_ocl_constraint(constraint, model)
        if not parsed:
            return "no"
        if parsed.get("skipped"):
            return "commit" if translate_invariant(constraint, model) is not None else "no"
        # The request schemas leave out what the server sets, so they cannot check a rule that reads it.
        owned = {attribute.name for attribute in cls.all_attributes() if is_server_owned_attribute(attribute)}
        return "no" if rule_attributes(parsed) & owned else "schema"
    except Exception:  # the generators' parsers are not this command's to fail on
        return None


def _rename_model(editor: ModelEditor, model: Any, new_name: str) -> Edited:
    """Rename the domain model or the GUI model itself: the name its constructor is given."""
    old_name, kind = model.name, type(model)
    call = editor.call_of(model)
    name_node = _name_argument(call) if call is not None else None
    if name_node is None:
        raise EditError(f"cannot find where the model {old_name} is named in {editor.path.name}; edit it by hand")
    editor.src.replace(editor.src.start(name_node), editor.src.end(name_node), _q(new_name))
    follows = " (the API's title and the database file follow it)" if model is editor.model else ""

    def gui_check(guis: list[Any]) -> str | None:
        return None if any(gui.name == new_name for gui in guis) else f"no GUI model named {new_name}"

    return Edited(editor.finish(), f"renamed the model {old_name} to {new_name}{follows}",
                  (lambda checked: None if checked.name == new_name else f"the model is named {checked.name}")
                  if kind is DomainModel else (lambda checked: None),
                  editor.warnings, gui_check=None if kind is DomainModel else gui_check)


def _refuse_move(editor: ModelEditor, path: str, new_name: str) -> None:
    """Refuse ``rename Author.name Book.name`` with the commands that do what it asks."""
    owner, _, name = new_name.partition(".")
    if "." not in path or not re.fullmatch(rf"{_NAME}\.{_NAME}", new_name):
        return
    if owner == path.split(".")[0]:
        raise EditError(f"'{new_name}' is not a name: write the new name alone, besser model rename {path} {name}")
    element = editor.resolve(path)
    if not isinstance(element, Property) or not isinstance(element.owner, Class):
        raise EditError(f"'{new_name}' is not a name: rename keeps {path} where it is; to move it, remove it and add "
                        f"it to {owner}")
    default = None if element.default_value is None else _default_text(element.default_value)
    spec = _attribute_text(_type_name(element.type), size_of(element), element.is_optional, default)
    raise EditError(f"'{new_name}' is not a name: rename keeps an attribute in its class. To move it: besser model "
                    f"remove {path}, then besser model add-attribute {owner} \"{name}:{spec}\" (the values stored in "
                    f"{path} are lost)")


def rename(editor: ModelEditor, path: str, new_name: str, keep_pages: bool = False) -> Edited:
    _refuse_move(editor, path, new_name)
    if not re.fullmatch(_NAME, new_name):
        raise EditError(f"'{new_name}' is not a name (letters, digits, _)")
    # A model by its own name, when no element of it has that name: the starter's 'Library' becomes the
    # application's name, which the API's title and the database file take.
    models = [editor.model, *editor.gui_models()]
    named = [model for model in models if model.name == path]
    if named and "." not in path:
        try:
            editor.resolve(path)
        except EditError:
            return _rename_model(editor, named[0], new_name)
    try:
        element = editor.resolve(path)
    except EditError as exc:
        # The same rename run a second time: say that it was made, so that nobody looks for what went wrong.
        renamed = f"{path.rsplit('.', 1)[0]}.{new_name}" if "." in path else new_name
        try:
            editor.resolve(renamed)
        except EditError:
            raise exc from None
        raise EditError(f"{exc}; {renamed} is there: this rename was made already (a rename runs once)") from exc
    old_name = element.name
    if not re.fullmatch(_NAME, new_name):
        raise EditError(f"'{new_name}' is not a name (letters, digits, _)")
    owner, attribute = editor.container_of(element)
    if new_name in _siblings(editor, element, owner, attribute):
        raise EditError(f"'{new_name}' is taken")
    var = editor.var_of(element)
    new_var = _renamed_variable(editor, var, old_name, new_name) if var is not None else None
    call = editor.call_of(element)
    name_node = _name_argument(call) if call is not None else None
    if name_node is not None:
        editor.src.replace(editor.src.start(name_node), editor.src.end(name_node), _q(new_name))
    elif var is not None and editor.src.assignment(var) is not None:
        editor.src.insert_after(editor.src.assignment(var), f"{new_var or var}.name = {_q(new_name)}\n")
    else:
        raise EditError(f"cannot find where {editor.describe(element)} is written; edit it by hand")
    if new_var is not None:
        _rename_variable(editor, var, new_var)
    link = _rename_link(editor, element, new_name) if isinstance(element, AssociationClass) else ""
    _rename_in_constraints(editor, element, old_name, new_name)
    _rename_in_bindings(editor, element, new_name)
    _rename_in_objects(editor, element, new_name)
    in_methods = _rename_in_methods(editor, element, new_name) \
        if not isinstance(element, (Association, Constraint)) else ""
    quoted = ""
    if isinstance(element, EnumerationLiteral):
        _rename_defaults(editor, element, new_name)
        quoted = _rename_literal_texts(editor, element, new_name)
    new_path = f"{path.rsplit('.', 1)[0]}.{new_name}" if "." in path else new_name
    summary = f"renamed {path} to {new_path}" + (f" (variable {var} -> {new_var})" if new_var else "") + link \
        + quoted + in_methods
    if not keep_pages:
        summary += _rename_in_gui(editor, element, old_name, new_name)
    # A filter names an attribute or a literal as text: a reference, which follows whatever the pages keep.
    filters, filters_follow = _rename_in_filters(editor, element, new_name)
    summary += filters
    if isinstance(element, Class):
        summary += _relink(editor, old_name, new_name)
    if isinstance(element, Class):
        summary += _ends_named_after(editor, element, old_name, new_name)
    _note_rename(editor, element, old_name, new_name)

    def check(model: DomainModel) -> str | None:
        try:
            resolve(model, new_path)
        except EditError as exc:
            return str(exc)
        return None

    return Edited(editor.finish(), summary, check, editor.warnings, gui_check=filters_follow)


def _note_rename(editor: ModelEditor, element: Any, old: str, new: str) -> None:
    """Add the rename of a class, attribute or association end to the ``renames`` of the model: the generated backend
    makes it in its database."""
    association = editor.association_of(element) if isinstance(element, Property) else None
    if association is not None and all(end.multiplicity.max > 1 for end in association.ends):
        old = f"{association.name}.{old}"  # it has a table of its own
    elif isinstance(element, Property) and (association is not None or isinstance(element.owner, Class)):
        old = editor.describe(element)
    elif not isinstance(element, Class):
        return
    item, renames = f"({_q(old)}, {_q(new)})", editor.collection(editor.model, "renames")
    model = editor.src.assignment(editor.model_var)
    if renames is not None:
        editor.add_to_literal(renames, item)
    elif model is not None:
        editor.src.insert_after(model, f"# Earlier names, oldest first: the application renames them in its database too\n"
                                       f"{editor.model_var}.renames = [{item}]\n")
    else:
        editor.warnings.append(f"the rename could not be noted in {editor.path.name}: 'besser migrate' makes it in a "
                               "database")


def _rename_in_filters(editor: ModelEditor, element: Any,
                       new: str) -> tuple[str, Callable[[list[Any]], str | None] | None]:
    """Rename an attribute, or an enumeration literal, in the filters of the cards, charts and tables that name
    it (see ``_renamed_filter``). Returns what changed, for the summary, and the check that the reloaded GUI
    models hold it (None: nothing changed)."""
    if not isinstance(element, (Property, EnumerationLiteral)):
        return "", None
    changed, wanted, written = [], [], set()
    for screen, shown, binding in _filters(editor):
        expression = binding.filter_expression
        renamed = _renamed_filter(binding, element, new)
        texts = _filter_texts(editor, binding) if renamed != expression else []
        if renamed != expression and not texts:
            editor.warnings.append(f"the filter of {_metric_text(shown)} still names {element.name}: "
                                   f"{editor.path.name} does not write it where a command can change it; "
                                   f"make it {_q(renamed)} by hand")
        elif renamed != expression:
            changed.append(_metric_text(shown))
        for text in texts:  # one text may be found from several bindings of a class with the same filter
            if editor.src.start(text) not in written:
                written.add(editor.src.start(text))
                editor.src.replace(editor.src.start(text), editor.src.end(text),
                                   _string_code(editor.src.segment(text), expression, renamed))
        if screen is not None:
            wanted.append(renamed if texts else expression)
    if not changed:
        return "", None
    changed = list(dict.fromkeys(changed))

    def gui_check(guis: list[Any]) -> str | None:
        held = [binding.filter_expression for _, _, binding in _filters_shown(guis)]
        return None if sorted(held) == sorted(wanted) else f"the filter of {', '.join(changed)} did not follow"

    return f"; filter of {', '.join(changed)} follow{'s' if len(changed) == 1 else ''}", gui_check


def _renamed_filter(binding: DataBinding, element: Any, new: str) -> str:
    """The filter of ``binding`` with ``element`` renamed: only as the attribute of a condition on its class, or
    as the value compared with an attribute of its enumeration. The rest stays as it is spelled."""
    text, attributes = binding.filter_expression, {a.name: a for a in binding.domain_concept.all_attributes()}
    spans, start = [], 0
    for end, following in [*(found.span() for found in _CONDITION_BREAK.finditer(text)), (len(text), len(text))]:
        condition = text[start:end]
        start, begin = following, start + len(condition) - len(condition.lstrip())
        match = _CONDITION.match(condition.strip())
        attribute = attributes.get(match["field"]) if match else None
        if attribute is None:
            continue
        if attribute is element:
            spans.append((begin, begin + len(element.name) - 1))
        elif isinstance(element, EnumerationLiteral) and attribute.type is element.owner \
                and match["value"].strip("'\"") == element.name:
            value = begin + match.start("value") + match["value"].index(element.name)
            spans.append((value, value + len(element.name) - 1))
    return _replace_tokens(text, spans, new)


def _filter_texts(editor: ModelEditor, binding: DataBinding) -> list[ast.Constant]:
    """Where the file writes the filter of ``binding``: in a ``DataBinding`` of its class, or in the
    ``build_data_binding`` of a converted file, which names the class."""
    found = []
    for call in ast.walk(editor.src.tree):
        if _callee(call) == "DataBinding":
            concept = argument(call, DataBinding.__init__, "domain_concept")
            of_class = isinstance(concept, ast.Name) and editor.namespace.get(concept.id) is binding.domain_concept
        elif _callee(call) == "build_data_binding" and len(call.args) > 1:
            of_class = getattr(call.args[1], "value", None) == binding.domain_concept.name
        else:
            continue
        text = _constructor_keyword(call, "filter_expression")
        if of_class and text is not None and isinstance(text.value, ast.Constant) \
                and text.value.value == binding.filter_expression:
            found.append(text.value)
    return found


def _rename_in_gui(editor: ModelEditor, element: Any, old: str, new: str) -> str:
    """Rename what the GUI derives from a renamed class or attribute; returns what changed, for the summary.

    The label of an attribute's or an association end's column derived from its name follows it. A class's screens
    and tables keep their titles unless derived from its name (``Authors``, ``Author``): those follow it, as do the
    heading of the screen, the label of a button or link that opens it, and the title of a card or chart
    of the class.
    """
    if isinstance(element, Property) and isinstance(element.owner, Class):
        return _relabel_columns(editor, element, element.owner, old, new)
    near = element.opposite_end() if isinstance(element, Property) and isinstance(element.owner, Association) else None
    if near is not None:
        return _relabel_columns(editor, element, near.type, old, new)
    if not isinstance(element, Class):
        return ""
    # The plural last, so that it wins for a name that is its own plural (News -> Articles).
    renamed = dict(zip(reversed(_derived_titles(old)), reversed(_derived_titles(new))))
    renamed[f"Go to the {_plural(old).lower()}"] = f"Go to the {_plural(new).lower()}"
    tables = editor.tables_of(element)
    changes = []
    routes: list[tuple[str, str]] = []
    # A screen's derived titles change together or not at all: its name (the page's route), heading,
    # tables and the buttons that open it, so that one page never shows two names.
    kept: list[Any] = []
    for gui in editor.gui_models():
        screens = _screens(gui)
        for screen in screens:
            contents = _contents(screen)
            if screen.record_class is not element and not any(table in contents for table in tables):
                continue
            new_name = renamed.get(screen.name, screen.name)
            # A route derived from the name follows it: the default (/Name), or as add-screen writes it (/name).
            written = {f"/{screen.name.lower()}": f"/{new_name.lower()}"}
            new_route = f"/{new_name}" if screen.route_path == f"/{screen.name}" else \
                written.get(screen.route_path, screen.route_path)
            clash = _clashing_screen(screens, new_name, renamed.get(screen.description, screen.description), screen,
                                     route=new_route)
            if clash is not None:
                kept += [table for table in tables if table in contents]
                editor.warnings.append(f"screen {screen.name} keeps its titles, as do its heading, tables and the "
                                       f"buttons that open it: {new_name} would be the route or page file of screen "
                                       f"{clash.name} (they ignore case)")
                continue
            changes += _replace_strings(editor, editor.call_of(screen), ("name", "component_id", "description"),
                                        renamed)
            _replace_strings(editor, editor.call_of(screen), ("route_path",), {screen.route_path: new_route})
            if new_route != screen.route_path:
                routes.append((screen.route_path, new_route))
            for _, _, items in _menus(editor):
                for _, item in _menu_items_to(editor, items, screen.route_path):
                    changes += _replace_strings(editor, item, ("label",), renamed)
                    _replace_strings(editor, item, ("url",), {screen.route_path: new_route})
            for link in (item for other in screens for item in _contents(other) if isinstance(item, Link)):
                if link.url == screen.route_path:
                    changes += _replace_strings(editor, editor.call_of(link), ("label", "description"), renamed)
                    _replace_strings(editor, editor.call_of(link), ("url",), {screen.route_path: new_route})
            for heading in contents:
                if isinstance(heading, Text):
                    changes += _replace_strings(editor, editor.call_of(heading), ("content",), renamed)
            buttons = [item for other in screens for item in _contents(other)
                       if isinstance(item, Button) and item.targetScreen is screen]
            for button in buttons:
                changes += _replace_strings(editor, editor.call_of(button), ("label", "description"), renamed)
    for table in tables:
        if table not in kept:
            changes += _replace_strings(editor, editor.call_of(table), ("title",), renamed)
    for _, metric in _metrics(editor):
        if getattr(getattr(metric, "data_binding", None), "domain_concept", None) is element:
            changes += _replace_strings(editor, editor.call_of(metric), ("metric_title", "title"), renamed)
    titles = sorted({f"{old_title} -> {new_title}" for old_title, new_title in changes
                     if old_title in _derived_titles(old)})
    moved = f", route {', '.join(f'{old_route} -> {new_route}' for old_route, new_route in routes)}" if routes else ""
    return f"; GUI titles {', '.join(titles)}{moved} (--keep-pages keeps them)" if titles or routes else ""


def _relink(editor: ModelEditor, old: str, new: str) -> str:
    """Point the links to the backend routes of a renamed class (``/old/...``) at its new ones; returns
    what changed, for the summary."""
    old_part, new_part = f"/{old.lower()}/", f"/{new.lower()}/"
    moved = []
    for link in {id(e): e for gui in editor.gui_models() for screen in _screens(gui) for e in _contents(screen)
                 if isinstance(e, Link) and old_part in (e.url or "")}.values():
        if _replace_strings(editor, editor.call_of(link), ("url",), {link.url: link.url.replace(old_part, new_part)}):
            moved.append(link.label or link.name)
    return f"; link {', '.join(sorted(moved))} now to {new_part}" if moved else ""


def _relabel_columns(editor: ModelEditor, attribute: Property, cls: Class, old: str, new: str) -> str:
    """Relabel the columns of the renamed ``attribute`` (or end) of ``cls`` labelled after its old name, wherever the
    file writes them (in the table's list, ``table.columns.append(...)``, ``[...] + [...]``, a variable);
    returns what changed, for the summary. A column the file does not write with the attribute's
    variable keeps its label, and a warning names its table."""
    old_labels, new_label = {_label(old), _joined_label(old)}, _label(new)
    old_label = _label(old)
    relabelled, left = [], []
    for table in _tables_inheriting(editor, cls):
        shown = sum(_columns_of(column, attribute) and column.label in old_labels for column in table.columns)
        if not shown:
            continue
        found = 0
        for call in _column_calls(editor, table):
            label, *shows = (_argument(call, name, index) for index, name in enumerate(_COLUMN_ARGUMENTS[_callee(call)]))
            if any(isinstance(node, ast.Name) and editor.namespace.get(node.id) is attribute for node in shows) \
                    and isinstance(label, ast.Constant) and label.value in old_labels:
                old_label = label.value
                editor.src.replace(editor.src.start(label), editor.src.end(label),
                                   _string_code(editor.src.segment(label), old_label, new_label))
                found += 1
        (relabelled if found else left).append(table.name)
        if found and found < shown:
            left.append(table.name)
    if left:
        editor.warnings.append(f"the column {old_label} of table {', '.join(left)} keeps its label: it is not "
                               f"written as FieldColumn(label=..., field=<variable>); relabel it by hand")
    return f"; column {old_label} -> {new_label} in table {', '.join(relabelled)}" if relabelled else ""


def _column_calls(editor: ModelEditor, table: Table) -> list[ast.Call]:
    """The column constructor calls the file writes for ``table``: in the statements that build it or
    set and call on its variable, and the values of the variables those name."""
    var = editor.var_of(table)
    if var is not None:
        statements = [editor.src.assignment(var)]
        for statement in editor.src.tree.body:  # table.columns = [...], table.columns.append(...)
            target = statement.targets[0] if isinstance(statement, ast.Assign) else \
                getattr(statement.value, "func", None) if isinstance(statement, ast.Expr) else None
            while isinstance(target, ast.Attribute):
                target = target.value
            if isinstance(target, ast.Name) and target.id == var:
                statements.append(statement)
    else:
        statements = [editor.call_of(table)]
    nodes = [node for statement in statements if statement is not None for node in ast.walk(statement)]
    for name in [node for node in nodes if isinstance(node, ast.Name)]:
        value = getattr(editor.src.assignment(name.id), "value", None)
        if _callee(value) in _COLUMN_ARGUMENTS:
            nodes.append(value)
    return list({id(node): node for node in nodes if _callee(node) in _COLUMN_ARGUMENTS}.values())


# The arguments of a column's constructor, in order: its label, then the attributes it shows.
_COLUMN_ARGUMENTS = {"FieldColumn": ("label", "field"), "LookupColumn": ("label", "path", "field")}


def _argument(call: ast.Call, name: str, index: int) -> ast.expr | None:
    """The argument ``name`` of ``call``, given by keyword or at position ``index``."""
    found = next((keyword_.value for keyword_ in call.keywords if keyword_.arg == name), None)
    return found if found is not None or index >= len(call.args) else call.args[index]


# Plurals no rule spells (``_plural``), and words that are their own plural.
_PLURALS = {
    "person": "people", "man": "men", "woman": "women", "child": "children", "mouse": "mice", "goose": "geese",
    "foot": "feet", "tooth": "teeth", "ox": "oxen", "leaf": "leaves", "loaf": "loaves", "thief": "thieves",
    "criterion": "criteria", "phenomenon": "phenomena", "datum": "data", "medium": "media",
}
_UNCOUNTABLE = {
    "news", "series", "species", "sheep", "fish", "deer", "equipment", "information", "software", "hardware",
    "feedback", "staff", "metadata", "furniture", "luggage", "baggage", "advice", "music",
}


def _plural(word: str) -> str:
    """The English plural of a class or role name (``books``, ``boxes``, ``categories``, ``shelves``,
    ``People``, ``SalesPeople``); a word already plural or uncountable (``News``, ``Books``) is kept.

    Only the last word of a compound name (``SalesPerson``, ``order_line``) changes.
    """
    match = re.search(r"([A-Z]?[a-z]+|[A-Z]+)$", word)
    if match is None:  # ends in a digit or "_"
        return word + "s"
    head, last = word[:match.start()], match.group()
    lower = last.lower()
    if lower in _PLURALS:
        plural = _PLURALS[lower]
        return head + (plural.upper() if last.isupper() and len(last) > 1 else
                       plural.capitalize() if last[0].isupper() else plural)
    if lower in _PLURALS.values() or lower in _UNCOUNTABLE:
        return word
    if lower.endswith("is"):
        return word[:-2] + "es"  # analysis -> analyses
    if lower.endswith(("ss", "us", "as", "os", "sh", "ch", "x", "z")):
        return word + "es"
    if lower.endswith("s"):  # Books, Categories, Series
        return word
    if re.search(r"[^aeiou]y$", lower):
        return word[:-1] + "ies"
    if lower.endswith("lf"):  # shelf, wolf, half
        return word[:-1] + "ves"
    if lower.endswith("ife"):  # knife, wife, life
        return word[:-2] + "ves"
    return word + "s"


def _ends_named_after(editor: ModelEditor, cls: Class, old: str, new: str) -> str:
    """A hint naming the ends of the renamed class ``cls`` still named after its old name ``old``
    (``authors`` after Author -> Writer), with the command that renames each; empty when there are none."""
    spellings = {_snake(old): _snake(new), old.lower(): new.lower(), old: new}
    commands = []
    for association in sorted(editor.model.associations, key=lambda a: a.name):
        for end in sorted(association.ends, key=lambda e: e.name):
            if end.type is not cls:
                continue
            holder = next((other.type for other in association.ends if other is not end), cls)
            renamed = next((named for old_form, new_form in spellings.items()
                            for named in ((old_form, new_form), (_plural(old_form), _plural(new_form)))
                            if end.name == named[0]), None)
            if renamed is not None:
                commands.append((f"{new if holder is cls else holder.name}.{end.name}", renamed[1]))
    if not commands:
        return ""
    return (f"; ends still named after {old}: {', '.join(described for described, _ in commands)} ("
            + "; ".join(f"rename {described} {name}" for described, name in commands) + ")")


def _renamed_variable(editor: ModelEditor, var: str, old_name: str, new_name: str) -> str | None:
    """The new variable of a renamed element whose variable spells its name (``Customer``, ``customer``)."""
    spellings = {old_name: new_name, _snake(old_name): _snake(new_name), old_name.lower(): new_name.lower()}
    spelled = spellings.get(var)
    if spelled is None or spelled == var or spelled in editor.namespace or keyword.iskeyword(spelled) \
            or hasattr(builtins, spelled):
        return None
    return spelled


def _siblings(editor: ModelEditor, element: Any, owner: Any, attribute: str) -> set[str]:
    """The names a renamed element must not take: those of the elements beside it."""
    if isinstance(element, Property):
        holder = owner
        if attribute == "ends":  # an end is a member of the class at the other end
            holder = next((end.type for end in owner.ends if end is not element), element.type)
        return {a.name for a in holder.all_attributes()} | {e.name for e in holder.association_ends()}
    if isinstance(element, (Class, Enumeration)):
        return {t.name for t in editor.model.types}
    return {getattr(item, "name", None) for item in getattr(owner, attribute, ())}


def _rename_variable(editor: ModelEditor, old: str, new: str) -> None:
    """Rename the Python variable ``old`` wherever the file uses it (see ``_references``)."""
    for node in _references(editor, {old}):
        start = editor.src.start(node)
        editor.src.replace(start, start + len(old), new)


def _references(editor: ModelEditor, names: Iterable[str]) -> list[ast.Name]:
    """Where the file refers to the variables ``names``: not a keyword argument's name (``title=``),
    an attribute after a dot (``x.title``) or text in a string, which only spell the same word."""
    names = set(names)
    return [node for node in _top_level_names(editor.src.tree) if node.id in names]


def _top_level_names(tree: ast.AST) -> list[ast.Name]:
    """The names in ``tree`` that stand for what the file's top level defines: not a function's own parameters and
    variables, which can be spelled the same."""
    names = []
    pending: list[tuple[ast.AST, set[str]]] = [(tree, set())]
    for node, local in pending:  # grows as it is read
        if isinstance(node, ast.Name) and node.id not in local:
            names.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            local = local | _local_names(node)
        pending += [(child, local) for child in ast.iter_child_nodes(node)]
    return names


def _local_names(function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> set[str]:
    """The parameters of ``function`` and the names its own statements assign, import or define."""
    names = {argument.arg for argument in ast.iter_child_nodes(function.args) if isinstance(argument, ast.arg)}
    declared_global: set[str] = set()
    pending: list[ast.AST] = [function.body] if isinstance(function, ast.Lambda) else list(function.body)
    for node in pending:  # grows as it is read
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.alias):
            names.add(node.asname or node.name.split(".")[0])
        elif isinstance(node, ast.Global):
            declared_global.update(node.names)
        else:  # a function, a class, "except ... as name", a pattern of "match"
            names.update(filter(None, (getattr(node, "name", None), getattr(node, "rest", None))))
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            pending += ast.iter_child_nodes(node)
    return names - declared_global


def _ocl_tokens(expression: str) -> list[Any]:
    """The tokens of an OCL text (strings are one token each, so a name inside quotes is no name)."""
    lexer = BOCLLexer(InputStream(expression))
    lexer.removeErrorListeners()
    return [token for token in lexer.getAllTokens() if token.channel == 0]


def _parses(text: str, model: DomainModel, context: Class) -> bool:
    try:
        parse_ocl(text, model, context_class=context)
    except Exception:  # noqa: BLE001 - any failure: the text does not hold against the model
        return False
    return True


def _member_occurrences(editor: ModelEditor, member: Property, constraint: Constraint,
                        candidates: list[Any]) -> list[Any] | None:
    """Which of ``candidates`` (``.name`` tokens) navigate to ``member``; ``None`` when that cannot be told.

    Two classes may have a member of the same name, so the text alone does not say. The parse does:
    with ``member`` renamed to a name nothing else has, exactly one choice of the tokens to rename
    still parses.
    """
    text = invariant_text(constraint)
    shift = len(text) - len(constraint.expression)
    if len(candidates) > _MAX_OCL_OCCURRENCES or not _parses(text, editor.model, constraint.context):
        return None
    old = member.name
    member.name = _OCL_PROBE
    try:
        fits = []
        for size in range(len(candidates) + 1):
            for chosen in itertools.combinations(candidates, size):
                probe = _replace_tokens(text, [(token.start + shift, token.stop + shift) for token in chosen],
                                        _OCL_PROBE)
                if _parses(probe, editor.model, constraint.context):
                    fits.append(list(chosen))
    finally:
        member.name = old
    return fits[0] if len(fits) == 1 else None


def _constraints_using(editor: ModelEditor, member: Property, removed: Sequence[Any]) -> list[str]:
    """The names of the constraints (other than ``removed``) that navigate to ``member``.

    One does when it parses, and no longer does with the member under a name nothing else has.
    """
    users = []
    for constraint in sorted(editor.model.constraints, key=lambda c: c.name):
        if constraint in removed or not isinstance(constraint.context, Class):
            continue
        tokens = _ocl_tokens(constraint.expression or "")
        if not any(token.text == member.name and index and tokens[index - 1].type == BOCLLexer.DOT
                   for index, token in enumerate(tokens)):
            continue
        text = invariant_text(constraint)
        if not _parses(text, editor.model, constraint.context):
            continue
        old = member.name
        member.name = _OCL_PROBE
        try:
            if not _parses(text, editor.model, constraint.context):
                users.append(constraint.name)
        finally:
            member.name = old
    return users


def _replace_tokens(text: str, spans: Iterable[tuple[int, int]], new: str) -> str:
    """``text`` with each (start, inclusive stop) span replaced by ``new``."""
    for start, stop in sorted(spans, reverse=True):
        text = text[:start] + new + text[stop + 1:]
    return text


def _renamed_tokens(editor: ModelEditor, element: Any, constraint: Constraint, old: str) -> list[Any] | None:
    """The tokens of ``constraint`` that name ``element``, renamed from ``old``; ``None`` when unknown."""
    tokens = _ocl_tokens(constraint.expression)
    previous = [None, None, *(token.type for token in tokens)]
    named = [(index, token) for index, token in enumerate(tokens) if token.text == old]
    if isinstance(element, (Class, Enumeration)):  # a type name, not a member after "." or "->"
        return [token for index, token in named if previous[index + 1] not in (BOCLLexer.DOT, BOCLLexer.ARROW)]
    if isinstance(element, EnumerationLiteral):  # Enum::LITERAL of this enumeration only
        return [token for index, token in named if previous[index + 1] == BOCLLexer.DOUBLECOLON
                and index >= 2 and tokens[index - 2].text == element.owner.name]
    if isinstance(element, Constraint):  # its own "inv name"
        return [token for index, token in named if previous[index + 1] == BOCLLexer.INV] \
            if constraint is element else []
    if isinstance(element, Property):
        candidates = [token for index, token in named if previous[index + 1] == BOCLLexer.DOT]
        return _member_occurrences(editor, element, constraint, candidates) if candidates else []
    return []


def _rename_in_constraints(editor: ModelEditor, element: Any, old: str, new: str) -> None:
    """Update the OCL of the constraints that name the renamed class, member, literal or constraint.

    Only names are rewritten, never text in quotes; a member's name only where it navigates to that
    member (see ``_member_occurrences``). A constraint left as it was and broken by the rename is
    caught by the validation the edit has to pass.
    """
    for constraint in sorted(editor.model.constraints, key=lambda c: c.name):
        if old not in (constraint.expression or ""):
            continue
        tokens = _renamed_tokens(editor, element, constraint, old)
        if tokens == []:
            continue
        call = editor.call_of(constraint)
        node = next((k.value for k in call.keywords if k.arg == "expression"), None) if call is not None else None
        if tokens is None or not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            editor.warnings.append(f"constraint {constraint.name} mentions '{old}': update its expression")
            continue
        expression = _replace_tokens(node.value, [(token.start, token.stop) for token in tokens], new)
        editor.src.replace(editor.src.start(node), editor.src.end(node), _string_code(editor.src.segment(node),
                                                                                       node.value, expression))


def _string_code(segment: str, value: str, new_value: str) -> str:
    """``new_value`` as a Python string literal, quoted as ``segment`` (the literal of ``value``) is when it can."""
    quote = segment[:3] if segment[:3] in ("'''", '"""') else segment[:1]
    if quote[:1] in ("'", '"') and segment[len(quote):-len(quote)] == value and quote not in new_value \
            and "\\" not in new_value and ("\n" not in new_value or len(quote) == 3):
        return f"{quote}{new_value}{quote}"
    return _q(new_value)


def _in_method_code(editor: ModelEditor, method: Method, element: Any) -> tuple[list[tuple[int, int]], bool]:
    """Where the Python code of ``method`` names ``element``: the characters of each place, and whether its name is
    also somewhere that cannot be told apart (a member of an object other than ``self``, a text)."""
    name = element.name
    try:
        code = _Text(method.code)
    except (SyntaxError, ValueError):  # another language, such as BESSER's action language
        return [], re.search(rf"\b{re.escape(name)}\b", method.code) is not None
    function = next((node for node in code.tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)
    parameters = [*function.args.posonlyargs, *function.args.args] if function is not None else []
    itself = parameters[0].arg if parameters else None
    holders: set[Class] = set()
    if isinstance(element, (Property, Method)):
        association = editor.association_of(element) if isinstance(element, Property) else None
        holder = element.owner if association is None else \
            next((end.type for end in association.ends if end is not element), element.type)
        holders = {holder, *holder.all_specializations()}
    owner = method.owner
    others = owner not in holders and name in {
        member.name for cls in (owner, *owner.all_parents())
        for member in (*cls.attributes, *cls.methods, *cls.association_ends())}
    valued = {f"{itself}.{attribute.name}" for attribute in owner.all_attributes()
              if isinstance(attribute.type, Enumeration) or _type_name(attribute.type) == "datetime"}
    places, unclear = [], False
    if method is element and function is not None and function.name == name:
        start = code.start(function) + re.match(r"(async\s+)?def\s+", code.text[code.start(function):]).end()
        places.append((start, start + len(name)))
    if isinstance(element, (Class, Enumeration)):
        places += [(code.start(node), code.end(node)) for node in _top_level_names(code.tree) if node.id == name]
    for node in ast.walk(code.tree):
        if isinstance(node, ast.Attribute) and node.attr == name:
            of = node.value.id if isinstance(node.value, ast.Name) else None
            if (of == itself and owner in holders) or (
                    isinstance(element, EnumerationLiteral) and of == element.owner.name):
                places.append((code.end(node) - len(name), code.end(node)))
            elif not isinstance(element, (Class, Enumeration)) and not (of == itself and others) \
                    and not (name in ("name", "value", "date") and ast.unparse(node.value) in valued):  # of the value
                unclear = True
        elif isinstance(node, ast.Constant) and node.value == name or isinstance(node, ast.keyword) and node.arg == name:
            unclear = True
    return places, unclear


# The functions with which a file converted from the editor refers to the domain model by name -> the position of the
# class name among their arguments; the attributes and ends of the class are named after it.
_BINDING_FUNCTIONS = {"build_data_binding": 1, "bind_domain_field": 1, "bind_data_source": 2}


def _rename_in_bindings(editor: ModelEditor, element: Any, new: str) -> None:
    """Rename a class, attribute or association end where a converted file binds its GUI to it by name: a table
    left on the old name would show nothing."""
    if not isinstance(element, (Class, Property)):
        return
    for _, metric in _metrics(editor):  # a chart grouped over a link: label_field_path="customer.name"
        binding = getattr(metric, "data_binding", None)
        followed = _label_path(binding) if binding is not None else None
        if followed is None or not any(member is element for member in followed):
            continue
        path = ".".join(new if member is element else member.name for member in followed)
        call = editor.call_of(metric)
        for node in ast.walk(call) if call is not None else ():
            if isinstance(node, ast.keyword) and node.arg == "label_field_path":
                editor.src.replace(editor.src.start(node.value), editor.src.end(node.value), _q(path))
    for call in ast.walk(editor.src.tree):
        function = _callee(call)
        if function == "bind_association_end" and isinstance(element, Property) and editor.association_of(element):
            names: list[ast.AST] = call.args[1:]
        elif function in _BINDING_FUNCTIONS and len(call.args) > _BINDING_FUNCTIONS[function]:
            index = _BINDING_FUNCTIONS[function]
            named = getattr(call.args[index], "value", None)
            cls = editor.model.get_class_by_name(named) if isinstance(named, str) else None
            if isinstance(element, Class):
                names = [call.args[index]] if cls is element else []
            elif cls is not None and element in (*cls.all_attributes(), *cls.all_association_ends()):
                names = [*call.args[index + 1:], *(keyword_.value for keyword_ in call.keywords if keyword_.arg != "name")]
            else:
                continue
        else:
            continue
        for node in (node for name in names for node in ast.walk(name)):
            if isinstance(node, ast.Constant) and node.value == element.name:
                editor.src.replace(editor.src.start(node), editor.src.end(node), _q(new))


def _methods_with_code(editor: ModelEditor) -> list[Method]:
    return [method for cls in sorted(editor.model.get_classes(), key=lambda c: c.name)
            for method in sorted(cls.methods, key=lambda m: m.name) if method.code]


def _rename_in_objects(editor: ModelEditor, element: Any, new: str) -> None:
    """Rename an attribute, an association end or a literal where the file writes an object model with it:
    ``book("dune").attributes(title="Dune")``, ``city.books = {dune}``, ``genre.NOVEL``."""
    def belongs_to(cls: Any) -> bool:
        return isinstance(cls, Class) and any(
            member is element for member in (*cls.all_attributes(), *cls.all_association_ends()))

    for node in ast.walk(editor.src.tree):
        if isinstance(node, ast.Attribute) and node.attr == element.name and isinstance(node.value, ast.Name):
            held = editor.namespace.get(node.value.id)
            if belongs_to(getattr(held, "classifier", None)) or (
                    isinstance(element, EnumerationLiteral) and held is element.owner):
                end = editor.src.end(node)
                editor.src.replace(end - len(node.attr), end, new)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ("attributes", "link"):
            start: ast.AST = node.func.value  # the call of the class that starts the builder
            while isinstance(start, (ast.Call, ast.Attribute)):
                start = start.func if isinstance(start, ast.Call) else start.value
            if not isinstance(start, ast.Name) or not belongs_to(editor.namespace.get(start.id)):
                continue
            for given in node.keywords:
                if node.func.attr == "attributes" and given.arg == element.name:
                    position = editor.src.start(given)
                    editor.src.replace(position, position + len(given.arg), new)
            end_name = argument(node, ObjectBuilder.link, "end_name") if node.func.attr == "link" else None
            if isinstance(end_name, ast.Constant) and end_name.value == element.name:
                editor.src.replace(editor.src.start(end_name), editor.src.end(end_name), _q(new))


def _rename_in_methods(editor: ModelEditor, element: Any, new: str) -> str:
    """Rename ``element`` in the Python code of the methods, which the generated backend runs; a warning names the
    methods where its name is left. Returns what changed, for the summary."""
    from besser.generators.backend.list_queries import renamed_query  # noqa: PLC0415 - starts faster without it

    changed = []
    for method in _methods_with_code(editor):
        places, unclear = _in_method_code(editor, method, element)
        shown = editor.describe(method)
        call = editor.call_of(method)
        node = next((k.value for k in call.keywords if k.arg == "code"), None) if call is not None else None
        declaration = renamed_query(method, element, new)
        if declaration is not None and isinstance(node, ast.Constant) and node.value == method.code:
            if declaration != method.code:  # the columns of an export or a summary, also those of a linked record
                editor.src.replace(editor.src.start(node), editor.src.end(node), _q(declaration))
                changed.append(shown)
            continue
        if places and isinstance(node, ast.Constant) and node.value == method.code:
            code = method.code
            for start, end in sorted(places, reverse=True):
                code = code[:start] + new + code[end:]
            editor.src.replace(editor.src.start(node), editor.src.end(node),
                               _string_code(editor.src.segment(node), method.code, code))
            changed.append(shown)
        elif places:
            unclear = True
        if unclear:
            editor.warnings.append(f"the code of method {shown} still has '{element.name}': if it means "
                                   f"{editor.describe(element).strip(chr(39))}, change it to {new} there")
    return f"; and in the code of {', '.join(changed)}" if changed else ""


def _rename_defaults(editor: ModelEditor, literal: EnumerationLiteral, new: str) -> None:
    """Rename the literal in the defaults of the attributes its enumeration types."""
    enumeration = literal.owner
    for cls in sorted(editor.model.get_classes(), key=lambda c: c.name):
        for attribute in sorted(cls.attributes, key=lambda a: a.name):
            default = attribute.default_value
            if attribute.type is not enumeration or not isinstance(default, str):
                continue
            if default.strip().removeprefix(f"{enumeration.name}.") != literal.name:
                continue
            call = editor.call_of(attribute)
            node = next((k.value for k in call.keywords if k.arg == "default_value"), None) \
                if call is not None else None
            if not (isinstance(node, ast.Constant) and node.value == default):
                editor.warnings.append(f"the default of {cls.name}.{attribute.name} is {literal.name}: "
                                       f"change it to {new}")
                continue
            editor.src.replace(editor.src.start(node), editor.src.end(node),
                               _string_code(editor.src.segment(node), default,
                                            re.sub(rf"\b{re.escape(literal.name)}(?=\s*$)", new, default)))


# ── an enumeration literal in OCL text ───────────────────────────────────────
#
# OCL compares an enumeration attribute to the literal's name in quotes (self.status <> 'Done'): the text
# names the literal, so a rename or a removal of the literal changes what the constraint means.

_COMPARISONS = (BOCLLexer.EQUAL, BOCLLexer.NOTEQUAL)


def _compared_navigation(tokens: Sequence[Any], index: int) -> list[str] | None:
    """The navigation the quoted text at ``index`` is compared to (``x.status = 'Done'``,
    ``'Done' <> self.book.status``): its start (``self`` or a variable) and the names after it, or ``None``
    when it is compared to something else."""
    if index >= 3 and tokens[index - 1].type in _COMPARISONS:
        position, names = index - 2, []
        while position >= 1 and tokens[position].type == BOCLLexer.ID and tokens[position - 1].type == BOCLLexer.DOT:
            names.insert(0, tokens[position].text)
            position -= 2
        if names and tokens[position].type in (BOCLLexer.SELF, BOCLLexer.ID):
            return [tokens[position].text, *names]
    position = index + 2
    if index + 1 < len(tokens) and tokens[index + 1].type in _COMPARISONS and position < len(tokens) \
            and tokens[position].type in (BOCLLexer.SELF, BOCLLexer.ID):
        navigation = [tokens[position].text]
        while position + 2 < len(tokens) and tokens[position + 1].type == BOCLLexer.DOT \
                and tokens[position + 2].type == BOCLLexer.ID:
            navigation.append(tokens[position + 2].text)
            position += 2
        following = tokens[position + 1].type if position + 1 < len(tokens) else None
        if len(navigation) > 1 and following not in (BOCLLexer.LPAREN, BOCLLexer.ARROW):
            return navigation
    return None


def _literal_texts(editor: ModelEditor, literal: EnumerationLiteral) -> tuple[dict[str, list[Any]], list[str]]:
    """The quoted names of ``literal`` in the constraints, compared to an attribute its enumeration types
    (constraint name -> tokens), and the constraints that hold the quoted name where that cannot be told."""
    quoted = f"'{literal.name}'"
    classes = editor.model.get_classes()
    found: dict[str, list[Any]] = {}
    unclear = []
    for constraint in sorted(editor.model.constraints, key=lambda c: c.name):
        if quoted not in (constraint.expression or ""):
            continue
        tokens = _ocl_tokens(constraint.expression)
        quotes = [token for token in tokens if token.type == BOCLLexer.STRING_LITERAL and token.text == quoted]
        mine = _literal_occurrences(editor, literal, constraint, quotes)
        doubt = False
        for index, token in enumerate(tokens):
            if token not in quotes or token in mine:
                continue
            navigation = _compared_navigation(tokens, index)
            if navigation is not None and navigation[0] == "self" and len(navigation) == 2:
                # An attribute of the context class: its type is known.
                owners = [constraint.context] if isinstance(constraint.context, Class) else classes
                types = {id(a.type): a.type for c in owners for a in c.all_attributes() if a.name == navigation[1]}
            else:
                types = {id(a.type): a.type for c in classes for a in c.attributes
                         if navigation is not None and a.name == navigation[-1]}
            if navigation is None or (literal.owner in types.values() and len(types) > 1):
                doubt = True
            elif literal.owner in types.values():
                mine.append(token)
        if doubt:
            unclear.append(constraint.name)
        if mine:
            found[constraint.name] = mine
    return found, unclear


def _literal_occurrences(editor: ModelEditor, literal: EnumerationLiteral, constraint: Constraint,
                         candidates: list[Any]) -> list[Any]:
    """Which of ``candidates`` (its quoted name) the parser compares to the enumeration of ``literal``.

    The parser refuses text that is no literal of the enumeration it is compared to. So with ``literal`` renamed to
    a name nothing else has, the fewest tokens to rename for the constraint to parse are those that mean it.
    """
    text = invariant_text(constraint)
    shift = len(text) - len(constraint.expression)
    if len(candidates) > _MAX_OCL_OCCURRENCES or not isinstance(constraint.context, Class) \
            or not _parses(text, editor.model, constraint.context):
        return []
    old = literal.name
    literal.name = _OCL_PROBE
    try:
        for size in range(len(candidates) + 1):
            for chosen in itertools.combinations(candidates, size):
                spans = [(token.start + shift, token.stop + shift) for token in chosen]
                if _parses(_replace_tokens(text, spans, f"'{_OCL_PROBE}'"), editor.model, constraint.context):
                    return list(chosen)
    finally:
        literal.name = old
    return []


def _rename_literal_texts(editor: ModelEditor, literal: EnumerationLiteral, new: str) -> str:
    """Rename the quoted name of a renamed literal in the constraints that compare it to an attribute of its
    enumeration; returns what changed, for the summary. Where that cannot be told, a warning names the constraint."""
    found, unclear = _literal_texts(editor, literal)
    by_name = {constraint.name: constraint for constraint in editor.model.constraints}
    changed = []
    for name, tokens in found.items():
        constraint = by_name[name]
        call = editor.call_of(constraint)
        node = next((k.value for k in call.keywords if k.arg == "expression"), None) if call is not None else None
        if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
            unclear.append(name)
            continue
        start, end = editor.src.start(node), editor.src.end(node)
        # Literal::NAME in the same text, renamed by _rename_in_constraints: one edit makes both changes.
        spans = [(token.start, token.stop, f"'{new}'") for token in tokens]
        spans += [(token.start, token.stop, new) for token in _renamed_tokens(editor, literal, constraint,
                                                                              literal.name) or ()]
        expression = node.value
        for low, high, text in sorted(spans, reverse=True):
            expression = expression[:low] + text + expression[high + 1:]
        editor.src.edits = [edit for edit in editor.src.edits if edit[:2] != (start, end)]
        editor.src.replace(start, end, _string_code(editor.src.segment(node), node.value, expression))
        changed.append(name)
    for name in sorted(set(unclear)):
        editor.warnings.append(f"constraint {name} holds '{literal.name}' where it may not mean "
                               f"{literal.owner.name}.{literal.name}: check it says '{new}' where it should")
    return f"; constraint {', '.join(changed)}: '{literal.name}' -> '{new}'" if changed else ""


def _refuse_literal_in_constraints(editor: ModelEditor, literals: Sequence[EnumerationLiteral]) -> None:
    """Refuse removing ``literals`` a constraint names; warn of a constraint that may name one."""
    for literal in literals:
        found, unclear = _literal_texts(editor, literal)
        users = set(found) | {constraint.name for constraint in editor.model.constraints
                              if literal.name in (constraint.expression or "")
                              and _renamed_tokens(editor, literal, constraint, literal.name)}
        if users:
            raise EditError(f"constraint {', '.join(sorted(users))} compares to {literal.owner.name}.{literal.name}: "
                            f"change it first, or remove it (besser model remove {sorted(users)[0]})")
        editor.warnings.extend(f"constraint {name} holds '{literal.name}' where it may mean "
                               f"{literal.owner.name}.{literal.name}: check it" for name in unclear)


def _refuse_literal_in_filters(editor: ModelEditor, literals: Sequence[EnumerationLiteral]) -> None:
    """Refuse removing ``literals`` the filter of a card, chart or table compares to: it would keep no object."""
    for literal in literals:
        users = {_metric_text(shown) + (f" of screen {screen.name}" if screen is not None else "")
                 for screen, shown, binding in _filters(editor) if _filter_names(binding, literal)}
        if users:
            raise EditError(f"the filter of {', '.join(sorted(users))} compares to {literal.owner.name}.{literal.name}: "
                            "change it first, or remove the card or chart (besser model remove-card, remove-chart)")


def _filter_names(binding: DataBinding, element: Any) -> bool:
    """Whether the filter of ``binding`` has a condition on the attribute ``element``, or compares to that literal."""
    return bool(binding.filter_expression) and isinstance(binding.domain_concept, Class) \
        and _renamed_filter(binding, element, f"{element.name}_") != binding.filter_expression


# ── changing an element in place ─────────────────────────────────────────────
#
# The element stays the object it was, written where it was: what refers to it (constraints, table columns,
# objects, method code) keeps referring to it. What the change would break is refused, named.

# The type names of besser info -> the types of the metamodel.
_PRIMITIVES = {name: getattr(structural_metamodel, constant) for name, constant in PRIMITIVE_TYPES.items()}
# What an OCL expression does with a value of a type; a constraint written for one kind does not hold for
# another. An enumeration's value is compared to quoted text, as a string is.
_VALUE_KINDS = {"int": "number", "float": "number", "str": "text", "bool": "boolean", "date": "time",
                "datetime": "time", "time": "time", "timedelta": "duration"}
# The Python values an object's attribute holds, per type.
_VALUE_CLASSES: dict[str, tuple[type, ...]] = {
    "int": (int,), "float": (float,), "str": (str,), "bool": (bool,), "date": (datetime.date,),
    "datetime": (datetime.datetime,), "time": (datetime.time,), "timedelta": (datetime.timedelta,),
}
# Property(name, type, owner, multiplicity, visibility, is_composite, is_navigable, is_id, is_read_only,
# is_optional, is_external_id, default_value): where an argument is when it is given by position.
_PROPERTY_POSITIONS = {"type": 1, "multiplicity": 3, "is_read_only": 8, "is_optional": 9, "is_external_id": 10,
                       "default_value": 11, "is_derived": 14}


def _type_name(type_: Any) -> str:
    return getattr(type_, "name", str(type_))


def _value_kind(type_: Any) -> str:
    return "text" if isinstance(type_, Enumeration) else _VALUE_KINDS.get(_type_name(type_), _type_name(type_))


def _default_text(value: Any) -> str:
    """A default as the command line writes it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(getattr(value, "name", value))


def _fits(value: Any, type_: Any) -> bool:
    """Whether an object's value is a value of ``type_``."""
    if value is None or _type_name(type_) == "any":
        return True
    if isinstance(type_, Enumeration):
        return str(getattr(value, "name", value)) in {literal.name for literal in type_.literals}
    classes = _VALUE_CLASSES.get(_type_name(type_), (object,))
    if isinstance(value, bool) and bool not in classes:
        return False
    if isinstance(value, datetime.datetime) and datetime.datetime not in classes:
        return False  # a datetime is a date to Python, not to a date column
    return isinstance(value, classes)


def _objects(editor: ModelEditor) -> list[tuple[str, Any]]:
    """The objects of the file's object models, with the name of their model."""
    return [(loaded.name, obj) for loaded in editor.loaded.of_kind("object") for obj in loaded.model.objects]


def _object_name(obj: Any) -> str:
    return str(getattr(obj, "name_", None) or obj.name)


def _unparsed(editor: ModelEditor) -> set[str]:
    """The constraints of the model that do not parse against it."""
    return {constraint.name for constraint in editor.model.constraints
            if isinstance(constraint.context, Class) and str(constraint.language).upper() == "OCL"
            and not _parses(invariant_text(constraint), editor.model, constraint.context)}


def _object_errors(editor: ModelEditor) -> set[str]:
    return {error for loaded in editor.loaded.of_kind("object")
            for error in loaded.model.validate(raise_exception=False)["errors"]}


def _broken_by(editor: ModelEditor, apply: Callable[[], None], undo: Callable[[], None]) -> tuple[list[str], list[str]]:
    """What a change, made on the loaded models by ``apply`` (and undone by ``undo``), breaks: the
    constraints that no longer parse, and the new errors of the object models."""
    constraints, errors = _unparsed(editor), _object_errors(editor)
    apply()
    try:
        return sorted(_unparsed(editor) - constraints), sorted(_object_errors(editor) - errors)
    finally:
        undo()


def _refuse_breaking(editor: ModelEditor, what: str, constraints: Sequence[str], errors: Sequence[str]) -> None:
    if constraints:
        raise EditError(f"constraint {', '.join(constraints)} would no longer hold against the model once {what}: "
                        f"change it first, or remove it (besser model remove {constraints[0]})")
    if errors:
        raise EditError(f"the object model would be invalid once {what}: {errors[0]} Change the objects first")


def _constructor_argument(call: ast.Call, name: str) -> ast.AST | None:
    """The argument ``name`` of a constructor call: its keyword, or its positional argument."""
    for keyword_ in call.keywords:
        if keyword_.arg == name:
            return keyword_
    position = _PROPERTY_POSITIONS.get(name) if _callee(call) == "Property" else None
    return call.args[position] if position is not None and position < len(call.args) else None


def _set_field(editor: ModelEditor, element: Any, field_name: str, code: str | None, default: str) -> None:
    """Make the field ``field_name`` of ``element`` the value ``code`` where the file writes it; ``None`` puts
    it back to its default (whose code is ``default``): the argument goes."""
    _set_fields(editor, element, [(field_name, code, default)])


def _set_fields(editor: ModelEditor, element: Any, fields: Sequence[tuple[str, str | None, str]]) -> None:
    """``_set_field`` for several fields (name, code, default) of one element: the arguments that go leave
    the constructor call in one edit, where one edit each would overlap for neighbours."""
    var = editor.var_of(element)
    call = editor.call_of(element)
    arguments = sorted([*call.args, *call.keywords], key=editor.src.start) if call is not None else []
    dropped: set[int] = set()
    for field_name, code, default in fields:
        later = [statement for statement in editor.src.attribute_statements(var, field_name)
                 if isinstance(statement, (ast.Assign, ast.AnnAssign))] if var else []
        if later:  # element.field = ... after the constructor: that statement is what holds
            value = later[-1].value
            editor.src.replace(editor.src.start(value), editor.src.end(value), code if code is not None else default)
        elif call is not None:
            node = _constructor_argument(call, field_name)
            if isinstance(node, ast.keyword) and code is None:
                dropped.add(arguments.index(node))
            elif node is not None:
                value = node.value if isinstance(node, ast.keyword) else node
                editor.src.replace(editor.src.start(value), editor.src.end(value),
                                   code if code is not None else default)
            elif code is not None:
                editor.src.add_item(arguments, editor.src.end(call) - 1, f"{field_name}={code}")
        else:
            statement = editor.src.assignment(var) if var else None
            if statement is None:
                raise EditError(f"cannot find where {editor.describe(element)} is written; edit it by hand")
            editor.src.insert_after(statement, f"{var}.{field_name} = {code if code is not None else default}\n")
    if dropped:
        editor.src.remove_items(call, arguments, dropped)


def _attribute_text(type_name: str, size: dict[str, int], optional: bool, default: str | None) -> str:
    """An attribute's type, length or digits, ``?`` and default as add-attribute writes them, without the name."""
    return (type_name + (f"({','.join(map(str, size.values()))})" if size else "") + ("?" if optional else "")
            + (f"={default}" if default is not None else ""))


# The flags of an attribute: the field of Property, and how 'besser info' marks it.
_FLAGS = {"derived": ("is_derived", "derived"), "read_only": ("is_read_only", "read-only"),
          "unique": ("is_external_id", "unique")}


def _marks(flags: dict[str, bool]) -> str:
    """How ``besser info`` marks an attribute's flags: `` (derived)``, `` (read-only)``, `` (unique)``."""
    return "".join(f" ({mark})" for flag, (_, mark) in _FLAGS.items() if flags[flag])


def set_attribute(editor: ModelEditor, path: str, spec: str | None = None, derived: bool | None = None,
                  read_only: bool | None = None, unique: bool | None = None) -> Edited:
    attribute = editor.resolve(path)
    if isinstance(attribute, Property) and editor.association_of(attribute) is not None:
        raise EditError(f"{path} is an association end: besser model set-multiplicity {path} "
                        f"{multiplicity_text(attribute.multiplicity.min, attribute.multiplicity.max)}")
    if not isinstance(attribute, Property) or not isinstance(attribute.owner, Class):
        raise EditError(f"'{path}' is not an attribute: name one as Class.attribute")
    cls, name = attribute.owner, attribute.name
    old_flags = {flag: bool(getattr(attribute, field_name)) for flag, (field_name, _) in _FLAGS.items()}
    new_flags = dict(old_flags)
    for flag, value in (("derived", derived), ("read_only", read_only), ("unique", unique)):
        if value is not None and value == old_flags[flag]:
            raise EditError(f"{path} is {'' if value else 'not '}{_FLAGS[flag][1]} already")
        if value is not None:
            new_flags[flag] = value
    example = f"e.g. besser model set-attribute {path} :int?=0"
    if spec is None and new_flags == old_flags:
        raise EditError("nothing to change: write :type, :type? (optional), =default, = (no default), --derived, "
                        f"--read-only, --unique (or --no-derived, --no-read-only, --no-unique); {example}")
    # Without CHANGE the type, ? and default stay as they are: the empty change.
    match = _ATTRIBUTE_CHANGE.match((spec or "").strip())
    if spec is not None and (not match or not (match["type"] or match["default"] is not None)):
        raise EditError(f"'{spec}' changes nothing: write the parts to change as add-attribute writes them, "
                        f"without the name: :type, :type? (optional), =default, = (no default); {example}")
    if match["name"] not in (None, name):
        raise EditError(f"'{spec}' names another attribute: write :type, :type? or =default, the name stays "
                        f"(besser model rename {path} {match['name']} renames it)")
    old_type, old_optional, old_default = attribute.type, attribute.is_optional, attribute.default_value
    old_size = size_of(attribute)
    old_text = _attribute_text(_type_name(old_type), old_size, old_optional,
                               None if old_default is None else _default_text(old_default))
    type_name = _TYPE_ALIASES.get(match["type"], match["type"]) if match["type"] else _type_name(old_type)
    optional = bool(match["optional"]) if match["type"] else old_optional
    size = _size(match, name) if match["type"] else old_size
    if optional and new_flags["unique"]:
        raise EditError(_optional_unique(cls.name, name)
                        + ("" if unique else f", after besser model set-attribute {path} --no-unique"))
    if match["type"]:
        editor.refuse_class_type(cls.name, name, type_name, optional, first=f"besser model remove {path}, then ")
        type_code = editor.type_code(type_name, (Enumeration,))
    new_type = _PRIMITIVES.get(type_name) or editor.model.get_type_by_name(type_name)
    retyped = new_type is not old_type
    default_given = match["default"].strip() if match["default"] is not None else None
    if default_given == "" and old_default is None:
        raise EditError(f"{path} has no default to drop")
    default = None if default_given == "" else default_given
    if default_given is None and old_default is not None:
        default = _default_text(old_default)
    default_code = None
    if default is not None and (default_given is not None or retyped):
        try:
            default_code = editor.default_code(type_name, default)
        except EditError as exc:
            if default_given is not None:
                raise
            q = "?" if optional else ""
            raise EditError(f"the default {default} of {path} does not fit {type_name} ({exc}): give one "
                            f"(besser model set-attribute {path} :{type_name}{q}=VALUE) or drop it "
                            f"(besser model set-attribute {path} :{type_name}{q}=)") from exc
    new_text = _attribute_text(type_name, size, optional, default)
    if new_text == old_text and not retyped and spec is not None:
        raise EditError(f"{path} is {old_text} already")
    changes: list[tuple[str, str | None, str]] = []  # the fields to set: name, code, the default's code
    if retyped:
        kinds = {_value_kind(old_type), _value_kind(new_type)}
        users = _constraints_using(editor, attribute, []) if len(kinds) == 2 and "any" not in kinds else []
        if users:
            raise EditError(f"constraint {', '.join(users)} uses {path} as {_type_name(old_type)} and would not "
                            f"hold for {type_name}: change it first, or remove it (besser model remove {users[0]})")
        wrong = [f"{_object_name(obj)} ({name}={_default_text(slot.value.value)})" for _, obj in _objects(editor)
                 for slot in obj.slots if slot.attribute is attribute and not _fits(slot.value.value, new_type)]
        if wrong:
            raise EditError(f"object {', '.join(sorted(wrong))} holds no {type_name}: change the value first")

        def retype() -> None:
            for field_name in old_size:  # only a str has a length, only a float digits
                setattr(attribute, field_name, None)
            attribute.type = new_type

        def undo() -> None:
            attribute.type = old_type
            for field_name, value in old_size.items():
                setattr(attribute, field_name, value)

        _refuse_breaking(editor, f"{path} is {type_name}", *_broken_by(editor, retype, undo))
        changes.append(("type", type_code, ""))
    wanted_default = None if default is None else (
        ast.literal_eval(default_code) if default_code is not None else old_default)
    if default_given is not None or size != old_size:
        refuse_misfit(path, wanted_default, size)
    if size != old_size:
        for _, obj in _objects(editor):
            for slot in obj.slots:
                if slot.attribute is attribute:
                    refuse_misfit(f"{_object_name(obj)}.{name}", slot.value.value, size)
        changes += [(field_name, None if field_name not in size else str(size[field_name]), "None")
                    for field_name in _SIZE_FIELDS if size.get(field_name) != old_size.get(field_name)]
    if optional != old_optional:
        changes.append(("is_optional", "True" if optional else None, "False"))
        if not optional and attribute.multiplicity.min == 0:  # a lower bound of 0 makes it optional too
            high = attribute.multiplicity.max
            high_code = '"*"' if high >= UNLIMITED_MAX_MULTIPLICITY else str(high)
            multiplicity = editor._structural("Multiplicity")
            changes.append(("multiplicity", None if high == 1 else f"{multiplicity}(1, {high_code})",
                            f"{multiplicity}(1, 1)"))
    if default_given is not None or (retyped and default is not None):
        changes.append(("default_value", default_code, "None"))
    for flag, (field_name, _) in _FLAGS.items():
        if new_flags[flag] != old_flags[flag]:
            changes.append((field_name, "True" if new_flags[flag] else None, "False"))
    _set_fields(editor, attribute, changes)

    def check(model: DomainModel) -> str | None:
        try:
            found = resolve(model, f"{cls.name}.{name}")
        except EditError as exc:
            return str(exc)
        held = _attribute_text(_type_name(found.type), size_of(found), found.is_optional,
                               None if found.default_value is None else _default_text(found.default_value))
        held += _marks({flag: bool(getattr(found, field_name)) for flag, (field_name, _) in _FLAGS.items()})
        wanted = _attribute_text(type_name, size, optional,
                                 None if wanted_default is None else _default_text(wanted_default))
        wanted += _marks(new_flags)
        return None if held == wanted else f"{cls.name}.{name} is {held}"

    key = unique_key(cls)
    new_key = [other for other in key if other != name] + ([name] if new_flags["unique"] and not attribute.is_id else [])
    return Edited(editor.finish(), f"changed {cls.name}.{name} from {old_text}{_marks(old_flags)} to "
                                   f"{new_text}{_marks(new_flags)}{_key_note(cls.name, key, new_key)}", check)


def set_multiplicity(editor: ModelEditor, path: str, multiplicity: str) -> Edited:
    end = editor.resolve(path)
    association = editor.association_of(end) if isinstance(end, Property) else None
    if association is None:
        raise EditError(f"'{path}' is not an association end: name one as Class.end or association.end")
    low, high = parse_multiplicity(multiplicity)
    old_low, old_high = end.multiplicity.min, end.multiplicity.max
    old_text, new_text = multiplicity_text(old_low, old_high), multiplicity_text(low, high)
    if old_text == new_text:
        raise EditError(f"{path} is {old_text} already")
    old_multiplicity = end.multiplicity

    def apply() -> None:
        end.multiplicity = structural_metamodel.Multiplicity(low, high)

    def undo() -> None:
        end.multiplicity = old_multiplicity

    _refuse_breaking(editor, f"{path} is {new_text}", *_broken_by(editor, apply, undo))
    high_code = '"*"' if high >= UNLIMITED_MAX_MULTIPLICITY else str(high)
    call = editor.call_of(end)
    node = _constructor_argument(call, "multiplicity") if call is not None else None
    value = node.value if isinstance(node, ast.keyword) else node
    if _callee(value) == "Multiplicity" and not value.keywords and len(value.args) == 2:
        # Only the bounds change: Multiplicity(0, "*") -> Multiplicity(1, "*"), quoted as the file quotes.
        bound_low, bound_high = value.args
        star = editor.src.segment(bound_high) if isinstance(bound_high, ast.Constant) and bound_high.value == "*" \
            else high_code
        editor.src.replace(editor.src.start(bound_low), editor.src.end(bound_high),
                           f"{low}, {star if high >= UNLIMITED_MAX_MULTIPLICITY else high}")
    else:
        _set_field(editor, end, "multiplicity", f"{editor._structural('Multiplicity')}({low}, {high_code})", "")
    holder = next((other.type for other in association.ends if other is not end), end.type)

    def check(model: DomainModel) -> str | None:
        found = next((e for a in model.associations if a.name == association.name for e in a.ends
                      if e.name == end.name), None)
        held = multiplicity_text(found.multiplicity.min, found.multiplicity.max) if found is not None else "missing"
        return None if held == new_text else f"{path} is {held}"

    if high > 1:
        editor.warnings += [
            f"{_metric_text(metric)} groups by {metric.data_binding.label_field_path}, over a link that leads to several "
            "objects now: each object counts under the first only" for _, metric in _metrics(editor)
            if metric.data_binding is not None and end in (_label_path(metric.data_binding) or ())]
    return Edited(editor.finish(), f"changed {holder.name}.{end.name} ({association.name}) from {old_text} to "
                                   f"{new_text}", check, editor.warnings)


def set_abstract(editor: ModelEditor, class_name: str, abstract: str) -> Edited:
    cls = editor.find_type(class_name, Class)
    wanted = abstract == "true"
    word = "abstract" if wanted else "concrete"
    if cls.is_abstract == wanted:
        raise EditError(f"{class_name} is {word} already")
    if wanted:
        objects = sorted(f"{_object_name(obj)} ({model_name})" for model_name, obj in _objects(editor)
                         if obj.classifier is cls)
        if objects:
            raise EditError(f"object {', '.join(objects)} is a {class_name}: an abstract class has no objects; "
                            "make each an object of a subclass first")
    _set_field(editor, cls, "is_abstract", "True" if wanted else None, "False")

    def check(model: DomainModel) -> str | None:
        found = model.get_class_by_name(class_name)
        return None if found is not None and found.is_abstract == wanted else f"{class_name} is not {word}"

    warnings = [f"no concrete class specializes {class_name}, so no {class_name} object can exist: add one "
                f"(besser model add-class NAME --parent {class_name})"] \
        if wanted and not any(not c.is_abstract for c in cls.all_specializations()) else []
    return Edited(editor.finish(), f"made {class_name} {word}", check, warnings)


def remove_parent(editor: ModelEditor, class_name: str, parent: str) -> Edited:
    cls = editor.find_type(class_name, Class)
    parent_class = editor.find_type(parent, Class)
    generalization = next((g for g in editor.model.generalizations
                           if g.specific is cls and g.general is parent_class), None)
    if generalization is None:
        parents = ", ".join(sorted(p.name for p in cls.parents())) or "none"
        raise EditError(f"{class_name} is no direct {parent} (its parents: {parents})")
    below = [cls, *sorted(cls.all_specializations(), key=lambda c: c.name)]

    def members() -> dict[Class, list[Property]]:
        return {c: [*(attribute for owner in _lineage(c) for attribute in sort_by_timestamp(owner.attributes)),
                    *sorted(c.all_association_ends(), key=lambda end: end.name)] for c in below}

    before = members()

    def detach() -> None:
        cls._delete_generalization(generalization)
        parent_class._delete_generalization(generalization)

    def attach() -> None:
        cls._add_generalization(generalization)
        parent_class._add_generalization(generalization)

    detach()
    try:
        after = members()
    finally:
        attach()
    # What each class no longer has: one that specializes the parent in another way too keeps its attributes.
    lost = {c: [member for member in before[c] if member not in after[c]] for c in below}
    held = sorted(f"{_object_name(obj)} ({slot.attribute.name})" for _, obj in _objects(editor)
                  for slot in obj.slots if slot.attribute in lost.get(obj.classifier, ()))
    if held:
        raise EditError(f"object {', '.join(held)} holds a value of an attribute {class_name} has from {parent}: "
                        "change the objects first")
    _refuse_breaking(editor, f"{class_name} is no {parent}", *_broken_by(editor, detach, attach))
    # The generalization goes from where it is written.
    var = editor.var_of(generalization)
    literal = editor.collection(editor.model, "generalizations")
    items = _items(literal) if literal is not None else []
    index = next((i for i, item in enumerate(items) if (isinstance(item, ast.Name) and item.id == var)
                  or (var is None and _generalizes(editor, item, cls, parent_class))), None)
    if var is not None:
        _forget_var(editor, var)
    elif index is None:
        raise EditError(f"cannot find where {class_name} is made a {parent} in {editor.path.name}; edit it by hand")
    if index is not None:
        editor.src.remove_items(literal, items, {index})
    # No table shows a column of what its class, or the object it looks up, no longer has.
    tables = []
    for table in editor.tables():
        gone = [column for column in table.columns if any(
            _columns_of(column, member) for member in lost.get(_bound_class(table), ())) or (
            isinstance(column, LookupColumn) and column.field in lost.get(column.path.type, ()))]
        located = _column_items(editor, table) if gone else None
        if gone and located is None:
            raise EditError(f"table {table.name} has a column of what {class_name} has from {parent}: "
                            "remove it by hand first")
        if gone:
            editor.src.remove_items(located[0][2], _items(located[0][2]),
                                    {i for i, (column, _, _) in enumerate(located) if column in gone})
            tables.append(table.name)
    # ... and a card or chart computed from it goes, as when the attribute is removed.
    drops: dict[int, tuple[ast.AST, set[int]]] = {}
    removed_vars: list[str] = []
    metrics = [(screen, metric) for screen, metric in _metrics(editor) if any(
        _reads(binding, member) for binding in _data_bindings(metric)
        for member in lost.get(binding.domain_concept, ()))]
    for _, metric in metrics:
        _remove_gui_element(editor, metric, drops, removed_vars)
    _refuse_in_table_filters(editor, lost)
    _drop_items(editor, drops, removed_vars, f"what shows an attribute {class_name} has from {parent}")
    for method in _methods_with_code(editor):
        used = [member.name for member in lost.get(method.owner, ()) if _in_method_code(editor, method, member)[0]]
        if used:
            editor.warnings.append(f"the code of method {editor.describe(method)} still uses {', '.join(used)}")
    summary = f"{class_name} is no longer a {parent}"
    if lost[cls]:
        summary += f" and no longer has {', '.join(member.name for member in lost[cls])}"
    if tables:
        summary += f"; its columns of {parent} from table {', '.join(tables)}"
    summary += _metrics_removed(metrics)

    def check(model: DomainModel) -> str | None:
        found = model.get_class_by_name(class_name)
        return None if found is not None and parent not in {p.name for p in found.parents()} \
            else f"{class_name} is still a {parent}"

    return Edited(editor.finish(), summary, check, editor.warnings)


def _generalizes(editor: ModelEditor, item: ast.AST, specific: Class, general: Class) -> bool:
    """Whether the item ``Generalization(general=..., specific=...)`` of a set makes ``specific`` a ``general``."""
    if _callee(item) != "Generalization":
        return False
    names = {k.arg: k.value for k in item.keywords}
    values = [names.get("general", item.args[0] if item.args else None),
              names.get("specific", item.args[1] if len(item.args) > 1 else None)]
    return [editor.namespace.get(v.id) if isinstance(v, ast.Name) else None for v in values] == [general, specific]


def _forget_var(editor: ModelEditor, var: str) -> None:
    """Delete the statements that define ``var`` or set something on it."""
    statement = editor.src.assignment(var)
    if statement is not None:
        editor.src.delete_statement(statement)
    for other in editor.src.attribute_statements(var):
        editor.src.delete_statement(other)


def _removed_elements(editor: ModelEditor, element: Any) -> tuple[list[Any], list[Any]]:
    """What removing ``element`` removes: the elements themselves (a class takes its associations,
    generalizations and constraints along; an association class goes with its association, whichever of
    the two is removed), and their members."""
    model = editor.model
    outer: list[Any] = []
    pending = [element]
    while pending:
        item = pending.pop(0)
        if any(item is other for other in outer):
            continue
        outer.append(item)
        if isinstance(item, Class):
            pending += [item.association] if isinstance(item, AssociationClass) else []
            pending += sorted((a for a in model.associations if any(end.type is item for end in a.ends)),
                              key=lambda a: a.name)
            pending += [g for g in model.generalizations if item in (g.general, g.specific)]
            pending += sorted((c for c in model.constraints if c.context is item), key=lambda c: c.name)
        elif isinstance(item, Association):
            pending += [cls for cls in model.get_classes()
                        if isinstance(cls, AssociationClass) and cls.association is item]
    if isinstance(element, Enumeration):
        users = [f"{cls.name}.{attribute.name}" for cls in model.get_classes() for attribute in cls.attributes
                 if attribute.type is element]
        if users:
            raise EditError(f"{element.name} is the type of {', '.join(sorted(users))}: remove or change those first")
    if isinstance(element, EnumerationLiteral):
        users = [f"{cls.name}.{attribute.name}" for cls in model.get_classes() for attribute in cls.attributes
                 if attribute.type is element.owner and attribute.default_value is not None
                 and str(getattr(attribute.default_value, "name", attribute.default_value)).strip()
                 .removeprefix(f"{element.owner.name}.") == element.name]
        if users:
            raise EditError(f"the default of {', '.join(sorted(users))} is {element.name}: change it first")
        _refuse_literal_in_constraints(editor, [element])
        _refuse_literal_in_filters(editor, [element])
    members: list[Any] = []
    for item in outer:
        if isinstance(item, Class):
            members += [*item.attributes, *item.methods]
        elif isinstance(item, Association):
            members += list(item.ends)
        elif isinstance(item, Enumeration):
            members += list(item.literals)
    return outer, members


def _queries_without(editor: ModelEditor, gone: set[int]) -> str:
    """Plan the CSV files without the columns that read an element of ``gone`` (ids); returns that, for the summary. What
    a file or a grouped summary cannot do without is refused."""
    from besser.generators.backend.list_queries import column_at, declared, query_code  # noqa: PLC0415

    changed = []
    for method in _methods_with_code(editor):
        address, kind, paths = declared(method) or ("", "", {})
        columns = {label: column_at(method.owner, label, path) for label, path in paths.items()}
        left = {label: path for label, path in paths.items() if not columns[label] or not any(
            id(member) in gone for member in (columns[label].end, columns[label].attribute))}
        if left == paths or id(method) in gone:
            continue
        shown = editor.describe(method)
        node = next((k.value for k in getattr(editor.call_of(method), "keywords", ()) if k.arg == "code"), None)
        if kind == "summary" or not left or node is None:
            raise EditError(f"{shown} reads it for GET {address}: remove that first (besser model remove {shown})")
        editor.src.replace(editor.src.start(node), editor.src.end(node), _q(query_code(method.name, address, kind, left)))
        changed.append(shown)
    return f"; its column from {', '.join(changed)}" if changed else ""


def remove(editor: ModelEditor, path: str) -> Edited:
    from besser.generators.backend.list_queries import declared  # noqa: PLC0415 - starts faster without it

    element = editor.resolve(path)
    if isinstance(element, Property) and editor.association_of(element) is not None:
        element = editor.association_of(element)  # an end goes with its association
    outer, members = _removed_elements(editor, element)
    for item in (item for item in [*outer, *members] if isinstance(item, Property)):
        users = _constraints_using(editor, item, outer)
        if users:
            raise EditError(f"constraint {', '.join(users)} uses {editor.describe(item)}: remove it first "
                            f"({', '.join(f'besser model remove {name}' for name in users)}); add-constraint adds "
                            "a changed one")
    removed_vars: list[str] = []
    drops: dict[int, tuple[ast.AST, set[int]]] = {}
    for item in [*outer, *members]:
        var = editor.var_of(item)
        if var is not None:
            removed_vars.append(var)
            _forget_var(editor, var)
            continue
        call = editor.call_of(item)
        if call is None:
            if item in members:  # written inside its owner, or by the code that builds it
                continue
            raise EditError(f"cannot find where {editor.describe(item)} is written (is it built by a function?); "
                            "edit it by hand")
        if editor.src.is_deleted(call):
            continue
        literal = editor.collection(*editor.container_of(item))
        index = next(i for i, node in enumerate(_items(literal)) if node is call)
        drops.setdefault(id(literal), (literal, set()))[1].add(index)
    # A removed variable leaves the set of its owner; any other use of it is the user's to change.
    for item in [*outer, *members]:
        var = editor.var_of(item)
        literal = editor.collection(*editor.container_of(item)) if var is not None else None
        for index, node in enumerate(_items(literal) if literal is not None else ()):
            if isinstance(node, ast.Name) and node.id == var:
                drops.setdefault(id(literal), (literal, set()))[1].add(index)
    # The GUI follows: a removed class's tables and screens go, and a removed attribute's columns.
    gui_removed = _gui_removals(editor, [item for item in outer if isinstance(item, Class)], [*outer, *members])
    main_pages = _remove_gui_elements(editor, gui_removed, drops, removed_vars)
    removed_properties = [item for item in [*outer, *members] if isinstance(item, Property)]
    # ... and the cards and charts computed from what goes: left there, they would show nothing or stop the
    # removal (they refer to the attribute's variable), and no line of the file is the user's to change.
    metrics = [(screen, metric) for screen, metric in _metrics(editor)
               if not any(metric is gone for gone in gui_removed)
               and _computed_from(metric, [item for item in outer if isinstance(item, Class)], removed_properties)]
    for _, metric in metrics:
        _remove_gui_element(editor, metric, drops, removed_vars)
    if element in removed_properties:
        _refuse_in_table_filters(editor, {cls: removed_properties for cls in editor.model.get_classes()})
    column_tables = []
    # Any table may show them: a column of another class's table follows an end to the attribute.
    for table in editor.tables():
        if table in gui_removed:
            continue
        located = _column_items(editor, table)
        users = [column for column in table.columns if any(_columns_of(column, item) for item in removed_properties)]
        if users and located is None:
            raise EditError(f"table {table.name} has a column of {editor.describe(element)}: remove it by hand first")
        for index, (column, written, literal) in enumerate(located or ()):
            if column in users:
                drops.setdefault(id(literal), (literal, set()))[1].add(index)
                if isinstance(written, ast.Name):  # defined on a line of its own, as a converted file has it
                    _forget_column(editor, written.id, removed_vars)
        if users:
            column_tables.append(table.name)
    _drop_items(editor, drops, removed_vars, editor.describe(element))
    named = element.name if isinstance(element, Association) and "." in path else path
    nouns = {Association: "association", Constraint: "constraint", AssociationClass: "association class"}
    also = [f"{noun} {item.name}" for item in outer[1:] for kind, noun in nouns.items() if isinstance(item, kind)]
    summary = f"removed {named}" + (f" and {', '.join(also)}" if also else "")
    links = _links_elsewhere(editor, gui_removed)
    named_gui = [_element_text(item) for item in _worth_naming(gui_removed)
                 if not any(item is link for _, link in links)]
    if named_gui:
        summary += f"; and {', '.join(named_gui)}"
    if isinstance(element, Property) and isinstance(element.owner, Class):
        key = unique_key(element.owner)
        summary += _key_note(element.owner.name, key, [name for name in key if name != element.name])
    if column_tables:
        summary += f"; its column from table {', '.join(column_tables)}"
    summary += _metrics_removed([*metrics, *links]) + main_pages
    summary += _queries_without(editor, {id(item) for item in [*outer, *members]})
    for method in _methods_with_code(editor):
        if method not in members and method is not element and declared(method) is None:
            used = [editor.describe(item).strip("'") for item in dict.fromkeys([element, *outer, *members])
                    if not isinstance(item, (Association, Constraint, Generalization))
                    and _in_method_code(editor, method, item)[0]]
            if used:
                editor.warnings.append(f"the code of method {editor.describe(method)} still uses {', '.join(used)}")

    def check(model: DomainModel) -> str | None:
        try:
            resolve(model, named)
        except EditError:
            return None
        return f"{named} is still there"

    return Edited(editor.finish(), summary, check, editor.warnings)


def _drop_items(editor: ModelEditor, drops: dict[int, tuple[ast.AST, set[int]]], removed_vars: Sequence[str],
                what: str) -> None:
    """Plan the removal of the items ``drops`` holds per set or list literal, and refuse when a line that
    stays still uses a variable of ``removed_vars`` (``what`` names what is removed, for the message)."""
    dropped = [_items(literal)[index] for literal, indices in drops.values() for index in indices]
    for literal, indices in drops.values():
        # A set inside an item that goes, such as the ends of an association written in its model's set, goes with it.
        if not editor.src.is_deleted(literal) and not any(_within(literal, item) for item in dropped):
            editor.src.remove_items(literal, _items(literal), indices)
    deleted = editor.src.replaced()
    still_used = sorted({node.lineno for node in _references(editor, removed_vars)
                         if not any(low <= editor.src.start(node) < high for low, high in deleted)})
    if still_used:
        lines = ", ".join(map(str, still_used))
        raise EditError(f"{what} is still used on line{'s' if len(still_used) > 1 else ''} "
                        f"{lines} of {editor.path.name}: change those lines first")


# ── the GUI model: screens and the tables that show a class ─────────────────
#
# A table bound to a class (``DataBinding``) shows one ``FieldColumn`` per attribute; the operations on
# the domain model keep those columns, and the titles derived from the class's name, in step.


def _contents(container: Any) -> list[Any]:
    """The view elements of a screen or container, at any depth, by name: ``view_elements`` is a set,
    and what a command says and writes must not change from one run to the next."""
    found = []
    for element in sorted(getattr(container, "view_elements", None) or (), key=lambda e: str(getattr(e, "name", ""))):
        found.append(element)
        found.extend(_contents(element))
    return found


def _screens(gui: Any) -> list[Screen]:
    """The screens of a GUI model, in the generator's order (modules, then screens, by name)."""
    return [screen for module in sorted(gui.modules, key=lambda m: m.name)
            for screen in sorted(module.screens, key=lambda s: s.name)]


def _openable(screens: Sequence[Screen]) -> list[Screen]:
    """The ``screens`` that a menu or a button can open: not the page of one record, which a row of a table opens."""
    return [screen for screen in screens if screen.record_class is None]


def _lineage(cls: Class) -> list[Class]:
    """``cls`` and the classes it inherits from, each after its own parents (by name among equals):
    the order of a table's columns, parents first."""
    ordered: list[Class] = []

    def visit(current: Class) -> None:
        for parent in sorted(current.parents(), key=lambda c: c.name):
            visit(parent)
        if current not in ordered:
            ordered.append(current)

    visit(cls)
    return ordered


def _tables_inheriting(editor: ModelEditor, cls: Class) -> list[Table]:
    """The tables of ``cls`` and of its subclasses: those that may show an attribute of ``cls``."""
    found = {id(table): table for owner in (cls, *cls.all_specializations()) for table in editor.tables_of(owner)}
    return sorted(found.values(), key=lambda table: table.name)


def _tables_following(editor: ModelEditor, cls: Class) -> list[Table]:
    """The tables that get a column for a new attribute of ``cls``: its own, and those of its subclasses
    that show inherited columns (as ``add-screen`` makes them), or whose class inherited no attribute yet."""
    found = list(editor.tables_of(cls))
    for sub in cls.all_specializations():
        inherited = sub.inherited_attributes()
        found += [table for table in editor.tables_of(sub) if not inherited or any(
            getattr(column, "field", None) in inherited for column in table.columns)]
    return sorted({id(table): table for table in found}.values(), key=lambda table: table.name)


def _bound_class(table: Table) -> Any:
    return getattr(getattr(table, "data_binding", None), "domain_concept", None)


def _label(name: str) -> str:
    """A column's label derived from its attribute's name, as words: ``due_date`` -> ``Due date``,
    ``workEmail`` -> ``Work email`` (an acronym stays: ``vatID`` -> ``Vat ID``)."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name.replace("_", " ")).split()
    words = [word if word.isupper() and len(word) > 1 else word.lower() for word in words]
    return " ".join(words)[:1].upper() + " ".join(words)[1:] if words else name


def _joined_label(name: str) -> str:
    """The label earlier versions derived (``workEmail`` -> ``WorkEmail``): a file written by them holds it."""
    return (name[:1].upper() + name[1:]).replace("_", " ")


def _derived_titles(class_name: str) -> list[str]:
    """The titles ``add-screen`` and the starter derive from a class's name: ``Authors``, then ``Author``."""
    return [_plural(class_name), class_name]


def _column_items(editor: ModelEditor, table: Table) -> list[tuple[Any, ast.AST, ast.AST]] | None:
    """Each column of ``table`` with the item of the list literal that writes it, and that literal;
    ``None`` when the file does not write the columns as one list."""
    literal = editor.collection(table, "columns")
    items = _items(literal) if literal is not None else []
    if len(items) != len(table.columns):
        return None
    return [(column, item, literal) for column, item in zip(table.columns, items)]


def _forget_column(editor: ModelEditor, var: str, removed_vars: list[str]) -> None:
    """Delete the line that defines the column ``var``, and the variable of the end it follows (``path``) when
    nothing else reads that."""
    statement = editor.src.assignment(var)
    path = next((keyword_.value.id for keyword_ in getattr(getattr(statement, "value", None), "keywords", ())
                 if keyword_.arg == "path" and isinstance(keyword_.value, ast.Name)), None)
    removed_vars.append(var)
    _forget_var(editor, var)
    if path is not None and path not in removed_vars and len(_references(editor, [path])) == 2:  # set, then read here
        assigned = editor.src.assignment(path)
        if assigned is not None and _callee(assigned.value) == "bind_association_end":
            removed_vars.append(path)
            _forget_var(editor, path)


def _columns_of(column: Any, member: Property) -> bool:
    return getattr(column, "field", None) is member or (isinstance(column, LookupColumn) and column.path is member)


def _replace_strings(editor: ModelEditor, call: ast.Call | None, keywords: Sequence[str],
                     renamed: dict[str, str]) -> list[tuple[str, str]]:
    """Replace the string arguments ``keywords`` of ``call`` that are a key of ``renamed``; returns the changes."""
    changes = []
    for keyword_ in call.keywords if call is not None else ():
        value = keyword_.value
        if keyword_.arg in keywords and isinstance(value, ast.Constant) and value.value in renamed:
            new = renamed[value.value]
            editor.src.replace(editor.src.start(value), editor.src.end(value),
                               _string_code(editor.src.segment(value), value.value, new))
            changes.append((value.value, new))
    return changes


def _attribute_variables(editor: ModelEditor, cls: Class) -> dict[int, str]:
    """The variable of each attribute of ``cls``; an attribute written inside its class's set gets one,
    defined before the class (as the starter writes them), so that a column can refer to it."""
    found = {id(attribute): editor.var_of(attribute) for attribute in cls.attributes if editor.var_of(attribute)}
    literal = editor.collection(cls, "attributes")
    items = _items(literal) if literal is not None else []
    by_name = {attribute.name: attribute for attribute in cls.attributes}
    texts, replaced = [], []
    for item in items:
        name = _name_argument(item) if _callee(item) == "Property" else None
        attribute = by_name.get(name.value) if name is not None else None
        if attribute is None or id(attribute) in found:
            texts.append(editor.src.segment(item))
            continue
        var = editor.free_name(_attribute_var_base(editor, cls, attribute.name))
        editor.src.insert_before(editor.src.top_statement(literal), f"{var} = {editor.src.segment(item)}\n", False)
        found[id(attribute)] = var
        texts.append(var)
        replaced.append((item, var))
    if replaced and editor.src.has_comments(literal, items):
        for item, var in replaced:
            editor.src.replace(editor.src.start(item), editor.src.end(item), var)
    elif replaced:
        # On one line when it fits, as the starter writes a class's attributes.
        start, end = editor.src.start(literal), editor.src.end(literal)
        line = (editor.src.text[editor.src.line_start(start):start] + "{" + ", ".join(texts) + "}"
                + editor.src.text[end:editor.src.line_end(end)].rstrip("\n"))
        if len(line) <= _MAX_LINE and isinstance(literal, ast.Set):
            editor.src.replace(start, end, "{" + ", ".join(texts) + "}")
        else:
            editor.src.rewrite_items(literal, items, texts)
    missing = sorted(attribute.name for attribute in cls.attributes if id(attribute) not in found)
    if missing:
        raise EditError(f"cannot find where {cls.name}.{', '.join(missing)} is written to refer to it from a "
                        f"table; give it a variable")
    return found


def _gui_model(editor: ModelEditor) -> Any:
    """The GUI model a new screen goes in: the file's only one, or the one ``--use`` names."""
    guis = editor.loaded.of_kind("gui")
    named = [gui for gui in guis if gui.names & set(editor.use)]
    guis = named or guis
    if not guis:
        raise EditError(f"{editor.path.name} has no GUI model: its first page adds one (besser model add-screen CLASS, "
                        "or add-page TITLE)")
    if len(guis) > 1:
        raise EditError(f"{editor.path.name} holds {len(guis)} GUI models; name one with --use "
                        f"({', '.join(gui.name for gui in guis)})")
    return guis[0].model


def new_gui_code(editor: ModelEditor) -> tuple[str, str]:
    """A GUI model for the domain model, without a screen: its variable and its code."""
    name = editor.model.name
    var = editor.free_name(f"{_snake(name)}_gui")
    return var, (f"# The GUI model: the pages of the application, which show the classes above\n"
                 f"{var} = {editor._gui('GUIModel')}(\n"
                 f"    name={_q(f'{name}App')}, package=\"\", versionCode=\"1\", versionName=\"1.0\", "
                 f"description={_q(f'The pages of {name}')},\n"
                 f"    modules={{{editor._gui('Module')}(name={_q(f'{_snake(name)}_module')}, screens=set())}},\n)\n")


def _clashing_screen(screens: Sequence[Screen], name: str, description: str | None,
                     besides: Screen | None = None, route: str | None = None) -> Screen | None:
    """The screen of ``screens`` (other than ``besides``) that a screen named ``name`` with ``description``
    (at ``route``; default: ``/name``) would collide with in the generated app: the same route but for
    case (routes ignore case, so one would open the other), or the same page file but for case (one
    overwrites the other on a case-insensitive file system, as macOS's and Windows' are)."""
    def keys(screen_route: str, screen_name: str, screen_description: str | None) -> set[tuple[str, str]]:
        return {("route", screen_route.lower()), ("file", _page_file(screen_name, screen_description).lower())}

    new = keys(route or f"/{name}", name, description)
    return next((other for other in screens if other is not besides
                 and keys(other.route_path, other.name, other.description) & new), None)


def _page_file(name: str, description: str | None) -> str:
    """The name of the page file the React generator writes for a screen, without ``.tsx`` (and without
    the number it appends to a name taken exactly): its description, or its name, in PascalCase with
    inner words lowercased (``OrderLines`` -> ``Orderlines``, ``Order lines`` -> ``OrderLines``)."""
    from besser.generators.react.page_builder import PageBuilderMixin  # noqa: PLC0415 - only for a GUI model

    return PageBuilderMixin._to_pascal_case(description or name.replace("_", " ").strip())


_ROUTE = re.compile(r"^(/[^\W_][\w-]*)+$")


def _screen_name(title: str) -> str:
    """A screen's name from its title: the title's words joined (Book reviews -> BookReviews)."""
    name = "".join(word[:1].upper() + word[1:] for word in re.split(r"\W+", title))
    if not name:
        raise EditError(f"'{title}' is no title: give it letters or digits")
    return name


def _new_screen(editor: ModelEditor, title: str, route: str | None, retitle: bool = False, main: bool = False,
                name: str | None = None) -> tuple[Any, list[Screen], str, str, ast.AST]:
    """What a new screen titled ``title`` needs: the GUI model, its screens, the new screen's name (after ``name``,
    when it is given) and route (the one asked for, or its name in lower case), and the literal that lists the screens.
    ``retitle``: a route asked for and taken may be that of the screen whose title was meant to change.
    ``main``: the new screen was to be the main page, which the screen in its place may have been meant to be."""
    gui = _gui_model(editor)
    screens = _screens(gui)
    name = _screen_name(name or title)
    retitle = retitle and route is not None
    route = route or f"/{name.lower()}"
    if not _ROUTE.match(route):
        raise EditError(f"'{route}' is not a route: write /name or /group/name (letters, digits, - and _)")
    clash = _clashing_screen(screens, name, title, route=route)
    notes = [f"set-main {clash.name} makes it the main page"] \
        if main and clash is not None and not clash.is_main_page else []
    if clash is not None and clash.name.lower() != name.lower() and clash.route_path.lower() == route.lower():
        if retitle:
            notes.insert(0, f"set-title {clash.route_path} '{title}' changes its title")
        raise EditError(f"screen {clash.name} of {gui.name} is at {clash.route_path} already: give another --route"
                        + (f" ({'; '.join(notes)})" if notes else ""))
    if clash is not None:
        raise EditError(f"{gui.name} has a screen named '{clash.name}' already: give another --title"
                        + (f" ({notes[0]})" if notes else ""))
    module = min(gui.modules, key=lambda m: m.name, default=None)
    literal = editor.collection(module, "screens") if module is not None else None
    if literal is None:
        raise EditError(f"cannot find where the screens of {gui.name} are written in {editor.path.name}; "
                        "edit it by hand")
    return gui, screens, name, route, literal


def _arguments(first: str, parts: Sequence[str]) -> str:
    """``parts`` as arguments, a comma after each, on as many lines as they need: the first starts with
    ``first``, the others are aligned under what follows it."""
    lines: list[str] = []
    current: list[str] = []
    for part in parts:
        if current and len(first) + len(", ".join([*current, part])) + 1 > _MAX_LINE:
            lines.append(", ".join(current) + ",")
            current = []
        current.append(part)
    lines.append(", ".join(current) + ",")
    return first + f"\n{' ' * len(first)}".join(lines)


# How the pages the screen commands write look: utility classes of Tailwind, which the generated React
# application ships, set on the elements. A page then has a navigation bar, a centred column, a heading,
# cards side by side and a panel round a chart, with no hand-written CSS and nothing new in a generator.
_MENU_CLASSES = ("bg-slate-900", "px-6", "py-3", "text-sm", "font-medium", "[&_a]:text-slate-200",
                 "[&_a:hover]:text-white")
_PAGE_CLASSES = ("max-w-5xl", "mx-auto", "px-6", "py-6")
_HEADING_CLASSES = ("text-2xl", "font-bold", "text-slate-900", "mb-4")
_CARDS_CLASSES = ("grid", "grid-cols-1", "md:grid-cols-3", "gap-4", "mb-4")
_PANEL_CLASSES = ("bg-white", "rounded-xl", "shadow", "p-4", "mb-4")
_BUTTON_CLASSES = ("mx-6", "mb-4", "px-4", "py-2", "rounded-lg", "bg-blue-700", "text-white", "text-sm", "font-medium")
_LINK_CLASSES = ("inline-block", "mb-4", "text-blue-700", "underline")


def _classes(names: Sequence[str]) -> str:
    return f"css_classes=[{', '.join(_q(name) for name in names)}]"


def _heading_code(editor: ModelEditor, var: str, title: str) -> str:
    """A page's heading, as an item of its content (written 8 columns in). Ordered first, so that what is
    added to the page later follows it."""
    text = _arguments(f"{' ' * 8}{editor._gui('Text')}(", [
        f"name={_q(var)}", f"component_id={_q(var)}", f"content={_q(title)}", 'tag_name="h1"',
        _classes(_HEADING_CLASSES), "display_order=1"])
    return text.strip()[:-1] + ")"


def _content_code(editor: ModelEditor, var: str, title: str, elements: Sequence[str]) -> str:
    """The container that holds a screen's content under its menu: a centred column."""
    items = "".join(f"        {element},\n" for element in elements)
    return (f"{var} = {editor._gui('ViewContainer')}(\n"
            f"    name={_q(var)}, component_id={_q(var)}, description={_q(title)}, display_order=1,\n"
            f"    {_classes(_PAGE_CLASSES)},\n"
            f"    view_elements={{\n{items}    }},\n)\n")


def _content_of(screen: Screen) -> Any:
    """Where what is added to a screen goes: the container the screen commands write under the menu (the
    screen's only plain container), or the screen itself when it has none (a page written otherwise)."""
    boxes = [element for element in screen.view_elements if type(element) is ViewContainer]
    return boxes[0] if len(boxes) == 1 else screen


def _next_order(container: Any) -> int:
    """The order of an element added after those ``container`` shows in an order (those without one come
    last on the page)."""
    return int(max((element.display_order for element in container.view_elements
                    if getattr(element, "display_order", None) is not None), default=0)) + 1


def _screen_code(editor: ModelEditor, var: str, name: str, title: str, route: str, main: bool,
                 elements: Sequence[str]) -> str:
    items = "".join(f"        {element},\n" for element in elements)
    arguments = [f"name={_q(name)}", f"component_id={_q(name)}", f"description={_q(title)}",
                 f"route_path={_q(route)}", *(["is_main_page=True"] if main else [])]
    return (f"{var} = {editor._gui('Screen')}(\n{_arguments('    ', arguments)}\n"
            f"    view_elements={{\n{items}    }},\n)\n")


def _menus(editor: ModelEditor) -> list[tuple[Menu, str, ast.AST]]:
    """The menus a command can keep in step with the screens, each with its variable and the literal of
    its items: those held by a variable, whose items the file writes as one set or list."""
    menus = {id(value): value for value in editor.namespace.values() if isinstance(value, Menu)}
    found = []
    for menu in sorted(menus.values(), key=lambda menu: menu.name):
        var, literal = editor.var_of(menu), editor.collection(menu, "menuItems")
        if var is not None and literal is not None:
            found.append((menu, var, literal))
    return found


def _navigation_menus(editor: ModelEditor, screens: Sequence[Screen]) -> list[list[tuple[Menu, str, ast.AST]]]:
    """The menus (see ``_menus``) shown on every one of ``screens``: a new screen joins them. A file converted from
    the editor has a menu for each screen, with the same links: those are one navigation, listed together."""
    alike: dict[Any, list[tuple[Menu, str, ast.AST]]] = {}
    for found in _menus(editor):
        alike.setdefault(frozenset((item.label, item.url) for item in found[0].menuItems), []).append(found)
    return [menus for menus in alike.values()
            if all(any(menu in _contents(screen) for menu, _, _ in menus) for screen in screens)]


def _menu_items_to(editor: ModelEditor, literal: ast.AST, route: str) -> list[tuple[int, ast.Call]]:
    """The items of a menu's literal that link to ``route``, with their index."""
    found = []
    for index, item in enumerate(_items(literal)):
        if isinstance(item, ast.Name):  # as besser convert writes them, a variable each
            item = getattr(editor.src.assignment(item.id), "value", None)
        url = _argument(item, "url", 1) if _callee(item) == "MenuItem" else None
        if isinstance(url, ast.Constant) and _opens(url.value, route):
            found.append((index, item))
    return found


def _link_screen(editor: ModelEditor, screens: Sequence[Screen], anchor: ast.stmt, screen_var: str,
                 screen_name: str, title: str, route: str, main: bool, button: bool = True) -> tuple[list[str], str, str]:
    """Make a new screen (the variable ``screen_var``, defined before ``anchor``) reachable: an item in
    each navigation menu, which it shows too; without a menu, a button on the main page (on the new
    screen to the others, when it becomes the main page), unless ``button`` is off. Returns the view
    elements the screen gets, the code that follows its definition, and how it is reached, for the summary."""
    current = next((screen for screen in screens if screen.is_main_page), screens[0] if screens else None)
    if main and current is not None and current.is_main_page:
        _unmake_main_page(editor, current)
    said = "the main page" if main or current is None else ""
    menus = [menus for menus in _navigation_menus(editor, screens)
             if all(editor.src.start(editor.src.assignment(var)) < editor.src.start(anchor) for _, var, _ in menus)]
    if menus:
        for _, _, items in (menu for alike in menus for menu in alike):
            item = f"{editor._gui('MenuItem')}(label={_q(title)}, url={_q(route)})"
            if _items(items):
                editor.add_to_literal(items, item)
            else:  # one item a line from the first on
                editor.src.replace(editor.src.start(items), editor.src.end(items), f"{{\n        {item},\n    }}")
        said += f"{', ' if said else ''}in menu {', '.join(alike[0][0].name for alike in menus)}"
        return [alike[0][1] for alike in menus], "", said
    if current is None:
        return [], "", said
    if not button:
        return [], "", f"no button on {current.name}"
    if not main:
        button_var = editor.free_name(f"to_{_snake(screen_name)}")
        return [], _navigation_button(editor, current, anchor, button_var, screen_var, screen_name, title), \
            f"button on {current.name}"
    code, opened = "", []
    for target in _openable(screens):
        target_var = editor.var_of(target)
        if target_var is None or editor.src.start(editor.src.assignment(target_var)) > editor.src.start(anchor):
            editor.warnings.append(f"no button on {screen_name} opens screen {target.name}: it has no variable "
                                   "above the screens' list to refer to it by; add the button by hand")
            continue
        button_var = editor.free_name(f"{_snake(screen_name)}_to_{_snake(target.name)}")
        code += _button_code(editor, button_var, target_var, target.name, target.description or target.name)
        code += f"{screen_var}.view_elements.add({button_var})\n"
        opened.append(target.name)
    return [], code, said + (f", with a button to {', '.join(opened)}" if opened else "")


def _unmake_main_page(editor: ModelEditor, screen: Screen) -> None:
    """Plan ``is_main_page=False`` on ``screen``, where the file makes it the main page."""
    call = editor.call_of(screen)
    flag = next((keyword_ for keyword_ in call.keywords if keyword_.arg == "is_main_page"), None) \
        if call is not None else None
    var = editor.var_of(screen)
    statements = [statement for statement in (editor.src.attribute_statements(var, "is_main_page") if var else [])
                  if isinstance(statement, ast.Assign)]
    value = statements[-1].value if statements else flag.value if flag is not None else None
    if value is None:
        raise EditError(f"cannot find where screen {screen.name} is made the main page in {editor.path.name}; "
                        "edit it by hand")
    editor.src.replace(editor.src.start(value), editor.src.end(value), "False")


def _has_screen(screen_name: str) -> Callable[[list[Any]], str | None]:
    def gui_check(guis: list[Any]) -> str | None:
        found = any(screen.name == screen_name for gui in guis for screen in _screens(gui))
        return None if found else f"no screen {screen_name}"
    return gui_check


def add_screen(editor: ModelEditor, class_name: str, title: str | None, route: str | None = None,
               rows: int | None = None, no_button: bool = False, no_menu: bool = False,
               no_related: bool = False, where: str | None = None) -> Edited:
    if rows is not None and rows < 1:
        raise EditError(f"--rows {rows}: a table shows at least 1 row a page")
    cls = editor.find_type(class_name, Class)
    where = _filter_expression(cls, where)
    for screen in _screens(_gui_model(editor)):
        if screen.record_class is None and any(
                isinstance(element, Table) and _bound_class(element) is cls
                and (element.data_binding.filter_expression or None) == where for element in _contents(screen)):
            if rows is not None and title is None and route is None and where is None:
                return _set_rows(editor, cls, rows)  # the page is there: --rows alone changes it
            notes = ["--rows alone changes the rows of its table"] if rows is not None else []
            if title is not None and title != screen.description:
                notes.append(f"set-title {screen.name} '{title}' changes its title")
            raise EditError(f"screen {screen.name} shows {class_name}{f' where {where}' if where else ''} already"
                            + (f" ({'; '.join(notes)})" if notes else ""))
    lineage = _lineage(cls)
    attributes = [attribute for owner in lineage for attribute in sort_by_timestamp(owner.attributes)]
    if not attributes:
        raise EditError(f"{class_name} has no attribute, own or inherited, for its table to show: add one first "
                        f"(besser model add-attribute {class_name} name:str)")
    menu = _first_menu(editor) if not (no_button or no_menu) else None
    if menu is not None:
        return _followed_by(editor, menu, add_screen, class_name, title, route, rows, no_button, no_menu, no_related, where)
    title = title or _plural(class_name)
    # The name is the title's words joined (Book reviews -> BookReviews); the route, unless given, that in lower case.
    _, screens, screen_name, route, literal = _new_screen(editor, title, route)
    anchor = editor.src.top_statement(literal)
    fields = {key: var for owner in lineage for key, var in _attribute_variables(editor, owner).items()}
    base = _snake(class_name)
    table, screen_var = editor.free_name(f"{base}_table"), editor.free_name(f"{base}_screen")
    heading, content = editor.free_name(f"{base}_heading"), editor.free_name(f"{base}_page")
    columns = "".join(f"        {editor._gui('FieldColumn')}(label={_q(_label(attribute.name))}, "
                      f"field={fields[id(attribute)]}),\n" for attribute in attributes)
    shown, navigation, reached = _link_screen(editor, screens, anchor, screen_var, screen_name, title, route, False,
                                              button=not no_button)
    code = (
        f"{table} = {editor._gui('Table')}(\n"
        f"    name={_q(table)}, component_id={_q(table)}, title={_q(title)},\n"
        f"    action_buttons=True, show_pagination=True,{f' rows_per_page={rows},' if rows else ''} "
        f"columns=[\n{columns}    ],\n)\n"
        f"{table}.data_binding = {editor._gui('DataBinding')}(domain_concept={editor.type_code(class_name)}"
        f"{f', filter_expression={_q(where)}' if where else ''})\n"
        + _opens_record(editor, screens, table, cls, anchor)
        + _content_code(editor, content, title, [_heading_code(editor, heading, title), table])
        + _screen_code(editor, screen_var, screen_name, title, route, not screens, [*shown, content])
        + navigation
    )
    editor.src.insert_before(anchor, code, separate=True)
    editor.add_to_literal(literal, screen_var)
    # The title when it is not the name: 'Deal lines' is the screen DealLines, and the answer must show it took.
    titled = "" if title == screen_name else f" titled '{title}'"
    no_add = f"; no button to add one, as {class_name} is abstract" if cls.is_abstract else ""
    summary = (f"added screen {screen_name}{titled} at {route} (table of {class_name}: "
               f"{', '.join(a.name for a in attributes)}{f'; where {where}' if where else ''}{f'; {rows} rows a page' if rows else ''}{no_add}; "
               f"{reached})")

    def gui_check(guis: list[Any]) -> str | None:
        shown = [screen for gui in guis for screen in _screens(gui) if screen.name == screen_name and any(
            isinstance(element, Table) and getattr(_bound_class(element), "name", None) == class_name
            for element in _contents(screen))]
        return None if shown else f"no screen {screen_name} showing {class_name}"

    edited = Edited(editor.finish(), summary, lambda model: None, editor.warnings, gui_check=gui_check)
    ends = [] if no_related else sort_by_timestamp(cls.all_association_ends())
    from besser.cli.request_edit import with_action_buttons  # noqa: PLC0415 - it imports this module

    edited = _with_related_columns(editor, edited, [(cls, end) for end in ends], only=table)
    return with_action_buttons(editor, edited, cls, filtered=bool(where))


def _opens_record(editor: ModelEditor, screens: Sequence[Screen], table: str, cls: Class, anchor: ast.stmt) -> str:
    """The code by which a click on a row of the new table ``table`` opens the page of one ``cls``, if there is one."""
    page = next((editor.var_of(screen) for screen in screens if screen.record_class is cls), None)
    written = editor.src.assignment(page) if page else None
    return f"{table}.row_screen = {page}\n" if written and editor.src.start(written) < editor.src.start(anchor) else ""


def _set_rows(editor: ModelEditor, cls: Class, rows: int) -> Edited:
    """Set the rows a page of the tables of ``cls``, whose screens are there already: the argument of
    each Table, changed or added."""
    names = []
    for table in editor.tables_of(cls):
        call = editor.call_of(table)
        if call is None or not call.keywords:
            raise EditError(f"cannot find where table {table.name} is written in {editor.path.name}: set its "
                            f"rows_per_page there by hand")
        given = next((keyword_ for keyword_ in call.keywords if keyword_.arg == "rows_per_page"), None)
        if given is not None:
            editor.src.replace(editor.src.start(given.value), editor.src.end(given.value), str(rows))
        else:  # before the columns, where add-screen writes it
            before = next((keyword_ for keyword_ in call.keywords if keyword_.arg == "columns"), call.keywords[-1])
            editor.src.replace(editor.src.start(before), editor.src.start(before), f"rows_per_page={rows}, ")
        names.append(table.name)

    def gui_check(guis: list[Any]) -> str | None:
        wrong = [table.name for gui in guis for screen in _screens(gui) for table in _contents(screen)
                 if isinstance(table, Table) and table.name in names and table.rows_per_page != rows]
        return f"table {', '.join(wrong)} does not show {rows} rows a page" if wrong else None

    return Edited(editor.finish(), f"table {', '.join(names)} now shows {rows} rows a page",
                  lambda model: None, editor.warnings, gui_check=gui_check)


def add_page(editor: ModelEditor, title: str | None, route: str | None, main: bool, no_menu: bool = False,
             heading: str | None = None) -> Edited:
    """Add a page headed ``heading``, or else ``title``; the page is named after ``title`` when both are given."""
    if not (title or heading):
        raise EditError("a page needs a title; write: besser model add-page TITLE")
    menu = _first_menu(editor) if not no_menu else None
    if menu is not None:
        return _followed_by(editor, menu, add_page, title, route, main, False, heading)
    name, title = title, heading or title
    _, screens, screen_name, route, literal = _new_screen(editor, title, route, retitle=True, main=main, name=name)
    anchor = editor.src.top_statement(literal)
    base = _snake(screen_name)
    screen_var, heading_var = editor.free_name(f"{base}_screen"), editor.free_name(f"{base}_heading")
    content = editor.free_name(f"{base}_page")
    shown, navigation, reached = _link_screen(editor, screens, anchor, screen_var, screen_name, title, route, main)
    code = (_content_code(editor, content, title, [_heading_code(editor, heading_var, title)])
            + _screen_code(editor, screen_var, screen_name, title, route, main or not screens, [*shown, content]))
    editor.src.insert_before(anchor, code + navigation, separate=True)
    editor.add_to_literal(literal, screen_var)
    return Edited(editor.finish(), f"added page {screen_name} at {route} ({reached or 'no link to it yet'})",
                  lambda model: None, editor.warnings, gui_check=_has_screen(screen_name))


def _first_menu(editor: ModelEditor) -> Edited | None:
    """The menu that comes with the second page: that of the application's one page, which the new page then joins.
    ``None`` when there are more pages or none, when the page has a navigation already (a menu, or a link to itself)
    and when the file writes the page where no command can put a menu."""
    screens = _screens(_gui_model(editor))
    if len(screens) != 1 or any(
            isinstance(element, Menu) or (isinstance(element, Link) and _opens(element.url, screens[0].route_path))
            for element in _contents(screens[0])):
        return None
    try:
        return add_menu(ModelEditor(editor.path, editor.src.text, editor.use))
    except EditError:  # the new page is linked with a button, and the answer says so
        return None


def add_menu(editor: ModelEditor) -> Edited:
    gui = _gui_model(editor)
    screens = _screens(gui)
    existing = _navigation_menus(editor, screens)
    if existing:  # nothing to do: an error would undo the batch this line is part of
        return Edited(editor.finish(), f"menu {existing[0][0][0].name} links the screens of {gui.name} already "
                                       "(no change)", lambda model: None)
    module = min(gui.modules, key=lambda m: m.name, default=None)
    literal = editor.collection(module, "screens") if module is not None else None
    if literal is None:
        raise EditError(f"cannot find where the screens of {gui.name} are written in {editor.path.name}; "
                        "edit it by hand")
    # The menu is defined before the first statement that writes a screen, and each screen shows it.
    first = editor.src.top_statement(literal)
    var = editor.free_name("menu")
    after, last = "", None
    for screen in screens:
        elements, screen_var = editor.collection(screen, "view_elements"), editor.var_of(screen)
        statement = editor.src.top_statement(elements) if elements is not None else \
            editor.src.assignment(screen_var) if screen_var else None
        if statement is None:
            raise EditError(f"cannot find where screen {screen.name} is written in {editor.path.name} to put the "
                            "menu on it: give it a variable")
        if editor.src.start(statement) < editor.src.start(first):
            first = statement
        if elements is not None:
            editor.add_to_literal(elements, var)
        else:
            after += f"{screen_var}.view_elements.add({var})\n"
            last = statement if last is None or editor.src.start(statement) > editor.src.start(last) else last
    items = "".join(f"        {editor._gui('MenuItem')}(label={_q(screen.description or screen.name)}, "
                    f"url={_q(screen.route_path)}),\n" for screen in _openable(screens))
    # Ordered first: a page's elements without an order follow those that have one.
    listed = "{\n" + items + "    }" if items else "set()"
    editor.src.insert_before(first, (
        f"{var} = {editor._gui('Menu')}(\n"
        f"    name={_q(var)}, component_id={_q(var)}, description=\"Navigation\", display_order=0,\n"
        f"    {_classes(_MENU_CLASSES)},\n"
        f"    menuItems={listed},\n)\n"), separate=True)
    if last is not None:
        editor.src.insert_after(last, after)
    replaced = _drop_navigation_buttons(editor, screens)

    def gui_check(guis: list[Any]) -> str | None:
        # Of this application: another GUI model of the file (--use) has its own pages.
        bare = [screen.name for shown in guis if shown.name == gui.name for screen in _screens(shown)
                if not any(isinstance(element, Menu) and element.name == var for element in _contents(screen))]
        return f"screen {', '.join(bare)} does not show the menu" if bare else None

    summary = f"added menu {var}" + (f" to {', '.join(screen.name for screen in screens)}" if screens else
                                     " (no screen yet: each new one joins it)")
    if replaced:
        summary += f"; it replaces the button{'s' if len(replaced) > 1 else ''} to {', '.join(replaced)}"
    return Edited(editor.finish(), summary, lambda model: None, editor.warnings, gui_check=gui_check)


def _drop_navigation_buttons(editor: ModelEditor, screens: Sequence[Screen]) -> list[str]:
    """Remove the buttons that only open a screen, as ``add-screen`` writes them while there is no menu:
    the menu links every screen, and beside it they are a second, unstyled navigation. Returns the
    screens they opened. A button the file writes inside a set stays (removing it there and adding the
    menu to the same set would be two edits of one place)."""
    in_sets = {item.id for node in ast.walk(editor.src.tree) if isinstance(node, (ast.Set, ast.List))
               for item in node.elts if isinstance(item, ast.Name)}
    buttons = {id(element): element for screen in screens for element in _contents(screen)
               if isinstance(element, Button) and getattr(element, "targetScreen", None) in screens}
    opened: list[str] = []
    for button in sorted(buttons.values(), key=lambda button: button.name):
        var = editor.var_of(button)
        if var is None or var in in_sets:
            continue
        _remove_gui_element(editor, button, {}, [])
        opened.append(button.targetScreen.name)
    return list(dict.fromkeys(opened))  # each screen once, whatever the number of buttons to it


def _end_variable(editor: ModelEditor, end: Property) -> tuple[str, int]:
    """The variable of an association end and where it is defined; an end written inside its association
    gets one, defined before it, so that a column can follow it."""
    var = editor.var_of(end)
    if var is not None:
        return var, editor.src.start(editor.src.assignment(var))
    association = editor.association_of(end)
    literal = editor.collection(association, "ends")
    item = next((item for item in _items(literal) if _builds(item, end)), None) if literal is not None else None
    if item is None:
        raise EditError(f"cannot find where {editor.describe(end)} is written to follow it from a table; "
                        "give it a variable")
    statement = editor.src.top_statement(literal)
    var = editor.free_name(f"{editor.var_of(association) or _snake(association.name)}_{end.name}")
    editor.src.insert_before(statement, f"{var} = {editor.src.segment(item)}\n", False)
    editor.src.replace(editor.src.start(item), editor.src.end(item), var)
    return var, editor.src.start(statement)


def _attribute_named(cls: Class, name: str) -> Property:
    found = next((attribute for attribute in cls.all_attributes() if attribute.name == name), None)
    if found is None:
        known = ", ".join(sorted(attribute.name for attribute in cls.all_attributes())) or "none"
        raise EditError(f"{cls.name} has no attribute '{name}' (its attributes: {known})")
    return found


def _field_variables(editor: ModelEditor, attributes: Sequence[Property]) -> dict[int, str]:
    """The variable of each of ``attributes``, for a GUI element to refer to them by."""
    owners = {id(attribute.owner): attribute.owner for attribute in attributes}
    return {key: var for owner in owners.values() for key, var in _attribute_variables(editor, owner).items()}


def _linked_attribute(cls: Class, path: str, why: str) -> tuple[Property, Property]:
    """The association end and the attribute ``path`` (``customer.name``) leads to from ``cls``; ``why`` the
    end must lead to one object, for the refusal."""
    end_name, _, attribute_name = path.partition(".")
    ends = {end.name: end for end in cls.all_association_ends()}
    if end_name not in ends or not attribute_name:
        to_one = sorted(name for name, end in ends.items() if end.multiplicity.max == 1)
        if isinstance(cls, AssociationClass) and end_name in {end.name for end in cls.association.ends}:
            raise EditError(f"'{path}' leads out of the association class {cls.name}, which pages do not follow: "
                            f"give {cls.name} an attribute of its own for it")
        raise EditError(f"'{path}' is not end.attribute of {cls.name}: write an association end that leads to "
                        f"one object ({', '.join(to_one) or 'it has none'}), then an attribute of its class")
    end = ends[end_name]
    if end.multiplicity.max != 1:
        raise EditError(f"{cls.name}.{end_name} is {multiplicity_text(end.multiplicity.min, end.multiplicity.max)}: "
                        f"{why}, so the end must be [1] or [0..1]")
    return end, _attribute_named(end.type, attribute_name)


def _label_path(binding: DataBinding) -> tuple[Property, Property] | None:
    """The end and the attribute a chart groups by over a link (``label_field_path``: ``customer.name``)."""
    if not binding.label_field_path or not isinstance(binding.domain_concept, Class):
        return None
    end_name, _, attribute_name = binding.label_field_path.partition(".")
    return next(((end, attribute) for end in binding.domain_concept.all_association_ends() if end.name == end_name
                 for attribute in end.type.all_attributes() if attribute.name == attribute_name), None)


def _with_related_columns(editor: ModelEditor, edited: Edited, shown_in: Iterable[tuple[Class, Property]],
                          only: str | None = None) -> Edited:
    """``edited``, with a column in the tables of each class of ``shown_in`` (``only``: in the table of this variable)
    that shows the record its to-one end leads to, by the attribute a record's own page is headed with. One that cannot
    be added is a warning."""
    from besser.generators.structural_utils import heading_attribute  # noqa: PLC0415 - only for a GUI model

    for class_name, end in dict.fromkeys((cls.name, end) for cls, end in shown_in):
        if end.multiplicity.max != 1 or not end.is_navigable:
            continue
        attribute = heading_attribute(sort_by_timestamp(end.type.all_attributes()))
        if attribute is None:
            edited.warnings.append(f"the table of {class_name} does not show {end.name}: {end.type.name} has no "
                                   "attribute to show it by")
            continue
        try:
            edited = _followed_by(editor, edited, add_column, class_name, f"{end.name}.{attribute.name}", None, only)
        except EditError as exc:
            edited.warnings.append(f"the table of {class_name} does not show {end.name}: {exc}")
    return edited


def add_column(editor: ModelEditor, class_name: str, path: str, label: str | None, only: str | None = None) -> Edited:
    """Add a column to the tables of a class that lack it; ``only`` to the table of this variable, when it is given."""
    cls = editor.find_type(class_name, Class)
    own = next((attribute for attribute in cls.all_attributes() if attribute.name == path), None)
    if own is not None:  # an attribute of the class itself: add-attribute adds this column already
        tables = [table for table in editor.tables_of(cls)
                  if not any(getattr(column, "field", None) is own and not isinstance(column, LookupColumn)
                             for column in table.columns)]
        if not tables:
            return _label_column(editor, cls, path, label)
        names = _add_columns(editor, tables, [(own.name, _field_variables(editor, [own])[id(own)])], label)
        return Edited(editor.finish(), f"added column {label or _label(own.name)} to table {', '.join(names)}",
                      lambda model: None, editor.warnings)
    end, attribute = _linked_attribute(cls, path, "a column shows one object")
    tables = [table for table in editor.tables_of(cls) if not any(
        isinstance(column, LookupColumn) and column.path is end and column.field is attribute
        for column in table.columns) and not _is_page_of(table, end) and only in (None, editor.var_of(table))]
    if not tables and editor.tables_of(cls):
        return _label_column(editor, cls, path, label)
    if not tables:
        raise EditError(f"no table of {class_name} to add the column to: "
                        f"add its screen first (besser model add-screen {class_name})")
    end_var, defined = _end_variable(editor, end)
    field_var = _field_variables(editor, [attribute])[id(attribute)]
    if label is None:
        label = _label(end.name)
        if any(column.label == label for table in tables for column in table.columns):  # another attribute of it
            label = f"{label} {_label(attribute.name).lower()}"
    for table in tables:
        columns = editor.collection(table, "columns")
        if columns is not None and editor.src.start(editor.src.top_statement(columns)) < defined:
            raise EditError(f"{editor.describe(end)} is written after table {table.name} in {editor.path.name}: "
                            "move its association above the table")
        editor.add(table, "columns", f"{editor._gui('LookupColumn')}(label={_q(label)}, path={end_var}, "
                                     f"field={field_var})",
                   lambda table=table: editor.free_name(f"{editor.var_of(table) or table.name}_{end.name}"),
                   need_var=False, separate=False)

    def gui_check(guis: list[Any]) -> str | None:
        shown = [column for gui in guis for screen in _screens(gui) for table in _contents(screen)
                 if isinstance(table, Table) for column in table.columns
                 if isinstance(column, LookupColumn) and column.label == label]
        return None if shown else f"no column {label}"

    return Edited(editor.finish(), f"added column {label} ({path}) to table {', '.join(t.name for t in tables)}",
                  lambda model: None, editor.warnings, gui_check=gui_check)


def _is_page_of(table: Table, end: Property) -> bool:
    """Whether every row of ``table`` leads over ``end`` to the same record: the one whose page the table is on."""
    context = table.data_binding.context_end
    return context is not None and context.opposite_end() is end


def _label_column(editor: ModelEditor, cls: Class, path: str, label: str | None) -> Edited:
    """What ``add-column`` does where every table of ``cls`` shows ``path``: give the column the ``label`` asked for."""
    names = []
    for table in editor.tables_of(cls):
        shown = [column for column in table.columns if _column_key(column) == path]
        if label is None or any(column.label == label for column in shown):
            continue
        item = next((item for column, item, _ in _column_items(editor, table) or () if column is shown[0]), None)
        if isinstance(item, ast.Name):
            item = getattr(editor.src.assignment(item.id), "value", None)
        if not _replace_strings(editor, item, ("label",), {shown[0].label: label}):
            raise EditError(f"cannot find where the label of column {path} of table {table.name} is written in "
                            f"{editor.path.name}: change it there by hand")
        names.append(table.name)
    said = f"column {path} of table {', '.join(names)} is labelled {label} now" if names else \
        f"{cls.name}.{path} is a column of its table already (no change)"
    return Edited(editor.finish(), said, lambda model: None, editor.warnings)


def _column_key(column: Any) -> str:
    """A column as the commands name it: its attribute, or ``end.attribute`` of a related object."""
    field_ = getattr(column, "field", None)
    if field_ is None:
        return str(getattr(column, "label", ""))
    path = column.path if isinstance(column, LookupColumn) else None
    return f"{path.name}.{field_.name}" if path is not None else field_.name


def order_columns(editor: ModelEditor, class_name: str, columns: Sequence[str]) -> Edited:
    """Put the named columns first, in the order given, in every table of the class; the others follow in
    the order they had. Only the places of the list's items change: each keeps the code that writes it."""
    cls = editor.find_type(class_name, Class)
    tables = editor.tables_of(cls)
    if not tables:
        raise EditError(f"no table of {class_name}: add its screen first (besser model add-screen {class_name})")
    if len(set(columns)) != len(columns):
        raise EditError(f"a column is named twice: {' '.join(columns)}")
    ordered: dict[str, list[str]] = {}
    for table in tables:
        items = _column_items(editor, table)
        if items is None:
            raise EditError(f"table {table.name} does not write its columns as one list in {editor.path.name}: "
                            "reorder them there by hand")
        keys = [_column_key(column) for column, _, _ in items]
        unknown = [name for name in columns if name not in keys]
        if unknown:
            raise EditError(f"table {table.name} has no column {', '.join(unknown)} (it has: {', '.join(keys)}; a "
                            f"related object's column is end.attribute)")
        order = [*columns, *(key for key in keys if key not in columns)]
        ordered[table.name] = order
        texts = {key: editor.src.segment(item) for key, (_, item, _) in zip(keys, items)}
        for key, (_, item, _), new in zip(keys, items, order):
            if key != new:
                editor.src.replace(editor.src.start(item), editor.src.end(item), texts[new])

    def gui_check(guis: list[Any]) -> str | None:
        for gui in guis:
            for screen in _screens(gui):
                for table in _contents(screen):
                    if isinstance(table, Table) and table.name in ordered:
                        got = [_column_key(column) for column in table.columns]
                        if got != ordered[table.name]:
                            return f"table {table.name} has its columns as {', '.join(got)}"
        return None

    summary = "; ".join(f"columns of table {name}: {', '.join(order)}" for name, order in ordered.items())
    return Edited(editor.finish(), summary, lambda model: None, editor.warnings, gui_check=gui_check)


# ── cards and charts: one number, or one per value of an attribute ──────────

_VALUE = re.compile(rf"^(?P<how>[A-Za-z]+):(?P<cls>{_NAME})(?:\.(?P<attribute>{_NAME}))?$")
# What a card or chart computes -> the member of DataAggregation.
_AGGREGATIONS = {"sum": "SUM", "avg": "AVG", "count": "COUNT", "min": "MIN", "max": "MAX", "median": "MEDIAN"}
# An operator is not cut in two: "pages >=" compares to nothing, not to "=".
COMPARISON = r"(?P<op>==|!=|>=|<=|[=<>](?!=))"
_CONDITION = re.compile(rf"^(?P<field>{_NAME})\s*{COMPARISON}\s*(?P<value>.+)$")
# Where the generated pages end one condition of a filter and begin the next (bindingData.ts).
_CONDITION_BREAK = re.compile(r"\s*(?:&&|\band\b|[;,])\s*", re.IGNORECASE)
_CHARTS = {"bar": "BarChart", "line": "LineChart", "pie": "PieChart"}


def _parse_value(editor: ModelEditor, spec: str) -> tuple[str, Class, Property | None]:
    """What ``sum:Deal.amount`` or ``count:Deal`` computes: how, over which class, of which attribute."""
    match = _VALUE.match(spec)
    how = match["how"].lower() if match else ""
    if how not in _AGGREGATIONS:
        raise EditError(f"'{spec}' is not a value: write sum:Class.attribute (also avg, min, max, median) or "
                        "count:Class")
    cls = editor.find_type(match["cls"], Class)
    if match["attribute"] is None:
        if how != "count":
            raise EditError(f"'{spec}': {how} is of an attribute, as {how}:{cls.name}.attribute")
        return how, cls, None
    attribute = _attribute_named(cls, match["attribute"])
    if how != "count" and _value_kind(attribute.type) != "number":
        raise EditError(f"{cls.name}.{attribute.name} is {_type_name(attribute.type)}: {how} is of an int or float "
                        "attribute")
    return how, cls, attribute


def _filter_expression(cls: Class, where: str | None) -> str | None:
    """``where`` as the generated pages read a filter: ``attribute op value`` conditions joined by
    ``and``. They drop without a word a condition they cannot read (and split a value at a comma), so
    anything else is refused here."""
    if where is None:
        return None
    if re.search(r"\s(or|OR)\s|\|\|", where):
        raise EditError(f"'{where}': the pages cannot read 'or'; they read conditions joined by 'and'")
    conditions = []
    for part in re.split(r"\s+and\s+|\s*&&\s*", where.strip()):
        match = _CONDITION.match(part.strip())
        attribute = next((a for a in cls.all_attributes() if match and a.name == match["field"]), None)
        if attribute is None:
            known = ", ".join(sorted(a.name for a in cls.all_attributes()))
            raise EditError(f"'{part.strip()}' is not a condition on {cls.name}: write attribute == value (also != > "
                            f">= < <=), several joined by 'and'; its attributes: {known}")
        value = match["value"].strip()
        if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        operator = "==" if match["op"] == "=" else match["op"]
        kind = _value_kind(attribute.type)
        if isinstance(attribute.type, Enumeration):
            value = re.sub(rf"^{attribute.type.name}(\.|::)", "", value)
            literals = [literal.name for literal in sort_by_timestamp(attribute.type.literals)]
            if value not in literals or operator not in ("==", "!="):
                raise EditError(f"'{part.strip()}': compare {attribute.name} with == or != to a literal of "
                                f"{attribute.type.name} ({', '.join(literals)})")
        elif kind == "number":
            try:
                float(value)
            except ValueError:
                raise EditError(f"'{part.strip()}': {attribute.name} is a number, '{value}' is not") from None
        elif kind == "boolean":
            value = value.lower()
            if value not in ("true", "false") or operator not in ("==", "!="):
                raise EditError(f"'{part.strip()}': compare {attribute.name} with == or != to true or false")
        elif re.search(r"[,;&'\"]|\band\b", value):
            raise EditError(f"'{part.strip()}': the pages cannot read a value that holds , ; & a quote or 'and'")
        quoted = kind not in ("number", "boolean")
        conditions.append(f"{attribute.name} {operator} " + (f"'{value}'" if quoted else value))
    return " and ".join(conditions)


def _find_screen(editor: ModelEditor, name: str) -> Screen:
    """The screen ``name`` names: by its name, title or route, whatever the case."""
    gui = _gui_model(editor)
    screens = _screens(gui)
    found = [screen for screen in screens
             if name.lower() in (screen.name.lower(), (screen.description or "").lower(), screen.route_path.lower())]
    if len(found) != 1:
        known = ", ".join(f"{screen.name} ({screen.route_path})" for screen in screens) or "none"
        raise EditError(f"{gui.name} has no screen '{name}' (its screens: {known}); 'besser model add-page' adds one")
    return found[0]


def _add_bound(editor: ModelEditor, screen_name: str, title: str, kind: type, constructor: str, title_argument: str,
               options: Sequence[str], how: str, cls: Class, attribute: Property | None, label: Property | None,
               where: str | None,
               label_path: str | None = None) -> tuple[str, str, Callable[[list[Any]], str | None]]:
    """Add to a screen an element that shows data of a class (a card or a chart, built by ``constructor``):
    after what the screen shows already. Returns the screen's name, the element's and the check."""
    screen = _find_screen(editor, screen_name)
    if any(isinstance(element, kind) and title in (getattr(element, "title", None),
                                                   getattr(element, "metric_title", None))
           for element in _contents(screen)):
        raise EditError(f"screen {screen.name} has a {kind.__name__.lower()} titled '{title}' already")
    fields = _field_variables(editor, [a for a in (attribute, label) if a is not None])
    binding = [f"domain_concept={editor.type_code(cls.name, (Class,))}"]
    if label is not None:
        binding.append(f"label_field={fields[id(label)]}")
    if label_path is not None:
        binding.append(f"label_field_path={_q(label_path)}")
    if attribute is not None:
        binding.append(f"data_field={fields[id(attribute)]}")
    binding.append(f"aggregation={editor._gui('DataAggregation')}.{_AGGREGATIONS[how]}")
    filter_expression = _filter_expression(cls, where)
    if filter_expression is not None:
        binding.append(f"filter_expression={_q(filter_expression)}")
    var = editor.free_name(_snake(_screen_name(title)))
    data = _arguments(f"    data_binding={editor._gui('DataBinding')}(", binding)

    def code(order: int) -> str:
        arguments = [f"name={_q(var)}", f"component_id={_q(var)}", f"{title_argument}={_q(title)}", *options,
                     f"display_order={order}"]
        return f"{editor._gui(constructor)}(\n{_arguments('    ', arguments)}\n{data[:-1]}),\n)"

    target = _content_of(screen)
    row = next((element for element in target.view_elements
                if type(element) is ViewContainer and element.name.endswith("_cards")), None)
    literal = editor.collection(target, "view_elements")
    if kind is MetricCard and row is not None:  # beside the cards the page shows
        editor.add(row, "view_elements", code(_next_order(row)), lambda: var, need_var=True, separate=False)
    elif kind is MetricCard and target is not screen and literal is not None:
        # The page's first card starts the row of its cards, under the heading and above the rest.
        anchor = editor.src.top_statement(literal)
        cards = editor.free_name(f"{target.name.removesuffix('_page')}_cards")
        editor._define(var, code(1), anchor, False)
        editor._define(cards, (
            f"{editor._gui('ViewContainer')}(\n"
            f"    name={_q(cards)}, component_id={_q(cards)}, description=\"Cards\", display_order=1.5,\n"
            f"    {_classes(_CARDS_CLASSES)},\n"
            f"    view_elements={{\n        {var},\n    }},\n)"), anchor, False)
        editor.add_to_literal(literal, cards)
    else:  # after the elements shown in an order; those without one come last on the page
        editor.add(target, "view_elements", code(_next_order(target)), lambda: var, need_var=True, separate=False)

    def gui_check(guis: list[Any]) -> str | None:
        shown = any(element.name == var for gui in guis for found in _screens(gui) if found.name == screen.name
                    for element in _contents(found))
        return None if shown else f"screen {screen.name} does not show {var}"

    return screen.name, var, gui_check


def _computed(how: str, cls: Class, attribute: Property | None, where: str | None) -> str:
    return (f"{how} of {cls.name}.{attribute.name}" if attribute is not None else f"{how} of {cls.name}") + (
        f" where {_filter_expression(cls, where)}" if where else "")


def add_card(editor: ModelEditor, screen: str, title: str, value: str, where: str | None) -> Edited:
    how, cls, attribute = _parse_value(editor, value)
    # No trend: the pages have no earlier value to compare with, and would show a made-up one.
    screen_name, _, gui_check = _add_bound(editor, screen, title, MetricCard, "MetricCard", "metric_title",
                                           ["show_trend=False"], how, cls, attribute, None, where)
    return Edited(editor.finish(), f"added card '{title}' to screen {screen_name} ({_computed(how, cls, attribute, where)})",
                  lambda model: None, editor.warnings, gui_check=gui_check)


def add_link(editor: ModelEditor, screen: str, label: str, url: str) -> Edited:
    target = _find_screen(editor, screen)
    if not re.fullmatch(r"(https?://|/)\S+", url):
        raise EditError(f"'{url}' is not an address: write /route of the application, or http(s)://... (a route of "
                        "the backend needs its whole address)")
    if any(getattr(element, "label", None) == label and type(element).__name__ == "Link"
           for element in _contents(target)):
        raise EditError(f"screen {target.name} has a link '{label}' already")
    content = _content_of(target)
    var = editor.free_name(_snake(_screen_name(label)))
    code = _arguments(f"{editor._gui('Link')}(", [f"name={_q(var)}", f"component_id={_q(var)}",
                                                 f"description={_q(label)}", f"label={_q(label)}", f"url={_q(url)}",
                                                 _classes(_LINK_CLASSES),
                                                 f"display_order={_next_order(content)}"])[:-1] + ")"
    editor.add(content, "view_elements", code, lambda: var, need_var=True, separate=False)

    def gui_check(guis: list[Any]) -> str | None:
        shown = any(element.name == var for gui in guis for found in _screens(gui) if found.name == target.name
                    for element in _contents(found))
        return None if shown else f"screen {target.name} does not show {var}"

    return Edited(editor.finish(), f"added link '{label}' to screen {target.name} ({url})", lambda model: None,
                  editor.warnings, gui_check=gui_check)


def add_chart(editor: ModelEditor, screen: str, title: str, value: str, by: str, kind: str,
              where: str | None) -> Edited:
    how, cls, attribute = _parse_value(editor, value)
    linked = "." in by or by in {end.name for end in cls.all_association_ends()}
    if linked:
        _linked_attribute(cls, by, "a chart groups each object under one value")
    label = None if linked else _attribute_named(cls, by)
    screen_name, _, gui_check = _add_bound(editor, screen, title, Chart, _CHARTS[kind], "title",
                                           [_classes(_PANEL_CLASSES)], how, cls, attribute, label, where,
                                           by if linked else None)
    return Edited(editor.finish(), f"added {kind} chart '{title}' to screen {screen_name} "
                                   f"({_computed(how, cls, attribute, where)} by {by})",
                  lambda model: None, editor.warnings, gui_check=gui_check)


def _button_code(editor: ModelEditor, button: str, screen_var: str, screen_name: str, title: str) -> str:
    """The code that defines the button ``button`` opening the screen ``screen_var``."""
    return (
        f"{button} = {editor._gui('Button')}(\n"
        f"    name={_q(button)}, component_id={_q(button)}, description={_q('Go to the ' + title.lower())}, "
        f"label={_q(title)},\n"
        f"    buttonType={editor._gui('ButtonType')}.CustomizableButton, "
        f"actionType={editor._gui('ButtonActionType')}.Navigate, targetScreen={screen_var},\n"
        f"    {_classes(_BUTTON_CLASSES)},\n)\n"
        f"{button}.events = {{{editor._gui('Event')}(name={_q(button + '_click')}, actions={{\n"
        f"    {editor._gui('Transition')}(name={_q('go_to_' + _snake(screen_name))}, "
        f"target_screen={screen_var}),\n}})}}\n"
    )


def _navigation_button(editor: ModelEditor, main: Screen, anchor: ast.stmt, button: str, screen_var: str,
                       screen_name: str, title: str) -> str:
    """The code that defines the button ``button`` opening the screen ``screen_var`` (named ``screen_name``,
    titled ``title``) and puts it on the screen ``main``; the code goes before the statement ``anchor``."""
    code = _button_code(editor, button, screen_var, screen_name, title)
    main_var = editor.var_of(main)
    if main_var is not None:
        return code + f"{main_var}.view_elements.add({button})\n"
    elements = editor.collection(main, "view_elements")
    if elements is None or editor.src.start(elements) < editor.src.start(anchor):
        raise EditError(f"cannot add the button that opens {screen_name} to the main screen {main.name}: "
                        "give that screen a variable")
    editor.add_to_literal(elements, button)
    return code


def _new_main_pages(editor: ModelEditor, removed: Sequence[Any], removed_vars: Sequence[str]) -> str:
    """When ``removed`` takes the main screen of a GUI model, make the first screen left that is not the
    page of one record (in the generator's order: module, then screen name) the main page, with a button to each other
    one (the generated app navigates with buttons only); returns what changed, for the summary."""
    said = ""
    for gui in editor.gui_models():
        screens = _screens(gui)
        left = [screen for screen in screens if screen not in removed]
        if not left or not any(screen.is_main_page and screen in removed for screen in screens) \
                or any(screen.is_main_page for screen in left):
            continue
        main = next(iter(_openable(left)), left[0])
        _make_main_page(editor, main)
        if _navigation_menus(editor, left):  # the menu reaches every screen: no button needed
            said += f"; {main.name} is the main page now"
            continue
        module = next(module for module in gui.modules if main in module.screens)
        literal = editor.collection(module, "screens")
        if literal is None:
            raise EditError(f"cannot find where the screens of {gui.name} are written in {editor.path.name}; "
                            "edit it by hand")
        anchor = editor.src.top_statement(literal)
        opened = {item.targetScreen for item in _contents(main) if isinstance(item, Button)}
        code, buttons = "", []
        for target in _openable(left):
            target_var = editor.var_of(target)
            if target is main or target in opened:
                continue
            if target_var is None:
                editor.warnings.append(f"no button on {main.name} opens screen {target.name}: it has no variable "
                                       "to refer to it by; give it one and add the button")
                continue
            name = f"to_{_snake(target.name)}"
            button = name if name in removed_vars else editor.free_name(name)
            code += _navigation_button(editor, main, anchor, button, target_var, target.name,
                                       target.description or target.name)
            buttons.append(target.name)
        if code:
            editor.src.insert_before(anchor, code, separate=True)
        said += f"; {main.name} is the main page now" + (f", with a button to {', '.join(buttons)}" if buttons else "")
    return said


def _make_main_page(editor: ModelEditor, screen: Screen) -> None:
    """Plan ``is_main_page=True`` on ``screen``: in its constructor call, or after its variable."""
    call = editor.call_of(screen)
    if call is not None:
        flag = next((keyword_ for keyword_ in call.keywords if keyword_.arg == "is_main_page"), None)
        if flag is not None:
            editor.src.replace(editor.src.start(flag.value), editor.src.end(flag.value), "True")
        else:
            editor.src.add_item(sorted([*call.args, *call.keywords], key=editor.src.start), editor.src.end(call) - 1,
                                "is_main_page=True")
        return
    var = editor.var_of(screen)
    if var is None or editor.src.assignment(var) is None:
        raise EditError(f"cannot find where screen {screen.name} is written to make it the main page; "
                        "edit it by hand")
    editor.src.insert_after(editor.src.assignment(var), f"{var}.is_main_page = True\n")


def _add_columns(editor: ModelEditor, tables: Sequence[Table], added: Sequence[tuple[str, str]],
                 label: str | None = None) -> list[str]:
    """Add a column per new attribute (name, variable), labelled after it without a ``label``, to each of ``tables``;
    returns the names of those that got them. A table whose columns the file does not write where a command can add to
    them (a function builds it) keeps its columns: a warning gives the code to add by hand."""
    done = []
    for table in tables:
        columns = [f"{editor._gui('FieldColumn')}(label={_q(label or _label(name))}, field={var})"
                   for name, var in added]
        try:
            for (name, _), column in zip(added, columns):
                editor.add(table, "columns", column,
                           lambda name=name: editor.free_name(f"{editor.var_of(table) or table.name}_{name}"),
                           need_var=False, separate=False)
        except EditError:
            editor.warnings.append(
                f"table {table.name} got no column for {', '.join(name for name, _ in added)}: {editor.path.name} "
                f"does not write its columns where a command can add to them; add {', '.join(columns)} by hand")
            continue
        done.append(table.name)
    return done


def _inherited_columns(editor: ModelEditor, cls: Class, parent: Class) -> str:
    """Give the tables that follow ``cls`` (see ``_tables_following``) a column per attribute it now
    inherits from ``parent``, after their columns; returns what changed, for the summary."""
    owners = [owner for owner in _lineage(parent) if owner not in cls.all_parents()]
    attributes = [attribute for owner in owners for attribute in sort_by_timestamp(owner.attributes)]
    tables = _tables_following(editor, cls)
    if not attributes or not tables:
        return ""
    fields = {key: var for owner in owners for key, var in _attribute_variables(editor, owner).items()}
    names = _add_columns(editor, tables, [(attribute.name, fields[id(attribute)]) for attribute in attributes])
    return (f"; column{'s' if len(attributes) > 1 else ''} {', '.join(a.name for a in attributes)} "
            f"added to table {', '.join(names)}")


def _gui_removals(editor: ModelEditor, classes: Sequence[Class], gone: Sequence[Any] = ()) -> list[Any]:
    """The GUI elements that go with ``classes``: their tables, the screens that show nothing else,
    and the buttons and links that open those screens. With the members ``gone``: the buttons that run one of these
    methods, and the tables of what one of these ends leads to on the page of a record."""
    tables = [table for cls in classes for table in editor.tables_of(cls)]
    screens = [screen for gui in editor.gui_models() for screen in _screens(gui)]
    members = {id(member) for member in gone}
    tables += [table for table in editor.tables() if table not in tables and table.data_binding is not None
               and id(table.data_binding.context_end) in members]
    removed: list[Any] = list(tables)
    removed += {id(element): element for screen in screens for element in _contents(screen)
                if isinstance(element, Button) and id(element.method_btn) in members}.values()
    for screen in screens:
        if screen.record_class is not None:  # the page of one record goes with its class, whatever else it shows
            if screen.record_class in classes:
                removed.append(screen)
            continue
        shown = [element for element in _contents(screen) if isinstance(element, Table)]
        if shown and all(table in tables for table in shown):
            removed.append(screen)
    return _with_screen_contents(editor, removed)


def _with_screen_contents(editor: ModelEditor, removed: list[Any]) -> list[Any]:
    """``removed`` with what goes with the screens in it: what they hold, and the buttons and links that open
    them."""
    screens = [screen for gui in editor.gui_models() for screen in _screens(gui)]
    gone = [element for element in removed if isinstance(element, Screen)]
    # What the removed screens hold goes with them, as do the buttons elsewhere that open them. What a
    # screen that stays shows too (a menu) stays.
    stays = [element for screen in screens if screen not in gone for element in _contents(screen)]
    held = [element for screen in gone for element in _contents(screen)
            if not isinstance(element, Menu) and not any(element is other for other in stays)]
    candidates = [element for screen in screens for element in _contents(screen)] + list(editor.namespace.values())
    for element in [*held, *candidates]:
        if element not in removed and (element in held or isinstance(element, Button) and element.targetScreen in gone):
            removed.append(element)
    for gui in editor.gui_models():  # a route is one of its own application
        routes = [screen.route_path for screen in _screens(gui) if screen in gone]
        for element in (item for screen in _screens(gui) for item in _contents(screen) if isinstance(item, Link)):
            if element not in removed and any(_opens(element.url, route) for route in routes):
                removed.append(element)
    return removed


def _opens(url: str | None, route: str) -> bool:
    """Whether a link to ``url`` opens the page at ``route``. The application's router ignores the case and a
    slash at the end, and a query or fragment comes after the page's address."""
    path = re.split(r"[?#]", url or "")[0]
    return bool(path) and (path.rstrip("/") or "/").lower() == (route.rstrip("/") or "/").lower()


def _links_elsewhere(editor: ModelEditor, removed: Sequence[Any]) -> list[tuple[Screen, Link]]:
    """The links of ``removed`` on screens that stay, each with its screen."""
    return [(screen, element) for gui in editor.gui_models() for screen in _screens(gui) if screen not in removed
            for element in _contents(screen) if isinstance(element, Link) and element in removed]


def _worth_naming(removed: Sequence[Any]) -> list[Any]:
    """The GUI elements of ``removed`` a summary names: all but the layout and the headings that repeat the
    title of a removed screen."""
    titles = {title for screen in removed if isinstance(screen, Screen) for title in (screen.name, screen.description)}
    return [element for element in removed if type(element) not in (ViewContainer, RecordDetails)
            and not (isinstance(element, Text) and element.content in titles)]


def _remove_gui_elements(editor: ModelEditor, removed: Sequence[Any], drops: dict[int, tuple[ast.AST, set[int]]],
                         removed_vars: list[str]) -> str:
    """Plan the removal of the GUI elements ``removed`` (see ``_gui_removals``): a screen among them also
    leaves the menus, and when it was the main page another becomes it; returns that, for the summary."""
    for element in removed:
        _remove_gui_element(editor, element, drops, removed_vars)
    inline = {id(item): item for gui in editor.gui_models() for screen in _screens(gui) for item in _contents(screen)
              if isinstance(item, Menu) and editor.var_of(item) is None}
    literals = [items for _, _, items in _menus(editor)]
    literals += [items for items in (editor.collection(menu, "menuItems") for menu in inline.values()) if items is not None]
    for screen in (item for item in removed if isinstance(item, Screen)):
        for items in literals:
            for index, _ in _menu_items_to(editor, items, screen.route_path):
                drops.setdefault(id(items), (items, set()))[1].add(index)
    return _new_main_pages(editor, removed, removed_vars)


def _metrics(editor: ModelEditor) -> list[tuple[Screen | None, Any]]:
    """The cards and charts of the file, each with the screen that shows it (None: held by a variable only)."""
    found: dict[int, tuple[Screen | None, Any]] = {}
    for gui in editor.gui_models():
        for screen in _screens(gui):
            for element in _contents(screen):
                if isinstance(element, (MetricCard, Chart)):
                    found.setdefault(id(element), (screen, element))
    for element in editor.namespace.values():
        if isinstance(element, (MetricCard, Chart)):
            found.setdefault(id(element), (None, element))
    return list(found.values())


def _data_bindings(shown: Any) -> list[DataBinding]:
    """What a card, chart or table takes its data from. The editor writes the bindings of a chart in its series."""
    bindings = [element.data_binding for element in (shown, *(getattr(shown, "series", None) or ()))]
    return [binding for binding in bindings if binding is not None]


def _filters(editor: ModelEditor) -> list[tuple[Screen | None, Any, DataBinding]]:
    """The bindings on a class that have a filter, each with the card, chart or table it is of, and its screen
    (None: held by a variable only)."""
    return [*_filters_shown(editor.gui_models()),
            *((None, shown, binding) for screen, shown in _metrics(editor) if screen is None
              for binding in _filtered(shown))]


def _filters_shown(guis: Sequence[Any]) -> list[tuple[Screen, Any, DataBinding]]:
    """``_filters`` of the screens of ``guis``: each element once, whatever the screens that show it."""
    found = {id(element): (screen, element) for gui in guis for screen in reversed(_screens(gui))
             for element in _contents(screen) if isinstance(element, (MetricCard, Chart, Table))}
    return [(screen, shown, binding) for screen, shown in found.values() for binding in _filtered(shown)]


def _filtered(shown: Any) -> list[DataBinding]:
    return [binding for binding in _data_bindings(shown)
            if binding.filter_expression and isinstance(binding.domain_concept, Class)]


def _metric_text(element: Any) -> str:
    """A card, chart, table or link as a summary names it: ``card 'Paid'``."""
    if isinstance(element, MetricCard):
        return f"card '{element.metric_title}'"
    if isinstance(element, Table):
        return f"table {element.name}"
    return f"link '{element.label}'" if isinstance(element, Link) else f"chart '{element.title}'"


def _element_text(element: Any) -> str:
    """Any GUI element as a summary names it: ``card 'Paid'``, ``button to_books``."""
    return _metric_text(element) if isinstance(element, (MetricCard, Chart, Link)) \
        else f"{type(element).__name__.lower()} {element.name}"


def _metrics_removed(metrics: Sequence[tuple[Screen | None, Any]]) -> str:
    """The cards, charts and links that went, by screen, for a summary."""
    return "".join(
        "; and " + ", ".join(_metric_text(element) for owner, element in metrics if owner is screen)
        + (f" of screen {screen.name}" if screen is not None else "")
        for screen in dict.fromkeys(screen for screen, _ in metrics))


def _reads(binding: DataBinding, attribute: Property) -> bool:
    """Whether ``binding`` sums or groups by ``attribute``, or its filter has a condition on it."""
    return any(field is attribute for field in (binding.data_field, binding.label_field, *(_label_path(binding) or ()))) \
        or _filter_names(binding, attribute)


def _computed_from(element: Any, classes: Sequence[Class], properties: Sequence[Property]) -> bool:
    """Whether the card or chart ``element`` is computed from one of ``classes`` or ``properties``: it
    counts the class, sums or groups by the attribute, or keeps the objects that meet a condition on it."""
    return any(binding.domain_concept in classes or any(_reads(binding, attribute) for attribute in properties)
               for binding in _data_bindings(element))


def _refuse_in_table_filters(editor: ModelEditor, gone: dict[Class, list[Property]]) -> None:
    """Refuse when the filter of a table has a condition on an attribute its class is to have no more."""
    for screen, shown, binding in _filters(editor):
        names = [member.name for member in gone.get(binding.domain_concept, ()) if _filter_names(binding, member)]
        if names and isinstance(shown, Table):
            shows = f", then add-screen {_bound_class(shown).name} for one without it" if _bound_class(shown) else ""
            raise EditError(f"the filter of table {shown.name} of screen {screen.name} has a condition on "
                            f"{', '.join(names)}: remove the page first (besser model remove-page {screen.name}{shows})")


# What remove-card, remove-chart and remove-link remove: the element's class, and how its title is read.
_SHOWN = {
    "card": (MetricCard, lambda element: element.metric_title),
    "chart": (Chart, lambda element: element.title),
    "link": (Link, lambda element: element.label),
}


def _remove_shown(editor: ModelEditor, screen_name: str, noun: str, title: str) -> Edited:
    """Remove from a screen the card, chart or link (``noun``) titled ``title``."""
    kind, title_of = _SHOWN[noun]
    screen = _find_screen(editor, screen_name)
    shown = [element for element in _contents(screen) if isinstance(element, kind)]
    found = [element for element in shown if title_of(element) == title] or [
        element for element in shown if title.lower() in (str(title_of(element)).lower(), element.name.lower())]
    if len(found) != 1:
        titles = ", ".join(sorted(f"'{title_of(element)}'" for element in shown)) or "none"
        raise EditError(f"screen {screen.name} has no {noun} titled '{title}' (its {noun}s: {titles})")
    drops: dict[int, tuple[ast.AST, set[int]]] = {}
    removed_vars: list[str] = []
    _remove_gui_element(editor, found[0], drops, removed_vars)
    _drop_items(editor, drops, removed_vars, f"{noun} '{title_of(found[0])}'")
    name = found[0].name

    def gui_check(guis: list[Any]) -> str | None:
        left = any(element.name == name for gui in guis for other in _screens(gui) if other.name == screen.name
                   for element in _contents(other))
        return f"screen {screen.name} still shows {name}" if left else None

    return Edited(editor.finish(), f"removed {_metric_text(found[0])} from screen {screen.name}", lambda model: None,
                  editor.warnings, gui_check=gui_check)


def remove_card(editor: ModelEditor, screen: str, title: str) -> Edited:
    return _remove_shown(editor, screen, "card", title)


def remove_chart(editor: ModelEditor, screen: str, title: str) -> Edited:
    return _remove_shown(editor, screen, "chart", title)


def remove_link(editor: ModelEditor, screen: str, label: str) -> Edited:
    return _remove_shown(editor, screen, "link", label)


def remove_page(editor: ModelEditor, screen: str) -> Edited:
    target = _find_screen(editor, screen)
    gui = next(gui for gui in editor.gui_models() if target in _screens(gui))
    if len(_screens(gui)) == 1:
        raise EditError(f"{target.name} is the only screen of {gui.name}: add another page first (an application "
                        "needs one)")
    removed = _with_screen_contents(editor, [target])
    drops: dict[int, tuple[ast.AST, set[int]]] = {}
    removed_vars: list[str] = []
    main_pages = _remove_gui_elements(editor, removed, drops, removed_vars)
    _drop_items(editor, drops, removed_vars, f"screen {target.name}")
    links = _links_elsewhere(editor, removed)
    held = []
    for noun, kind in (("card", MetricCard), ("chart", Chart), ("link", Link)):
        count = sum(isinstance(element, kind) and not any(element is link for _, link in links) for element in removed)
        if count:
            held.append(f"{count} {noun}{'s' if count > 1 else ''}")
    tables = [element for element in removed if isinstance(element, Table)]
    held += [f"table {table.name}" for table in tables]
    held += [_element_text(element) for element in _worth_naming(removed)
             if not isinstance(element, (Screen, Table, MetricCard, Chart, Link))]
    summary = f"removed page {target.name} ({target.route_path})" + (f" with {', '.join(held)}" if held else "")
    # A class whose only table went has no page left: say how it gets one again.
    left = [table for table in editor.tables() if not any(table is gone for gone in tables)]
    classes = list(dict.fromkeys(cls.name for cls in map(_bound_class, tables)
                                 if cls is not None and not any(_bound_class(table) is cls for table in left)))
    if classes:
        summary += (f" (class {', '.join(classes)} keeps no page: "
                    f"{', '.join(f'add-screen {name}' for name in classes)})")
    summary += _metrics_removed(links)

    def gui_check(guis: list[Any]) -> str | None:
        still = any(other.name == target.name for found in guis for other in _screens(found))
        return f"screen {target.name} is still there" if still else None

    if main_pages:
        main_pages += " (set-main SCREEN chooses another)"
    return Edited(editor.finish(), summary + main_pages, lambda model: None, editor.warnings, gui_check=gui_check)


def set_title(editor: ModelEditor, screen: str, title: str) -> Edited:
    """Change a screen's title where the file writes it: the screen's description, and what was titled
    after it (its heading, its tables, its link in the menus, the buttons that open it). Its name and its
    route stay: the links to it and the code that names it keep working."""
    target = _find_screen(editor, screen)
    old = target.description or target.name
    _screen_name(title)  # a title has letters or digits
    if title == old:  # nothing to do: an error would undo the batch this line is part of
        return Edited(editor.finish(), f"screen {target.name} is titled '{title}' already (no change)",
                      lambda model: None)
    gui = next(gui for gui in editor.gui_models() if target in _screens(gui))
    screens = _screens(gui)
    clash = _clashing_screen(screens, target.name, title, target, route=target.route_path)
    if clash is not None:  # the page file is named after the title
        raise EditError(f"screen {clash.name} of {gui.name} is titled '{clash.description or clash.name}' already: "
                        "give another title")
    renamed = {old: title, f"Go to the {old.lower()}": f"Go to the {title.lower()}"}
    call = editor.call_of(target)
    if call is None or any(keyword_.arg == "description" for keyword_ in call.keywords) \
            and not _replace_strings(editor, call, ("description",), renamed):
        raise EditError(f"cannot find where the title of screen {target.name} is written in {editor.path.name}; "
                        "edit it by hand")
    if not any(keyword_.arg == "description" for keyword_ in call.keywords):
        editor.src.add_item(sorted([*call.args, *call.keywords], key=editor.src.start), editor.src.end(call) - 1,
                            f"description={_q(title)}")
    follow = []
    content = _content_of(target)
    if content is not target:
        _replace_strings(editor, editor.call_of(content), ("description",), renamed)
    for element in _contents(target):
        if isinstance(element, Text) and _replace_strings(editor, editor.call_of(element), ("content",), renamed):
            follow.append("heading")
        if isinstance(element, Table) and _replace_strings(editor, editor.call_of(element), ("title",), renamed):
            follow.append(f"table {element.name}")
    for _, _, items in _menus(editor):
        for _, item in _menu_items_to(editor, items, target.route_path):
            if _replace_strings(editor, item, ("label",), renamed):
                follow.append("menu link")
    buttons = {id(item): item for other in screens for item in _contents(other)
               if isinstance(item, Button) and item.targetScreen is target}
    for button in sorted(buttons.values(), key=lambda button: button.name):
        if _replace_strings(editor, editor.call_of(button), ("label", "description"), renamed):
            follow.append(f"button {button.name}")
    follow = list(dict.fromkeys(follow))
    followed = f"its {', '.join(follow)} follow{'s' if len(follow) == 1 else ''}; " if follow else ""

    def gui_check(guis: list[Any]) -> str | None:
        titled = any(other.name == target.name and other.description == title
                     for found in guis for other in _screens(found))
        return None if titled else f"screen {target.name} is not titled '{title}'"

    return Edited(editor.finish(), f"set the title of screen {target.name} to '{title}' (was '{old}'; {followed}"
                                   f"its name and route {target.route_path} stay)",
                  lambda model: None, editor.warnings, gui_check=gui_check)


def set_main(editor: ModelEditor, screen: str) -> Edited:
    """Make a screen the main page, the one the app opens on, in place of the one that was. Without a menu
    it gets a button to each other screen it does not open yet, as the main page that follows a removed one."""
    target = _find_screen(editor, screen)
    if target.record_class is not None:  # its address needs a record: the app would open on an empty page
        raise EditError(f"screen {target.name} is the page of one {target.record_class.name}: choose a list or overview "
                        "page")
    if target.is_main_page:  # nothing to do: an error would undo the batch this line is part of
        return Edited(editor.finish(), f"screen {target.name} is the main page already (no change)",
                      lambda model: None)
    gui = next(gui for gui in editor.gui_models() if target in _screens(gui))
    screens = _screens(gui)
    was = [other for other in screens if other.is_main_page]
    for other in was:
        _unmake_main_page(editor, other)
    var = editor.var_of(target)
    flags = [statement for statement in (editor.src.attribute_statements(var, "is_main_page") if var else [])
             if isinstance(statement, ast.Assign)]
    if flags:  # a statement after its definition says it is not: that one decides
        editor.src.replace(editor.src.start(flags[-1].value), editor.src.end(flags[-1].value), "True")
    else:
        _make_main_page(editor, target)
    buttons = []
    if not _navigation_menus(editor, screens):  # the generated app navigates with buttons only
        module = next(module for module in gui.modules if target in module.screens)
        literal = editor.collection(module, "screens")
        if literal is None:
            raise EditError(f"cannot find where the screens of {gui.name} are written in {editor.path.name}; "
                            "edit it by hand")
        anchor = editor.src.top_statement(literal)
        opened = {item.targetScreen for item in _contents(target) if isinstance(item, Button)}
        code = ""
        for other in _openable(screens):
            if other is target or other in opened:
                continue
            other_var = editor.var_of(other)
            if other_var is None:
                editor.warnings.append(f"no button on {target.name} opens screen {other.name}: it has no variable "
                                       "to refer to it by; give it one and add the button")
                continue
            code += _navigation_button(editor, target, anchor, editor.free_name(f"to_{_snake(other.name)}"),
                                       other_var, other.name, other.description or other.name)
            buttons.append(other.name)
        if code:
            editor.src.insert_before(anchor, code, separate=True)

    def gui_check(guis: list[Any]) -> str | None:
        mains = [other.name for found in guis if found.name == gui.name for other in _screens(found)
                 if other.is_main_page]
        return None if mains == [target.name] else f"screen {target.name} is not the main page"

    return Edited(editor.finish(), f"screen {target.name} is the main page now (was "
                                   f"{', '.join(other.name for other in was) or 'none'})"
                                   + (f", with a button to {', '.join(buttons)}" if buttons else ""),
                  lambda model: None, editor.warnings, gui_check=gui_check)


def _remove_gui_element(editor: ModelEditor, element: Any, drops: dict[int, tuple[ast.AST, set[int]]],
                        removed_vars: list[str]) -> None:
    """Plan the removal of a GUI element: its variable and every statement on it, and its place in any set."""
    var = editor.var_of(element)
    if var is None:
        call = editor.call_of(element)
        if call is None:
            raise EditError(f"cannot find where {type(element).__name__.lower()} {element.name} is written; "
                            "edit it by hand")
        if editor.src.is_deleted(call):
            return
        for literal in (node for node in ast.walk(editor.src.tree) if isinstance(node, (ast.Set, ast.List))):
            if any(item is call for item in literal.elts):
                drops.setdefault(id(literal), (literal, set()))[1].add(
                    next(index for index, item in enumerate(literal.elts) if item is call))
                return
        raise EditError(f"cannot find where {type(element).__name__.lower()} {element.name} is written; "
                        "edit it by hand")
    removed_vars.append(var)
    _forget_var(editor, var)
    for statement in editor.src.tree.body:  # screen.view_elements.add(button): a statement on what it holds
        target = statement.targets[0] if isinstance(statement, ast.Assign) and len(statement.targets) == 1 \
            else getattr(statement.value, "func", None) if isinstance(statement, ast.Expr) else None
        while isinstance(target, ast.Attribute):
            target = target.value
        opens = isinstance(statement, ast.Assign) and isinstance(statement.targets[0], ast.Attribute) \
            and statement.targets[0].attr == "row_screen" and isinstance(statement.value, ast.Name) \
            and statement.value.id == var  # table.row_screen = screen: a row opens nothing then
        if (opens or isinstance(target, ast.Name) and target.id == var) and not editor.src.is_deleted(statement):
            editor.src.delete_statement(statement)
    for literal in (node for node in ast.walk(editor.src.tree) if isinstance(node, (ast.Set, ast.List))):
        for index, item in enumerate(literal.elts):
            if isinstance(item, ast.Name) and item.id == var:
                drops.setdefault(id(literal), (literal, set()))[1].add(index)
    # screen.view_elements.add(button), module.screens.add(screen)
    for statement in editor.src.tree.body:
        value = getattr(statement, "value", None)
        if isinstance(statement, ast.Expr) and isinstance(value, ast.Call) and len(value.args) == 1 \
                and isinstance(value.args[0], ast.Name) and value.args[0].id == var:
            editor.src.delete_statement(statement)


# Operation name -> what it does, the arguments it takes (for help and batch lines) and its function.
DOMAIN_OPERATIONS: dict[str, tuple[str, Callable[..., Edited]]] = {
    "add-class": ("add a class: NAME [ATTRIBUTE...] [--parent CLASS] [--abstract] [--screen [--title TITLE] "
                  "[--route /PATH] [--rows N] [--no-button] [--no-menu] [--no-related]] [--unique NAME...]", add_class),
    "add-attribute": ("add attributes to a class: CLASS ATTRIBUTE... [--derived] [--read-only] [--unique]", add_attribute),
    "add-parent": ("make a class specialize another (a generalization): CLASS PARENT", add_parent),
    "add-association": ("add an association: NAME END END [--composite] [--no-related]", add_association),
    "add-association-class": ("add a class that is an association, with attributes of its own: NAME END END "
                              "[ATTRIBUTE...]", add_association_class),
    "add-method": ("add a method: CLASS 'name(param:type, ...) -> type' [--code CODE]", add_method),
    "add-constraint": ("add an OCL invariant: CLASS EXPRESSION [--name NAME]", add_constraint),
    "add-screen": ("add a screen with a table of a class to the GUI model: CLASS [--title TITLE] [--route /PATH] "
                   "[--rows N] [--where CONDITION] [--no-button] [--no-menu] [--no-related]",
                   add_screen),
    "add-page": ("add a screen with a heading, for cards and charts: TITLE [--title TITLE] [--route /PATH] [--main] "
                 "[--no-menu]",
                 add_page),
    "add-menu": ("add a menu with a link to every screen, on every screen", add_menu),
    "add-column": ("add a table column showing an attribute of a related object: CLASS END.ATTRIBUTE [--label LABEL]",
                   add_column),
    "order-columns": ("put columns first in the tables of a class, in the order given: CLASS COLUMN...",
                      order_columns),
    "add-card": ("add a metric card to a screen: SCREEN TITLE sum:CLASS.ATTRIBUTE|count:CLASS [--where CONDITION]",
                 add_card),
    "add-link": ("add a link to a screen: SCREEN LABEL URL", add_link),
    "add-chart": ("add a chart to a screen: SCREEN TITLE VALUE --by ATTRIBUTE [--kind bar|line|pie] "
                  "[--where CONDITION]", add_chart),
    "remove-card": ("remove a metric card from a screen: SCREEN TITLE", remove_card),
    "remove-chart": ("remove a chart from a screen: SCREEN TITLE", remove_chart),
    "remove-link": ("remove a link from a screen: SCREEN LABEL", remove_link),
    "remove-page": ("remove a screen with what it shows (a class it shows stays): SCREEN", remove_page),
    "set-title": ("change a screen's title in place (its name and route stay): SCREEN TITLE", set_title),
    "set-main": ("make a screen the main page, in place of the one that was: SCREEN", set_main),
    "set-enum": ("create an enumeration or set its literals: NAME LITERAL...", set_enum),
    "rename": ("rename a class, enumeration, member, literal, association or constraint: PATH NEW_NAME "
               "[--keep-pages]", rename),
    "remove": ("remove an element (a class with its associations): PATH", remove),
    "set-attribute": ("change an attribute's type, ?, default, or flags, in place: CLASS.ATTRIBUTE "
                      "[:TYPE[?][=DEFAULT]] [--[no-]derived] [--[no-]read-only] [--[no-]unique]", set_attribute),
    "set-multiplicity": ("change an association end's multiplicity in place: ASSOCIATION.END|CLASS.END MULTIPLICITY",
                         set_multiplicity),
    "set-abstract": ("make a class abstract (true) or concrete (false): CLASS true|false", set_abstract),
    "remove-parent": ("make a class no longer specialize a parent (the class stays): CLASS PARENT", remove_parent),
}
