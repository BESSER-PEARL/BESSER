"""Names a template writes itself that give way to the model's classes.

A generated router says ``from sql_alchemy import *`` and then uses the model's classes under their own
names. A class called ``Depends``, ``query`` or ``len`` would hide FastAPI's function, a local variable or
the builtin of that name. The model keeps its name; the template's gets a trailing underscore
(``from fastapi import Depends as Depends_``), and a builtin is written ``builtins.len``.

:class:`TemplateNames` does this for a whole environment, so templates are written as usual::

    names = TemplateNames(env, {"Depends", "query"})
    code = names.resolve(env.get_template("router.py.j2").render(...))

It marks each such identifier in the text of the templates, not in what ``{{ }}`` expressions print:
those are the model's. ``resolve`` then renames the marked ones where they are Python names, and restores
them in strings, comments, ``.attributes`` and ``keyword=`` arguments. A template that builds code inside
an expression marks the name itself: ``{{ code('link_attrs' | own ~ '(link)') }}``. With no clash the
render is unchanged.
"""

from __future__ import annotations

import builtins
import re
from collections.abc import Iterable, Iterator

from jinja2 import Environment
from jinja2.ext import Extension
from jinja2.lexer import Token, TokenStream

from besser.generators.python_names import KEPT_NAMES, free_name

#: Builtins the templates use as a variable, not as the builtin.
_VARIABLES_NAMED_LIKE_A_BUILTIN = frozenset({"id"})

_MARK = "\x04"
# Not the prefix of a string: r"...".
_IDENTIFIER = re.compile(r"""(?<!\w)[^\W\d]\w*(?![\w"'])""")
_WORD = re.compile(r"\w+")
_MARKED = re.compile(rf"(?P<dot>\.)?{_MARK}(?P<name>\w+){_MARK}(?P<keyword>=(?!=))?")
_PYTHON = re.compile(
    r"""(?P<import>^[ \t]*(?:from[ \t]+\S+[ \t]+)?import[ \t][^\n]*)
      | (?P<def>^[ \t]*(?:async[ \t]+)?def[ \t][^\n]*)
      | (?P<comment>\#[^\n]*)
      | (?P<prefix>(?<!\w)[rRbBuUfF]{1,2})?
        (?P<string>\"{3}(?:\\.|[^\\])*?\"{3}|'{3}(?:\\.|[^\\])*?'{3}|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
      | (?P<code>(?:\.)?\x04\w+\x04(?:=(?!=))?)""",
    re.MULTILINE | re.DOTALL | re.VERBOSE)
_FORMAT_FIELD = re.compile(r"\{[^{}]*\}")


class TemplateNames:
    """The identifiers of ``env``'s templates that ``names``, the names of a model, take."""

    def __init__(self, env: Environment, names: Iterable[str]):
        taken = set(names)
        self._renamed = {}
        for name in taken - KEPT_NAMES:
            if hasattr(builtins, name) and name not in _VARIABLES_NAMED_LIKE_A_BUILTIN:
                self._renamed[name] = f"builtins.{name}"
            else:
                self._renamed[name] = free_name(name, taken)
        env.extend(template_names=frozenset(self._renamed))
        env.add_extension(_MarkTemplateNames)
        env.filters["own"] = lambda name: f"{_MARK}{name}{_MARK}" if name in self._renamed else name

    def resolve(self, rendered: str) -> str:
        """``rendered`` with every marked identifier renamed, or restored where it is no Python name."""
        if _MARK not in rendered:
            return rendered
        self._uses_builtins = False
        resolved = _PYTHON.sub(self._resolve_part, rendered)
        return f"import builtins\n{resolved}" if self._uses_builtins else resolved

    def _resolve_part(self, part: re.Match) -> str:
        text = part.group(0)
        if part.group("import"):
            return self._resolve_import(text)
        if part.group("def"):
            return self._resolve_code(text, keywords=False)
        if part.group("code"):
            return self._resolve_code(text)
        if part.group("string") and "f" in (part.group("prefix") or "").lower():
            text = _FORMAT_FIELD.sub(lambda field: self._resolve_code(field.group(0)), text)
        return _restored(text)

    def _resolve_code(self, text: str, keywords: bool = True) -> str:
        def renamed(match: re.Match) -> str:
            name = match.group("name")
            if match.group("dot") or (keywords and match.group("keyword")):
                return _restored(match.group(0))
            self._uses_builtins |= self._renamed[name].startswith("builtins.")
            return self._renamed[name] + (match.group("keyword") or "")
        return _MARKED.sub(renamed, text)

    def _resolve_import(self, line: str) -> str:
        """An import binds the renamed name: ``from fastapi import Depends as Depends_``."""
        if _MARK not in line:
            return line
        head, statement, items = _restored(line).partition("import ")
        bound = []
        for item in items.split(","):
            source, _, alias = item.strip().partition(" as ")
            name = alias or source.partition(".")[0]
            if name not in self._renamed or f"{_MARK}{name}{_MARK}" not in line:
                bound.append(item.strip())
            elif "." in source and not alias:  # import fastapi.routing
                bound += [source, f"{name} as {free_name(name, self._renamed)}"]
            else:
                bound.append(f"{source} as {free_name(name, self._renamed)}")
        return head + statement + ", ".join(bound)


def _restored(text: str) -> str:
    return text.replace(_MARK, "")


class _MarkTemplateNames(Extension):
    """Marks the identifiers of ``environment.template_names`` in the text of a template.

    The text next to an expression is left alone: ``{{ class.name }}_list`` is one name.
    """

    def compile_key(self, source: str) -> frozenset[str]:
        """The names this extension can mark in ``source``: the rest of the model's change nothing in it."""
        return self.environment.template_names.intersection(_WORD.findall(source))

    def filter_stream(self, stream: TokenStream) -> Iterator[Token]:
        names = self.environment.template_names
        if not names:
            yield from stream
            return
        after_expression = False
        tokens = iter(stream)
        token = next(tokens, None)
        while token is not None:
            following = next(tokens, None)
            if token.type == "data":
                before_expression = following is not None and following.type == "variable_begin"
                token = Token(token.lineno, "data",
                              _marked(token.value, names, after_expression, before_expression))
            # {{ class.name }}{% if backend %}Create{% endif %}
            if token.type in ("data", "variable_end"):
                after_expression = token.type == "variable_end"
            yield token
            token = following


def _marked(text: str, names: frozenset[str], after_expression: bool, before_expression: bool) -> str:
    def mark(match: re.Match) -> str:
        partial = ((after_expression and match.start() == 0) or (before_expression and match.end() == len(text)))
        return match.group(0) if partial or match.group(0) not in names else f"{_MARK}{match.group(0)}{_MARK}"
    return _IDENTIFIER.sub(mark, text)
