"""A Jinja environment that compiles a template once per process.

A generator builds its environment on every run, and Jinja keeps compiled templates per environment, so each run
compiled the same files again: over 90% of the time of generating a web app.

Compiled code holds more than the source: the options, the kind of each filter, and the result of every filter
called on constants. All of it is in the key, or kept out of the code when it depends on the model.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Hashable

from jinja2 import Environment
from jinja2.defaults import DEFAULT_FILTERS, DEFAULT_TESTS
from jinja2.utils import _PassArg

#: Several times the number of templates BESSER has; the oldest entry leaves first.
MAX_ENTRIES = 1024

_OPTIONS = ("block_start_string", "block_end_string", "variable_start_string", "variable_end_string",
            "comment_start_string", "comment_end_string", "line_statement_prefix", "line_comment_prefix",
            "trim_blocks", "lstrip_blocks", "newline_sequence", "keep_trailing_newline", "optimized", "is_async",
            "autoescape", "finalize", "undefined")

_compiled: dict[Hashable, object] = {}
_lock = threading.Lock()


def _own(functions: dict[str, Callable], defaults: dict[str, Callable]) -> dict[str, Callable]:
    return {name: function for name, function in functions.items() if defaults.get(name) is not function}


def _not_constant(function: Callable) -> Callable:
    """``function`` as the compiler sees it: it takes the same arguments, and has no value before the render."""
    def unknown(*_args, **_kwargs):
        raise RuntimeError("known at render time only")
    pass_arg = _PassArg.from_obj(function)
    if pass_arg is not None:
        unknown.jinja_pass_arg = pass_arg
    return unknown


class CachedEnvironment(Environment):
    """An ``Environment`` that shares compiled templates with every other one of the same configuration.

    An extension whose parsing depends on its environment says how in ``compile_key(source)``.
    """

    def compile(self, source, name=None, filename=None, raw=False, defer_init=False):
        if raw or defer_init or not isinstance(source, str):
            return super().compile(source, name, filename, raw, defer_init)
        key = self._compile_key(source, name, filename)
        with _lock:
            code = _compiled.get(key)
        if code is None:
            code = Environment.compile(self._compiler(), source, name, filename)
            with _lock:
                while len(_compiled) >= MAX_ENTRIES:
                    del _compiled[next(iter(_compiled))]
                _compiled[key] = code
        return code

    def _compile_key(self, source: str, name: str | None, filename: str | None) -> Hashable:
        extensions = tuple((identifier, extension.compile_key(source) if hasattr(extension, "compile_key") else None)
                           for identifier, extension in self.extensions.items())
        functions = tuple(frozenset((key, _PassArg.from_obj(function)) for key, function in _own(own, default).items())
                          for own, default in ((self.filters, DEFAULT_FILTERS), (self.tests, DEFAULT_TESTS)))
        return (source, name, filename, type(self), extensions, functions,
                tuple(getattr(self, option) for option in _OPTIONS))

    def _compiler(self) -> Environment:
        """A copy to compile with, whose own filters and tests are left for the render: they can read the model.
        A copy, because other threads render with this environment meanwhile."""
        compiler = self.overlay()
        compiler.filters = self.filters | {name: _not_constant(own)
                                           for name, own in _own(self.filters, DEFAULT_FILTERS).items()}
        compiler.tests = self.tests | {name: _not_constant(own)
                                       for name, own in _own(self.tests, DEFAULT_TESTS).items()}
        return compiler
