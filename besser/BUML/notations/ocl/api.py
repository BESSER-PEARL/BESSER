"""Public parsing API for B-OCL.

:func:`parse_ocl` is the canonical entry point for any consumer that needs an
OCL AST. It mirrors the wiring already used by ``OCLWrapper.evaluate`` in the
B-OCL-Interpreter, with three differences:

- It uses :class:`WrappingVisitor` so the returned AST has reconstructed
  property chains and Python ``bool`` values for boolean literals.
- It raises :class:`BOCLSyntaxError` on parse errors instead of silently
  returning a partial AST.
- It returns an :class:`OCLConstraint` so the context class is preserved for
  downstream pretty-printing and rule lookups.
"""

import re

from antlr4 import InputStream, CommonTokenStream

from besser.BUML.metamodel.ocl.ocl import OCLConstraint, OCLExpression, PropertyCallExpression, VariableExp
from besser.BUML.metamodel.structural import Class, DomainModel, Property
from besser.BUML.notations.ocl.BOCLLexer import BOCLLexer
from besser.BUML.notations.ocl.BOCLParser import BOCLParser
from besser.BUML.notations.ocl.error_handling import (
    BOCLErrorListener, BOCLSyntaxError,
)
from besser.BUML.notations.ocl.wrapping_visitor import WrappingVisitor


_CONTEXT_RE = re.compile(r"\bcontext\s+(\w+)\s*(?:\binv\b|::)")
_CONDITION_RE = re.compile(r"\b(?:inv|pre|post)\b")
_COMMENT_RE = re.compile(r"--[^\r\n]*")
#: A string literal (as in ``BOCL.g4``) or a ``--`` comment, so that a ``--`` in a string is no comment.
#: The closing quote (group 1 or 2) is optional: a quote that is never closed then matches up to where its
#: string breaks off, instead of failing there and again from each ``\'`` on the way (quadratic).
_STRING_OR_COMMENT_RE = re.compile(r"""'(?:[^'\\\r\n]|\\.)*(?:(')|\\?)|"(?:[^"\\\r\n]|\\.)*(?:(")|\\?)|--[^\r\n]*""")


def parse_ocl(text: str, model: DomainModel,
              context_class: Class = None) -> OCLConstraint:
    """Parse an OCL constraint string into a fresh AST.

    Args:
        text: The OCL source, e.g. ``"context Employee inv: self.age > 16"``.
        model: The :class:`DomainModel` used to resolve the context class and
            property bindings.
        context_class: Optional explicit context :class:`Class`. If omitted,
            the class is parsed from the ``context X inv|pre|post|init`` header
            and resolved against ``model.types``.

    Returns:
        An :class:`OCLConstraint` whose ``expression`` is the parsed AST and
        whose ``context`` is the resolved context class.

    Raises:
        BOCLSyntaxError: if the text fails to lex or parse, holds several
            invariants (see :func:`split_invariants`) or is just ``null``.
        ValueError: if the context class cannot be located in the model.
    """
    text = blank_comments(text)
    if context_class is None:
        match = _CONTEXT_RE.search(text)
        if match is None:
            raise ValueError(
                "parse_ocl: input does not contain a "
                "'context <ClassName> inv|pre|post|init' header"
            )
        ctx_name = match.group(1)
        context_class = _resolve_class(model, ctx_name)
        if context_class is None:
            raise ValueError(
                f"parse_ocl: context class {ctx_name!r} not found in domain model"
            )

    tree = _parse_tree(text)
    if len(_conditions(tree)) > 1:
        raise BOCLSyntaxError([
            "The text holds several conditions; parse each 'inv', 'pre' or 'post' with its own 'context' header"
        ])

    visitor = WrappingVisitor(model, None, context_class)
    expression = visitor.visit(tree)
    if isinstance(expression, Property):
        # ``inv: active`` is ``self.active`` with an implicit ``self``.
        navigation = PropertyCallExpression(expression.name, expression)
        navigation.source = VariableExp("self", None)
        expression = navigation
    elif not isinstance(expression, OCLExpression):
        raise BOCLSyntaxError(["A constraint needs a condition, and 'null' is not one"])

    return OCLConstraint(
        name="parsed",
        context=context_class,
        expression=expression,
        language="OCL",
    )


def likely_slips(text: str, model: DomainModel, context_class: Class) -> list[str]:
    """What to tell the user about the undeclared names in a rule :func:`parse_ocl` reads, with the name they may mean."""
    visitor = WrappingVisitor(model, None, context_class)
    visitor.visit(_parse_tree(blank_comments(text)))
    return list(dict.fromkeys(visitor.likely_slips))


def blank_comments(text: str) -> str:
    """``text`` with spaces in place of each OCL ``--`` comment; every other character keeps its position.

    The lexer has no rule for these comments: it reads ``--`` as two minus signs. A quote that is never
    closed starts no string, so a ``--`` after it is a comment: ``/* it's */ self.n > 0 -- positive`` is valid.
    """
    return _STRING_OR_COMMENT_RE.sub(
        lambda match: match.group() if match.lastindex else _COMMENT_RE.sub(_spaces, match.group()), text)


def _spaces(match: re.Match) -> str:
    return " " * len(match.group())


def with_comment_lines_above(text: str, start: int) -> int:
    """``start``, or the start of the ``--`` comment lines right above it when it begins its line."""
    line = text.rfind("\n", 0, start) + 1
    if text[line:start].strip():
        return start
    while line > 0:
        above = text.rfind("\n", 0, line - 1) + 1
        content = text[above:line].strip()
        if content and not content.startswith("--"):
            break
        line = above
    return line


def split_invariants(text: str) -> list[str]:
    """Write a ``context`` block with several conditions as one block per ``inv``, ``pre`` or ``post``.

    ``context Account inv a: self.n > 0 inv b: self.n < 100`` gives
    ``context Account inv a: self.n > 0`` and ``context Account inv b: self.n < 100``.
    A ``--`` comment goes with the condition on its line, or below it when it has a line of
    its own. Any other text, also one that does not parse, is returned as it is, in a list of one.
    """
    if len(_CONDITION_RE.findall(text)) < 2:
        return [text]
    try:
        tree = _parse_tree(blank_comments(text))
    except BOCLSyntaxError:
        return [text]
    conditions = _conditions(tree)
    if len(conditions) < 2:
        return [text]
    first = conditions[0].start.start
    context = tree.contextDeclaration() or tree.operationContract()
    header = f"{' '.join(blank_comments(text)[context.start.start:first].split())} "
    starts = [with_comment_lines_above(text, condition.start.start) for condition in conditions]
    return [text[:starts[1]].rstrip()] + [
        header + text[start:end].strip() for start, end in zip(starts[1:], [*starts[2:], len(text)])
    ]


def _parse_tree(text: str) -> BOCLParser.OclFileContext:
    """The parse tree of ``text``; raises :class:`BOCLSyntaxError` when it does not lex or parse."""
    error_listener = BOCLErrorListener()
    lexer = BOCLLexer(InputStream(text))
    lexer.removeErrorListeners()
    lexer.addErrorListener(error_listener)
    parser = BOCLParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(error_listener)
    tree = parser.oclFile()
    if error_listener.has_errors():
        raise BOCLSyntaxError(error_listener.errors)
    return tree


def _conditions(tree: BOCLParser.OclFileContext) -> list:
    """The ``inv``, ``pre`` or ``post`` nodes of ``tree``, none for an init."""
    if tree.contextDeclaration() is not None:
        return tree.contextDeclaration().constraint()
    return tree.operationContract().operationCondition() if tree.operationContract() is not None else []


def _resolve_class(model: DomainModel, name: str):
    for t in model.types:
        if isinstance(t, Class) and t.name == name:
            return t
    return None
