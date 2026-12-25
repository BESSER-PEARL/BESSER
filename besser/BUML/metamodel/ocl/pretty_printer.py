"""Pretty-print B-OCL ASTs back to OCL source text.

Renders an OCL expression — or a full :class:`OCLConstraint` — to a
canonical string using the precedence hierarchy locked in by the post-grammar-
fix B-OCL grammar:

    Postfix > Unary > Mul > Add > Comp > AND > XOR > OR > IMPLIES

Parentheses are added only where strictly required by the precedence relation
between a node and its parent.
"""

from besser.BUML.metamodel.ocl.ocl import (
    OCLConstraint, OperationCallExpression, LoopExp, IfExp,
    PropertyCallExpression, VariableExp, TypeExp,
    IntegerLiteralExpression, RealLiteralExpression,
    BooleanLiteralExpression, StringLiteralExpression, DateLiteralExpression,
    EnumLiteralExpression, InfixOperator, CollectionLiteralExp, CollectionRange,
)


# Precedence — higher binds tighter.
_PREC_TOP = 0
_PREC_IMPLIES = 10
_PREC_OR = 20
_PREC_XOR = 30
_PREC_AND = 40
_PREC_EQUAL = 45
_PREC_COMP = 50
_PREC_ADD = 60
_PREC_MUL = 70
_PREC_UNARY = 80
_PREC_POSTFIX = 90

#: AST operation name -> its OCL ``->`` spelling. The visitors name these
#: after the grammar token (``INCLUDES``, ``ASSET``, ...), which is not what
#: they are called in OCL source; without this map they printed as
#: ``.INCLUDES(v)`` / ``.ASSET()`` — text that re-parses as an unrelated
#: method call instead of the collection operation it came from.
_ARROW_OPS = {
    "Size": "size",
    "IsEmpty": "isEmpty",
    "NotEmpty": "notEmpty",
    "Sum": "sum",
    "First": "first",
    "Last": "last",
    "INCLUDES": "includes",
    "EXCLUDES": "excludes",
    "UNION": "union",
    "PREPEND": "prepend",
    "APPEND": "append",
    "SYMMETRICDIFFERENCE": "symmetricDifference",
    "SUBSEQUENCE": "subSequence",
    "SUBORDEREDSET": "subOrderedSet",
    "ASSET": "asSet",
    "INTERSECTION": "intersection",
    "ISUNIQUE": "isUnique",
    "COUNT": "count",
    "INCLUDESALL": "includesAll",
    "EXCLUDESALL": "excludesAll",
    "INCLUDING": "including",
    "EXCLUDING": "excluding",
    "AT": "at",
    "MAX": "max",
    "MIN": "min",
    "FLATTEN": "flatten",
    "ASSEQUENCE": "asSequence",
    "ASBAG": "asBag",
    "ASORDEREDSET": "asOrderedSet",
}

_OP_PREC = {
    "implies": _PREC_IMPLIES,
    "or": _PREC_OR,
    "xor": _PREC_XOR,
    "and": _PREC_AND,
    "<": _PREC_COMP, ">": _PREC_COMP, "<=": _PREC_COMP, ">=": _PREC_COMP,
    "=": _PREC_EQUAL, "<>": _PREC_EQUAL,
    "+": _PREC_ADD, "-": _PREC_ADD,
    "*": _PREC_MUL, "/": _PREC_MUL,
}

_TYPE_TEST_NAMES = {
    "OCLISTYPEOF": "oclIsTypeOf",
    "OCLISKINDOF": "oclIsKindOf",
    "OCLASTYPE": "oclAsType",
}


def pretty_print(node) -> str:
    """Render an OCL AST or :class:`OCLConstraint` to OCL source text.

    For an :class:`OCLConstraint`, emits ``context <ClassName> inv: <expr>``.
    For a raw expression, emits the expression alone.
    """
    if isinstance(node, OCLConstraint):
        return f"context {node.context.name} inv: {_render(node.ast, _PREC_TOP)}"
    return _render(node, _PREC_TOP)


def _paren(text: str, child_prec: int, parent_prec: int) -> str:
    return f"({text})" if child_prec < parent_prec else text


def _render(node, parent_prec: int) -> str:
    if node is None:  # the parser builds null as None
        return "null"
    if isinstance(node, OperationCallExpression):
        return _render_operation(node, parent_prec)
    if isinstance(node, LoopExp):
        return _render_loop(node)
    if isinstance(node, IfExp):
        return _render_if(node)
    if isinstance(node, PropertyCallExpression):
        return _render_property_call(node)
    if isinstance(node, VariableExp):
        return node.name
    if isinstance(node, TypeExp):
        return node.name
    if isinstance(node, BooleanLiteralExpression):
        return _render_boolean(node.value)
    if isinstance(node, (IntegerLiteralExpression, RealLiteralExpression)):
        # A negative number is written with the unary minus.
        prec = _PREC_UNARY if str(node.value).startswith("-") else _PREC_POSTFIX
        return _paren(str(node.value), prec, parent_prec)
    if isinstance(node, CollectionLiteralExp):
        return f"{node.kind}{{{', '.join(_render_item(item) for item in node.collectionItems)}}}"
    if isinstance(node, StringLiteralExpression):
        return f"'{node.value}'"
    if isinstance(node, DateLiteralExpression):
        return str(node.value)
    if isinstance(node, EnumLiteralExpression):
        return f"{node.type.name}::{node.value.name}"
    # Fallback for bare structural-model objects (Property leaked from an
    # un-wrapped visitor) and anything else with a ``name``.
    if hasattr(node, "name"):
        return str(node.name)
    return repr(node)


def _render_item(item) -> str:
    if isinstance(item, CollectionRange):
        return f"{_render(item.first, _PREC_ADD)}..{_render(item.last, _PREC_ADD)}"
    return _render(item.value, _PREC_TOP)


def _render_boolean(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip().lower()


def _render_property_call(node: PropertyCallExpression) -> str:
    if node.source is None:
        return node.property.name
    return f"{_render(node.source, _PREC_POSTFIX)}.{node.property.name}"


def _render_operation(node: OperationCallExpression, parent_prec: int) -> str:
    op = node.operation
    args = node.arguments

    if op == "not":
        operand = _render(args[0], _PREC_UNARY)
        return _paren(f"not {operand}", _PREC_UNARY, parent_prec)

    if op == "-" and len(args) == 1:
        operand = _render(args[0], _PREC_UNARY)
        if operand.startswith("-"):  # "--" starts a comment in the editor's OCL box
            operand = f"({operand})"
        return _paren(f"-{operand}", _PREC_UNARY, parent_prec)

    if op == "ATPRE":
        return f"{_render(node.source, _PREC_POSTFIX)}@pre"

    if op == "ALLInstances":
        # OCL spec uses ``::`` for class-scoped operations.
        return f"{_render(node.source, _PREC_POSTFIX)}::allInstances()"

    if op in _ARROW_OPS:
        rendered_args = ", ".join(
            _render(a, _PREC_TOP) for a in args if not isinstance(a, InfixOperator)
        )
        return f"{_render(node.source, _PREC_POSTFIX)}->{_ARROW_OPS[op]}({rendered_args})"

    if op in _TYPE_TEST_NAMES:
        method = _TYPE_TEST_NAMES[op]
        type_arg = args[0]
        return (f"{_render(node.source, _PREC_POSTFIX)}."
                f"{method}({_render(type_arg, _PREC_TOP)})")

    # Comparison or arithmetic (3-argument shape with InfixOperator marker).
    if len(args) == 3 and isinstance(args[1], InfixOperator):
        prec = _OP_PREC.get(op, _PREC_COMP)
        left = _render(args[0], prec)
        right = _render(args[2], prec + 1)
        return _paren(f"{left} {op} {right}", prec, parent_prec)

    # Boolean binary (2-argument shape).
    if op in ("and", "or", "xor", "implies") and len(args) == 2:
        prec = _OP_PREC[op]
        left = _render(args[0], prec)
        right = _render(args[1], prec + 1)
        return _paren(f"{left} {op} {right}", prec, parent_prec)

    # Generic method-call fallback (e.g. user-defined methods).
    rendered_args = ", ".join(
        _render(a, _PREC_TOP) for a in args if not isinstance(a, InfixOperator)
    )
    if node.source is not None:
        return f"{_render(node.source, _PREC_POSTFIX)}.{op}({rendered_args})"
    return f"{op}({rendered_args})"


def _render_loop(node: LoopExp) -> str:
    src = _render(node.source, _PREC_POSTFIX) if node.source is not None else ""
    iters = ", ".join(it.name for it in node.iterator)
    body = _render(node.body[0], _PREC_TOP) if node.body else ""
    if iters:
        return f"{src}->{node.name}({iters} | {body})"
    return f"{src}->{node.name}({body})"


def _render_if(node: IfExp) -> str:
    cond = _render(node.ifCondition, _PREC_TOP)
    then_e = _render(node.thenExpression, _PREC_TOP)
    else_e = _render(node.elseCondition, _PREC_TOP)
    return f"if {cond} then {then_e} else {else_e} endif"
