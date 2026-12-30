"""Read a SQL ``CHECK`` as an OCL invariant body.

The subset mirrors what the SQL generators write back (``ocl_check_constraints.py``): a comparison between a
column and a literal, or an ``and`` of such comparisons. Anything else is left to the caller as a deviation,
with the reason.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import sqlglot
from sqlglot import exp

_NUMERIC = {"int", "float"}
_OPERATORS = {exp.EQ: "=", exp.NEQ: "<>", exp.LT: "<", exp.LTE: "<=", exp.GT: ">", exp.GTE: ">="}
_FLIPPED = {"=": "=", "<>": "<>", "<": ">", "<=": ">=", ">": "<", ">=": "<="}
#: String ordering depends on the collation, so strings and booleans compare for equality only.
_EQUALITY_ONLY = {"str", "bool"}


@dataclass(frozen=True)
class OclCheck:
    """``body`` is the OCL expression, or ``None`` with the ``reason`` the check is not read."""
    body: Optional[str]
    reason: str = ""


class _Unsupported(Exception):
    pass


def check_to_ocl(sqltext: str, column_types: Dict[str, str], attribute_names: Dict[str, str]) -> OclCheck:
    """Translate ``sqltext``; ``column_types`` and ``attribute_names`` are keyed by column name."""
    try:
        tree = sqlglot.parse_one(sqltext, read="mysql")
        parts = [_comparison(node, column_types, attribute_names) for node in _conjuncts(tree)]
    except _Unsupported as exc:
        return OclCheck(None, str(exc))
    except sqlglot.errors.SqlglotError:
        return OclCheck(None, "the expression cannot be parsed")
    return OclCheck(" and ".join(parts))


def _conjuncts(node: exp.Expression) -> List[exp.Expression]:
    while isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.And):
        return _conjuncts(node.left) + _conjuncts(node.right)
    return [node]


def _comparison(node: exp.Expression, types: Dict[str, str], names: Dict[str, str]) -> str:
    operator = _OPERATORS.get(type(node))
    if operator is None:
        raise _Unsupported(f"only comparisons joined by AND are read, not {type(node).__name__.upper()}")
    left, right = _unparen(node.left), _unparen(node.right)
    if isinstance(left, exp.Column) and not isinstance(right, exp.Column):
        column, literal = left, right
    elif isinstance(right, exp.Column) and not isinstance(left, exp.Column):
        column, literal, operator = right, left, _FLIPPED[operator]
    else:
        raise _Unsupported("only a comparison between one column and a literal is read")
    column_name = column.name
    if column_name not in types:
        raise _Unsupported(f"column {column_name!r} is not an attribute of the class")
    kind = types[column_name]
    if kind in _EQUALITY_ONLY and operator not in ("=", "<>"):
        raise _Unsupported(f"{kind} values are compared for equality only")
    return f"self.{names[column_name]} {operator} {_literal(literal, kind)}"


def _unparen(node: exp.Expression) -> exp.Expression:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _literal(node: exp.Expression, kind: str) -> str:
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal) and not node.this.is_string:
        node = exp.Literal.number(f"-{node.this.name}")
    if kind in _NUMERIC and isinstance(node, exp.Literal) and not node.is_string:
        return node.name
    if kind == "str" and isinstance(node, exp.Literal) and node.is_string:
        return "'" + node.name.replace("'", "''") + "'"
    if kind == "bool" and isinstance(node, exp.Boolean):
        return "true" if node.this else "false"
    raise _Unsupported(f"the literal {node.sql()} does not fit a {kind} column")
