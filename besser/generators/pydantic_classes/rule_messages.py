"""What a generated application says when a value breaks an OCL rule of the model.

The person using the application reads it, so OCL is the last resort: the description the author gave the rule,
else the comparison itself (``pages must be >= 10``), else the author's name for the rule, else the attributes it
is about. The web app turns ``must be >= 10`` and ``Constraint '<name>' violated: ...`` into words (``errorText.ts``,
``client.ts``).
"""

import ast
import re
from typing import Any, Dict, Iterable, Optional

#: The comparisons of Python, each with the one that holds when its sides change places and when it is negated.
_COMPARISONS = {
    ast.Lt: ("<", ">", ">="), ast.LtE: ("<=", ">=", ">"), ast.Gt: (">", "<", "<="),
    ast.GtE: (">=", "<=", "<"), ast.Eq: ("==", "==", "!="), ast.NotEq: ("!=", "!=", "=="),
}


def own_description(constraint, constraints: Iterable) -> Optional[str]:
    """The description of ``constraint``, or None when another rule of its class has the same one.

    The editor gives the description of a box to every rule in it: it is about all of them, and does not say which
    one was broken.
    """
    description = " ".join((constraint.description or "").split())
    if not description or getattr(constraint.context, "name", None) is None:
        return None
    shared = any(other is not constraint and other.context is constraint.context
                 and " ".join((other.description or "").split()) == description for other in constraints)
    return None if shared else description


def has_given_name(constraint) -> bool:
    """Whether the author named the rule: the editor calls one without a name ``<Class>_inv_<n>_<m>``."""
    return bool(constraint.name) and not re.fullmatch(r"\w+_inv_\d+_\d+", constraint.name)


def rule_message(constraint, parsed: Dict[str, Any], constraints: Iterable) -> str:
    """The message of a rule that ``ocl_utils`` translated to ``parsed``; ``constraints`` are those of its class."""
    # The description of a value range is derived from the range, which the comparison says as well.
    derived = constraint.name == f"{constraint.context.name}_{parsed.get('property')}_range"
    description = None if derived else own_description(constraint, constraints)
    if description:
        return description
    if 'property' in parsed:
        source = parsed.get('python_expression') or f"v {parsed['python_operator']} {parsed['value_repr']}"
        condition = _condition(ast.parse(source, mode='eval').body)
        if condition:
            return f"{parsed['property']} must be {condition}"
        named = f" '{constraint.name}'" if has_given_name(constraint) else ""
        return f"Constraint{named} violated: {parsed['message']}"
    if has_given_name(constraint):
        return ast.literal_eval(parsed['message_repr'])
    names = [name.replace("_", " ") for name in parsed['properties']]
    if len(names) == 1:
        return f"{names[0]} has a value that is not allowed"
    return f"{', '.join(names[:-1])} and {names[-1]} do not go together"


def _condition(node: ast.AST) -> Optional[str]:
    """``node`` as what the value ``v`` must be (``>= 1 and < 9``, ``yes``), or None when it is more than comparisons
    of ``v`` with literals."""
    if isinstance(node, ast.BoolOp):
        parts = [_condition(value) for value in node.values]
        # "yes" and a condition in a condition do not read as one
        if not all(parts) or any(not isinstance(value, ast.Compare) for value in node.values):
            return None
        return (" and " if isinstance(node.op, ast.And) else " or ").join(parts)
    negated = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
    if negated:
        node = node.operand
    if isinstance(node, ast.Name):
        return "no" if negated else "yes"
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return None
    left, right = node.left, node.comparators[0]
    turned = not isinstance(left, ast.Name)
    value = left if turned else right
    if not isinstance(right if turned else left, ast.Name) or not _is_literal(value):
        return None
    sign, mirrored, opposite = _COMPARISONS[type(node.ops[0])]
    if turned:
        sign = mirrored
        opposite = next(entry[2] for entry in _COMPARISONS.values() if entry[0] == sign)
    sign = opposite if negated else sign
    if isinstance(value, ast.Constant) and isinstance(value.value, bool) and sign in ("==", "!="):
        return "yes" if value.value == (sign == "==") else "no"
    return f"{sign} {ast.unparse(value)}"


def _is_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
    return isinstance(node, ast.Constant)
