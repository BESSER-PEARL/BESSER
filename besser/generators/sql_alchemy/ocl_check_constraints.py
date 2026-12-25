"""Translate simple OCL invariants into SQL ``CHECK`` constraints.

Only a deliberately small, safe subset of OCL is translated: an invariant whose
context is a class with its own table and whose body is a comparison between
``self.<attribute>`` and a literal or another attribute of the class, or an ``and`` of such comparisons::

    context Book inv: self.pages > 0
    context Book inv: self.pages >= 1 and self.pages <= 1000
    context Book inv: self.title <> ''
    context Book inv: 0 < self.price
    context Loan inv: self.lentOn <= self.dueOn

Anything else (``or``, ``not``, navigation, collection operations, enum literals,
inherited or derived attributes, ...) is
skipped silently, with a debug log entry: a constraint that cannot be enforced
by the database is still enforced by the application-level validators.

The result is rendered by the SQLAlchemy template as
``CheckConstraint(_sa_column(<name>, <type>) <op> <literal>, name=...)`` so the
column quoting and the literal rendering are left to each SQL dialect.

``get_unique_invariants`` reads one more shape, which a unique column enforces::

    context Customer inv: Customer.allInstances()->isUnique(login)
"""

import ast
import hashlib
import logging
import math
import re
from typing import Dict, List, Optional, Tuple

from besser.BUML.metamodel.ocl.ocl import (
    BooleanLiteralExpression,
    IntegerLiteralExpression,
    OCLConstraint,
    OperationCallExpression,
    PropertyCallExpression,
    RealLiteralExpression,
    StringLiteralExpression,
    TypeExp,
    VariableExp,
)
from besser.BUML.metamodel.structural import Class, Constraint, DomainModel, Property
from besser.generators.structural_utils import is_shadowed_by_association_end

logger = logging.getLogger(__name__)

#: OCL comparison operator -> Python operator used on the SQLAlchemy column.
_COMPARISON_OPERATORS = {
    "=": "==",
    "<>": "!=",
    "<": "<",
    "<=": "<=",
    ">": ">",
    ">=": ">=",
}

#: Operator to use when the literal is on the left (``0 < self.x`` -> ``self.x > 0``).
_FLIPPED = {"==": "==", "!=": "!=", "<": ">", "<=": ">=", ">": "<", ">=": "<="}

_NUMERIC_TYPES = {"int", "float"}

#: Attribute type -> literal classes it may be compared with, and the allowed operators.
_ALLOWED_BY_TYPE = {
    "int": ((IntegerLiteralExpression, RealLiteralExpression), set(_FLIPPED)),
    "float": ((IntegerLiteralExpression, RealLiteralExpression), set(_FLIPPED)),
    # String ordering depends on the database collation: equality only.
    "str": ((StringLiteralExpression,), {"==", "!="}),
    "bool": ((BooleanLiteralExpression,), {"==", "!="}),
}

#: Attribute types whose columns every database orders, by what they can be compared with.
_ORDERED = {"int": "number", "float": "number", "date": "date", "datetime": "datetime", "time": "time"}

_INVARIANT_HEADER = re.compile(r"^\s*context\s+(\w+)\s+inv\b")

#: Longest constraint name emitted: the lowest identifier limit of the supported
#: dialects (Oracle before 12.2).
_MAX_NAME_LENGTH = 30


class _NotTranslatable(Exception):
    """Raised internally when an expression falls outside the supported subset."""


def get_check_constraints(model: DomainModel, types: Dict[str, str],
                          table_classes: List[Class]) -> Dict[str, List[Dict[str, str]]]:
    """Collect the CHECK constraints derivable from the model's OCL invariants.

    Args:
        model: The domain model whose ``constraints`` and attribute value ranges
            (``min_value`` / ``max_value``) are inspected.
        types: Attribute type name -> SQLAlchemy type expression, as used by the
            generated module (e.g. ``"int" -> "Integer_"``).
        table_classes: Classes that are mapped to their own table.

    Returns:
        Class name -> list of ``{"name": <constraint name>, "expression": <python>,
        "constraint": <the OCL constraint>}``, ordered by constraint name, where
        ``expression`` is a SQLAlchemy column expression in the generated module's
        namespace. Classes without any translatable constraint are absent.
    """
    table_class_names = {cls.name for cls in table_classes}
    result: Dict[str, List[Dict[str, str]]] = {}
    used_names = set()
    # The value ranges of int and float attributes are derived invariants. They are translated
    # from the attribute, not from their OCL text.
    range_attributes = {}
    for cls in model.get_classes():
        for attribute in cls.attributes:
            range_constraint = attribute.value_range_constraint()
            if range_constraint is not None:
                range_attributes[range_constraint] = attribute
    for constraint in sorted([*model.constraints, *range_attributes], key=lambda c: (c.context.name, c.name)):
        context = constraint.context
        if context.name not in table_class_names:
            logger.debug("OCL constraint %r skipped: class %r has no table of its own",
                         constraint.name, context.name)
            continue
        if constraint in range_attributes:
            expression = translate_value_range(range_attributes[constraint], types)
        else:
            expression = translate_constraint(constraint, model, types)
        if expression is None:
            continue
        name = constraint_name(context.name, constraint.name, used_names)
        result.setdefault(context.name, []).append({"name": name, "expression": expression, "constraint": constraint})
    return result


def get_unique_invariants(model: DomainModel, table_classes: List[Class]) -> List[Tuple[Constraint, Property]]:
    """The invariants ``<Class>.allInstances()->isUnique(<attribute>)`` a unique column enforces.

    ``<Class>`` is the context class, it has a table of its own (``table_classes``) and
    ``<attribute>`` is one of its own stored, single-valued attributes: that table then
    holds every instance and the column. Returns ``(constraint, attribute)`` pairs,
    ordered by class and constraint name.
    """
    table_class_names = {cls.name for cls in table_classes}
    result = []
    for constraint in sorted(model.constraints, key=lambda c: (c.context.name, c.name)):
        if constraint.context.name not in table_class_names:
            continue
        ocl_ast = _parse(constraint, model)
        attribute = _unique_attribute(ocl_ast, constraint.context) if ocl_ast is not None else None
        if attribute is not None:
            result.append((constraint, attribute))
    return result


def _unique_attribute(expression, context: Class) -> Optional[Property]:
    """The attribute of ``<context>.allInstances()->isUnique(<attribute>)``, else ``None``."""
    if not (isinstance(expression, OperationCallExpression) and _operator(expression) == "isunique"
            and len(expression.arguments) == 1 and isinstance(expression.arguments[0], Property)):
        return None
    source = expression.source
    if not (isinstance(source, OperationCallExpression) and _operator(source) == "allinstances"
            and isinstance(source.source, TypeExp) and source.source.name == context.name):
        return None
    try:
        attribute = _own_attribute(context, expression.arguments[0])
    except _NotTranslatable:
        return None
    return None if is_shadowed_by_association_end(attribute) else attribute


def translate_constraint(constraint, model: DomainModel, types: Dict[str, str]) -> Optional[str]:
    """Translate one OCL invariant into a SQLAlchemy column expression (as Python source).

    Returns ``None`` when the constraint is not in the supported subset.
    """
    ocl_ast = _parse(constraint, model)
    if ocl_ast is None:
        return None
    try:
        comparisons = _flatten_and(ocl_ast)
        parts = [_translate_comparison(comp, constraint.context, types) for comp in comparisons]
    except _NotTranslatable as exc:
        logger.debug("OCL constraint %r skipped: %s", constraint.name, exc)
        return None
    expression = parts[0] if len(parts) == 1 else f"_sa_and({', '.join(parts)})"
    # Defense in depth: the expression is written into a module that is executed.
    try:
        ast.parse(expression, mode="eval")
    except SyntaxError:  # pragma: no cover - every part is built from literals and repr()
        logger.debug("OCL constraint %r skipped: produced invalid Python", constraint.name)
        return None
    return expression


def translate_value_range(attribute: Property, types: Dict[str, str]) -> Optional[str]:
    """Translate the value range (``min_value`` / ``max_value``) of an attribute into a column expression.

    Returns ``None`` when the attribute's type has no column type. A derived or multi-valued attribute
    does not get here: it has no range invariant (``Property.value_range_constraint``).
    """
    type_name = attribute.type.name
    if type_name not in _NUMERIC_TYPES or type_name not in types:
        logger.debug("Value range of %r skipped: not a numeric column", attribute.name)
        return None
    column = f"_sa_column({attribute.name!r}, {types[type_name]})"
    parts = []
    if attribute.min_value is not None:
        parts.append(f"{column} >= {attribute.min_value!r}")
    if attribute.max_value is not None:
        parts.append(f"{column} <= {attribute.max_value!r}")
    return parts[0] if len(parts) == 1 else f"_sa_and({', '.join(parts)})"


def _parse(constraint, model: DomainModel):
    """Return the OCL AST of an invariant, or ``None`` if it is not an OCL invariant."""
    if isinstance(constraint, OCLConstraint):
        return constraint.ast
    if (constraint.language or "").strip().upper() != "OCL":
        logger.debug("OCL constraint %r skipped: language %r", constraint.name, constraint.language)
        return None
    text = constraint.expression or ""
    header = _INVARIANT_HEADER.match(text)
    if header is None or header.group(1) != constraint.context.name or text.count("context") != 1:
        logger.debug("OCL constraint %r skipped: not a single invariant on its context class",
                     constraint.name)
        return None
    # Deferred import: the ANTLR parser is only needed when there are constraints.
    from besser.BUML.notations.ocl.api import parse_ocl  # pylint: disable=import-outside-toplevel
    try:
        return parse_ocl(text, model, context_class=constraint.context).ast
    except Exception as exc:  # pylint: disable=broad-except
        # Translation is best effort: a constraint the parser rejects is skipped.
        logger.debug("OCL constraint %r skipped: could not be parsed (%s)", constraint.name, exc)
        return None


def _flatten_and(expression) -> list:
    """Split nested ``a and b and c`` into its operands."""
    if isinstance(expression, OperationCallExpression) and _operator(expression) == "and":
        if len(expression.arguments) != 2:
            raise _NotTranslatable("unexpected 'and' shape")
        left, right = expression.arguments
        return _flatten_and(left) + _flatten_and(right)
    return [expression]


def _operator(expression: OperationCallExpression) -> str:
    return (expression.operation or "").strip().lower()


def _translate_comparison(expression, context: Class, types: Dict[str, str]) -> str:
    if not isinstance(expression, OperationCallExpression):
        raise _NotTranslatable("not a comparison")
    operator = _COMPARISON_OPERATORS.get(_operator(expression))
    if operator is None:
        raise _NotTranslatable(f"unsupported operation {expression.operation!r}")
    # Binary infix operations are stored as [left, InfixOperator, right].
    if len(expression.arguments) != 3:
        raise _NotTranslatable("unexpected comparison shape")
    left, _, right = expression.arguments
    if _is_self_attribute(left) and _is_self_attribute(right):
        return _translate_pair(*(_own_attribute(context, side.property) for side in (left, right)), operator, types)
    if _is_self_attribute(left):
        prop_call, literal = left, right
    elif _is_self_attribute(right):
        prop_call, literal = right, left
        operator = _FLIPPED[operator]
    else:
        raise _NotTranslatable("no 'self.<attribute>' operand")

    attribute = _own_attribute(context, prop_call.property)
    type_name = attribute.type.name
    allowed = _ALLOWED_BY_TYPE.get(type_name)
    if allowed is None or type_name not in types:
        raise _NotTranslatable(f"attribute type {type_name!r} not supported")
    literal_classes, operators = allowed
    if not isinstance(literal, literal_classes):
        raise _NotTranslatable(f"operand is not a literal compatible with {type_name!r}")
    if operator not in operators:
        raise _NotTranslatable(f"operator not supported for {type_name!r}")

    value = _literal_value(literal, type_name)
    return f"_sa_column({attribute.name!r}, {types[type_name]}) {operator} {value!r}"


def _translate_pair(left: Property, right: Property, operator: str, types: Dict[str, str]) -> str:
    kinds = {_ORDERED.get(attribute.type.name) for attribute in (left, right)}
    if None in kinds or len(kinds) > 1:
        raise _NotTranslatable(f"{left.name!r} and {right.name!r} are not compared alike by every database")
    left, right = (f"_sa_column({attribute.name!r}, {types[attribute.type.name]})" for attribute in (left, right))
    return f"{left} {operator} {right}"


def _is_self_attribute(expression) -> bool:
    if not isinstance(expression, PropertyCallExpression):
        return False
    source = getattr(expression, "source", None)
    return isinstance(source, VariableExp) and source.name == "self"


def _own_attribute(context: Class, prop) -> Property:
    """The context class's own, stored, single-valued attribute named like ``prop``."""
    name = getattr(prop, "name", None)
    attribute = next((attr for attr in context.attributes if attr.name == name), None)
    if attribute is None:
        raise _NotTranslatable(f"{name!r} is not an attribute of {context.name!r} itself")
    if attribute.is_derived:
        raise _NotTranslatable(f"{name!r} is derived (computed by the application)")
    if attribute.multiplicity.max > 1:
        raise _NotTranslatable(f"{name!r} is multi-valued")
    return attribute


def _literal_value(literal, type_name: str):
    value = literal.value
    if type_name in _NUMERIC_TYPES:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            try:
                value = float(value) if isinstance(literal, RealLiteralExpression) else int(value)
            except (TypeError, ValueError) as exc:
                raise _NotTranslatable("numeric literal could not be read") from exc
        if not math.isfinite(value):
            raise _NotTranslatable("non-finite numeric literal")
        return value
    if type_name == "bool":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise _NotTranslatable("boolean literal could not be read")
    if not isinstance(value, str):
        raise _NotTranslatable("string literal could not be read")
    if "\\" in value:
        # The parser keeps OCL escapes raw; their meaning is ambiguous in SQL.
        raise _NotTranslatable("string literal with escape sequences")
    return value


def constraint_name(class_name: str, name: str, used: set, prefix: str = "ck") -> str:
    """Deterministic, dialect-safe constraint name, unique within the model."""
    base = re.sub(r"[^0-9a-zA-Z_]", "_", f"{prefix}_{class_name}_{name}").lower()
    if len(base) > _MAX_NAME_LENGTH:
        digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:6]
        base = f"{base[:_MAX_NAME_LENGTH - 7]}_{digest}"
    name, index = base, 1
    while name in used:
        index += 1
        suffix = f"_{index}"
        name = f"{base[:_MAX_NAME_LENGTH - len(suffix)]}{suffix}"
    used.add(name)
    return name
