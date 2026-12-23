"""
OCL Constraint Utilities for Pydantic Generator

This module uses the B-OCL parser infrastructure to extract validation
information from OCL constraint expressions for use in Pydantic field validators.

It leverages the bocl ANTLR-based visitor parser and traverses the parsed
OCL expression tree.

Three result shapes are produced:

* Field validator (single property):
  ``{'property', 'python_operator', 'value_repr', 'message', 'message_repr', ...}``
  or ``{'property', 'python_expression', 'message', 'message_repr', ...}``
* Model validator (two or more properties of the same class):
  ``{'model_expression', 'message_repr', 'validator_name', ...}``
* Skipped (collections, relationships, anything not confidently translatable):
  ``{'skipped': True}``

Every generated expression is compiled with :func:`compile` and screened with
an AST white-list before being handed to the template, so the generator can
never emit Python code that does not parse.

A related, separate function -- :func:`get_rejected_constraints_for_class` --
covers constraints that never make it as far as :func:`parse_ocl_constraint`
at all: ones the web editor's OCL converter rejected outright, which it
records on ``domain_model.conversion_issues`` instead of attaching to
``domain_model.constraints``. Both that function and the ``skipped`` path
above leave the same kind of trace comment in the generated file (see
``SKIP_COMMENT_TEMPLATE``) rather than silently dropping the rule.
"""

import ast
import logging
import re
from typing import Optional, Dict, Any, List
from antlr4 import InputStream, CommonTokenStream
from besser.BUML.notations.ocl.api import blank_comments
from besser.BUML.notations.ocl.BOCLLexer import BOCLLexer
from besser.BUML.notations.ocl.BOCLParser import BOCLParser
from besser.BUML.notations.ocl.visitor import BOCLVisitorImpl
from besser.BUML.notations.ocl.error_handling import BOCLErrorListener

from besser.BUML.metamodel.ocl.ocl import (
    OperationCallExpression, PropertyCallExpression,
    IntegerLiteralExpression, RealLiteralExpression,
    StringLiteralExpression, BooleanLiteralExpression,
    DateLiteralExpression, InfixOperator
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

#: Matches a single- or double-quoted string literal (honouring backslash escapes).
_STRING_LITERAL = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")

#: OCL constructs that cannot be expressed as a Pydantic validator on a Create model.
_COLLECTION_MARKERS = re.compile(
    r"->"
    r"|\b(?:forAll|exists|select|reject|collect|iterate|closure|allInstances"
    r"|oclIsKindOf|oclIsTypeOf|oclAsType|oclIsUndefined|oclIsNew"
    r"|isEmpty|notEmpty|implies|xor)\b"
    r"|\.\s*(?:size|sum|first|last|count|asSet|asBag|asSequence|asOrderedSet)\s*\("
)

#: OCL leftovers that must never survive into generated Python.
_RESIDUAL_OCL = re.compile(
    r"->"
    r"|\.\s*(?:matches|size|sum|toUpper|toLower|substring|indexOf|concat"
    r"|includes|excludes|oclIs\w+|oclAs\w+)\s*\("
)

#: ``<target>.matches('<regex>')`` where target is ``self.<prop>`` or the ``v`` placeholder.
_MATCHES_CALL = re.compile(
    r"(?P<target>self\s*\.\s*\w+|\bv\b)\s*\.\s*matches\s*\(\s*"
    r"(?:'(?P<sq>(?:[^'\\]|\\.)*)'|\"(?P<dq>(?:[^\"\\]|\\.)*)\")\s*\)"
)

#: A constraint body that consists of nothing but a single ``matches`` call.
_PURE_MATCHES = re.compile(
    r"^\s*self\s*\.\s*(?P<prop>\w+)\s*\.\s*matches\s*\(\s*"
    r"(?:'(?P<sq>(?:[^'\\]|\\.)*)'|\"(?P<dq>(?:[^\"\\]|\\.)*)\")\s*\)\s*$"
)

#: Names the generated validator bodies are allowed to reference.
_ALLOWED_NAMES = frozenset({'v', 'self', 're'})

#: AST nodes allowed inside a generated validator expression.
_ALLOWED_NODES = (
    ast.Expression, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.Compare, ast.Constant,
    ast.Load, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
)

#: OCL string escapes that are safe to resolve. ``\b`` is deliberately absent:
#: inside a regex it means "word boundary", not "backspace".
_OCL_ESCAPES = {'\\': '\\', "'": "'", '"': '"', 'n': '\n', 't': '\t', 'r': '\r'}

#: Emitted for a constraint this generator cannot enforce here: either it
#: reached this module but isn't expressible as a Pydantic validator
#: (``skipped``, see :func:`get_constraints_for_class`), or the web editor's
#: OCL type-checker rejected it before it ever got here (``rejected``, see
#: :func:`get_rejected_constraints_for_class`). Both paths render through
#: this one template via :func:`_format_unenforced_comment`, so the comment
#: text -- the handoff contract for the LLM agent that must implement the
#: rule elsewhere -- has a single source of truth.
SKIP_COMMENT_TEMPLATE = (
    "TODO: OCL constraint '{name}' is NOT enforced in this file.\n"
    "OCL: {expression}\n"
    "Reason: {reason}\n"
    "Fix: implement in the router handler for this operation, after loading\n"
    "related rows via the database session. Do not add this check here."
)

#: Emitted instead of :data:`SKIP_COMMENT_TEMPLATE` for a constraint the generated backend
#: checks before each commit (``besser/generators/backend/ocl_invariants.py``).
ENFORCED_AT_COMMIT_TEMPLATE = (
    "OCL constraint '{name}' is enforced when a change is committed (database.py).\n"
    "OCL: {expression}"
)

#: Emitted instead of :data:`SKIP_COMMENT_TEMPLATE` for a constraint a unique column of the
#: generated database enforces (``SQLAlchemyGenerator.get_unique_invariants``).
ENFORCED_BY_UNIQUE_COLUMN_TEMPLATE = (
    "OCL constraint '{name}' is enforced by a unique column (sql_alchemy.py).\n"
    "OCL: {expression}"
)

#: Reason text for a constraint that reached this module but could not be
#: translated (as opposed to one rejected upstream by the OCL converter,
#: which carries its own reason -- see ``get_rejected_constraints_for_class``).
_NOT_TRANSPILABLE_REASON = "not transpilable into a Pydantic validator on a single Create payload"


def _format_unenforced_comment(name: Optional[str], expression: str, reason: str) -> List[str]:
    """
    Render :data:`SKIP_COMMENT_TEMPLATE` into ready-to-emit ``#``-prefixed lines.

    Every output line -- including any newline embedded in ``expression`` or
    ``reason`` -- is prefixed individually, so nothing can slip out of comment
    context into executable code.
    """
    text = SKIP_COMMENT_TEMPLATE.format(name=name or "unnamed", expression=expression, reason=reason)
    return [f"# {line}".rstrip() for line in text.splitlines()]


def format_enforced_at_commit_comment(name: Optional[str], expression: str,
                                      template: str = ENFORCED_AT_COMMIT_TEMPLATE) -> List[str]:
    """``template`` (:data:`ENFORCED_AT_COMMIT_TEMPLATE` by default) as ``#``-prefixed lines, one prefix per line."""
    text = template.format(name=name or "unnamed", expression=expression)
    return [f"# {line}".rstrip() for line in text.splitlines()]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_ocl_constraint(constraint, domain_model) -> Optional[Dict[str, Any]]:
    """
    Parse an OCL constraint using the BESSER OCL parser and extract validation info.

    This uses the ANTLR-based parser to properly parse OCL expressions,
    similar to the B-OCL-Interpreter's update_logical_exp function, and falls
    back to a regex-based translation when the tree cannot be exploited.

    Args:
        constraint: A Constraint object from the domain model
        domain_model: The DomainModel for context resolution

    Returns:
        A dict describing a field validator, a model validator, or a skipped
        constraint (``{'skipped': True}``). Never returns broken Python.
    """
    constraint_name = getattr(constraint, 'name', None)
    expression = blank_comments(constraint.expression)
    body = _extract_expression_body(expression)

    if not body or _is_untranslatable(body):
        return {'skipped': True}

    result = _parse_with_antlr(constraint, domain_model)

    if result is None:
        result = _fallback_parse(expression)

    if result is None:
        result = _model_level_parse(body, constraint_name)

    if result is None:
        return {'skipped': True}

    # The regex parsers take any ``self.<name>``: a validator on a name the class does not have
    # stops the generated module from importing.
    context = constraint.context
    features = {feature.name for feature in context.all_attributes() | context.all_association_ends()}
    unknown = sorted(rule_attributes(result) - features)
    if unknown:
        reason = f"'{context.name}' has no attribute or association end '{unknown[0]}'"
        logger.warning("OCL constraint '%s' is not enforced: %s", constraint_name, reason)
        return {'skipped': True, 'reason': reason}

    return _finalize_result(result, constraint_name)


def get_constraints_for_class(
    constraints: set,
    class_name: str,
    domain_model,
    include_model_level: bool = False,
    include_skipped: bool = False,
) -> List[Dict[str, Any]]:
    """
    Get all parsed constraints for a specific class.

    Args:
        constraints: Set of Constraint objects from the domain model
        class_name: Name of the class to get constraints for
        domain_model: The DomainModel for parsing context
        include_model_level: Include multi-property constraints, which need a
            model-level validator. Callers that only render per-field validators
            (e.g. the Django generator) leave this off.
        include_skipped: Include untranslatable constraints as ``{'skipped': True}``
            so the caller can leave a trace comment instead of dropping them.

    Returns:
        List of parsed constraint dicts, ordered by constraint name so the
        generated code is deterministic.
    """
    parsed = []
    used_validator_names = set()

    relevant = [
        c for c in constraints
        if c.context is not None and c.context.name == class_name and c.language == "OCL"
    ]

    for constraint in sorted(relevant, key=lambda c: (c.name or "")):
        result = parse_ocl_constraint(constraint, domain_model)
        if not result:
            continue
        if result.get('skipped') and not include_skipped:
            continue
        if 'model_expression' in result and not include_model_level:
            continue
        result['constraint_name'] = constraint.name
        result['constraint'] = constraint  # what the generated validator traces back to
        if result.get('skipped'):
            result['comment_lines'] = _format_unenforced_comment(
                constraint.name, constraint.expression, result.get('reason', _NOT_TRANSPILABLE_REASON)
            )
        if 'validator_name' in result:
            result['validator_name'] = _unique_name(
                result['validator_name'], used_validator_names
            )
        parsed.append(result)

    return parsed


def get_rejected_constraints_for_class(
    conversion_issues: Optional[List[Dict[str, Any]]],
    class_name: str,
) -> List[Dict[str, Any]]:
    """
    Build trace comments for OCL invariants that never reached this module.

    The web editor's OCL type-checker records a constraint it rejects (bad
    syntax, wrong property name, ...) in ``domain_model.conversion_issues``
    instead of attaching it to ``domain_model.constraints``. That makes it
    invisible to the Pydantic generator -- and to whoever has to implement it
    -- so every issue whose ``context`` names this class gets the same
    trace-comment treatment as a skipped constraint (see
    :func:`get_constraints_for_class`).

    Args:
        conversion_issues: ``domain_model.conversion_issues`` -- a list of dicts
            with ``context``/``name``/``expression``/``reason`` keys -- or None.
        class_name: Name of the class to get rejected constraints for.

    Returns:
        List of ``{'rejected': True, 'constraint_name', 'comment_lines'}`` dicts,
        ordered by constraint name so the generated code is deterministic.
    """
    rejected = []
    for issue in conversion_issues or []:
        if issue.get('context') != class_name:
            continue
        name = issue.get('name') or 'unnamed'
        expression = issue.get('expression') or issue.get('original_text') or ''
        reason = issue.get('reason') or 'rejected by the OCL converter'
        if reason.startswith('Warning: '):
            reason = reason[len('Warning: '):]
        # The converter quotes the whole constraint back inside its reason
        # ("Invalid OCL syntax in '<expression>': Property 'x' not found..."),
        # which the comment already prints verbatim on its own OCL line. Keep
        # the diagnosis, drop the second copy.
        if expression:
            reason = reason.replace(f" in '{expression}'", "", 1)
        rejected.append({
            'rejected': True,
            'constraint_name': name,
            'comment_lines': _format_unenforced_comment(name, expression, reason),
        })

    return sorted(rejected, key=lambda r: r['constraint_name'])


def build_constraints_map(
    domain_model,
    include_model_level: bool = False,
    include_skipped: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Build a mapping from class names to their parsed OCL constraints.

    Args:
        domain_model: The DomainModel object
        include_model_level: Include multi-property (model-level) constraints
        include_skipped: Include untranslatable constraints as ``{'skipped': True}``,
            and constraints the OCL converter rejected outright -- read from
            ``domain_model.conversion_issues`` -- as ``{'rejected': True}``.

    Returns:
        Dict mapping class name -> list of parsed constraints
    """
    constraints_map = {}
    conversion_issues = getattr(domain_model, 'conversion_issues', None) if include_skipped else None

    # The value ranges of int and float attributes (min_value / max_value) are derived
    # invariants, enforced exactly like the ones written by hand.
    all_constraints = set(domain_model.constraints) | set(domain_model.value_range_constraints())

    if not all_constraints and not conversion_issues:
        return constraints_map

    for cls in domain_model.get_classes():
        class_constraints = get_constraints_for_class(
            all_constraints,
            cls.name,
            domain_model,
            include_model_level=include_model_level,
            include_skipped=include_skipped,
        )
        if conversion_issues:
            class_constraints = class_constraints + get_rejected_constraints_for_class(
                conversion_issues, cls.name
            )
        if class_constraints:
            constraints_map[cls.name] = class_constraints

    return constraints_map


#: Reason given for a rule that reads an attribute the Create and Update schemas of a backend leave out.
_SERVER_OWNED_REASON = (
    "it reads '{attribute}', which the server sets (derived or read-only): request bodies do not carry it, "
    "so the schema cannot check it"
)


def rule_attributes(parsed: Dict[str, Any]) -> set:
    """The attributes of its class a translated rule reads: its property, or each ``self.x`` of its expression."""
    if 'model_expression' in parsed:
        return set(re.findall(r"\bself\.(\w+)", parsed['model_expression']))
    return {parsed['property']} if 'property' in parsed else set()


def skip_rules_on_server_owned_attributes(constraints_map: Dict[str, List[Dict[str, Any]]], domain_model) -> None:
    """Turn each rule that reads a server-owned attribute into a skipped one, in place.

    A backend's Create and Update schemas leave out the attributes the server sets
    (``is_server_owned_attribute``). A ``field_validator`` on a field the schema does not have stops the
    module from importing, and a ``model_validator`` that reads it raises on every request: such a rule
    gets the trace comment of a rule the schemas cannot enforce instead.
    """
    from besser.generators.structural_utils import is_server_owned_attribute  # it imports this package
    for cls in domain_model.get_classes():
        entries = constraints_map.get(cls.name)
        if not entries:
            continue
        owned = {attribute.name for attribute in cls.all_attributes() if is_server_owned_attribute(attribute)}
        for index, parsed in enumerate(entries):
            if parsed.get('skipped') or parsed.get('rejected'):
                continue
            read = sorted(rule_attributes(parsed) & owned)
            if not read:
                continue
            constraint = parsed.get('constraint')
            entries[index] = {
                'skipped': True,
                'server_owned': True,
                'constraint_name': parsed.get('constraint_name'),
                'constraint': constraint,
                'comment_lines': _format_unenforced_comment(
                    parsed.get('constraint_name'), getattr(constraint, 'expression', ''),
                    _SERVER_OWNED_REASON.format(attribute=read[0])),
            }


# ---------------------------------------------------------------------------
# ANTLR-based extraction
# ---------------------------------------------------------------------------

def _parse_with_antlr(constraint, domain_model) -> Optional[Dict[str, Any]]:
    """
    Run the ANTLR visitor parser and try to extract validation info from the tree.

    Returns None when the parser errors out or the tree yields nothing usable.
    """
    try:
        input_stream = InputStream(blank_comments(constraint.expression))

        lexer = BOCLLexer(input_stream)
        lexer.removeErrorListeners()
        error_listener = BOCLErrorListener()
        lexer.addErrorListener(error_listener)

        stream = CommonTokenStream(lexer)
        parser = BOCLParser(stream)
        parser.removeErrorListeners()
        parser.addErrorListener(error_listener)

        tree = parser.oclFile()

        if error_listener.has_errors():
            return None

        visitor = BOCLVisitorImpl(domain_model, None, constraint.context)
        root = visitor.visit(tree)

        if root is None:
            return None

        return _extract_from_tree(root)
    except Exception:
        return None


def _extract_from_tree(tree) -> Optional[Dict[str, Any]]:
    """
    Extract validation info from a parsed OCL expression tree.

    Handles simple expressions of the form: self.property <operator> value
    Similar to the update_logical_exp function in B-OCL-Interpreter.

    Args:
        tree: The root of the parsed OCL expression tree

    Returns:
        Dict with validation info or None
    """
    if isinstance(tree, OperationCallExpression):
        result = _extract_from_operation(tree)
        if result:
            return result

    # Check if we need to traverse source to find the operation
    if hasattr(tree, 'source') and tree.source is not None:
        return _extract_from_tree(tree.source)

    return None


def _extract_from_operation(op_exp: OperationCallExpression) -> Optional[Dict[str, Any]]:
    """
    Extract validation info from an OperationCallExpression.

    Based on the B-OCL-Interpreter's handling in update_logical_exp.

    Args:
        op_exp: An OperationCallExpression node

    Returns:
        Dict with validation info or None
    """
    args = op_exp.arguments

    property_name = None
    operator = None
    value = None
    value_repr = None
    value_type = None

    for arg in args:
        if isinstance(arg, PropertyCallExpression):
            return None  # ``self.dept.budget``: a field of another class
        elif isinstance(arg, InfixOperator):
            operator = arg.get_infix_operator()
        elif isinstance(arg, IntegerLiteralExpression):
            value = arg.value
            value_repr = str(arg.value)
            value_type = 'int'
        elif isinstance(arg, RealLiteralExpression):
            value = arg.value
            value_repr = str(arg.value)
            value_type = 'float'
        elif isinstance(arg, StringLiteralExpression):
            value = arg.value
            value_repr = repr(arg.value)
            value_type = 'str'
        elif isinstance(arg, BooleanLiteralExpression):
            value = arg.value
            value_repr = str(arg.value)
            value_type = 'bool'
        elif isinstance(arg, DateLiteralExpression):
            value = arg.value
            value_repr = repr(str(arg.value))
            value_type = 'date'

    # Also check the referredOperation for the operator
    if operator is None and op_exp.referredOperation is not None:
        if hasattr(op_exp.referredOperation, 'get_infix_operator'):
            operator = op_exp.referredOperation.get_infix_operator()
        elif hasattr(op_exp.referredOperation, 'operator'):
            operator = op_exp.referredOperation.operator

    if property_name is None or operator is None or value is None:
        return None

    python_operator = _OPERATOR_MAP.get(operator, operator)

    return {
        'property': property_name,
        'operator': operator,
        'python_operator': python_operator,
        'value': value,
        'value_repr': value_repr,
        'value_type': value_type
    }


# ---------------------------------------------------------------------------
# Expression helpers
# ---------------------------------------------------------------------------

#: Map OCL operators to Python operators.
_OPERATOR_MAP = {
    '>': '>',
    '<': '<',
    '>=': '>=',
    '<=': '<=',
    '=': '==',
    '<>': '!='
}


def _extract_expression_body(expression: str) -> str:
    """
    Extract the OCL expression body from a full constraint string.
    """
    expression = expression.strip()
    match = re.search(
        r"context\s+\w+\s+inv(?:\s+\w+)?\s*:\s*(.+)",
        expression,
        flags=re.IGNORECASE | re.DOTALL
    )
    if match:
        return match.group(1).strip()
    return expression


def _strip_string_literals(text: str) -> str:
    """
    Blank out quoted string literals so structural checks ignore their contents.
    """
    return _STRING_LITERAL.sub("''", text)


def _is_untranslatable(body: str) -> bool:
    """
    Report whether an OCL body uses constructs the Pydantic generator cannot express.
    """
    return bool(_COLLECTION_MARKERS.search(_strip_string_literals(body)))


def _apply_outside_quotes(text: str, transform) -> str:
    """
    Apply a transformation function only to text outside quoted string literals.
    """
    pieces = []
    position = 0
    for match in _STRING_LITERAL.finditer(text):
        pieces.append(transform(text[position:match.start()]))
        pieces.append(match.group(0))
        position = match.end()
    pieces.append(transform(text[position:]))
    return "".join(pieces)


def _replace_outside_quotes(text: str, pattern: str, repl: str) -> str:
    """
    Regex replace outside quoted string literals.
    """
    return _apply_outside_quotes(text, lambda part: re.sub(pattern, repl, part))


def _collapse_whitespace_outside_quotes(text: str) -> str:
    """
    Collapse consecutive whitespace outside quoted string literals.
    """
    return _apply_outside_quotes(text, lambda part: re.sub(r"\s+", " ", part)).strip()


def _unescape_ocl_string(raw: str) -> str:
    """
    Resolve the escape sequences of an OCL string literal.

    ``\\b`` is left untouched on purpose: within a regex it is a word boundary.
    """
    out = []
    index = 0
    length = len(raw)
    while index < length:
        char = raw[index]
        if char == '\\' and index + 1 < length and raw[index + 1] in _OCL_ESCAPES:
            out.append(_OCL_ESCAPES[raw[index + 1]])
            index += 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _regex_literal(regex: str) -> str:
    """
    Render a regex as a Python literal, preferring a raw string when it is safe.

    A raw string cannot end with an odd number of backslashes and cannot contain
    its own quote character or a newline, so those cases fall back to ``repr``.
    """
    trailing_backslashes = len(regex) - len(regex.rstrip('\\'))
    if trailing_backslashes % 2 == 0 and '\n' not in regex and '\r' not in regex:
        if "'" not in regex:
            return f"r'{regex}'"
        if '"' not in regex:
            return f'r"{regex}"'
    return repr(regex)


def _translate_matches(text: str) -> str:
    """
    Translate OCL ``matches`` as a whole-string match, not a prefix match.

    ``re.match`` also permits a trailing newline when a regex ends with ``$``;
    ``re.fullmatch`` enforces the entire value without rewriting its pattern.
    """
    def replace(match: "re.Match") -> str:
        raw = match.group('sq')
        if raw is None:
            raw = match.group('dq')
        regex = _unescape_ocl_string(raw)
        target = re.sub(r"\s+", "", match.group('target'))
        return f"re.fullmatch({_regex_literal(regex)}, {target}) is not None"

    return _MATCHES_CALL.sub(replace, text)


def _normalize_operators(expression: str) -> str:
    """
    Rewrite OCL comparison operators as Python operators, outside string literals.
    """
    normalized = _replace_outside_quotes(expression, r"<>", "!=")
    normalized = _replace_outside_quotes(normalized, r"(?<![<>=!])=(?!=)", "==")
    return normalized


def _normalize_ocl_expression(expression: str, property_name: str) -> str:
    """
    Normalize an OCL expression into a Python expression for a single property.

    The property reference becomes the ``v`` placeholder used by field validators.
    """
    normalized = _normalize_operators(expression)
    normalized = _replace_outside_quotes(
        normalized,
        rf"\bself\.{re.escape(property_name)}\b",
        "v"
    )
    normalized = _collapse_whitespace_outside_quotes(normalized)
    return _translate_matches(normalized)


def _normalize_model_expression(expression: str) -> str:
    """
    Normalize an OCL expression into a Python expression that keeps ``self.<prop>``
    references, as used by model-level validators.
    """
    normalized = _normalize_operators(expression)
    normalized = _collapse_whitespace_outside_quotes(normalized)
    normalized = _replace_outside_quotes(normalized, r"\bself\s*\.\s*(\w+)", r"self.\1")
    return _translate_matches(normalized)


def _safe_identifier(name: str) -> str:
    """
    Turn a constraint name into a valid Python identifier.
    """
    identifier = re.sub(r"\W", "_", name or "")
    if not identifier:
        identifier = "constraint"
    if identifier[0].isdigit():
        identifier = f"_{identifier}"
    return identifier


def _unique_name(base: str, used: set) -> str:
    """
    Return `base`, suffixed with a counter if it has already been handed out.
    """
    candidate = base
    counter = 2
    while candidate in used:
        candidate = f"{base}_{counter}"
        counter += 1
    used.add(candidate)
    return candidate


# ---------------------------------------------------------------------------
# Regex-based parsing
# ---------------------------------------------------------------------------

def _fallback_parse(expression: str) -> Optional[Dict[str, Any]]:
    """
    Fallback regex-based parser for single-property OCL constraint expressions.
    Used when the ANTLR parser doesn't produce usable results.

    Args:
        expression: The OCL constraint expression string

    Returns:
        A dict with keys: property, operator, value, python_operator
        or for compound expressions: property, python_expression, message.
        Returns None if the expression references anything but one property.
    """
    # Extract the core OCL expression body (after "inv:")
    expression_body = _extract_expression_body(expression)
    if not expression_body:
        return None

    # Identify properties referenced in the expression
    properties = re.findall(r"\bself\.(\w+)\b", expression_body)
    if not properties:
        return None

    unique_properties = set(properties)
    if len(unique_properties) != 1:
        # Multi-property constraints are handled by _model_level_parse
        return None

    property_name = unique_properties.pop()
    multiple_references = len(properties) > 1

    # Pattern to match: self.<property> <operator> <value>
    simple_pattern = rf"self\.{re.escape(property_name)}\s*(>=|<=|<>|>|<|=)\s*(.+)"
    match = re.fullmatch(simple_pattern, expression_body.strip())
    if not match or multiple_references:
        # Handle compound expressions like "self.age > 10 and self.age < 20"
        python_expression = _normalize_ocl_expression(expression_body, property_name)
        return {
            'property': property_name,
            'python_expression': python_expression,
            'message': _build_compound_message(
                property_name, expression_body, python_expression
            )
        }

    operator = match.group(1)
    value_str = match.group(2).strip()

    python_operator = _OPERATOR_MAP.get(operator)
    if not python_operator:
        return None

    # Parse the value
    parsed_value = _parse_value(value_str)

    return {
        'property': property_name,
        'operator': operator,
        'python_operator': python_operator,
        'value': parsed_value['value'],
        'value_repr': parsed_value['repr'],
        'value_type': parsed_value['type']
    }


def _model_level_parse(body: str, constraint_name: Optional[str]) -> Optional[Dict[str, Any]]:
    """
    Build a model-level validator for constraints referencing 2+ properties
    of the same class (e.g. ``self.check_in <= self.check_out``).

    Args:
        body: The OCL expression body (already stripped of the context header)
        constraint_name: Name of the constraint, used for the validator name

    Returns:
        A dict with ``model_expression`` / ``message`` / ``validator_name`` or None
    """
    properties = re.findall(r"\bself\.(\w+)\b", body)
    if len(set(properties)) < 2:
        return None

    model_expression = _normalize_model_expression(body)
    readable = _collapse_whitespace_outside_quotes(body)

    return {
        'properties': sorted(set(properties)),
        'model_expression': model_expression,
        'validator_name': _safe_identifier(constraint_name),
        'message': _build_model_message(constraint_name, readable)
    }


def _build_compound_message(property_name: str, body: str, python_expression: str) -> str:
    """
    Build a human-readable error message for a single-property compound constraint.
    """
    pure_match = _PURE_MATCHES.match(body.strip())
    if pure_match:
        raw = pure_match.group('sq')
        if raw is None:
            raw = pure_match.group('dq')
        return f"{property_name} must match '{_unescape_ocl_string(raw)}'"

    if 're.fullmatch(' in python_expression:
        readable = _collapse_whitespace_outside_quotes(body)
        return f"{property_name} must satisfy: {readable}"

    message_expression = _replace_outside_quotes(python_expression, r"\bv\b", "")
    message_expression = _collapse_whitespace_outside_quotes(message_expression)
    return f"{property_name} must be {message_expression}"


def _build_model_message(constraint_name: Optional[str], readable: str) -> str:
    """
    Build a human-readable error message for a model-level constraint.
    """
    if constraint_name:
        return f"Constraint '{constraint_name}' violated: {readable}"
    return f"Constraint violated: {readable}"


def _parse_value(value_str: str) -> Dict[str, Any]:
    """
    Parse an OCL value and determine its type.
    """
    value_str = value_str.strip()

    # Check for integer
    try:
        int_val = int(value_str)
        return {'value': int_val, 'repr': str(int_val), 'type': 'int'}
    except ValueError:
        pass

    # Check for float
    try:
        float_val = float(value_str)
        return {'value': float_val, 'repr': str(float_val), 'type': 'float'}
    except ValueError:
        pass

    # Check for string (single quotes in OCL)
    if value_str.startswith("'") and value_str.endswith("'"):
        str_val = _unescape_ocl_string(value_str[1:-1])
        return {'value': str_val, 'repr': repr(str_val), 'type': 'str'}

    # Check for boolean
    if value_str.lower() in ('true', 'false'):
        bool_val = value_str.lower() == 'true'
        return {'value': bool_val, 'repr': str(bool_val), 'type': 'bool'}

    # Default: treat as raw value
    return {'value': value_str, 'repr': value_str, 'type': 'unknown'}


# ---------------------------------------------------------------------------
# Safety net
# ---------------------------------------------------------------------------

def _is_safe_expression(expression: str, allow_self: bool) -> bool:
    """
    Check that a generated expression parses and only uses white-listed constructs.

    ``compile(expression, '<ocl>', 'eval')`` guarantees the emitted code is at
    least syntactically valid; the AST walk additionally rejects leaked OCL
    identifiers, unknown free variables and arbitrary calls.
    """
    try:
        compile(expression, '<ocl>', 'eval')
        tree = ast.parse(expression, mode='eval')
    except (SyntaxError, ValueError):
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in _ALLOWED_NAMES:
                return False
            if node.id == 'self' and not allow_self:
                return False
        elif isinstance(node, ast.Attribute):
            # Only single-level attribute access on a white-listed name; ``v`` is a field's value, not a record.
            if not isinstance(node.value, ast.Name) or node.value.id == 'v':
                return False
        elif isinstance(node, ast.Call):
            func = node.func
            is_re_fullmatch = (
                isinstance(func, ast.Attribute)
                and func.attr == 'fullmatch'
                and isinstance(func.value, ast.Name)
                and func.value.id == 're'
            )
            if not is_re_fullmatch:
                return False
        elif not isinstance(node, _ALLOWED_NODES):
            return False

    return True


def _finalize_result(
    result: Optional[Dict[str, Any]], constraint_name: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """
    Validate a parsed constraint and enrich it with template-ready fields.

    Adds ``message_repr`` (a safely quoted Python literal, so the template never
    interpolates raw text into a quoted string) and ``uses_re``. Falls back to
    ``{'skipped': True}`` whenever the expression would not compile or still
    contains OCL syntax.
    """
    if result is None or result.get('skipped'):
        return result

    if 'model_expression' in result:
        expression = result['model_expression']
        allow_self = True
        result.setdefault('validator_name', _safe_identifier(constraint_name))
    elif 'python_expression' in result:
        expression = result['python_expression']
        allow_self = False
    else:
        expression = f"v {result['python_operator']} {result['value_repr']}"
        allow_self = False
        result.setdefault(
            'message',
            f"{result['property']} must be {result['python_operator']} {result['value_repr']}"
        )

    stripped = _strip_string_literals(expression)
    if _RESIDUAL_OCL.search(stripped) or not _is_safe_expression(expression, allow_self):
        return {'skipped': True}

    result['message_repr'] = repr(result['message'])
    result['uses_re'] = 're.fullmatch(' in stripped
    return result
