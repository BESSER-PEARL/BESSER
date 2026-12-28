"""OCL invariants as negative tests for the runtime probe (FastAPI only).

The FastAPI scaffold enforces a simple invariant (one attribute against a literal, a compound of
those, or a comparison of the class's own attributes) as a validator on the Create schema;
``besser.generators.pydantic_classes.ocl_utils`` decides which. A rule on one record that it leaves to
the check at commit (decimal arithmetic, ``implies``) is read from its parsed tree. For each such rule this module
finds values that break it by evaluating the generator's own validator expression on a few
candidates, and the constructibility probe's child sends a create that differs from one the app
accepted only in those values (``constructibility._probe_rules``). Every other invariant - one the
generator leaves to the handler, one the OCL converter rejected, one no candidate breaks - is a
case with a ``reason`` and becomes ``rule unverified:``: no request tested it.

``valid_values`` is the other half: values that satisfy the rules where the probe's own samples (a 1
for "pages > 10") do not, without which neither the class nor its rules are tested.
"""

from __future__ import annotations

import ast
import datetime as _dt
import itertools
import json
import logging
import re
from re import _constants as _sre, _parser as _sre_parser  # the standard library's own pattern parser
from types import SimpleNamespace

logger = logging.getLogger(__name__)

RULE_PREFIX = "rule:"
RULE_UNVERIFIED_PREFIX = "rule unverified:"

# Value combinations tried per rule that compares several attributes.
_MAX_COMBINATIONS = 512
# Sets of valid values for a class whose rules read a unique attribute: a new record needs a new one.
_UNIQUE_SETS = 40
_PAYLOAD_CHARS = 300
_BODY_CHARS = 160
# Arithmetic operations in one evaluated rule; with no power or shift, and literals the generator's
# screen already compiled, this bounds the size of every value an evaluation can build.
_MAX_ARITHMETIC = 32
_NUMBER_TYPES = ("int", "float")
# An integer literal in arithmetic: a hexadecimal one has no digit limit, and products of long ones are slow.
_MAX_LITERAL = 10 ** 30
# A ``matches`` pattern: its length (compiling is linear in it) and ``_pattern_cost`` (steps and memory).
_MAX_PATTERN_CHARS = 2000
_MAX_PATTERN_COST = 10_000
_ONE_CHARACTER = (_sre.LITERAL, _sre.NOT_LITERAL, _sre.IN, _sre.ANY)
_NOT_EVALUATED = ("it is not evaluated here, because its arithmetic is not provably on small numbers only (or "
                  "is too long), or its pattern is not provably quick to match, and evaluating it could take "
                  "unbounded memory or time")
_NOT_ENFORCED = ("the generator does not enforce it in the Create schema (it is not translatable into a "
                 "validator there), so the app's own code has to, and no check built a request that breaks it")


def rule_cases(domain_model) -> list[dict]:
    """One case per OCL invariant of a class: ``{"entity", "constraint", "expression"}`` plus
    ``values`` (field -> a JSON value that breaks it) or ``reason`` (why no request can test it)."""
    if domain_model is None or not (getattr(domain_model, "constraints", None)
                                    or getattr(domain_model, "conversion_issues", None)):
        return []
    try:
        classes = {cls.name: cls for cls in domain_model.get_classes()}
        rules = _rules(domain_model, classes)
    except Exception:
        logger.warning("rule check: the model's invariants could not be read", exc_info=True)
        return []
    rejected = {(issue.get("context"), issue.get("name") or "unnamed"): issue
                for issue in getattr(domain_model, "conversion_issues", None) or [] if isinstance(issue, dict)}
    cases = []
    for entity, parsed in sorted(rules.items()):
        for rule in parsed:
            name = rule.get("constraint_name") or "unnamed"
            constraint = rule.get("constraint")
            case = {"entity": entity, "constraint": name}
            if rule.get("rejected"):
                issue = rejected.get((entity, name), {})
                case["expression"] = issue.get("expression") or issue.get("original_text") or ""
                case["reason"] = ("the OCL converter rejected it (" + str(issue.get("reason") or "no reason given")
                                  + "), so the generator does not enforce it")
            else:
                case["expression"] = getattr(constraint, "expression", "") or ""
                if rule.get("skipped"):
                    case["reason"] = _NOT_ENFORCED
                else:
                    types = _attribute_types(classes.get(entity))
                    # A rule with a literal is also tried on that literal, a subject of any length.
                    evaluable = _bounded(_rule_expression(rule), types, rule.get("property"),
                                         patterns="value" not in rule)
                    values = _violating_values(rule, types) if evaluable else None
                    if not evaluable:
                        case["reason"] = _NOT_EVALUATED
                    elif values is None:
                        case["reason"] = "no value of its attributes' types that breaks it was found"
                    else:
                        case["values"] = values
            cases.append(case)
    return cases


def _rules(domain_model, classes: dict) -> dict:
    """class name -> its parsed rules. One the Create schema leaves to the check at commit (``database.py``)
    is taken from its parsed tree, where it reads one record and can be evaluated here."""
    from besser.generators.pydantic_classes.ocl_utils import build_constraints_map

    in_schema, from_tree = (build_constraints_map(domain_model, include_model_level=True, include_skipped=True,
                                                  from_tree=tree) for tree in (False, True))
    return {entity: [tree if rule.get("skipped") and _evaluable_tree(tree, _attribute_types(classes.get(entity)))
                     else rule for rule, tree in zip(rules, from_tree[entity], strict=True)]
            for entity, rules in in_schema.items()}


def _evaluable_tree(rule: dict, types: dict) -> bool:
    if rule.get("skipped"):
        return False
    expression = _rule_expression(rule)
    return _bounded(expression, types) and {
        node.id for node in ast.walk(ast.parse(expression)) if isinstance(node, ast.Name)} <= {"self", "re", "round"}


def valid_values(domain_model) -> dict:
    """class name -> sets of attribute values that satisfy every rule this module can evaluate, for the
    attributes whose usual sample (``constructibility._sample``) does not.

    The backend generator's own values for the tests it writes (``api_tests.rule_abiding_values``). A
    class with a rule this process must not evaluate (``_bounded``) is left out, as is one no values are
    found for: the probe then sends its usual samples."""
    if domain_model is None:
        return {}
    from besser.generators.backend.api_tests import rule_abiding_values

    try:
        classes = {cls.name: cls for cls in domain_model.get_classes()}
        rules = _rules(domain_model, classes)
        bounded = {name for name, cls in classes.items() if all(
            _bounded(_rule_expression(rule), _attribute_types(cls), rule.get("property"))
            for owner in (cls, *cls.all_parents()) for rule in rules.get(owner.name, [])
            if not (rule.get("skipped") or rule.get("rejected")))}
        return rule_abiding_values(domain_model, sorted(bounded), _UNIQUE_SETS, _usual_sample, rules)
    except Exception:
        logger.warning("rule check: no values could be derived from the model's invariants", exc_info=True)
        return {}


def _usual_sample(cls, attribute, ordinal: int):
    """The probe's own sample for ``attribute`` by its model type; None for a type a rule cannot be tried
    on this way (a date, an enumeration)."""
    from besser.spec_driven_agent.validation.constructibility import _sample

    kind = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}.get(
        getattr(attribute.type, "name", ""))
    return kind and _sample(attribute.name, {"type": kind, "maxLength": attribute.max_length}, 1, entity=cls.name,
                            ordinal=ordinal, unique=attribute.is_id or attribute.is_external_id)


def _attribute_types(cls) -> dict:
    """attribute name -> its type name (own and inherited attributes)."""
    if cls is None:
        return {}
    try:
        return {prop.name: getattr(prop.type, "name", "") for prop in cls.all_attributes()}
    except Exception:
        return {}


def _candidates(type_name: str, literal=None) -> list:
    """A few values of ``type_name``, around the rule's literal where it has one."""
    if type_name in ("int", "float"):
        cast = int if type_name == "int" else float
        around = []
        if isinstance(literal, (int, float)) and not isinstance(literal, bool):
            around = [literal, literal - 1, literal + 1]
        return [cast(value) for value in (*around, 0, -1, 1, 1_000_000)]
    if type_name == "str":
        return ["", "x", *([literal + "x"] if isinstance(literal, str) else [])]
    if type_name == "bool":
        return [False, True]
    if type_name == "date":
        return [_dt.date(2026, 1, 2), _dt.date(2026, 1, 1)]
    return []


def _rule_expression(rule: dict) -> str:
    """The validator expression the generator emits for ``rule``."""
    if "model_expression" in rule:
        return rule["model_expression"]
    return rule.get("python_expression") or f"v {rule.get('python_operator')} {rule.get('value_repr')}"


def _numeric(node, types: dict, field) -> bool:
    """Whether ``node`` is a number for every candidate: a number literal, an int or float
    attribute, or arithmetic on those."""
    if isinstance(node, ast.Constant):
        return (isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
                and not (isinstance(node.value, int) and abs(node.value) > _MAX_LITERAL))
    if isinstance(node, ast.Name):
        return node.id == "v" and types.get(field) in _NUMBER_TYPES
    if isinstance(node, ast.Attribute):
        return (isinstance(node.value, ast.Name) and node.value.id == "self"
                and types.get(node.attr) in _NUMBER_TYPES)
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.USub, ast.UAdd)) and _numeric(node.operand, types, field)
    if isinstance(node, ast.BinOp):
        return (isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod))
                and _numeric(node.left, types, field) and _numeric(node.right, types, field))
    return False


def _pattern_cost(items) -> int:
    """An upper estimate of the steps ``re`` takes to match the parsed pattern ``items`` on a subject
    of at most one character, above ``_MAX_PATTERN_COST`` when it is not known to be small.

    Alternatives add up and what follows multiplies; a repeated group counts once per required
    iteration (each allocates) and its own choices once per iteration, which is what makes
    ``(?:(?:x?){300}){300}`` or thirty nested ``(...)*`` slow even on an empty subject."""
    cost = 1
    for op, value in items:
        if op in (_sre.MAX_REPEAT, _sre.MIN_REPEAT, _sre.POSSESSIVE_REPEAT):
            low, high, body = value
            if not (len(body) == 1 and body[0][0] in _ONE_CHARACTER):
                times = max(low, 1)
                if times > _MAX_PATTERN_COST:
                    return _MAX_PATTERN_COST + 1
                cost *= times * _pattern_cost(body) ** times
            cost *= 2 if high > low else 1
        elif op is _sre.BRANCH:
            cost *= sum(_pattern_cost(alternative) for alternative in value[1])
        elif op is _sre.SUBPATTERN:
            cost *= _pattern_cost(value[3])
        elif op in (_sre.ASSERT, _sre.ASSERT_NOT):
            cost *= _pattern_cost(value[1])
        elif op is _sre.ATOMIC_GROUP:
            cost *= _pattern_cost(value)
        elif op not in (*_ONE_CHARACTER, _sre.AT, _sre.GROUPREF):
            return _MAX_PATTERN_COST + 1
        if cost > _MAX_PATTERN_COST:
            return _MAX_PATTERN_COST + 1
    return cost


def _quick_match(node: ast.Call) -> bool:
    """Whether ``node`` is the generator's ``re.fullmatch('<pattern>', <attribute>)`` with a pattern
    that is short and cheap: the subject is then a candidate of at most one character."""
    if len(node.args) != 2 or node.keywords:
        return False
    pattern, subject = node.args
    if not (isinstance(pattern, ast.Constant) and isinstance(pattern.value, str)
            and len(pattern.value) <= _MAX_PATTERN_CHARS and isinstance(subject, (ast.Name, ast.Attribute))):
        return False
    try:
        return _pattern_cost(_sre_parser.parse(pattern.value)) <= _MAX_PATTERN_COST
    except (re.error, RecursionError, OverflowError, ValueError):
        return False


def _rounded(node: ast.Call) -> bool:
    """Whether ``node`` is the ``round(<computed>, 9)`` a translated rule compares decimals with."""
    return (isinstance(node.func, ast.Name) and node.func.id == "round" and len(node.args) == 2
            and not node.keywords and isinstance(node.args[1], ast.Constant) and node.args[1].value == 9)


def _bounded(expression: str, types: dict, field=None, patterns: bool = True) -> bool:
    """Whether evaluating ``expression`` on candidates can only build small values, quickly.

    This process is shared, and the generator's screen allows ``*``, ``+`` and ``%`` on any operand:
    ``v * 200000000`` on a string, or ``'%2000000000d' % v``, allocates what the rule's author chose.
    So every operator that can build a larger value must have number operands (``types`` maps an
    attribute to its type name; ``field`` is the attribute ``v`` stands for), their count is capped,
    and a power, a shift or any other operator is refused. ``-``, ``/`` and ``//`` cannot grow a
    string or a list, so they are left to fail at evaluation as before. An integer literal in such
    arithmetic is at most ``_MAX_LITERAL``. A ``re.fullmatch`` must be the generator's own on a cheap
    pattern (``_quick_match``), and none is allowed when ``patterns`` is false.
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    arithmetic = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and not (_rounded(node) or patterns and _quick_match(node)):
            return False
        if not isinstance(node, ast.BinOp):
            continue
        arithmetic += 1
        if arithmetic > _MAX_ARITHMETIC:
            return False
        if isinstance(node.op, (ast.Sub, ast.Div, ast.FloorDiv)):
            continue
        if not isinstance(node.op, (ast.Add, ast.Mult, ast.Mod)) or not _numeric(node, types, field):
            return False
    return True


def _holds(expression: str, names: dict) -> bool:
    """The generator's validator expression (AST-screened by ``ocl_utils``) on ``names``."""
    return bool(eval(compile(expression, "<ocl>", "eval"), {"__builtins__": {}, "re": re, "round": round}, names))


def _json_value(value):
    return value.isoformat() if isinstance(value, _dt.date) else value


def _violating_values(rule: dict, types: dict) -> dict | None:
    """field -> a JSON value, together breaking ``rule``; None when no candidate does."""
    if "model_expression" in rule:
        fields = list(rule.get("properties") or [])
        pools = [_candidates(types.get(field, "")) for field in fields]
        if not fields or not all(pools):
            return None
        for combination in itertools.islice(itertools.product(*pools), _MAX_COMBINATIONS):
            values = dict(zip(fields, combination))
            try:
                if not _holds(rule["model_expression"], {"self": SimpleNamespace(**values)}):
                    return {field: _json_value(value) for field, value in values.items()}
            except Exception:
                continue
        return None
    field = rule.get("property")
    expression = _rule_expression(rule)
    for candidate in _candidates(types.get(field, ""), rule.get("value")):
        try:
            if not _holds(expression, {"v": candidate}):
                return {field: _json_value(candidate)}
        except Exception:
            continue
    return None


def rule_issue_text(entry: dict, rel: str) -> str | None:
    """The finding for one rule the probe's child reports, or None when the app refused it."""
    verdict = entry.get("verdict")
    if verdict == "refused":
        return None
    entity, path = entry.get("entity"), entry.get("path")
    rule = f"{entity} invariant {entry.get('constraint')} ({entry.get('expression')})"
    if verdict == "untested":
        where = f"POST {path} - " if path else ""
        return f"{RULE_UNVERIFIED_PREFIX} {rel}: {where}{rule} was not tested: {entry.get('reason')}"
    changed = ", ".join(sorted(entry.get("values") or {}))
    status = entry.get("status")
    body = (entry.get("body") or "")[:_BODY_CHARS]
    payload = json.dumps(entry.get("payload", {}), sort_keys=True)[:_PAYLOAD_CHARS]
    sent = (f"the probe sent a create that breaks it, built like one the app accepted with only {changed} "
            f"changed; attempted input: {payload}")
    if verdict == "accepted":
        seen = f"the app created the {entity} ({status})"
    elif verdict == "stored":
        seen = (f"the app answered {status} ({body}) yet stored the {entity}: its count grew. "
                "Check the rule before writing, or roll the write back when refusing")
    else:
        seen = (f"the app failed with a server error ({status}: {body}), while the same request without "
                f"the violation created a {entity}")
    return (f"{RULE_PREFIX} {rel}: POST {path} - {rule} is not enforced: {sent}; {seen}. Refuse a {entity} that "
            "breaks this rule with a 4xx (the Create schema's validator, or a check in the create handler); do "
            "not change or drop the rule itself")
