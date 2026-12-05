"""OCL invariants as negative tests for the runtime probe (FastAPI only).

The FastAPI scaffold enforces a simple invariant (one attribute against a literal, a compound of
those, or a comparison of the class's own attributes) as a validator on the Create schema;
``besser.generators.pydantic_classes.ocl_utils`` decides which. For each such rule this module
finds values that break it by evaluating the generator's own validator expression on a few
candidates, and the constructibility probe's child sends a create that differs from one the app
accepted only in those values (``constructibility._probe_rules``). Every other invariant - one the
generator leaves to the handler, one the OCL converter rejected, one no candidate breaks - is a
case with a ``reason`` and becomes ``rule unverified:``: no request tested it.
"""

from __future__ import annotations

import datetime as _dt
import itertools
import json
import logging
import re
from types import SimpleNamespace

logger = logging.getLogger(__name__)

RULE_PREFIX = "rule:"
RULE_UNVERIFIED_PREFIX = "rule unverified:"

# Value combinations tried per rule that compares several attributes.
_MAX_COMBINATIONS = 512
_PAYLOAD_CHARS = 300
_BODY_CHARS = 160
_NOT_ENFORCED = ("the generator does not enforce it in the Create schema (it is not translatable into a "
                 "validator there), so the app's own code has to, and no check built a request that breaks it")


def rule_cases(domain_model) -> list[dict]:
    """One case per OCL invariant of a class: ``{"entity", "constraint", "expression"}`` plus
    ``values`` (field -> a JSON value that breaks it) or ``reason`` (why no request can test it)."""
    if domain_model is None or not (getattr(domain_model, "constraints", None)
                                    or getattr(domain_model, "conversion_issues", None)):
        return []
    from besser.generators.pydantic_classes.ocl_utils import build_constraints_map

    try:
        rules = build_constraints_map(domain_model, include_model_level=True, include_skipped=True)
        classes = {cls.name: cls for cls in domain_model.get_classes()}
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
                    values = _violating_values(rule, _attribute_types(classes.get(entity)))
                    if values is None:
                        case["reason"] = "no value of its attributes' types that breaks it was found"
                    else:
                        case["values"] = values
            cases.append(case)
    return cases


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


def _holds(expression: str, names: dict) -> bool:
    """The generator's validator expression (AST-screened by ``ocl_utils``) on ``names``."""
    return bool(eval(compile(expression, "<ocl>", "eval"), {"__builtins__": {}, "re": re}, names))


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
    expression = rule.get("python_expression") or f"v {rule.get('python_operator')} {rule.get('value_repr')}"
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
