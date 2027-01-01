"""``besser validate --ocl``: check the OCL constraints of the models of one file.

The check is the editor's (``check_ocl_constraint``, behind ``/validate-diagram``):
every constraint of a domain model is parsed, and the invariants are evaluated
on each object model of the same file that instantiates it. It needs the
``bocl`` evaluator (``besser[ocl]``), which is optional: without it the check
is skipped with a warning.

bocl writes an invariant, with the object model's values in it, as a Python
expression. The checker computes it only when it holds nothing but literals,
lists and operators, and gives a warning for any other. The invariants are
evaluated on the object models of a ``.py`` model, and on those of an editor
``.json`` export with ``--exec-py``. The value ranges of the attributes are
checked on the object models in both cases: the checker compares numbers.

``parse_problems`` is the part every validation runs, with or without ``--ocl``:
it parses each invariant against the model, without evaluating anything.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from besser.cli.loading import LoadedModel

# Every OCL message starts with this, then the checker's label: "[Book inv positive_pages]".
OCL_PREFIX = "OCL constraint"
_OCL_EXTRA = 'pip install "besser[ocl]"'
# A message of ``check_ocl_constraint``: an optional marker ("❌", "OCL"), the label, the rest.
_CHECKER_MESSAGE = re.compile(r"^\S*?\s*(\[[^\]]*\])\s*(.*)$", re.DOTALL)
# What an operation of the parser's tree gives when it is no truth value ('Size' of a text or a collection).
# The tree types every operation Boolean. First, Last, a cast and the calls of a method it does not know are left out:
# what they give is not known.
_GIVES = {**dict.fromkeys(("+", "-", "*", "/", "Size", "Sum"), "a number"),
          **dict.fromkeys(("ALLInstances", "UNION", "INTERSECTION", "ASSET", "APPEND", "PREPEND", "SUBSEQUENCE",
                           "SUBORDEREDSET", "SYMMETRICDIFFERENCE", "select", "reject", "collect", "closure"),
                          "a collection")}
_INVARIANT = re.compile(r"\s*context\s+\w+\s+inv\b", re.IGNORECASE)
_TAKES_CONDITIONS = ("and", "or", "xor", "implies", "not", "forAll", "exists")
# An error of ``parse_problems``: the constraint's name, its class.
_PARSE_ERROR = re.compile(rf"^{OCL_PREFIX} '([^']*)' on (\S+) does not parse: ")


class OclUnavailable(Exception):
    """What the OCL check needs is not installed; the message says what to install."""


@dataclass
class OclOutcome:
    """The OCL findings of one file, by the ``id()`` of the ``LoadedModel`` they are about."""

    errors: dict[int, list[str]] = field(default_factory=dict)
    warnings: dict[int, list[str]] = field(default_factory=dict)
    # Constraints parsed and value ranges, over all the file's domain models.
    constraints: int = 0
    # (domain model, object model) pairs the invariants were evaluated on.
    evaluations: int = 0
    # (domain model, object model) pairs left unevaluated: evaluating was not allowed.
    unevaluated: int = 0


def load_checker() -> Callable[..., dict[str, Any]]:
    """The editor's ``check_ocl_constraint``.

    Raises:
        OclUnavailable: ``bocl`` is not installed.
    """
    try:
        from besser.utilities.web_modeling_editor.backend.services.validators.ocl_checker import (
            check_ocl_constraint,
        )
    except ModuleNotFoundError as exc:
        module = (exc.name or "").split(".")[0]
        if module != "bocl":  # besser itself or a package it requires: a broken install, not a missing extra
            raise
        raise OclUnavailable(
            f"OCL constraints not checked: the OCL evaluator is not installed (missing module: "
            f"{module!r}); install it with: {_OCL_EXTRA}"
        ) from exc
    return check_ocl_constraint


def _message(entry: str) -> tuple[str, str]:
    """``entry``, a message of the checker, as (its label, the message under the stable prefix)."""
    entry = entry.strip()
    match = _CHECKER_MESSAGE.match(entry)
    if not match:
        return entry, f"{OCL_PREFIX}: {entry}"
    label, rest = match.groups()
    return label, f"{OCL_PREFIX} {label}: {rest}"


def invariant_text(constraint: Any) -> str:
    """The OCL text of an invariant, with its ``context X inv name:`` header added when it has none."""
    expression = constraint.expression or ""
    if expression.lstrip().lower().startswith("context"):
        return expression
    return f"context {constraint.context.name} inv {constraint.name}: {expression}"


def _not_true_or_false(node: Any) -> str | None:
    """What the parsed OCL expression ``node`` gives when that is certainly not true or false ("a number");
    None for a condition, and for an expression whose type the parser does not tell."""
    # pylint: disable=import-outside-toplevel
    from besser.BUML.metamodel.ocl.ocl import (
        BooleanLiteralExpression, IfExp, LiteralExpression, LoopExp, OperationCallExpression, PropertyCallExpression,
        VariableExp,
    )
    from besser.BUML.metamodel.structural import AnyType, BooleanType, Class, Enumeration, PrimitiveDataType

    if isinstance(node, IfExp):
        return _not_true_or_false(node.thenExpression) or _not_true_or_false(node.elseCondition)
    if isinstance(node, (LoopExp, OperationCallExpression)):
        operation = node.name if isinstance(node, LoopExp) else node.operation
        if operation in _TAKES_CONDITIONS:
            operands = node.body if isinstance(node, LoopExp) else node.arguments
            return next(filter(None, map(_not_true_or_false, operands)), None)
        return _GIVES.get(operation)
    if isinstance(node, LiteralExpression):
        return None if isinstance(node, BooleanLiteralExpression) else "a value"
    if isinstance(node, VariableExp):
        return "an object" if node.name == "self" else None
    if isinstance(node, PropertyCallExpression):
        given = node.property.type
        if isinstance(given, Class):
            return "a collection" if node.property.multiplicity.max > 1 else "an object"
        if isinstance(given, (PrimitiveDataType, Enumeration)) and given not in (BooleanType, AnyType):
            return f"a value of type {given.name}"
    return None


def not_a_condition(text: str, node: Any) -> str | None:
    """What the invariant ``text``, parsed as ``node``, uses in place of a condition; None when it is one. An
    ``init`` is no invariant: its value has the type of its attribute."""
    return _not_true_or_false(node) if _INVARIANT.match(text) else None


def mistaken(text: str, model: Any, context: Any) -> tuple[str | None, str | None]:
    """What the invariant ``text``, on the class ``context``, uses in place of a condition (``not_a_condition``), and
    the first name in it that is no name of the model with the one it may mean; None for what is right.

    Raises:
        BOCLSyntaxError, ValueError: It does not parse.
    """
    from besser.BUML.notations.ocl.api import likely_slips, parse_ocl  # pylint: disable=import-outside-toplevel

    disabled = logging.root.manager.disable
    logging.disable(logging.WARNING)  # the metamodel warns three times of a variable called None
    try:
        given = not_a_condition(text, parse_ocl(text, model, context_class=context).ast)
        return given, next(iter(likely_slips(text, model, context)), None)
    finally:
        logging.disable(disabled)


def parse_problems(domain_model: Any) -> tuple[list[str], list[str]]:
    """The OCL invariants of ``domain_model`` that do not parse against the model, as (errors, warnings).

    The parse is the editor's (``parse_ocl``) and resolves each name in its context class, so an
    unknown attribute or role is an error as well as a syntax error. Nothing is evaluated, and it
    needs no optional package. A failure of the parser itself is a warning: the constraint may be fine.
    """
    from besser.BUML.metamodel.structural import Class  # pylint: disable=import-outside-toplevel
    from besser.BUML.notations.ocl.api import parse_ocl  # pylint: disable=import-outside-toplevel
    from besser.BUML.notations.ocl.error_handling import BOCLSyntaxError  # pylint: disable=import-outside-toplevel

    errors, warnings = [], []
    for constraint in sorted(getattr(domain_model, "constraints", None) or (), key=lambda c: c.name):
        if str(constraint.language).upper() != "OCL" or not isinstance(constraint.context, Class):
            continue
        try:
            text = invariant_text(constraint)
            given = not_a_condition(text, parse_ocl(text, domain_model, context_class=constraint.context).ast)
            if given:
                warnings.append(f"{OCL_PREFIX} '{constraint.name}' on {constraint.context.name} is not a condition: "
                                f"it uses {given} where true or false is expected")
        except (BOCLSyntaxError, ValueError) as exc:
            reason = " ".join(str(exc).split())
            errors.append(f"{OCL_PREFIX} '{constraint.name}' on {constraint.context.name} does not parse: {reason}")
        except Exception as exc:  # noqa: BLE001 - a parser defect must not block the model
            warnings.append(f"{OCL_PREFIX} '{constraint.name}' on {constraint.context.name} not checked: "
                            f"the OCL parser failed ({type(exc).__name__}: {exc})")
    return errors, warnings


def _instantiates(object_model: Any, domain_model: Any) -> bool:
    """Whether some object of ``object_model`` is an instance of a class of ``domain_model``."""
    types = domain_model.types
    return any(getattr(obj, "classifier", None) in types for obj in object_model.objects)


def check_ocl(models: list[LoadedModel], checker: Callable[..., dict[str, Any]], evaluate: bool) -> OclOutcome:
    """Check the OCL constraints of the domain models among ``models`` with ``checker``.

    A syntax error is reported on the domain model, and so is a constraint the
    editor JSON converter dropped because it does not parse. Only with
    ``evaluate`` are the invariants evaluated (see the module docstring). An invariant an object
    model violates is reported on the object model, unless the constraint
    does not parse (it is already reported). The value ranges of the attributes
    count as constraints and are checked on the object models with or without
    ``evaluate``: the checker compares numbers. An object model is paired with
    the domain models whose classes it instantiates, or, when none match,
    with the file's only domain model.
    """
    outcome = OclOutcome()
    domains = [loaded for loaded in models if loaded.kind == "domain"]
    for domain in domains:
        syntax = checker(domain.model)
        constraints = len(syntax["valid_constraints"]) + len(syntax["invalid_constraints"])
        outcome.constraints += constraints
        if not syntax["success"] and not constraints:  # the checker itself failed
            outcome.errors.setdefault(id(domain), []).append(f"{OCL_PREFIX}s not checked: {syntax['message']}")
            continue
        broken = set()
        # Every validation reports the invariants that do not parse (``parse_problems``): not twice.
        reported = {f"[{context} inv {constraint}]" for constraint, context in
                    (_PARSE_ERROR.match(error).groups() for error in parse_problems(domain.model)[0])}
        for entry in syntax["invalid_constraints"]:
            label, message = _message(entry)
            broken.add(label)
            if label not in reported:
                outcome.errors.setdefault(id(domain), []).append(message)
        dropped = getattr(domain.model, "ocl_warnings", None) or []
        outcome.constraints += len(dropped)
        outcome.errors.setdefault(id(domain), []).extend(f"{OCL_PREFIX} dropped: {reason}" for reason in dropped)
        ranges = len(domain.model.value_range_constraints())
        outcome.constraints += ranges
        if not constraints and not ranges:
            continue
        for instance in _object_models_of(domain, domains, models):
            if evaluate or ranges:
                _evaluate(domain, instance, broken, checker, outcome, evaluate)
            if evaluate or not constraints:
                outcome.evaluations += 1
            else:
                outcome.unevaluated += 1
    return outcome


def _object_models_of(domain: LoadedModel, domains: list[LoadedModel],
                      models: list[LoadedModel]) -> list[LoadedModel]:
    """The object models among ``models`` to evaluate the invariants of ``domain`` on."""
    paired = []
    for instance in (loaded for loaded in models if loaded.kind == "object"):
        matching = [candidate for candidate in domains if _instantiates(instance.model, candidate.model)]
        if domain in matching or (not matching and len(domains) == 1):
            paired.append(instance)
    return paired


def _evaluate(domain: LoadedModel, instance: LoadedModel, broken: set[str],
              checker: Callable[..., dict[str, Any]], outcome: OclOutcome, evaluate: bool) -> None:
    """Check ``instance`` against ``domain``; skip the ``broken`` (unparsable) constraints.

    The value ranges are always checked, the invariants only with ``evaluate``.
    """
    evaluated = checker(domain.model, instance.model, evaluate=evaluate)
    if not evaluated["success"] and not (evaluated["invalid_constraints"] or evaluated["valid_constraints"]):
        outcome.errors.setdefault(id(instance), []).append(f"{OCL_PREFIX}s not evaluated: {evaluated['message']}")
        return
    for entry in evaluated["invalid_constraints"]:
        label, message = _message(entry)
        if label not in broken:
            outcome.errors.setdefault(id(instance), []).append(message)
    for entry in evaluated["warnings"]:
        outcome.warnings.setdefault(id(instance), []).append(_message(entry)[1])
