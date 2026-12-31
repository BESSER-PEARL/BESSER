"""The tests the backend generator writes for its own API (option ``tests``): ``tests/conftest.py``,
``tests/test_generated_api.py`` and ``tests/samples.py`` in the backend folder.

For each concrete class, ``test_generated_api.py`` creates an object with a payload that is valid for the generated
API, reads it back, finds it in the list, updates it and deletes it. The payload is built here, from the
B-UML model, by the rules the generated code follows:

- the ``<Class>Create`` fields (``templates/router.py.j2`` and the pydantic template): every client-supplied
  attribute (``is_server_owned_attribute``), and the association ends the schema requires: a to-one end on
  the side that holds the foreign key with a lower bound of 1 (a 1:1 end whose foreign key is deferred is
  optional), a many-to-many end with a lower bound (its minimum number of ids), an end through an
  association class with a lower bound (link objects ``{"target": id, ...}``);
- the objects those ends name are created first, in dependency order, each with its own required ends; an
  abstract class is stood for by a concrete subclass (joined inheritance: a subclass row is a parent row);
- the OCL constraints the Create schema enforces (``ocl_utils.build_constraints_map``, as the pydantic
  generator calls it) are evaluated here on the candidate values, so the payload satisfies them: numeric
  comparisons, ``matches('regex')`` and expressions over several attributes;
- deleting an object that a related object needs (a lower bound on this class's end) is refused with 409:
  the test expects that refusal.

A read-only attribute (``is_read_only``) is the server's to set, so the test also sends a value for it, on
the update and on a second create, and expects that value not to be stored. The value sent is chosen when
the test runs, other than the one the server holds, and nothing is expected of what the server stores
instead: a default, or what hand-written code computes. A password (``is_password_field``) is posted, but
neither compared nor updated: no answer carries it and PUT ignores it.

``samples.py`` gives hand-written tests the same payloads at run time: ``make(client, "<Class>", **values)``
posts a valid object after the objects its required ends name, each call with fresh values, and ``seed``
fills a database with linked objects of every class.

A class for which no valid payload can be derived gets a skipped test that says why, never a failing one.
The Spec-Driven Agent's ``validation/constructibility.py`` builds payloads too, but at run time from the
running app's OpenAPI schemas; it shares only ``rule_abiding_values``, because no schema states the OCL rules.
"""

from __future__ import annotations

import ast
import enum
import itertools
import logging
import os
import re
import types
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Callable

from jinja2 import Environment, FileSystemLoader

from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY, AssociationClass, Class, DomainModel, Enumeration, Property,
)
from besser.generators.backend.api_generator import get_association_classes, get_pk_names
from besser.generators.backend.ocl_invariants import collect_invariants
from besser.generators.pydantic_classes.ocl_utils import build_constraints_map, skip_rules_on_server_owned_attributes
from besser.generators.structural_utils import (
    end_key,
    get_demanded_ends,
    is_password_field,
    is_many_valued,
    is_server_owned_attribute,
    is_shadowed_by_association_end,
)
from besser.utilities.template_cache import CachedEnvironment

logger = logging.getLogger(__name__)

_TEMPLATES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
TESTS_FOLDER = "tests"

# Objects one test may create, prerequisites included: a deeper chain of required ends is skipped.
_MAX_OBJECTS = 30
# Value combinations tried for one OCL constraint over several attributes.
_MAX_COMBINATIONS = 5000
_BASE_DATE = date(2024, 1, 1)
# Attribute types whose value the read-back compares; an enumeration reads back as its value, the others
# (timedelta, any) in a database-dependent form.
_COMPARED_TYPES = ("str", "string", "int", "integer", "float", "bool", "boolean", "date", "datetime", "time")
_UPDATE_ORDER = ("str", "string", "int", "integer", "float", "date", "datetime", "time", "bool", "boolean")
# Two values a test may send for a read-only attribute, by type: it sends the one the server does not hold.
# Numbers no default or computed total is likely to equal. A date or a time is not probed: it reads back
# in a database-dependent form, so "not the sent value" would prove nothing.
_READ_ONLY_TEXTS = ["sent by the client", "sent by the client again"]
_READ_ONLY_PROBES = {
    "str": _READ_ONLY_TEXTS, "string": _READ_ONLY_TEXTS,
    "int": [987654, 987655], "integer": [987654, 987655], "float": [987654.5, 987655.5],
    "bool": [True, False], "boolean": [True, False],
}


class _Unbuildable(Exception):
    """No valid payload can be derived; the message is the skip reason."""


@dataclass
class _Object:
    """One object a test creates: the python variable that holds its id and the payload it is posted with."""

    var: str
    cls: Class
    fields: list[tuple[str, str]]  # (field, python source of its value), in payload order
    values: dict[str, Any]  # attribute -> python value, as the API validates it
    links: list[tuple[Any, Property]] = field(default_factory=list)  # (association, far end) linked at creation
    # Per required end: (field, shape, variables of the objects created for it, attributes of each link)
    ends: list[tuple[str, str, list[str], list[dict]]] = field(default_factory=list)


@dataclass
class _ClassTest:
    """The test of one class: rendered lines, or the reason it is skipped."""

    name: str
    cls: Class
    lines: list[str] = field(default_factory=list)
    skip: str | None = None

    @property
    def skip_source(self) -> str:
        return repr(self.skip)

    @property
    def probes_read_only(self) -> bool:
        """Whether the test sends read-only attributes, so the file needs the helpers that check them."""
        return any(line.startswith("read_only = ") for line in self.lines)


# ── values ─────────────────────────────────────────────────────────────────


def _type_name(attribute: Property) -> str:
    return "enum" if isinstance(attribute.type, Enumeration) else getattr(attribute.type, "name", "")


def _json_source(value: Any) -> str:
    """The python source of ``value`` as the JSON payload carries it."""
    if isinstance(value, list):
        return f"[{', '.join(map(_json_source, value))}]"
    if isinstance(value, enum.Enum):
        return repr(value.name)
    if isinstance(value, (date, datetime, time)):
        return repr(value.isoformat())
    if isinstance(value, timedelta):
        return repr(int(value.total_seconds()))
    return repr(value)


def _regex_sample(pattern: str, variant: int) -> str | None:
    """A string matching ``pattern``, varied by ``variant``; None when the pattern is beyond this sampler."""
    import re._parser as sre_parse  # noqa: PLC0415  (stdlib: the parser ``re`` compiles with)

    try:
        parsed = sre_parse.parse(pattern)
    except re.error:
        return None
    categories = {
        sre_parse.CATEGORY_DIGIT: "1234567890", sre_parse.CATEGORY_WORD: "abcdefghXYZ_01",
        sre_parse.CATEGORY_SPACE: " ", sre_parse.CATEGORY_NOT_DIGIT: "abcxyz",
        sre_parse.CATEGORY_NOT_WORD: "-.!", sre_parse.CATEGORY_NOT_SPACE: "abc123",
    }
    position = [variant]

    def pick(options: str) -> str:
        position[0] += 1
        return options[position[0] % len(options)]

    def char_set(items) -> str | None:
        if items and items[0][0] == sre_parse.NEGATE:
            excluded = set()
            for op, av in items[1:]:
                if op == sre_parse.LITERAL:
                    excluded.add(chr(av))
                elif op == sre_parse.RANGE:
                    excluded.update(chr(c) for c in range(av[0], av[1] + 1))
                else:
                    return None
            options = "".join(c for c in "abcxyzABC123" if c not in excluded)
            return options or None
        options = ""
        for op, av in items:
            if op == sre_parse.LITERAL:
                options += chr(av)
            elif op == sre_parse.RANGE:
                options += "".join(chr(c) for c in range(av[0], min(av[1], av[0] + 9) + 1))
            elif op == sre_parse.CATEGORY and av in categories:
                options += categories[av]
            else:
                return None
        return options or None

    def render(sequence) -> str | None:
        out = []
        for op, av in sequence:
            if op == sre_parse.LITERAL:
                out.append(chr(av))
            elif op == sre_parse.ANY:
                out.append(pick("abcxyz"))
            elif op == sre_parse.IN:
                options = char_set(av)
                if options is None:
                    return None
                out.append(pick(options))
            elif op in (sre_parse.MAX_REPEAT, sre_parse.MIN_REPEAT):
                low, high, inner = av
                count = max(low, 1) if high != 0 else 0
                if high is not sre_parse.MAXREPEAT:
                    count = min(count, high)
                for _ in range(count):
                    part = render(inner)
                    if part is None:
                        return None
                    out.append(part)
            elif op == sre_parse.SUBPATTERN:
                part = render(av[-1])
                if part is None:
                    return None
                out.append(part)
            elif op == sre_parse.BRANCH:
                part = render(av[1][0])
                if part is None:
                    return None
                out.append(part)
            elif op == sre_parse.AT:
                continue
            else:
                return None
        return "".join(out)

    return render(parsed)


def _constants(expressions: list[str]) -> tuple[list[float], list[str], list[str]]:
    """The numeric and string constants of ``expressions`` and the patterns they ``re.fullmatch``."""
    numbers: list[float] = []
    strings: list[str] = []
    patterns: list[str] = []
    for source in expressions:
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) \
                    and isinstance(node.args[0].value, str):
                patterns.append(node.args[0].value)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
                    and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) \
                    and not isinstance(node.operand.value, bool):
                numbers.append(-node.operand.value)
            elif isinstance(node, ast.Constant):
                if isinstance(node.value, bool):
                    continue
                if isinstance(node.value, (int, float)):
                    numbers.append(node.value)
                elif isinstance(node.value, str):
                    strings.append(node.value)
    return numbers, [s for s in strings if s not in patterns], patterns


def _unique(values: list) -> list:
    seen: list = []
    for value in values:
        if not any(type(value) is type(other) and value == other for other in seen):
            seen.append(value)
    return seen


def _fitted(text: str, attribute: Property) -> str:
    """``text`` cut to the ``max_length`` of ``attribute``, keeping its end: the number that tells objects apart."""
    return text if attribute.max_length is None else text[-attribute.max_length:]


def _candidates(cls: Class, attribute: Property, ordinal: int, expressions: list[str]) -> list | None:
    """The values tried for ``attribute`` of an object numbered ``ordinal``, the likeliest first; None for a
    type no value is generated for."""
    values = _single_values(cls, attribute, ordinal, expressions)
    if values and is_many_valued(attribute):
        return [[values[n % len(values)] for n in range(max(attribute.multiplicity.min, 1))]]
    return values


def _single_values(cls: Class, attribute: Property, ordinal: int, expressions: list[str]) -> list | None:
    kind = _type_name(attribute)
    numbers, strings, patterns = _constants(expressions)
    if kind == "enum":
        members = enum.Enum(attribute.type.name, {literal.name: literal.name for literal in attribute.type.literals})
        # The default first: a literal, or its name, qualified or not ("Status.TODO").
        default = str(getattr(attribute.default_value, "name", attribute.default_value)).rsplit(".", 1)[-1]
        return sorted(members, key=lambda member: (member.name != default, member.name))
    if kind in ("str", "string"):
        first = (f"{cls.name.lower()}-{attribute.name.lower()}-{ordinal}" if attribute.is_id
                 else f"{cls.name} {attribute.name} {ordinal}")
        samples = [_regex_sample(pattern, ordinal + shift) for pattern in patterns for shift in range(4)]
        options = [*(s for s in samples if s is not None), first, *strings, f"{first}x", "x" * 10, ""]
        return _unique([_fitted(option, attribute) for option in options])
    if kind in ("int", "integer"):
        ints = [int(n) for n in numbers]
        derived = [v for n in ints for v in (n + ordinal, n, n + 1, n - 1, n * 2, n + 10, n - 10, n + 100)]
        return _unique([ordinal, *derived, 0, 1, 10, 100, 1000, -1, ordinal + 1000])
    if kind == "float":
        derived = [float(v) for n in numbers for v in (n + ordinal, n, n + 0.5, n - 0.5, n + 1, n - 1, n * 2, n + 10)]
        floats = _unique([ordinal + 0.5, *derived, 0.5, 1.0, 10.0, 100.0, 0.0, -1.0, ordinal + 1000.5])
        if attribute.precision is None:
            return floats
        # A float stored in DECIMAL(precision, scale) must fit it, and read back as sent.
        room = 10 ** (attribute.precision - attribute.scale)
        return [value for value in floats if round(value, attribute.scale) == value and abs(value) < room]
    if kind in ("bool", "boolean"):
        return [True, False]
    if kind == "date":
        return [_BASE_DATE + timedelta(days=ordinal + shift) for shift in (0, 365, -365, 30, -30, 3650)]
    if kind == "datetime":
        start = datetime(_BASE_DATE.year, _BASE_DATE.month, _BASE_DATE.day, 9, 30)
        return [start + timedelta(days=ordinal + shift) for shift in (0, 365, -365, 30, -30, 3650)]
    if kind == "time":
        return [time(9, 30), time(12, 0), time(18, 45), time(0, 15), time(23, 30)]
    if kind == "timedelta":
        return [timedelta(hours=1), timedelta(days=1), timedelta(0)]
    if kind == "any":
        return [f"{cls.name} {attribute.name} {ordinal}"]
    return None


@dataclass(frozen=True)
class _Constraint:
    name: str
    attributes: tuple[str, ...]
    source: str  # a python expression over ``v`` (one attribute) or ``self``
    on_value: bool


def _class_constraints(cls: Class, constraints_map: dict) -> list[_Constraint]:
    """The OCL constraints the ``<cls>Create`` schema enforces: its own and its parents'."""
    found = []
    for owner in [cls, *sorted(cls.all_parents(), key=lambda parent: parent.name)]:
        for parsed in constraints_map.get(owner.name, []):
            if parsed.get("skipped") or parsed.get("rejected"):
                continue
            name = parsed.get("constraint_name") or "unnamed"
            if "model_expression" in parsed:
                source = parsed["model_expression"]
                names = tuple(sorted(set(re.findall(r"\bself\.(\w+)", source))))
                found.append(_Constraint(name, names, source, False))
            elif "property" in parsed:
                source = parsed.get("python_expression") or f"v {parsed['python_operator']} {parsed['value_repr']}"
                found.append(_Constraint(name, (parsed["property"],), source, True))
    return found


def _holds(constraint: _Constraint, values: dict[str, Any]) -> bool:
    """Whether the validator the pydantic generator writes for ``constraint`` accepts ``values``. The source
    passed its AST white-list (names ``v``, ``self``, ``re``; no calls but ``re.fullmatch``, and ``round`` in a
    rule checked at commit)."""
    if any(name not in values for name in constraint.attributes):
        return False
    scope: dict[str, Any] = {"re": re, "round": round}
    if constraint.on_value:
        scope["v"] = values[constraint.attributes[0]]
    else:
        scope["self"] = types.SimpleNamespace(**values)
    try:
        return bool(eval(constraint.source, {"__builtins__": {}}, scope))  # noqa: S307 (white-listed source)
    except Exception:  # a validator that raises rejects the payload too
        return False


def _satisfy(constraints: list[_Constraint], candidates: dict[str, list], values: dict[str, Any],
             owner: str) -> dict[str, Any]:
    """``values`` changed where needed so that every constraint holds."""
    values = dict(values)
    for _ in range(2 * len(constraints) + 1):
        failing = [constraint for constraint in constraints if not _holds(constraint, values)]
        if not failing:
            return values
        constraint = failing[0]
        names = [name for name in constraint.attributes if name in candidates]
        if len(names) != len(constraint.attributes):
            raise _Unbuildable(f"the OCL constraint '{constraint.name}' of {owner} reads a value the payload "
                               "does not carry")
        touching = [other for other in constraints if set(other.attributes) & set(names)]
        for combination in itertools.islice(itertools.product(*(candidates[name] for name in names)),
                                            _MAX_COMBINATIONS):
            trial = {**values, **dict(zip(names, combination))}
            if all(_holds(other, trial) for other in touching):
                values = trial
                break
        else:
            raise _Unbuildable(f"no value found that satisfies the OCL constraint '{constraint.name}' of {owner}")
    raise _Unbuildable(f"no values found that satisfy the OCL constraints of {owner} together")


# ── the model as the generated API reads it ────────────────────────────────


class _ApiShape:
    """What the generated API asks of each class, read from the model once."""

    def __init__(self, model: DomainModel, http_methods: list[str]):
        self.model = model
        self.http_methods = set(http_methods)
        self.demanded = get_demanded_ends(model)
        self.assoc_classes = get_association_classes(model)
        self.link_class = {info["association"]: name for name, info in self.assoc_classes.items()}
        self.pk_names = get_pk_names(model)
        self.constraints_map = build_constraints_map(model, include_model_level=True, include_skipped=True)
        skip_rules_on_server_owned_attributes(self.constraints_map, model)
        # The rules database.py checks when a change is committed (ocl_invariants): they read related
        # objects, which no payload derived here is known to satisfy.
        self.commit_rules: dict[str, list[str]] = {}
        for invariant in collect_invariants(model):
            self.commit_rules.setdefault(invariant["class_name"], []).append(invariant["name"])
        self.classes = {cls.name: cls for cls in model.get_classes()}

    def attributes(self, cls: Class) -> list[Property]:
        """The client-supplied attributes of ``cls``, inherited ones included, by name."""
        found = {}
        for owner in [*sorted(cls.all_parents(), key=lambda parent: parent.name), cls]:
            for attribute in owner.attributes:
                if not is_server_owned_attribute(attribute) and not is_shadowed_by_association_end(attribute):
                    found[attribute.name] = attribute
        return [found[name] for name in sorted(found)]

    def read_only_probes(self, cls: Class) -> dict[str, list]:
        """Two values to send for each read-only attribute of ``cls``, inherited ones included, by name; an
        attribute with fewer than two possible values, or of a type that is not compared, is left out."""
        probes = {}
        for owner in [*sorted(cls.all_parents(), key=lambda parent: parent.name), cls]:
            for attribute in owner.attributes:
                if not attribute.is_read_only or attribute.is_id:
                    continue
                if isinstance(attribute.type, Enumeration):
                    values = sorted(literal.name for literal in attribute.type.literals)[:2]
                else:
                    values = _READ_ONLY_PROBES.get(_type_name(attribute), [])
                if len(values) == 2:
                    probes[attribute.name] = values
        return {name: probes[name] for name in sorted(probes)}

    def is_creatable(self, cls: Class) -> bool:
        return not cls.is_abstract and not isinstance(cls, AssociationClass)

    def stand_ins(self, cls: Class) -> list[Class]:
        """The classes whose objects can stand for a ``cls``: itself when concrete, then its concrete
        subclasses, by name."""
        found = [cls] if self.is_creatable(cls) else []
        found += [sub for sub in sorted(cls.all_specializations(), key=lambda sub: sub.name) if self.is_creatable(sub)]
        return found

    def required_ends(self, cls: Class) -> list[tuple[Any, Property, int, str]]:
        """The association ends ``<cls>Create`` requires: (association, far end, how many, shape) with shape
        ``id``, ``ids`` or ``links``, by field name."""
        required = {}
        for owner in [cls, *sorted(cls.all_parents(), key=lambda parent: parent.name)]:
            for association in sorted(owner.associations, key=lambda assoc: assoc.name):
                ends = sorted(association.ends, key=lambda end: end.name)
                if len(ends) != 2:
                    continue
                # A class linked to itself is at both ends
                for far in ends if ends[0].type is ends[1].type else [end for end in ends if end.type is not owner]:
                    shape = self._required_shape(association, far)
                    if shape:
                        required[far.name] = (association, far, max(far.multiplicity.min, 1), shape)
        return [required[name] for name in sorted(required)]

    def _required_shape(self, association, far: Property) -> str | None:
        if end_key(far) not in self.demanded:
            return None
        if association.name in self.link_class:
            return "links"
        return "ids" if far.multiplicity.max > 1 else "id"

    def guards(self, association, far: Property) -> bool:
        """Whether the objects at ``far`` of ``association`` need at least one object at its other end: the
        generated delete of that object refuses to leave them without (``lower_bound_guards`` in
        ``router.py.j2``; never for a self association, whose ends it does not tell apart)."""
        ends = list(association.ends)
        if len(ends) != 2 or ends[0].type is ends[1].type:
            return False
        near = ends[0] if ends[1] is far else ends[1]
        whole = near.is_composite and near.multiplicity.max <= 1 and association.name not in self.link_class
        return far.is_navigable and near.multiplicity.min > 0 and not whole


# ── one test ───────────────────────────────────────────────────────────────


class _Planner:
    """The objects one test creates, prerequisites first."""

    def __init__(self, shape: _ApiShape):
        self.shape = shape
        self.objects: list[_Object] = []
        self.used: set[tuple[str, str]] = set()  # unique attribute values already taken

    def _state(self):
        return len(self.objects), set(self.used)

    def _restore(self, state) -> None:
        del self.objects[state[0]:]
        self.used = state[1]

    def values(self, cls: Class, ordinal: int, check_constraints: bool = True) -> dict[str, Any]:
        """Valid attribute values for an object of ``cls`` numbered ``ordinal``."""
        constraints = _class_constraints(cls, self.shape.constraints_map) if check_constraints else []
        candidates: dict[str, list] = {}
        for attribute in self.shape.attributes(cls):
            expressions = [c.source for c in constraints if attribute.name in c.attributes]
            options = _candidates(cls, attribute, ordinal, expressions)
            if options is None:
                raise _Unbuildable(f"{cls.name}.{attribute.name} has type {_type_name(attribute)}, "
                                   "for which no test value is generated")
            if attribute.is_id or attribute.is_external_id:
                options = [v for v in options if (attribute.name, _json_source(v)) not in self.used]
            if not options:
                raise _Unbuildable(f"no unused value for the unique {cls.name}.{attribute.name}")
            candidates[attribute.name] = options
        values = _satisfy(constraints, candidates, {name: options[0] for name, options in candidates.items()},
                          cls.name)
        for attribute in self.shape.attributes(cls):
            if attribute.is_id or attribute.is_external_id:
                self.used.add((attribute.name, _json_source(values[attribute.name])))
        return values

    def build(self, cls: Class, chain: tuple[str, ...] = ()) -> _Object:
        """Plan an object of ``cls`` after the objects its required ends name."""
        chain = (*chain, cls.name)
        fields: list[tuple[str, str]] = []
        links = []
        ends = []
        for association, far, count, kind in self.shape.required_ends(cls):
            targets = [self._prerequisite(far, chain) for _ in range(count)]
            links.append((association, far))
            link_values = []
            if kind == "id":
                fields.append((far.name, targets[0]))
            elif kind == "ids":
                fields.append((far.name, f"[{', '.join(targets)}]"))
            else:
                link_class = self.shape.classes[self.shape.link_class[association.name]]
                items = []
                for target in targets:
                    ordinal = len(self.objects) + 1
                    attrs = self.values(link_class, ordinal, check_constraints=False)
                    link_values.append(attrs)
                    link_attrs = "".join(f", {name!r}: {_json_source(value)}" for name, value in attrs.items())
                    items.append(f"{{'target': {target}{link_attrs}}}")
                fields.append((far.name, f"[{', '.join(items)}]"))
            ends.append((far.name, kind, targets, link_values))
        if len(self.objects) >= _MAX_OBJECTS:
            raise _Unbuildable(f"more than {_MAX_OBJECTS} objects would be created first")
        ordinal = len(self.objects) + 1
        values = self.values(cls, ordinal)
        payload = [(name, _json_source(value)) for name, value in values.items()]
        obj = _Object(var=f"{cls.name.lower()}_{ordinal}", cls=cls, fields=sorted(payload + fields),
                      values=values, links=links, ends=ends)
        self.objects.append(obj)
        return obj

    def _prerequisite(self, far: Property, chain: tuple[str, ...]) -> str:
        """The variable holding the id of a new object that can stand at ``far``."""
        target = far.type
        stand_ins = self.shape.stand_ins(target)
        if not stand_ins:
            raise _Unbuildable(f"{chain[-1]} requires a {target.name} ({far.name}), and {target.name} has no "
                               "class the API can create")
        reason = ""
        for stand_in in stand_ins:
            if stand_in.name in chain:
                reason = (f"{' -> '.join(chain)} -> {stand_in.name}: a cycle of required association ends, so "
                          "none of them can be created first")
                continue
            state = self._state()
            try:
                return self.build(stand_in, chain).var
            except _Unbuildable as exc:
                self._restore(state)
                reason = str(exc)
        raise _Unbuildable(reason)


def _read_together(constraints: list[_Constraint], names: set[str]) -> set[str]:
    """``names`` and every attribute a chain of ``constraints`` ties to them."""
    while more := {name for c in constraints if names & set(c.attributes) for name in c.attributes} - names:
        names = names | more
    return names


def rule_abiding_values(model: DomainModel, classes: list[str], count: int,
                        usual: Callable[[Class, Property, int], Any],
                        constraints_map: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    """For each of ``classes`` whose OCL constraints refuse a caller's ``usual`` values (of an attribute, for an
    object by its number): up to ``count`` sets of JSON values that satisfy all of them together, each naming only
    the attributes the refusing constraints depend on. The sets differ in a unique attribute; one set is enough for
    a class without one. A class no values are found for is left out. ``constraints_map`` holds the constraints
    (``build_constraints_map``), also those checked at commit."""
    shape = _ApiShape(model, ["POST"])
    skip_rules_on_server_owned_attributes(constraints_map, model)
    shape.constraints_map = constraints_map
    found: dict[str, list[dict[str, Any]]] = {}
    for name in sorted(classes):
        cls = shape.classes.get(name)
        if cls is None or not shape.is_creatable(cls):
            continue
        attributes = shape.attributes(cls)
        constraints = _class_constraints(cls, shape.constraints_map)
        # The first and the last object: a usual value may grow with the number.
        samples = [{a.name: usual(cls, a, ordinal) for a in attributes} for ordinal in (1, count)]
        read = _read_together(constraints, {name for c in constraints for name in c.attributes
                                            if not all(_holds(c, values) for values in samples)})
        if not read:
            continue
        unique = any(a.is_id or a.is_external_id for a in attributes if a.name in read)
        planner = _Planner(shape)
        for ordinal in range(1, (count if unique else 1) + 1):
            try:
                values = planner.values(cls, ordinal)
            except _Unbuildable as exc:
                if ordinal == 1:
                    logger.info("no values that satisfy the rules of %s: %s", name, exc)
                break
            found.setdefault(name, []).append({key: _json_value(value) for key, value in values.items()
                                               if key in read})
    return found


def _update(shape: _ApiShape, planner: _Planner, obj: _Object) -> tuple[str, Any] | None:
    """An attribute of ``obj`` to change, and its new valid value; None when none can change."""
    constraints = _class_constraints(obj.cls, shape.constraints_map)
    pk = shape.pk_names.get(obj.cls.name, "id")
    # Never a key, own or inherited: a subclass's row is addressed by its parent's is_id attribute, which
    # is not the class's own primary key name.
    attributes = [a for a in shape.attributes(obj.cls)
                  if a.name != pk and not a.is_id and not a.is_external_id and _type_name(a) in _UPDATE_ORDER
                  and not is_password_field(a.name, a.type.name)]
    attributes.sort(key=lambda a: (_UPDATE_ORDER.index(_type_name(a)), a.name))
    for attribute in attributes:
        current = obj.values[attribute.name]
        expressions = [c.source for c in constraints if attribute.name in c.attributes]
        options = list(_candidates(obj.cls, attribute, len(planner.objects) + 1, expressions) or [])
        if isinstance(current, str):
            options.insert(0, _fitted(f"{current} updated", attribute))
        for option in options:
            if type(option) is type(current) and option == current:
                continue
            trial = {**obj.values, attribute.name: option}
            if all(_holds(c, trial) for c in constraints):
                return attribute.name, option
    return None


def _payload_source(obj: _Object) -> str:
    return "{" + ", ".join(f"{name!r}: {source}" for name, source in obj.fields) + "}"


def _compared(shape: _ApiShape, cls: Class) -> set[str]:
    """The attributes of ``cls`` whose value the read-back compares: no password, which no answer carries."""
    return {a.name for a in shape.attributes(cls)
            if _type_name(a) in _COMPARED_TYPES and not is_password_field(a.name, a.type.name)}


def _expected(shape: _ApiShape, obj: _Object, names=None) -> str:
    compared = _compared(shape, obj.cls)
    items = [(name, value) for name, value in obj.values.items()
             if name in compared and (names is None or name in names)]
    return "{" + ", ".join(f"{name!r}: {_json_source(value)}" for name, value in items) + "}"


def _class_test(shape: _ApiShape, cls: Class) -> _ClassTest:
    name = f"test_{cls.name.lower()}"
    if cls.is_abstract:
        return _ClassTest(name, cls, skip=f"{cls.name} is abstract: the tests of its subclasses create it")
    if isinstance(cls, AssociationClass):
        return _ClassTest(name, cls, skip=f"{cls.name} is an association class: its links are created with "
                                           "the objects it links, so test them in your own tests")
    if "POST" not in shape.http_methods:
        return _ClassTest(name, cls, skip="the API has no POST route (http_methods), so nothing can be created")
    for owner in [cls, *sorted(cls.all_parents(), key=lambda parent: parent.name)]:
        if owner.name in shape.commit_rules:
            return _ClassTest(name, cls, skip=f"the rule {shape.commit_rules[owner.name][0]} of {owner.name} is "
                                               "checked on the stored objects when a change is committed: "
                                               "test it in your own tests")
    planner = _Planner(shape)
    try:
        obj = planner.build(cls)
    except _Unbuildable as exc:
        return _ClassTest(name, cls, skip=f"no valid {cls.name} payload: {exc}")
    return _ClassTest(name, cls, lines=_test_lines(shape, planner, obj))


def _test_lines(shape: _ApiShape, planner: _Planner, obj: _Object) -> list[str]:
    cls = obj.cls
    path, key, pk = f"/{cls.name.lower()}/", cls.name.lower(), shape.pk_names.get(cls.name, "id")
    lines = []
    for prerequisite in planner.objects[:-1]:
        p_cls = prerequisite.cls
        lines.append(f"{prerequisite.var} = _create(client, {f'/{p_cls.name.lower()}/'!r}, "
                     f"{p_cls.name.lower()!r}, {_payload_source(prerequisite)})"
                     f"[{shape.pk_names.get(p_cls.name, 'id')!r}]")
    read_only = shape.read_only_probes(cls)
    lines.append(f"payload = {_payload_source(obj)}")
    if read_only:
        lines += [f"created = _create(client, {path!r}, {key!r}, payload)",
                  f"item_id = created[{pk!r}]",
                  "# Read-only attributes, the server's to set: a value sent for one is not stored.",
                  f"read_only = {read_only!r}",
                  "created_with = dict(payload)"]
    else:
        lines.append(f"item_id = _create(client, {path!r}, {key!r}, payload)[{pk!r}]")
    if "GET" in shape.http_methods:
        lines.append(f"_assert_fields(_read(client, {path!r}, {key!r}, item_id), {_expected(shape, obj)})")
        lines += [f"listed = client.get({path!r})",
                  "assert listed.status_code == 200, listed.text",
                  f"assert item_id in [item.get({pk!r}) for item in listed.json()]"]
    if "PUT" in shape.http_methods and not cls.is_read_only:
        change = _update(shape, planner, obj)
        if change is not None:
            obj.values[change[0]] = change[1]
            lines.append(f"payload[{change[0]!r}] = {_json_source(change[1])}")
        lines += [f"response = client.put(_item({path!r}, item_id), json=payload)",
                  "assert response.status_code == 200, response.text"]
        if read_only:
            lines += [f"sent = _values_not_held(_object(response.json(), {key!r}), read_only)",
                      f"response = client.put(_item({path!r}, item_id), json={{**payload, **sent}})",
                      "assert response.status_code == 200, response.text",
                      f"_assert_ignored(_object(response.json(), {key!r}), sent)"]
        if change is not None and "GET" in shape.http_methods and change[0] in _compared(shape, cls):
            lines.append(f"_assert_fields(_read(client, {path!r}, {key!r}, item_id), "
                         f"{_expected(shape, obj, {change[0]})})")
    if "DELETE" in shape.http_methods and not cls.is_read_only:
        needed_by = sorted({far.type.name for association, far in obj.links if shape.guards(association, far)})
        lines.append(f"response = client.delete(_item({path!r}, item_id))")
        if needed_by:
            lines.append(f"# The {', '.join(needed_by)} it was created with needs at least one {cls.name}: "
                         "the API refuses to delete it.")
            lines.append("assert response.status_code == 409, response.text")
            if "GET" in shape.http_methods:
                lines.append(f"assert client.get(_item({path!r}, item_id)).status_code == 200")
        else:
            lines.append("assert response.status_code == 200, response.text")
            if "GET" in shape.http_methods:
                lines.append(f"assert client.get(_item({path!r}, item_id)).status_code == 404")
            # Not when a composition is among its links: deleting it may have deleted an object the
            # payload names.
            if read_only and not any(end.is_composite for association, _ in obj.links for end in association.ends):
                lines += ["# The same create again, now with the read-only attributes sent.",
                          "sent = _values_not_held(created, read_only)",
                          f"_assert_ignored(_create(client, {path!r}, {key!r}, {{**created_with, **sent}}), sent)"]
    return lines


# ── sample objects ─────────────────────────────────────────────────────────


@dataclass
class _Sample:
    """How ``samples.py`` makes an object of one class: the source of its values for the ``n``-th object
    made, and its required ends."""

    cls: Class
    pk: str
    values: list[tuple[str, str]]  # (attribute, python source of its value, which may read ``n``)
    ends: list[dict]  # required ends, as samples.py reads them


def _numbered_source(cls: Class, attribute: Property) -> str | None:
    """The source of a value of ``attribute`` that differs for each ``n``, as ``_candidates`` numbers its
    first choice; None for a type whose values are not numbered."""
    kind = _type_name(attribute)
    if is_many_valued(attribute):
        return None
    if kind in ("str", "string"):
        text = (f"{cls.name.lower()}-{attribute.name.lower()}-" if attribute.is_id
                else f"{cls.name} {attribute.name} ")
        source = f"{text!r} + str(n)"
        return source if attribute.max_length is None else f"({source})[-{attribute.max_length}:]"
    if kind in ("int", "integer"):
        return "n"
    if kind == "float":
        if attribute.precision is None:
            return "n + 0.5"
        # Fewer digits before the point than the column holds, whatever n is, and none after it that the
        # column would round.
        room = 10 ** (attribute.precision - attribute.scale)
        return f"n % {room} + 0.5" if attribute.scale else f"float(n % {room})"
    if kind == "date":
        return "_day(n)"
    if kind == "datetime":
        return "_day(n) + 'T09:30:00'"
    return None


def _sample(shape: _ApiShape, cls: Class) -> _Sample:
    """The sample of ``cls``, from the payload its test would post. An attribute no OCL constraint reads is
    numbered, so every object made differs; one a constraint reads keeps the value found to satisfy it."""
    planner = _Planner(shape)
    obj = planner.build(cls)
    by_var = {planned.var: planned for planned in planner.objects}
    constrained = {name for constraint in _class_constraints(cls, shape.constraints_map)
                   for name in constraint.attributes}
    attributes = {attribute.name: attribute for attribute in shape.attributes(cls)}
    values = []
    for name, value in sorted(obj.values.items()):
        numbered = None if name in constrained else _numbered_source(cls, attributes[name])
        values.append((name, numbered or _json_source(value)))
    ends = []
    for (name, kind, targets, link_values), (association, far) in zip(obj.ends, obj.links):
        near = next(end for end in association.ends if end is not far)
        end = {"end": name, "as": kind, "of": [by_var[target].cls.name.lower() for target in targets]}
        if kind == "id":
            # Any number of objects may name the same one: seed() links to one that exists. Below a limit each gets its own.
            end["shared"] = near.multiplicity.max >= UNLIMITED_MAX_MULTIPLICITY
        if kind == "links":
            end["with"] = [{attr: _json_value(value) for attr, value in attrs.items()} for attrs in link_values]
        ends.append(end)
    return _Sample(cls, shape.pk_names.get(cls.name, "id"), values, ends)


def _json_value(value: Any) -> Any:
    """``value`` as the JSON payload carries it (see ``_json_source``)."""
    return ast.literal_eval(_json_source(value))


def class_samples(model: DomainModel, http_methods: list[str]) -> tuple[list[_Sample], dict[str, str]]:
    """The sample of each class ``samples.py`` can make, required classes first, and for every other
    class why it cannot."""
    shape = _ApiShape(model, http_methods)
    samples: dict[str, _Sample] = {}
    unavailable: dict[str, str] = {}
    for cls in sorted(model.get_classes(), key=lambda cls: cls.name):
        key = cls.name.lower()
        if cls.is_abstract:
            subclasses = ", ".join(sub.name for sub in shape.stand_ins(cls)) or "none can be created"
            unavailable[key] = f"{cls.name} is abstract: make one of its subclasses ({subclasses})"
        elif isinstance(cls, AssociationClass):
            unavailable[key] = (f"{cls.name} is an association class: its links are created with the objects "
                                "it links")
        elif "POST" not in shape.http_methods:
            unavailable[key] = "the API has no POST route (http_methods), so nothing can be created"
        else:
            try:
                samples[key] = _sample(shape, cls)
            except _Unbuildable as exc:
                unavailable[key] = f"no valid {cls.name} payload: {exc}"
    # make() creates the objects an end requires by making their class: keep the classes that can be
    # made in an order, required classes first.
    ordered: list[_Sample] = []
    while True:
        ready = [key for key, sample in samples.items() if sample not in ordered
                 and all(target in {made.cls.name.lower() for made in ordered}
                         for end in sample.ends for target in end["of"])]
        if not ready:
            break
        ordered.append(samples[ready[0]])
    for key, sample in samples.items():
        if sample not in ordered:
            unavailable[key] = (f"no valid {sample.cls.name} payload: the classes its required ends name "
                                "cannot be made first")
    return ordered, dict(sorted(unavailable.items()))


# ── files ──────────────────────────────────────────────────────────────────


def _env() -> Environment:
    return CachedEnvironment(loader=FileSystemLoader(_TEMPLATES_DIR), trim_blocks=True, lstrip_blocks=True,
                             keep_trailing_newline=True)


def class_tests(model: DomainModel, http_methods: list[str]) -> list[_ClassTest]:
    """The test of each class of ``model``, by class name."""
    shape = _ApiShape(model, http_methods)
    tests = [_class_test(shape, cls) for cls in sorted(model.get_classes(), key=lambda cls: cls.name)]
    for test in tests:
        if test.skip:
            logger.warning("API test of %s skipped: %s", test.cls.name, test.skip)
    return tests


def generate_api_tests(model: DomainModel, http_methods: list[str], output_dir: str, accounts: bool = False,
                       sign_in_providers: bool = False, left_out: "list[tuple[str, str]]" = ()) -> None:
    """Write ``tests/conftest.py``, ``tests/samples.py`` and ``tests/test_generated_api.py`` into the backend
    folder ``output_dir``. With ``accounts``, the ``client`` fixture is signed in as the first account, and
    ``tests/test_accounts.py`` checks who is let in. ``left_out``: the routes that the API is generated without."""
    folder = os.path.join(output_dir, TESTS_FOLDER)
    os.makedirs(folder, exist_ok=True)
    env = _env()
    with open(os.path.join(folder, "conftest.py"), mode="w", encoding="utf-8", newline="\n") as f:
        f.write(env.get_template("tests_conftest.py.j2").render(accounts=accounts))
    samples, unavailable = class_samples(model, http_methods)
    with open(os.path.join(folder, "samples.py"), mode="w", encoding="utf-8", newline="\n") as f:
        f.write(env.get_template("tests_samples.py.j2").render(model=model, samples=samples,
                                                               unavailable=unavailable, accounts=accounts))
    if accounts:
        with open(os.path.join(folder, "test_accounts.py"), mode="w", encoding="utf-8", newline="\n") as f:
            f.write(env.get_template("tests_accounts.py.j2").render(sign_in_providers=sign_in_providers))
    with open(os.path.join(folder, "test_generated_api.py"), mode="w", encoding="utf-8", newline="\n") as f:
        f.write(env.get_template("tests_api.py.j2").render(model=model, tests=class_tests(model, http_methods),
                                                            left_out=left_out))
