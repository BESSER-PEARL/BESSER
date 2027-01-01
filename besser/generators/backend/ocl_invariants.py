"""OCL invariants a request payload cannot settle, as Python checks the generated backend runs at commit.

A Pydantic schema sees one request payload, so ``pydantic_classes/ocl_utils.py`` leaves a TODO for a
rule that needs other rows, and for one beyond its text patterns. The generated backend has the rows:
``database.py`` checks each rule translated here on the records a change touched, and their direct
neighbours, before the change is committed, and refuses a violating change with HTTP 422 naming the rule.

Translated, over the tree of B-OCL: navigation from ``self`` and from iterator variables through
attributes and association ends; the iterators, collection and string operations of ``_Translator``;
arithmetic; comparisons of numbers, strings, booleans, enumeration literals, dates and records;
``if``, ``let``, ``null``, type tests and the logical operators. A rule using anything else
(``allInstances``, a method of the model) keeps its TODO.

One kind of rule inside the subset keeps its TODO too: one that can fail while an end of ``self``
whose records each need a record of ``self``'s class is still empty (``self.items->notEmpty()``
when every item needs an order). Enforced at commit, it would refuse creating the first record.

An operation other than ``=`` and ``<>`` that meets an empty value leaves the rule undefined, and it
is not applied to that record; ``=`` and ``<>`` compare an empty value as ``null``.

A rule ``self.x = <value>`` on a derived attribute ``x`` is no check: it says what the value is.
:func:`collect_computed` translates the value, and ``database.py`` stores it.
"""

import ast
import keyword
import logging
import re
from typing import Dict, List, Optional, Tuple

from besser.BUML.metamodel.ocl.ocl import (
    BooleanLiteralExpression, CollectionLiteralExp, CollectionRange, DateLiteralExpression, EnumLiteralExpression,
    IfExp, InfixOperator, IntegerLiteralExpression, LoopExp, OperationCallExpression,
    PropertyCallExpression, RealLiteralExpression, StringLiteralExpression, VariableExp,
)
from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Enumeration, Property
from besser.BUML.notations.ocl.api import blank_comments, parse_ocl
from besser.BUML.notations.ocl.visitor import linked_ends
from besser.generators.pydantic_classes.ocl_utils import parse_ocl_constraint, rule_attributes, unescape_ocl_string
from besser.generators.pydantic_classes.rule_messages import own_description
from besser.generators.python_names import link_rows_names
from besser.generators.structural_utils import end_hidden_by_attribute, is_many_valued, is_shadowed_by_association_end
from besser.generators.sql_alchemy.sql_alchemy_generator import orm_attribute_names

logger = logging.getLogger(__name__)

_INVARIANT_HEADER = re.compile(r"^\s*context\s+\w+\s+inv\b")

_COMPARISONS = {"=": "==", "<>": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}
_PRIMITIVE_KINDS = {"int": "num", "float": "num", "str": "str", "bool": "bool",
                    "date": "date", "datetime": "datetime", "time": "time", "timedelta": "timedelta"}
_SCALARS = {*_PRIMITIVE_KINDS.values(), "enum"}
#: The kinds of day and moment, which compare as days.
_DAYS = {"date", "datetime"}

#: The only operations a rule on an end whose records need ``self`` first may use: each holds on an
#: empty collection, and none negates another (``not``, ``implies``, ``= false`` would turn
#: ``isEmpty`` into a minimum that refuses creating ``self``).
_HOLD_ON_EMPTY = {
    "isempty", "isunique", "excludes", "excludesall", "forall", "and", "or",
    "select", "reject", "collect", "sortedby", "asset", "assequence", "asbag", "asorderedset", "flatten", "intersection",
}
#: The collection operations that yield the elements they are given, as Python over ``{0}`` and ``{1}``.
_COLLECTIONS = {
    "asset": "_distinct({0})", "asorderedset": "_distinct({0})", "assequence": "{0}", "asbag": "{0}", "flatten": "{0}",
    "union": "({0} + {1})", "intersection": "[item for item in {0} if item in {1}]",
    "including": "({0} + [{1}])", "excluding": "[item for item in {0} if item != {1}]",
    "append": "({0} + [{1}])", "prepend": "([{1}] + {0})",
}
#: The operations of a string, as Python over the string ``{0}`` and its arguments.
_STRING_OPERATIONS = {
    "size": ("len({0})", "num", ()), "toupper": ("{0}.upper()", "str", ()), "touppercase": ("{0}.upper()", "str", ()),
    "tolower": ("{0}.lower()", "str", ()), "tolowercase": ("{0}.lower()", "str", ()),
    "concat": ("({0} + {1})", "str", ("str",)), "indexof": ("({0}.find({1}) + 1)", "num", ("str",)),
    "substring": ("_substring({0}, {1}, {2})", "str", ("num", "num")), "at": ("_substring({0}, {1}, {1})", "str", ("num",)),
    "startswith": ("{0}.startswith({1})", "bool", ("str",)), "endswith": ("{0}.endswith({1})", "bool", ("str",)),
    "contains": ("({1} in {0})", "bool", ("str",)), "matches": ("_matches({0}, {1})", "bool", ("str",)),
}
#: The operations of a number, as Python over the number ``{0}`` and its argument.
_NUMBER_OPERATIONS = {
    "abs": ("abs({0})", 0), "floor": ("({0} // 1)", 0), "round": ("(({0} + 0.5) // 1)", 0),
    "max": ("max({0}, {1})", 1), "min": ("min({0}, {1})", 1),
    "mod": ("_divide({0}, 'mod', {1})", 1), "div": ("_divide({0}, 'div', {1})", 1),
}

#: AST nodes a translated check may contain; everything else means a translation bug.
_ALLOWED_NODES = (
    ast.Expression, ast.BoolOp, ast.UnaryOp, ast.BinOp, ast.IfExp, ast.Compare, ast.Call, ast.Name, ast.Constant,
    ast.List, ast.ListComp, ast.GeneratorExp, ast.comprehension, ast.Lambda, ast.arguments, ast.arg, ast.keyword,
    ast.Attribute, ast.Load, ast.Store, ast.Add, ast.Sub, ast.Mult, ast.FloorDiv,
    ast.And, ast.Or, ast.Not, ast.USub, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
    ast.Is, ast.IsNot,
)
#: The helpers every backend with rules has (``database.py.j2``), and those only the rules that call them need.
_BASIC_HELPERS = {"_nav", "_coll", "_is_unique", "_cmp"}
_MORE_HELPERS = {
    "_val", "_literal", "_gather", "_distinct", "_different", "_at", "_extreme", "_closure", "_is_kind", "_as_kind",
    "_divide", "_substring", "_matches", "_now", "_day", "_iso", "_add_days",
}
_BUILTINS = {"len", "all", "any", "sum", "sorted", "range", "list", "round", "abs", "min", "max"}
_ALLOWED_METHODS = {"upper", "lower", "find", "startswith", "endswith", "count"}
#: The links that a value over ``closure`` reads: as many as there are.
_ANY_STEPS = 1_000_000
_RESERVED = {"obj", "item"} | _BASIC_HELPERS | _MORE_HELPERS | _BUILTINS


def needs_more_helpers(invariants: List[Dict[str, str]]) -> bool:
    """Whether a check of :func:`collect_invariants` or a value of :func:`collect_computed` calls a helper beyond the
    basic ones."""
    return any(isinstance(node, ast.Name) and node.id in _MORE_HELPERS
               for invariant in invariants for node in ast.walk(ast.parse(invariant["python"], mode="eval")))


class _Unsupported(Exception):
    """The rule uses something outside the translated subset."""


def collect_invariants(model: DomainModel) -> List[Dict[str, str]]:
    """The invariants of ``model`` the backend enforces at commit, ordered by name.

    Each is ``{"class_name", "name", "expression", "description", "python"}``: ``python`` is an expression over
    ``obj``, a record of ``class_name`` (or of a subclass), true when the rule holds. The rules are
    those the Pydantic schemas skip, and those that read an inherited attribute or end: the endpoints
    of the parent class change it too, with a schema that does not know the rule.
    """
    invariants = []
    computed = {rule["name"] for rule in collect_computed(model)}
    for constraint in sorted(model.constraints, key=lambda c: c.name or ""):
        if constraint.name in computed or constraint.language != "OCL" or not isinstance(constraint.context, Class):
            continue
        if not _INVARIANT_HEADER.match(blank_comments(constraint.expression or "")):
            continue
        parsed = parse_ocl_constraint(constraint, model)
        if not (parsed and parsed.get("skipped")) and not _reads_inherited(constraint.context, parsed):
            continue
        python = translate_invariant(constraint, model)
        if python is not None:
            invariants.append({
                "class_name": constraint.context.name,
                "name": constraint.name,
                "expression": " ".join(constraint.expression.split()),
                "description": own_description(constraint, model.constraints),
                "python": python,
            })
    return invariants


def collect_computed(model: DomainModel, warn: bool = False) -> List[Dict[str, object]]:
    """The derived attributes that a rule ``self.x = <value>`` of ``model`` defines, ordered by the name of the rule,
    a value after those it reads. A class can have its own rule for an attribute that a parent's rule computes too.

    Each is ``{"class_name", "name", "expression", "attribute", "python", "convert", "reads", "ways_back", "steps"}``:
    ``python`` is the value over ``obj``, a record of ``class_name``; ``convert`` the Python that makes it fit the column,
    or None; ``reads`` the members it reads, as (class, member); ``ways_back`` the links that lead from a record it
    reads back to ``obj``, in ``steps`` steps at most. With ``warn``, a rule of that form that cannot be computed is
    logged with the reason; it is treated as any other rule.
    """
    computed, defined = [], {}
    for constraint in sorted(model.constraints, key=lambda c: c.name or ""):
        attribute = _defined_attribute(constraint)
        if attribute is None:
            continue
        try:
            if (constraint.context, attribute.name) in defined:
                raise _Unsupported(f"the rule {defined[constraint.context, attribute.name]} computes it already")
            rule = _computed(constraint, attribute, model)
        except _Unsupported as reason:
            if warn:
                logger.warning("The rule %s does not compute %s.%s: %s", constraint.name, constraint.context.name,
                               attribute.name, reason)
            continue
        defined[constraint.context, attribute.name] = constraint.name
        computed.append(rule)
    ordered = []
    while computed:
        names = {rule["attribute"] for rule in computed}
        ready = [rule for rule in computed if names.isdisjoint(
            {member for _, member in rule["reads"]} - {rule["attribute"]})] or computed
        last = ordered[-1]["class_name"] if ordered else None
        ordered.append(next((rule for rule in ready if rule["class_name"] == last), ready[0]))  # one class in one go
        computed.remove(ordered[-1])
    return ordered


def _defined_attribute(constraint) -> Optional[Property]:
    """The derived attribute ``x`` of a rule that starts with ``self.x =``, or None for any other rule."""
    if constraint.language != "OCL" or not isinstance(constraint.context, Class):
        return None
    body = re.match(r"\s*context\s+\w+\s+inv\b[^:]*:\s*(?:self\s*\.\s*)?(\w+)\s*=",
                    blank_comments(constraint.expression or ""))
    return next((attribute for attribute in constraint.context.all_attributes()
                 if body and attribute.name == body[1] and attribute.is_derived), None)


def _computed(constraint, attribute: Property, model: DomainModel) -> Dict[str, object]:
    """The entry of ``constraint`` in :func:`collect_computed`; :class:`_Unsupported` says why there is none."""
    if attribute.is_id or is_many_valued(attribute) or is_shadowed_by_association_end(attribute):
        raise _Unsupported("an identifier, a list or a name that a link has too is not computed")
    tree = _parse(constraint, model)
    operands = [a for a in getattr(tree, "arguments", None) or () if not isinstance(a, InfixOperator)]
    if str(getattr(tree, "operation", "")) != "=" or len(operands) != 2:
        raise _Unsupported(f"write its value in brackets, self.{attribute.name} = (...)")
    names = orm_attribute_names(model)
    translator = _Translator(constraint.context, names, model)
    python, kind, _ = translator.expr(operands[1])
    wanted = "enum" if isinstance(attribute.type, Enumeration) else _PRIMITIVE_KINDS.get(attribute.type.name)
    if kind != wanted:
        raise _Unsupported(f"the value is a {kind} and the attribute a {wanted or attribute.type.name}")
    name = names.get(attribute.name, attribute.name)
    if f"_nav(obj, {name!r})" in python:
        raise _Unsupported("its value reads itself")
    if translator.one_way:
        raise _Unsupported(f"an attribute has the name of the link back from {min(translator.one_way)}")
    if "_now(" in python:
        raise _Unsupported("it reads the clock, and a stored value does not change with it")
    _check_safe(python)
    convert = {"int": "round"}.get(attribute.type.name)
    if wanted == "enum":
        convert = f"_models.{attribute.type.name}.__getitem__"
    elif attribute.precision:
        convert = f"lambda value: round(value, {attribute.scale})"
    return {"class_name": constraint.context.name, "name": constraint.name, "attribute": name,
            "expression": " ".join(constraint.expression.split()), "python": python, "convert": convert,
            "reads": sorted(translator.reads), "ways_back": sorted(translator.ways_back), "steps": translator.steps}


def _reads_inherited(context: Class, parsed) -> bool:
    inherited = {feature.name for parent in context.all_parents()
                 for feature in (*parent.attributes, *parent.association_ends())}
    return bool(parsed) and not inherited.isdisjoint(rule_attributes(parsed))


def translate_invariant(constraint, model: DomainModel) -> Optional[str]:
    """``constraint`` as a Python expression over ``obj``, or None when it is outside the subset."""
    try:
        python = _translate(_Translator(constraint.context, orm_attribute_names(model), model), constraint)
    except _Unsupported as reason:
        logger.debug("OCL invariant %s not translated: %s", constraint.name, reason)
        return None
    _check_safe(python)
    return python


def translate_record_rule(constraint, model: DomainModel, django: bool = False) -> Optional[str]:
    """A rule on the attributes of one record as plain Python over ``self``, or None for any other rule.

    For a class without a database session. An operation on an empty value and a division by zero raise
    ``TypeError``: the rule does not apply to that record.
    """
    try:
        python = _translate(_RecordTranslator(constraint.context, {}, model), constraint)
        tree = _PlainPython(constraint.context, model, django).visit(ast.parse(python, mode="eval"))
        python = ast.unparse(tree)
        ast.parse(python, mode="eval")  # an attribute may have the name of a keyword
    except (_Unsupported, SyntaxError) as reason:
        logger.debug("OCL invariant %s needs more than one record: %s", constraint.name, reason)
        return None
    return python


def _translate(translator: "_Translator", constraint) -> str:
    python, kind, _ = translator.expr(_parse(constraint, translator.model))
    if kind != "bool" or (translator.part_ends and translator.ops - _HOLD_ON_EMPTY):
        raise _Unsupported("it is no condition, or refuses the first record")
    return python


def _parse(constraint, model):
    """The B-OCL tree of ``constraint``; :class:`_Unsupported` when it does not parse."""
    try:
        return parse_ocl(constraint.expression, model, context_class=constraint.context).ast
    except Exception as error:  # the visitor raises on what it cannot type; that rule keeps its TODO
        raise _Unsupported(f"it does not parse: {error}") from error


def _check_safe(python: str) -> None:
    """Refuse to emit anything but the expression shapes the translator writes."""
    tree = ast.parse(python, mode="eval")
    variables = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    variables |= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
    for node in ast.walk(tree):
        if (not isinstance(node, _ALLOWED_NODES)
                or isinstance(node, ast.Name) and node.id not in _RESERVED | variables
                or isinstance(node, ast.Attribute) and node.attr not in _ALLOWED_METHODS):
            raise ValueError(f"unexpected node in translated OCL: {ast.dump(node)}")


#: What a step of the translation gives: the Python code, its kind, and what its elements are.
_Step = Tuple[str, str, object]


class _Translator:
    """Walks a B-OCL tree into Python; each step returns ``(code, kind, element)``.

    ``kind`` is one of ``_SCALARS`` (a value, ``"enum"`` as the name of its literal), ``"null"``,
    ``"obj"`` (at most one record), ``"objs"`` (records), ``"vals"`` (values of several records)
    or ``"other"``. ``element`` is the class of the records, or the kind of the values.
    """

    def __init__(self, context: Class, orm_names: Dict[str, str], model: Optional[DomainModel] = None):
        self.model = model
        self.orm_names = orm_names  # model name -> mapped name of an attribute (see orm_attribute_names)
        self.variables = {"self": ("obj", "obj", context)}
        self.implicit = [("obj", context)]  # what a bare name navigates from, innermost last
        self.ops = set()
        self.part_ends = set()
        # For a computed value: what it reads, the links back to ``self``, and how many links away it reads at most.
        self.reads, self.ways_back, self.steps = set(), set(), 0
        self.one_way = set()  # the ends it reads that no link leads back over

    def expr(self, node) -> _Step:
        if node is None:
            return "None", "null", None
        if isinstance(node, BooleanLiteralExpression):
            return repr(bool(node.value)), "bool", None
        if isinstance(node, (IntegerLiteralExpression, RealLiteralExpression)):
            return repr(node.value), "num", None
        if isinstance(node, StringLiteralExpression):
            return repr(unescape_ocl_string(str(node.value))), "str", None
        if isinstance(node, EnumLiteralExpression):
            return self._enumeration_literal(node.value), "enum", None
        if isinstance(node, DateLiteralExpression):
            return self._date(str(node.value))
        if isinstance(node, CollectionLiteralExp):
            return self._collection_literal(node)
        if isinstance(node, VariableExp):
            if node.name not in self.variables:
                raise _Unsupported(f"the name {node.name}")
            return self.variables[node.name]
        if isinstance(node, Property):
            return self._implicit_navigation(node)
        if isinstance(node, PropertyCallExpression):
            return self._property_call(node)
        if isinstance(node, IfExp):
            return self._if(node)
        if isinstance(node, LoopExp):
            return self._loop(node)
        if isinstance(node, OperationCallExpression):
            return self._operation(node)
        raise _Unsupported(type(node).__name__)

    def _implicit_navigation(self, prop: Property) -> _Step:
        for base, owner in reversed(self.implicit):
            if isinstance(owner, Class) and prop in {*owner.all_attributes(), *owner.all_association_ends(),
                                                     *linked_ends(owner)}:
                return self._navigate(base, owner, prop)
        raise _Unsupported(f"{prop.name} is not a feature of the context")

    @staticmethod
    def _enumeration_literal(literal) -> str:
        return repr(literal.name)

    def _property_call(self, node: PropertyCallExpression) -> _Step:
        base, kind, owner = self.expr(node.source)
        if kind not in ("obj", "objs") or owner is None:
            raise _Unsupported(f"navigation from a {kind}")
        code, step_kind, element = self._navigate(base, owner, node.property)
        # Navigating from several records collects from each of them, as OCL does.
        if kind == "objs" and step_kind not in ("obj", "objs", "vals"):
            return code, "vals", step_kind
        return code, "objs" if kind == "objs" and step_kind == "obj" else step_kind, element

    def _navigate(self, base: str, owner: Class, prop: Property) -> _Step:
        end = next((e for e in owner.all_association_ends() if e.name == prop.name), None)
        if end is not None:
            opposite = end.opposite_end()
            # Each record there needs one of ``self``'s class, so none exists before the first ``self``.
            if base == "obj" and opposite.multiplicity.min >= 1:
                self.part_ends.add(end.name)
            self._note_link(owner, end, opposite)
            kind = "objs" if end.multiplicity.max > 1 else "obj"
            return f"_nav({base}, {end.name!r})", kind, end.type
        end = next((e for e in linked_ends(owner) if e.name == prop.name), None)
        if end is not None:
            self._note_link(owner, end, None)
            return f"_nav({base}, {end.name!r})", "obj", end.type
        attribute = next((a for a in owner.all_attributes() if a.name == prop.name), None)
        if attribute is None:
            raise _Unsupported(f"{prop.name} is not a feature of {owner.name}")
        self.reads.add((owner.name, self.orm_names.get(attribute.name, attribute.name)))
        code = f"_nav({base}, {self.orm_names.get(attribute.name, attribute.name)!r})"
        if isinstance(attribute.type, Enumeration):
            code, kind = f"_literal({code})", "enum"
        else:
            kind = _PRIMITIVE_KINDS.get(attribute.type.name, "other")
        return (code, "vals", kind) if attribute.multiplicity.max > 1 else (code, kind, None)

    def _note_link(self, owner: Class, end: Property, opposite: Optional[Property]) -> None:
        """Note the way back over ``end`` of ``owner``; ``opposite`` is None from an association class to an object
        it links."""
        self.steps += 1
        self.reads.add((owner.name, end.name))
        if opposite is None:
            self.ways_back.add((end.type.name, link_rows_names(self.model)[owner.name, end.name]))
            return
        link = next((cls for cls in self.model.get_classes()
                     if isinstance(cls, AssociationClass) and cls.association is end.owner), None)
        if link is not None:  # a written row of the link changes what the end holds
            self.ways_back.add((link.name, opposite.name))
            self.reads.add((link.name, end.name))
        if end_hidden_by_attribute(opposite, end.type):
            self.one_way.add(end.name)
        self.ways_back.add((end.type.name, opposite.name))

    def _value(self, node, *kinds: str) -> str:
        """The code of a value of one of ``kinds``, which is there: an empty one leaves the rule undefined."""
        return self._present(self.expr(node), *kinds)

    @staticmethod
    def _present(step: _Step, *kinds: str) -> str:
        """:meth:`_value` of a translated step."""
        code, kind, _ = step
        if kind not in kinds:
            raise _Unsupported(f"a {kind} where a {' or '.join(kinds)} is needed")
        return f"_val({code})" if _may_be_empty(code) else code

    @staticmethod
    def _items(step: _Step) -> Tuple[str, object]:
        """``(code of a list, element)`` of a collection; one value is a collection of one, null of none."""
        code, kind, element = step
        if kind not in ("obj", "objs", "vals"):
            raise _Unsupported(f"a {kind} used as a collection")
        return f"_coll({code})" if kind == "obj" or code.startswith(("_nav(", "_literal(")) else code, element

    @staticmethod
    def _several(element) -> str:
        return "objs" if isinstance(element, Class) else "vals"

    @staticmethod
    def _one(element) -> Tuple[str, object]:
        """``(kind, element)`` of one element of a collection."""
        return ("obj", element) if isinstance(element, Class) else (element, None)

    def _if(self, node: IfExp) -> _Step:
        condition = self._boolean(node.ifCondition)
        (then, then_kind, element), (other, other_kind, _) = self.expr(node.thenExpression), self.expr(node.elseCondition)
        kind = then_kind if then_kind != "null" else other_kind
        if other_kind not in (kind, "null") or kind not in _SCALARS | {"obj"}:
            raise _Unsupported(f"if with a {then_kind} and a {other_kind}")
        self.ops.add("if")
        return f"({then} if {condition} else {other})", kind, element

    def _date(self, text: str) -> _Step:
        """``Date::today()`` or ``Date::now()``, with days added to it."""
        read = re.fullmatch(r"Date::(today|now)\(\)((?:\.addDays\(-?\d+\))*)", text)
        if read is None:
            raise _Unsupported(text)
        days = sum(int(number) for number in re.findall(r"-?\d+", read.group(2)))
        kind = "date" if read.group(1) == "today" else "datetime"
        return f"_now({kind!r}, {days})", kind, None

    def _collection_literal(self, node: CollectionLiteralExp) -> _Step:
        if len(node.collectionItems) == 1 and isinstance(node.collectionItems[0], CollectionRange):
            ends = node.collectionItems[0]
            return f"list(range({self._value(ends.first, 'num')}, {self._value(ends.last, 'num')} + 1))", "vals", "num"
        values = [self.expr(None if isinstance(item, CollectionRange) else item.value) for item in node.collectionItems]
        kinds = {(kind, element) for _, kind, element in values}
        if len(kinds) != 1 or not next(iter(kinds))[0] in _SCALARS | {"obj"}:
            raise _Unsupported("a collection of different kinds of values")
        kind, element = next(iter(kinds))
        code = f"[{', '.join(code for code, _, _ in values)}]"
        code = code if node.kind in ("Bag", "Sequence") else f"_distinct({code})"
        return (code, "objs", element) if kind == "obj" else (code, "vals", kind)

    # ------------------------------------------------------------------
    # Iterators
    # ------------------------------------------------------------------
    def _loop(self, node: LoopExp) -> _Step:
        items, element = self._items(self.expr(node.source))
        name = node.name
        if len(node.iterator) > 1 and name not in ("forAll", "exists") or not node.body:
            raise _Unsupported(f"{name} with several variables")
        kind, one = self._one(element)
        names = [self._variable(variable.name) for variable in node.iterator] or [f"item{len(self.implicit)}"]
        for variable in node.iterator:
            if isinstance(variable.type, Class) and variable.type is not one:
                raise _Unsupported(f"{name} over the {variable.type.name} records only")

        outer = self.variables, self.implicit, self.ops, set(self.part_ends)
        self.variables = {**self.variables, **{v.name: (code, kind, one) for v, code in zip(node.iterator, names)}}
        if not node.iterator:
            self.implicit = [*self.implicit, (names[0], one)]
        self.ops = set()
        step = self._iterate(name, items, element, names, node.body[0])
        body_ops, body_parts = self.ops, self.part_ends - outer[3]
        self.variables, self.implicit, self.ops, _ = outer
        # The body runs on no empty collection, so only an end of ``self`` it reads makes its operations count.
        self.ops |= {name.lower()} | (body_ops if body_parts else set())
        return step

    @staticmethod
    def _variable(name: str) -> str:
        return f"{name}_" if name in _RESERVED or keyword.iskeyword(name) else name

    def _iterate(self, name: str, items: str, element, names: List[str], body) -> _Step:
        item, several = names[0], self._several(element)
        each = " ".join(f"for {variable} in {items}" for variable in names)
        if name == "forAll":
            return f"all({self._boolean(body)} {each})", "bool", None
        if name == "exists":
            return f"any({self._boolean(body)} {each})", "bool", None
        if name == "select":
            return f"[{item} {each} if {self._boolean(body)}]", several, element
        if name == "reject":
            return f"[{item} {each} if not {self._boolean(body)}]", several, element
        if name == "one":
            return f"(len([{item} {each} if {self._boolean(body)}]) == 1)", "bool", None
        if name == "any":
            return (f"_at([{item} {each} if {self._boolean(body)}], 1)", *self._one(element))
        if name == "sortedBy":
            return f"sorted({items}, key=lambda {item}: {self._value(body, *_SCALARS)})", several, element
        code, kind, inner = self.expr(body)
        if kind == "null" or kind == "other":
            raise _Unsupported(f"{name} of a {kind}")
        if name == "closure":
            self.steps = _ANY_STEPS
            return f"_closure({items}, lambda {item}: {code})", several, element
        if name == "isUnique":
            return f"_different([{code} {each}])", "bool", None
        inner = inner if kind in ("obj", "objs", "vals") else kind
        return f"_gather({code} {each})", self._several(inner), inner

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------
    def _operation(self, node: OperationCallExpression) -> _Step:
        op = str(node.operation).lower()
        self.ops.add(op)
        args = list(node.arguments or [])
        if op in ("and", "or", "xor", "implies"):
            left, right = (self._boolean(a) for a in args)
            joined = {"and": f"({left} and {right})", "or": f"({left} or {right})",
                      "xor": f"({left} != {right})", "implies": f"(not {left} or {right})"}[op]
            return joined, "bool", None
        if op == "not":
            return f"(not {self._boolean(args[0])})", "bool", None
        if op in _COMPARISONS:
            return self._comparison(op, args)
        if op in ("+", "-", "*", "/"):
            return self._arithmetic(op, [a for a in args if not isinstance(a, InfixOperator)])
        if node.source is None:
            raise _Unsupported(f"{op} without a source")
        if op in ("oclisundefined", "oclisinvalid"):
            code, kind, _ = self.expr(node.source)
            if kind not in _SCALARS | {"obj"}:
                raise _Unsupported(f"{op} on a {kind}")
            return f"({code} is None)", "bool", None
        source = self.expr(node.source)
        kind = source[1]
        if op in ("ocliskindof", "oclistypeof", "oclastype"):
            return self._type_operation(op, source, args[0].name)
        if kind == "str" and op in _STRING_OPERATIONS:
            return self._string_operation(op, source, args)
        if kind == "num" and op in _NUMBER_OPERATIONS and len(args) == _NUMBER_OPERATIONS[op][1]:
            values = [self._present(source, "num"), *(self._value(value, "num") for value in args)]
            return _NUMBER_OPERATIONS[op][0].format(*values), "num", None
        if kind in _DAYS and op == "adddays" and len(args) == 1:
            return f"_add_days({self._present(source, kind)}, {self._value(args[0], 'num')})", kind, None
        return self._collection(op, source, args)

    def _boolean(self, node) -> str:
        code, kind, _ = self.expr(node)
        if kind != "bool":
            raise _Unsupported(f"{kind} used as a condition")
        return code

    def _arithmetic(self, op: str, args: list) -> _Step:
        if len(args) == 1:
            return f"(-{self._value(args[0], 'num')})", "num", None
        first = self.expr(args[0])
        if op == "+" and first[1] == "str":
            return self._string_operation("concat", first, args[1:])
        left, right = self._present(first, "num"), self._value(args[1], "num")
        return (f"_divide({left}, '/', {right})" if op == "/" else f"({left} {op} {right})"), "num", None

    def _string_operation(self, op: str, source: _Step, args: list) -> _Step:
        template, kind, expected = _STRING_OPERATIONS[op]
        if len(args) != len(expected):
            raise _Unsupported(f"{op} with {len(args)} arguments")
        if op == "matches":
            try:
                re.compile(unescape_ocl_string(getattr(args[0], "value", None) or ""))
            except re.error as error:
                raise _Unsupported(f"the pattern of matches: {error}") from error
        values = [self._present(source, "str"), *(self._value(a, k) for a, k in zip(args, expected))]
        return template.format(*values), kind, None

    def _type_operation(self, op: str, source: _Step, type_name: str) -> _Step:
        code, kind, _ = source
        target = self.model.get_class_by_name(type_name) if self.model is not None else None
        if kind != "obj" or target is None:
            raise _Unsupported(f"{op} on a {kind}")
        if op == "oclastype":
            return f"_as_kind({code}, {target.name!r})", "obj", target
        return f"_is_kind({code}, {target.name!r}, {op == 'oclistypeof'})", "bool", None

    def _comparison(self, op: str, args: list) -> _Step:
        operands = [a for a in args if not isinstance(a, InfixOperator)]
        if len(operands) != 2:
            raise _Unsupported("comparison shape")
        (left, left_kind, _), (right, right_kind, _) = (self.expr(a) for a in operands)
        kinds = {left_kind, right_kind}
        equality = op in ("=", "<>")
        if "null" in kinds:
            code, kind = (left, left_kind) if right_kind == "null" else (right, right_kind)
            if not equality or kind not in _SCALARS | {"obj"}:
                raise _Unsupported(f"comparison of a {kind} with null")
            return f"({code} is {'None' if op == '=' else 'not None'})", "bool", None
        if "str" in kinds and len(kinds) == 2 and kinds - {"str"} <= {"date", "datetime", "time"}:
            other = next(iter(kinds - {"str"}))
            left, right = (f"_iso({other!r}, {code})" if kind == "str" else code
                           for code, kind in ((left, left_kind), (right, right_kind)))
        elif kinds == _DAYS:
            left, right = f"_day({left})", f"_day({right})"
        elif len(kinds) > 1 or not (left_kind in _SCALARS - {"enum"} or equality and left_kind in ("obj", "enum")):
            raise _Unsupported(f"comparison of {left_kind} and {right_kind}")
        elif left_kind == "num":  # a computed 0.1 + 0.2 equals 0.3
            left, right = (f"round({self._present((code, 'num', None), 'num')}, 9)" if _is_computed(a) else code
                           for code, a in zip((left, right), operands))
        if equality:
            return f"({left} {_COMPARISONS[op]} {right})", "bool", None
        if left_kind == right_kind == "num" and _is_upper_bound(op, *operands):
            # No record is within it: this comparison never refuses the first one.
            self.ops -= {op, "size", "sum"}
        return f"_cmp({left}, {_COMPARISONS[op]!r}, {right})", "bool", None

    def _collection(self, op: str, source: _Step, args: list) -> _Step:
        if op in ("isempty", "notempty"):
            code, kind, _ = source
            if kind in _SCALARS:  # ``self.note->isEmpty()``: a value is a collection of one, null of none
                return f"({code} is {'None' if op == 'isempty' else 'not None'})", "bool", None
        items, element = self._items(source)
        if op == "isempty":
            return f"(len({items}) == 0)", "bool", None
        if op == "notempty":
            return f"(len({items}) > 0)", "bool", None
        if op == "size":
            return f"len({items})", "num", None
        if op == "isunique":
            return self._unique(items, element, args[0] if args else None)
        if op == "sum" and element == "num":
            return f"sum({items})", "num", None
        if op in ("max", "min") and element in _SCALARS:
            return f"_extreme({op}, {items})", element, None
        if op in ("first", "last"):
            return (f"_at({items}, {1 if op == 'first' else -1})", *self._one(element))
        if op == "at":
            return (f"_at({items}, {self._value(args[0], 'num')})", *self._one(element))
        if op in ("includesall", "excludesall"):
            others, _ = self._items(self.expr(args[0]))
            return f"all(item {'in' if op == 'includesall' else 'not in'} {items} for item in {others})", "bool", None
        if op in ("union", "intersection"):
            others, other_element = self._items(self.expr(args[0]))
            if isinstance(element, Class) != isinstance(other_element, Class):
                raise _Unsupported(f"{op} of different kinds of elements")
            return _COLLECTIONS[op].format(items, others), self._several(element), element
        if op not in _COLLECTIONS and op not in ("includes", "excludes", "count"):
            raise _Unsupported(op)
        value = self.expr(args[0])[0] if args else ""
        if op == "count":
            return f"{items}.count({value})", "num", None
        if op in ("includes", "excludes"):
            return f"({value} {'in' if op == 'includes' else 'not in'} {items})", "bool", None
        return _COLLECTIONS[op].format(items, value), self._several(element), element

    def _unique(self, items: str, element, key) -> _Step:
        name = key.name if isinstance(key, (VariableExp, Property)) else None
        features = set()
        if isinstance(element, Class):  # a key with several values per record has no single value to compare
            features = ({a.name for a in element.all_attributes()}
                        | {e.name for e in element.all_association_ends() if e.multiplicity.max == 1})
        if name not in features:
            raise _Unsupported("isUnique key")
        if any(a.name == name and not is_shadowed_by_association_end(a) for a in element.all_attributes()):
            name = self.orm_names.get(name, name)
        self.reads.add((element.name, name))
        return f"_is_unique({items}, {name!r})", "bool", None


class _RecordTranslator(_Translator):
    """Keeps the enumeration of a literal, which a field of a record holds as its member."""

    @staticmethod
    def _enumeration_literal(literal) -> str:
        return f"{literal.owner.name}.{literal.name}"


class _PlainPython(ast.NodeTransformer):
    """A check over ``obj`` and the helpers of ``database.py`` as Python over ``self`` that needs no helper."""

    #: The helpers whose empty values Python refuses by itself, or that only ``database.py`` needs.
    _AS_IS = {"_val", "_literal", "_distinct"}
    _OF_A_STRING = {"upper", "lower", "find", "startswith", "endswith"}
    _ORDERINGS = {"<": ast.Lt, "<=": ast.LtE, ">": ast.Gt, ">=": ast.GtE}

    def __init__(self, context: Class, model: DomainModel, django: bool):
        self.attributes = {attribute.name for attribute in context.all_attributes()}
        self.enumerations = {enumeration.name for enumeration in model.get_enumerations()}
        self.django = django

    def generic_visit(self, node):
        if not isinstance(node, (*_ALLOWED_NODES, ast.boolop, ast.operator, ast.unaryop, ast.cmpop)) or isinstance(
                node, (ast.ListComp, ast.GeneratorExp, ast.Lambda)):
            raise _Unsupported(f"a {type(node).__name__} in a rule on one record")
        return super().generic_visit(node)

    def visit_Name(self, node):
        if node.id not in _BUILTINS:  # the record itself, or a helper
            raise _Unsupported(node.id)
        return node

    def visit_Attribute(self, node):
        if not isinstance(node.value, ast.Name) or node.value.id not in self.enumerations:
            raise _Unsupported(node.attr)
        return ast.Constant(node.attr) if self.django else node

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute):
            if node.func.attr not in self._OF_A_STRING:
                raise _Unsupported(node.func.attr)
            # ``str.upper(None)`` is the TypeError of every other operation on an empty value.
            return ast.Call(_name(f"str.{node.func.attr}"), [self.visit(node.func.value), *map(self.visit, node.args)], [])
        helper = node.func.id
        if helper == "_nav" and isinstance(node.args[0], ast.Name) and node.args[0].id == "obj":
            if node.args[1].value not in self.attributes:
                raise _Unsupported(f"{node.args[1].value} is another record")
            return ast.Attribute(ast.Name("self"), node.args[1].value)
        if helper in self._AS_IS:
            return self.visit(node.args[0])
        if helper == "_cmp":
            return ast.Compare(self.visit(node.args[0]), [self._ORDERINGS[node.args[1].value]()], [self.visit(node.args[2])])
        if helper == "_divide":
            return self._division(self.visit(node.args[0]), node.args[1].value, self.visit(node.args[2]))
        if helper == "_matches":
            found = ast.Call(_name("re.fullmatch"), [self.visit(node.args[1]), self.visit(node.args[0])], [])
            return ast.Compare(found, [ast.IsNot()], [ast.Constant(None)])
        if helper == "_iso" and isinstance(node.args[1], ast.Constant):
            return ast.Call(self._day(f"{node.args[0].value}.fromisoformat"), [node.args[1]], [])
        if helper == "_now" and isinstance(node.args[1], ast.Constant) and node.args[1].value == 0:
            return ast.Call(self._day("date.today" if node.args[0].value == "date" else "datetime.now"), [], [])
        return self.generic_visit(node)

    def _day(self, function: str) -> ast.expr:
        return _name(f"_datetime.{function}" if self.django else function)

    @staticmethod
    def _division(left: ast.expr, operation: str, right: ast.expr) -> ast.expr:
        """``left / right``, or OCL's ``div`` and ``mod``, which round towards zero.

        A divisor that may be zero is written ``(right or None)``, so that a division by zero raises the
        ``TypeError`` of an empty value.
        """
        above_zero = isinstance(right, ast.Constant) and right.value > 0
        size = right if above_zero or operation == "/" else ast.Call(ast.Name("abs"), [right], [])
        divisor = size if above_zero else ast.BoolOp(ast.Or(), [size, ast.Constant(None)])
        if operation == "/":
            return ast.BinOp(left, ast.Div(), divisor)
        operator = ast.FloorDiv() if operation == "div" else ast.Mod()
        rounded = ast.BinOp(ast.Call(ast.Name("abs"), [left], []), operator, divisor)
        negative = ast.Compare(left, [ast.Lt()], [ast.Constant(0)])
        if operation == "div" and not above_zero:
            negative = ast.Compare(negative, [ast.NotEq()], [ast.Compare(right, [ast.Lt()], [ast.Constant(0)])])
        return ast.IfExp(negative, ast.UnaryOp(ast.USub(), rounded), rounded)


def _name(dotted: str) -> ast.expr:
    return ast.parse(dotted, mode="eval").body


def _may_be_empty(code: str) -> bool:
    """Whether a translated value can be None: an attribute, an element of a collection, a variable or an ``if``."""
    node = ast.parse(code, mode="eval").body
    return isinstance(node, (ast.Name, ast.IfExp)) or any(_calls(node, name) for name in ("_nav", "_literal", "_at"))


def _calls(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name


def _is_computed(node) -> bool:
    """Whether ``node`` is the result of arithmetic, which a floating point number holds inexactly."""
    if isinstance(node, IfExp):
        return _is_computed(node.thenExpression) or _is_computed(node.elseCondition)
    return isinstance(node, OperationCallExpression) and str(node.operation).lower() in ("+", "-", "*", "/", "sum")


def _is_upper_bound(op: str, left, right) -> bool:
    """Whether the comparison is ``<collection>->size() <= <number>``, the same of ``->sum()``, or the other way round."""
    if op in (">", ">="):
        op, left, right = {">": "<", ">=": "<="}[op], right, left
    return (op in ("<", "<=") and isinstance(left, OperationCallExpression) and left.operation in ("Size", "Sum")
            and isinstance(right, (IntegerLiteralExpression, RealLiteralExpression)) and (right.value > 0 or op == "<=" and right.value == 0))
