"""Bug-fixing subclass of the generated B-OCL visitor.

The default ``BOCLVisitorImpl`` (in ``visitor.py``) has several issues that
break any consumer that needs the AST in its proper shape:

1. **Chain flattening in ``visitDotNavigation``**: the receiver expression
   visit result is discarded, so ``self.r1.r2`` parses to a bare leaf
   ``Property`` with no chain in the AST.
2. **Same flattening in ``visitDotKeywordNavigation``**: an attribute named
   like a keyword (``size``) has the same bug.
3. **Wrong lookup context for chained navigation**: every step of a property
   chain is resolved against ``self.context_class`` rather than against the
   receiver's actual type, so ``self.employer.minSalary`` would look up
   ``minSalary`` on ``Employee`` (the constraint context) instead of on
   ``Department`` (the type of ``self.employer``).
4. **Untyped iterators**: the base visitor types the variable of
   ``forAll(e | …)`` in its scope only; this subclass also records the
   inferred type on the ``IteratorExp``.

It also refuses a name the model does not have, and reads text compared with
an enumeration or a date as a value of it.

This subclass overrides the affected methods to fix all of the above. Until
the fixes are upstreamed into ``BOCLVisitorImpl`` itself, all consumers
should parse via ``WrappingVisitor`` (or via :func:`parse_ocl`, which uses it).
"""

from datetime import date, datetime, time

from besser.BUML.metamodel.ocl.ocl import (
    IteratorExp, LoopExp, OperationCallExpression,
    OrderedSetType, PropertyCallExpression, SequenceType, SetType, StringLiteralExpression, VariableExp,
)
from besser.BUML.metamodel.structural import Class, Enumeration, Property
from besser.BUML.notations.ocl.BOCLParser import BOCLParser
from besser.BUML.notations.ocl.error_handling import BOCLSyntaxError
from besser.BUML.notations.ocl.visitor import BOCLVisitorImpl


# Operations whose result is a Sequence or an OrderedSet.
_ORDERED_OPERATIONS = {"SUBSEQUENCE", "SUBORDEREDSET", "APPEND", "PREPEND", "ASSEQUENCE", "ASORDEREDSET"}
_PRIMITIVE_TYPES = {"Boolean", "Integer", "Real", "String", "string", "str", "Str", "int", "float", "bool",
                    "Date", "date", "datetime", "time", "timedelta", "any"}
#: Primitive type -> how Python reads its text, and an example of that text.
_TEMPORAL = {"date": (date, "2026-01-31"), "datetime": (datetime, "2026-01-31T08:30"), "time": (time, "08:30")}
#: What other languages call ``null``, and how they ask for it.
_NULLS = {"null", "none", "nil", "undefined"}
_NULL_CHECKS = {"isnull", "isnotnull", "isnone", "isdefined", "isundefined"}


class WrappingVisitor(BOCLVisitorImpl):
    """``BOCLVisitorImpl`` subclass that produces a chain-preserving AST."""

    def __init__(self, dm, om, context_class):
        super().__init__(dm, om, context_class)
        # Element types of the enclosing short-form iterators (``src->op(body)``),
        # innermost last: their implicit iterator is the body's implicit source.
        self._implicit_iterator_types = []
        # How many of them are outside the ``let`` value being read; -1 outside any.
        self._let_depth = -1
        #: What to say about each name that looks like a slip for one the model declares. Any undeclared
        #: name stays a variable of the tree: the rules of a knowledge graph name its individuals this way.
        self.likely_slips = []

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _check_closure(self, loop):
        """Validate a ``closure`` loop and set its result type.

        OCL 2.4 §8.3.7 (IteratorExp closure): one iterator; the body yields
        the source element type or a collection of it; the result is an
        OrderedSet for a Sequence/OrderedSet source and a Set otherwise.
        """
        if len(loop.iterator) > 1:
            raise BOCLSyntaxError(["'closure' takes exactly one iterator variable"])
        element = self._receiver_type(loop.source)
        body = loop.body[0]
        if (isinstance(body, VariableExp) and body.name != "self"
                and body.name not in self.iterators_context):
            # ``visitIdExpr`` found no property of that name.
            raise BOCLSyntaxError([
                f"'{body.name}' in the 'closure' body is not a property of "
                f"'{element.name if element is not None else '?'}'"
            ])
        body_type = None
        if not (isinstance(body, LoopExp) and body.name == "collect"):
            body_type = self._receiver_type(body)
        if isinstance(element, Class) and body_type is not None and not (
                body_type is element
                or isinstance(body_type, Class) and element in body_type.all_parents()):
            raise BOCLSyntaxError([
                f"The 'closure' body must yield {element.name} or a collection "
                f"of {element.name}, not {body_type.name}"
            ])
        ordered = (
            isinstance(loop.source, OperationCallExpression)
            and loop.source.operation in _ORDERED_OPERATIONS
        ) or isinstance(getattr(loop.source, "type", None), (OrderedSetType, SequenceType))
        kind, result_type = ("OrderedSet", OrderedSetType) if ordered else ("Set", SetType)
        loop.type = result_type(f"{kind}({element.name})" if element is not None else kind)

    def _wrap_navigation(self, receiver, name):
        """The navigation ``receiver.name`` as a ``PropertyCallExpression``."""
        prop = self._navigated_property(receiver, name)
        pce = PropertyCallExpression(prop.name, prop)
        pce.source = receiver
        return pce

    # ------------------------------------------------------------------
    # Overrides
    # ------------------------------------------------------------------
    def visitDotNavigation(self, ctx):
        # ``Status.OPEN``, as programming languages write ``Status::OPEN``.
        owner, name = ctx.expression().getText(), ctx.ID().getText()
        if owner not in self.iterators_context and isinstance(self._get_class_by_name(owner), Enumeration):
            return self._enum_literal(owner, name)
        return self._wrap_navigation(self.visit(ctx.expression()), name)

    def visitDotKeywordNavigation(self, ctx):
        return self._wrap_navigation(self.visit(ctx.expression()), ctx.keyword().getText())

    # ``visitAllInstancesExp`` (``X.allInstances()``), ``visitArrowasSet``,
    # ``visitIntersection`` and ``visitIsunique`` live on ``BOCLVisitorImpl``:
    # the B-OCL evaluator (``bocl.OCLWrapper``) builds its AST with the base
    # visitor, so they must be there for evaluation to see them too.

    def _iterator(self, name, declared, element):
        # Without a type, the one inferred from the iterated source.
        return IteratorExp(name, declared or element or "NotMentioned")

    def _check_loop(self, loop):
        if loop.name == "closure":
            self._check_closure(loop)

    def visitIdExpr(self, ctx):
        # OCL 2.4 §7.8: an implicit source resolves against the innermost
        # implicit iterator before ``self``.
        name = ctx.ID().getText()
        if name in self.iterators_context:
            return super().visitIdExpr(ctx)
        for depth in range(len(self._implicit_iterator_types) - 1, -1, -1):
            element = self._implicit_iterator_types[depth]
            prop = self._resolve_property(name, element) if isinstance(element, Class) else None
            if prop is not None:
                if depth < self._let_depth:
                    raise BOCLSyntaxError([f"Name the variable of the iterator around the 'let' to use '{name}' in it: "
                                           f"write '->forAll(x | let a = x.{name} in ...)'"])
                return prop
        node = super().visitIdExpr(ctx)
        if isinstance(node, Property) and self._let_depth >= 0:
            return self._wrap_navigation(VariableExp("self", None), name)
        if isinstance(node, VariableExp) and self._get_class_by_name(name) is None:
            self._note_likely_slip(name)
        return node

    def _type_exp(self, name):
        if self._get_class_by_name(name) is None and name not in _PRIMITIVE_TYPES:
            raise BOCLSyntaxError([f"'{name}' is not a class of the model{self._did_you_mean(name, self._type_names())}"],
                                  missing_element=name)
        return super()._type_exp(name)

    def _note_likely_slip(self, name):
        """Note a name that is no variable, property, class or enumeration when the model has a close one."""
        meant = self._literal_like(name)
        if name.lower() in _NULLS and not (meant or "").endswith(f"::{name}"):
            meant = "null"
        context = self.context_class
        known = [*self.iterators_context, *self._type_names()]
        if isinstance(context, Class):
            known += sorted(feature.name for feature in context.all_attributes() | context.all_association_ends())
        hint = f". Did you mean '{meant}'?" if meant else self._did_you_mean(name, known)
        owner = getattr(context, "name", "?")
        if hint:
            self.likely_slips.append(f"Unknown name '{name}': '{owner}' has no such attribute or association end, "
                                     f"and no variable is called so{hint}")

    def visitDotMethodCall(self, ctx):
        name = ctx.ID().getText()
        if name.lower() in _NULL_CHECKS:
            value = ctx.expression().getText()
            self.likely_slips.append(f"'{name}' is not OCL: compare with null, '{value} <> null' or '{value} = null'")
        return super().visitDotMethodCall(ctx)

    def _let_value(self, ctx):
        # The value is written out in the body, where a bare name could mean another object's property.
        outer, self._let_depth = self._let_depth, len(self._implicit_iterator_types)
        try:
            return self.visit(ctx)
        finally:
            self._let_depth = outer

    def _short_loop(self, name, source, body):
        loop = LoopExp(name, None)
        loop.source = self.visit(source)
        self._implicit_iterator_types.append(self._receiver_type(loop.source))
        loop.add_body(self.visit(body))
        self._implicit_iterator_types.pop()
        self._check_loop(loop)
        return loop

    def visitIsunique(self, ctx: BOCLParser.IsuniqueContext):
        if ctx.iteratorVarDecl():
            return super().visitIsunique(ctx)
        source = self.visit(ctx.expression(0))
        self._implicit_iterator_types.append(self._receiver_type(source))
        key = self.visit(ctx.expression(1))
        self._implicit_iterator_types.pop()
        oce = OperationCallExpression(name="ISUNIQUE", operation="ISUNIQUE", arguments=[key])
        oce.source = source
        return oce

    def visitComparisonExpr(self, ctx: BOCLParser.ComparisonExprContext):
        """A comparison; text compared with an enumeration or a date is read as a value of it."""
        node = super().visitComparisonExpr(ctx)
        for this, other in ((0, 2), (2, 0)):
            node.arguments[this] = self._typed_text(node.arguments[this], self._receiver_type(node.arguments[other]))
        return node

    def _typed_text(self, literal, type_):
        """``'OPEN'`` as ``Status::OPEN`` beside an enumeration; ``literal`` itself otherwise.

        Raises:
            BOCLSyntaxError: when the text is no literal of the enumeration, or no ISO date or time.
        """
        if not isinstance(literal, StringLiteralExpression):
            return literal
        text = literal.value
        if isinstance(type_, Enumeration):
            names = sorted(known.name for known in type_.literals)
            if text not in names:
                raise BOCLSyntaxError([f"'{text}' is not a literal of the enumeration '{type_.name}': write one of "
                                       f"{', '.join(f'{type_.name}::{name}' for name in names)}"])
            return self._enum_literal(type_.name, text)
        example = _TEMPORAL.get(getattr(type_, "name", None))
        if example:
            try:
                example[0].fromisoformat(text)
            except ValueError:
                raise BOCLSyntaxError([f"'{text}' is compared with a {type_.name}: write it as '{example[1]}'"]) from None
        return literal
