import difflib

from besser.BUML.metamodel.ocl.ocl import (
    CollectionItem, CollectionLiteralExp, CollectionRange,
    OperationCallExpression, LoopExp, IfExp, IteratorExp,
    IntegerLiteralExpression, RealLiteralExpression,
    BooleanLiteralExpression, StringLiteralExpression,
    DateLiteralExpression, EnumLiteralExpression, InfixOperator,
    PropertyCallExpression, TypeExp, VariableExp,
)
from besser.BUML.metamodel.ocl.substitute import substitute
from besser.BUML.metamodel.ocl.walk import walk
from besser.BUML.metamodel.structural.structural import AssociationClass, Enumeration, Property
from .error_handling import BOCLSyntaxError, ITERATE_ADVICE
from .BOCLVisitor import BOCLVisitor
from .BOCLParser import BOCLParser


#: Collection operations whose result holds elements of the source collection's type.
_KEEP_ELEMENT_TYPE = {
    "ASSET", "First", "Last", "INTERSECTION", "SUBSEQUENCE", "SUBORDEREDSET", "APPEND", "PREPEND",
    "UNION", "SYMMETRICDIFFERENCE", "ASSEQUENCE", "ASBAG", "ASORDEREDSET", "INCLUDING", "EXCLUDING", "AT", "FLATTEN",
}
#: The ``->`` operations the grammar has no keyword for: OCL name -> (name in the tree, number of arguments).
NAMED_OPERATIONS = {
    "count": ("COUNT", 1), "includesAll": ("INCLUDESALL", 1), "excludesAll": ("EXCLUDESALL", 1),
    "including": ("INCLUDING", 1), "excluding": ("EXCLUDING", 1), "at": ("AT", 1),
    "max": ("MAX", 0), "min": ("MIN", 0), "flatten": ("FLATTEN", 0),
    "asSequence": ("ASSEQUENCE", 0), "asBag": ("ASBAG", 0), "asOrderedSet": ("ASORDEREDSET", 0),
}
#: The iterators the grammar has no keyword for.
NAMED_ITERATORS = ("one", "any", "sortedBy")
#: The collection operations and iterators the grammar has a keyword for, to suggest one for a misspelt name.
_KEYWORD_OPERATIONS = (
    "forAll", "exists", "select", "reject", "collect", "closure", "isUnique", "size", "isEmpty", "notEmpty", "sum",
    "includes", "excludes", "union", "intersection", "first", "last", "prepend", "append", "asSet",
)
#: A ``let`` is written out where its variables are used; past this many nodes it is refused.
_MAX_LET_NODES = 2000


def linked_ends(cls) -> list:
    """The ends an object of the association class ``cls`` links, by name; none for another class.

    Each holds exactly one object, whatever the multiplicity of the end.
    """
    return sorted(cls.association.ends, key=lambda end: end.name) if isinstance(cls, AssociationClass) else []


class BOCLVisitorImpl(BOCLVisitor):
    """Visitor that builds an OCL AST from the ANTLR4 parse tree.

    Replaces the old BOCLListener + RootHandler + FactoryInstance chain
    with a single, clean visitor that returns AST nodes directly.
    """

    def __init__(self, dm, om, context_class):
        self.dm = dm
        self.om = om
        self.context_class = context_class
        self.context_name = None
        self.iterators_context = {}

    # ------------------------------------------------------------------
    # Property / attribute resolution
    # ------------------------------------------------------------------
    def _resolve_property(self, name, context_class=None):
        if context_class is None:
            context_class = self.context_class
        if context_class is None:
            return None
        if not hasattr(context_class, "all_attributes"):
            # An iterator variable over a primitive-typed collection
            # (``self.title->forAll(v | ...)``) is typed with a PrimitiveDataType,
            # which has no properties to navigate. That is "not found", not a crash.
            return None
        for attr in context_class.all_attributes():
            if attr.name == name:
                return attr
        for end in (*context_class.all_association_ends(), *linked_ends(context_class)):
            if end.name == name:
                return end
        return None

    def _resolve_property_in_iterators(self, name):
        for var_name, cls in self.iterators_context.items():
            prop = self._resolve_property(name, cls)
            if prop is not None:
                return prop
        return None

    def _receiver_type(self, receiver):
        """Static type of ``receiver``, or None if it can't be inferred.

        The type of a collection is the type of its elements: ``self.books``,
        ``Book.allInstances()`` and ``self.books->select(...)`` are all ``Book``.
        """
        if isinstance(receiver, VariableExp):
            if receiver.name == "self":
                return self.context_class
            return self.iterators_context.get(receiver.name)
        if isinstance(receiver, Property):
            return receiver.type
        if isinstance(receiver, PropertyCallExpression):
            return receiver.property.type
        if isinstance(receiver, LoopExp):
            if receiver.name in ("select", "reject", "closure", "any", "sortedBy"):
                return self._receiver_type(receiver.source)
            if receiver.name == "collect":
                body = receiver.body[0]
                if isinstance(body, VariableExp) and body.name in {it.name for it in receiver.iterator}:
                    return self._receiver_type(receiver.source)
                return self._receiver_type(body)
            return None
        if isinstance(receiver, IfExp):
            return self._receiver_type(receiver.thenExpression)
        if isinstance(receiver, OperationCallExpression):
            if receiver.operation == "ALLInstances":
                return self._get_class_by_name(getattr(receiver.source, "name", None))
            if receiver.operation == "OCLASTYPE":
                return self._get_class_by_name(receiver.arguments[0].name)
            if receiver.operation in _KEEP_ELEMENT_TYPE:
                return self._receiver_type(receiver.source)
        return None

    def _navigated_property(self, receiver, name):
        """The property ``receiver.name`` refers to.

        It is looked up on the receiver's type. Only when that type is unknown
        do the context class and the enclosing iterators stand in for it.

        Raises:
            BOCLSyntaxError: if there is no such property. It has no ``missing_element`` when the
                receiver's type is unknown: the model may well have the property.
        """
        target_type = self._receiver_type(receiver)
        if target_type is not None:
            prop = self._resolve_property(name, target_type)
        else:
            prop = self._resolve_property(name) or self._resolve_property_in_iterators(name)
        if prop is not None:
            return prop
        context_name = self.context_class.name if self.context_class is not None else "?"
        message = f"Property '{name}' not found in context '{context_name}'"
        meant = self._literal_like(name)
        if target_type is None:
            raise BOCLSyntaxError([f"{message}: the type of the expression it is navigated from is not known"
                                   + (f". Did you mean '{meant}'?" if meant else "")])
        owner_name = getattr(target_type, "name", target_type)
        if target_type is not self.context_class:
            message += f": it is navigated from '{owner_name}', which has no such property"
        if isinstance(target_type, Enumeration) and target_type.literals:
            example = meant or f"{owner_name}::{min(literal.name for literal in target_type.literals)}"
            message += f". Compare an enumeration with its literal, as in '= {example}'"
        link = next((t for t in self.dm.types if isinstance(t, AssociationClass) and t.name.lower() == name.lower()),
                    None) if self.dm is not None else None
        if link is not None:
            message += (f". '{link.name}' is an association class: write the rule in 'context {link.name}', where "
                        + " and ".join(f"'self.{end.name}'" for end in linked_ends(link)) + " are the linked objects")
        raise BOCLSyntaxError([message], missing_element=f"{owner_name}.{name}")

    def _literal_like(self, name):
        """The literal called ``name``, in any case, as a rule writes it (``Status::OPEN``); None when there is none."""
        enumerations = self.dm.get_enumerations() if self.dm is not None else ()
        found = sorted((literal.name != name, f"{enumeration.name}::{literal.name}") for enumeration in enumerations
                       for literal in enumeration.literals if literal.name.lower() == name.lower())
        return found[0][1] if found else None

    def _get_class_by_name(self, name):
        for t in self.dm.types:
            if t.name == name:
                return t
        return None

    # ------------------------------------------------------------------
    # Top-level rules
    # ------------------------------------------------------------------
    def visitOclFile(self, ctx: BOCLParser.OclFileContext):
        return self.visit(ctx.getChild(0))

    def visitContextDeclaration(self, ctx: BOCLParser.ContextDeclarationContext):
        self.context_name = ctx.ID().getText()
        results = []
        for c in ctx.constraint():
            results.append(self.visit(c))
        if len(results) == 1:
            return results[0]
        return results

    def visitConstraint(self, ctx: BOCLParser.ConstraintContext):
        return self.visit(ctx.expression())

    def visitOperationContract(self, ctx: BOCLParser.OperationContractContext):
        """The conditions of an operation, which may use its parameters and ``result``."""
        self.context_name = ctx.ID(0).getText()
        self.iterators_context["result"] = self._get_class_by_name(ctx.typeRef().getText()) if ctx.typeRef() else None
        for param in ctx.paramList().param() if ctx.paramList() else ():
            if param.name():
                self.iterators_context[param.name().getText()] = self._get_class_by_name(param.typeRef().getText())
        results = [self.visit(condition.expression()) for condition in ctx.operationCondition()]
        return results[0] if len(results) == 1 else results

    def visitInitConstraints(self, ctx: BOCLParser.InitConstraintsContext):
        self.context_name = ctx.ID(0).getText()
        return self.visit(ctx.expression())

    # ------------------------------------------------------------------
    # Expression alternatives
    # ------------------------------------------------------------------

    # --- Dot postfix ---
    def visitDotNavigation(self, ctx: BOCLParser.DotNavigationContext):
        receiver = self.visit(ctx.expression())
        prop = self._navigated_property(receiver, ctx.ID().getText())
        # Top-level access (`self.x`, `iter.x`) keeps the legacy bare-Property
        # AST so existing evaluator paths still work. Chained navigation
        # (`self.x.y`) wraps in a PropertyCallExpression so the evaluator can
        # walk the chain by traversing association ends.
        if isinstance(receiver, VariableExp):
            return prop
        pce = PropertyCallExpression(prop.name, prop)
        pce.source = receiver
        return pce

    def visitDotSize(self, ctx: BOCLParser.DotSizeContext):
        source = self.visit(ctx.expression())
        oce = OperationCallExpression(name="Size", operation="Size", arguments=[])
        oce.source = source
        return oce

    def visitDotKeywordNavigation(self, ctx: BOCLParser.DotKeywordNavigationContext):
        """Resolve ``self.size`` or ``self.date``: a property may be named like a keyword of the grammar.

        The lexer reads such a name as its keyword, so ``dotNavigation``, which expects an ``ID``,
        never matches it (BESSER-PEARL/BESSER#198).
        """
        receiver = self.visit(ctx.expression())
        prop = self._navigated_property(receiver, ctx.keyword().getText())
        if isinstance(receiver, VariableExp):
            return prop
        pce = PropertyCallExpression(prop.name, prop)
        pce.source = receiver
        return pce

    def visitAtPre(self, ctx: BOCLParser.AtPreContext):
        """``self.total@pre``: the value before the operation, which only a postcondition knows."""
        condition = ctx.parentCtx
        while condition is not None and not isinstance(condition, BOCLParser.OperationConditionContext):
            condition = condition.parentCtx
        if condition is None or not condition.POST():
            raise BOCLSyntaxError(["'@pre' is the value before an operation: only a postcondition can use it, for "
                                   "example 'context Account::pay(amount: Real) post: self.total = self.total@pre - amount'"])
        oce = OperationCallExpression(name="ATPRE", operation="ATPRE", arguments=[])
        oce.source = self.visit(ctx.expression())
        return oce

    def visitDotMethodCall(self, ctx: BOCLParser.DotMethodCallContext):
        source = self.visit(ctx.expression())
        method_name = ctx.ID().getText()
        args = []
        if ctx.argList():
            args = [self.visit(e) for e in ctx.argList().expression()]

        # Handle Date method chains: Date::today().addDays(N)
        if isinstance(source, DateLiteralExpression) and method_name == "addDays":
            days = ""
            if args and isinstance(args[0], IntegerLiteralExpression):
                days = str(args[0].value)
            return DateLiteralExpression("date", f"{source.value}.addDays({days})")

        oce = OperationCallExpression(name=method_name, operation=method_name, arguments=args)
        oce.source = source
        return oce

    def visitAllInstancesExp(self, ctx: BOCLParser.AllInstancesExpContext):
        """``Session.allInstances()`` — the dot form of ``Session::allInstances()``.

        Without this override the generated ``visitChildren`` returns the
        value of the last child (the ``)`` token, i.e. ``None``), so any
        loop over ``X.allInstances()`` silently iterated over nothing in the
        evaluator. Both forms now produce the same ``ALLInstances`` node.
        """
        source = self.visit(ctx.expression())
        if isinstance(source, VariableExp):
            type_exp = TypeExp(source.name, source.name)
        else:
            type_exp = source
        oce = OperationCallExpression(name="ALLInstances", operation="ALLInstances", arguments=[])
        oce.source = type_exp
        return oce

    def _type_exp(self, name):
        return TypeExp(name, name)

    def visitDotOclIsTypeOf(self, ctx: BOCLParser.DotOclIsTypeOfContext):
        source = self.visit(ctx.expression())
        type_exp = self._type_exp(ctx.typeRef().getText())
        oce = OperationCallExpression(name="OCLISTYPEOF", operation="OCLISTYPEOF", arguments=[type_exp])
        oce.source = source
        return oce

    def visitDotOclAsType(self, ctx: BOCLParser.DotOclAsTypeContext):
        source = self.visit(ctx.expression())
        type_exp = self._type_exp(ctx.typeRef().getText())
        oce = OperationCallExpression(name="OCLASTYPE", operation="OCLASTYPE", arguments=[type_exp])
        oce.source = source
        return oce

    def visitDotOclIsKindOf(self, ctx: BOCLParser.DotOclIsKindOfContext):
        source = self.visit(ctx.expression())
        type_exp = self._type_exp(ctx.typeRef().getText())
        oce = OperationCallExpression(name="OCLISKINDOF", operation="OCLISKINDOF", arguments=[type_exp])
        oce.source = source
        return oce

    # --- Arrow postfix ---
    def visitArrowIterator(self, ctx: BOCLParser.ArrowIteratorContext):
        return self._loop(ctx.iteratorOp().getText(), ctx)

    def _loop(self, name, ctx):
        """The iterator ``name`` of ``source->name(variables | body)``."""
        loop = LoopExp(name, None)
        loop.source = self.visit(ctx.expression(0))
        # The variables are visible in the body only, where they may hide outer ones.
        outer_iterators = dict(self.iterators_context)
        for variable, declared, element in self._iterator_types(ctx.iteratorVarDecl(), loop.source):
            self.iterators_context[variable] = declared or element
            loop.addIterator(self._iterator(variable, declared, element))
        loop.add_body(self.visit(ctx.expression(1)))
        self._check_loop(loop)
        self.iterators_context = outer_iterators
        return loop

    def _iterator_types(self, declaration, source):
        """``(name, declared class or None, inferred type or None)`` of each variable of an iterator.

        A type covers the variables before it that have none, as in ``forAll(a, b : Book | ...)``.
        """
        element = self._receiver_type(source)
        types = []
        for variable in declaration.iteratorVar():
            declared = None
            if variable.typeRef():
                type_name = variable.typeRef().getText()
                declared = self._get_class_by_name(type_name)
                if declared is None and variable.typeRef().ID():
                    raise BOCLSyntaxError([f"The type '{type_name}' of the variable '{variable.ID().getText()}' is "
                                           f"not a class of the model{self._did_you_mean(type_name, self._type_names())}"],
                                          missing_element=type_name)
            types.append((variable.ID().getText(), declared, element))
        for index in range(len(types) - 2, -1, -1):
            if types[index][1] is None:
                types[index] = (types[index][0], types[index + 1][1], element)
        return types

    def _iterator(self, name, declared, element):  # pylint: disable=unused-argument
        # Without a type, the variable ranges over the source's elements.
        return IteratorExp(name, declared or "NotMentioned")

    def _check_loop(self, loop):
        """Hook: refuse an iterator whose body does not fit it."""

    def _type_names(self):
        return sorted(t.name for t in self.dm.types) if self.dm is not None else []

    @staticmethod
    def _did_you_mean(name, names):
        by_case = [known for known in names if known.lower() == name.lower()]
        close = by_case or difflib.get_close_matches(name, names, n=1, cutoff=0.7)
        return f". Did you mean '{close[0]}'?" if close else ""

    def visitArrowNamedIterator(self, ctx: BOCLParser.ArrowNamedIteratorContext):
        """An iterator without a keyword of its own, such as ``one(l | l.quantity > 1)``."""
        name = ctx.ID().getText()
        if name not in NAMED_ITERATORS:
            raise self._unknown_operation(name)
        return self._loop(name, ctx)

    def visitArrowNamedCall(self, ctx: BOCLParser.ArrowNamedCallContext):
        """A collection operation without a keyword of its own, such as ``count(x)`` or ``max()``."""
        name = ctx.ID().getText()
        arguments = ctx.argList().expression() if ctx.argList() else []
        if name in NAMED_ITERATORS and len(arguments) == 1:
            return self._short_loop(name, ctx.expression(), arguments[0])
        if name not in NAMED_OPERATIONS:
            raise self._unknown_operation(name)
        operation, expected = NAMED_OPERATIONS[name]
        if len(arguments) != expected:
            raise BOCLSyntaxError([f"'->{name}' takes {expected or 'no'} argument{'s' * (expected != 1)}, "
                                   f"not {len(arguments)}"])
        oce = OperationCallExpression(name=operation, operation=operation, arguments=[self.visit(a) for a in arguments])
        oce.source = self.visit(ctx.expression())
        return oce

    def _unknown_operation(self, name):
        if name == "iterate":
            return BOCLSyntaxError([ITERATE_ADVICE])
        known = [*_KEYWORD_OPERATIONS, *NAMED_OPERATIONS, *NAMED_ITERATORS]
        return BOCLSyntaxError([f"'->{name}' is not an operation on collections"
                                f"{self._did_you_mean(name, known) or '. Use one of: ' + ', '.join(known)}"])

    def visitArrowIteratorShort(self, ctx: BOCLParser.ArrowIteratorShortContext):
        return self._short_loop(ctx.iteratorOp().getText(), ctx.expression(0), ctx.expression(1))

    def _short_loop(self, name, source, body):
        """The iterator ``name`` of ``source->name(body)``, which names no variable."""
        loop = LoopExp(name, None)
        loop.source = self.visit(source)
        loop.add_body(self.visit(body))
        return loop

    def visitArrowSize(self, ctx: BOCLParser.ArrowSizeContext):
        source = self.visit(ctx.expression())
        oce = OperationCallExpression(name="Size", operation="Size", arguments=[])
        oce.source = source
        return oce

    def visitArrowIsEmpty(self, ctx: BOCLParser.ArrowIsEmptyContext):
        source = self.visit(ctx.expression())
        oce = OperationCallExpression(name="IsEmpty", operation="IsEmpty", arguments=[])
        oce.source = source
        return oce

    def visitArrowNotEmpty(self, ctx: BOCLParser.ArrowNotEmptyContext):
        source = self.visit(ctx.expression())
        oce = OperationCallExpression(name="NotEmpty", operation="NotEmpty", arguments=[])
        oce.source = source
        return oce

    def visitArrowasSet(self, ctx: BOCLParser.ArrowasSetContext):
        source = self.visit(ctx.expression())
        oce = OperationCallExpression(name="ASSET", operation="ASSET", arguments=[])
        oce.source = source
        return oce

    def visitIntersection(self, ctx: BOCLParser.IntersectionContext):
        source = self.visit(ctx.expression(0))
        arg = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="INTERSECTION", operation="INTERSECTION", arguments=[arg])
        oce.source = source
        return oce

    def visitIsunique(self, ctx: BOCLParser.IsuniqueContext):
        """``isUnique(email)``, or ``isUnique(p | p.email)`` as the standard writes it: the same tree."""
        if ctx.iteratorVarDecl():
            loop = self._loop("isUnique", ctx)
            body = loop.body[0]
            navigation = ctx.expression(1).getText().split(".")
            if len(loop.iterator) != 1 or len(navigation) != 2 or navigation[0] != loop.iterator[0].name \
                    or not isinstance(body, (Property, PropertyCallExpression)):
                return loop
            source, key = loop.source, body.property if isinstance(body, PropertyCallExpression) else body
        else:
            source, key = self.visit(ctx.expression(0)), self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="ISUNIQUE", operation="ISUNIQUE", arguments=[key])
        oce.source = source
        return oce

    def visitArrowSum(self, ctx: BOCLParser.ArrowSumContext):
        source = self.visit(ctx.expression())
        oce = OperationCallExpression(name="Sum", operation="Sum", arguments=[])
        oce.source = source
        return oce

    def visitArrowIncludes(self, ctx: BOCLParser.ArrowIncludesContext):
        source = self.visit(ctx.expression(0))
        arg = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="INCLUDES", operation="INCLUDES", arguments=[arg])
        oce.source = source
        return oce

    def visitArrowExcludes(self, ctx: BOCLParser.ArrowExcludesContext):
        source = self.visit(ctx.expression(0))
        arg = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="EXCLUDES", operation="EXCLUDES", arguments=[arg])
        oce.source = source
        return oce

    def visitArrowUnion(self, ctx: BOCLParser.ArrowUnionContext):
        source = self.visit(ctx.expression(0))
        arg = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="UNION", operation="UNION", arguments=[arg])
        oce.source = source
        return oce

    def visitArrowFirst(self, ctx: BOCLParser.ArrowFirstContext):
        source = self.visit(ctx.expression())
        oce = OperationCallExpression(name="First", operation="First", arguments=[])
        oce.source = source
        return oce

    def visitArrowLast(self, ctx: BOCLParser.ArrowLastContext):
        source = self.visit(ctx.expression())
        oce = OperationCallExpression(name="Last", operation="Last", arguments=[])
        oce.source = source
        return oce

    def visitArrowPrepend(self, ctx: BOCLParser.ArrowPrependContext):
        source = self.visit(ctx.expression(0))
        arg = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="PREPEND", operation="PREPEND", arguments=[arg])
        oce.source = source
        return oce

    def visitArrowAppend(self, ctx: BOCLParser.ArrowAppendContext):
        source = self.visit(ctx.expression(0))
        arg = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="APPEND", operation="APPEND", arguments=[arg])
        oce.source = source
        return oce

    def visitArrowSymDiff(self, ctx: BOCLParser.ArrowSymDiffContext):
        source = self.visit(ctx.expression(0))
        arg = self.visit(ctx.expression(1))
        oce = OperationCallExpression(
            name="SYMMETRICDIFFERENCE", operation="SYMMETRICDIFFERENCE", arguments=[arg]
        )
        oce.source = source
        return oce

    def visitArrowSubSequence(self, ctx: BOCLParser.ArrowSubSequenceContext):
        source = self.visit(ctx.expression(0))
        arg1 = self.visit(ctx.expression(1))
        arg2 = self.visit(ctx.expression(2))
        oce = OperationCallExpression(
            name="SUBSEQUENCE", operation="SUBSEQUENCE", arguments=[arg1, arg2]
        )
        oce.source = source
        return oce

    def visitArrowSubOrderedSet(self, ctx: BOCLParser.ArrowSubOrderedSetContext):
        source = self.visit(ctx.expression(0))
        arg1 = self.visit(ctx.expression(1))
        arg2 = self.visit(ctx.expression(2))
        oce = OperationCallExpression(
            name="SUBORDEREDSET", operation="SUBORDEREDSET", arguments=[arg1, arg2]
        )
        oce.source = source
        return oce

    # --- Unary ---
    def visitUnaryExpr(self, ctx: BOCLParser.UnaryExprContext):
        operand = self.visit(ctx.expression())
        if ctx.NOT():
            return OperationCallExpression(name="unary_not", operation="not", arguments=[operand])
        # A negated number is a negative literal, which every consumer of literals reads.
        if isinstance(operand, (IntegerLiteralExpression, RealLiteralExpression)):
            return type(operand)("NP", -operand.value)
        return OperationCallExpression(name="unary_minus", operation="-", arguments=[operand])

    # --- Binary arithmetic ---
    def visitMulDivExpr(self, ctx: BOCLParser.MulDivExprContext):
        left = self.visit(ctx.expression(0))
        right = self.visit(ctx.expression(1))
        op = ctx.getChild(1).getText()
        infix = InfixOperator(op)
        oce = OperationCallExpression(name="Operation", operation=op, arguments=[left, infix, right])
        return oce

    def visitAddSubExpr(self, ctx: BOCLParser.AddSubExprContext):
        left = self.visit(ctx.expression(0))
        right = self.visit(ctx.expression(1))
        op = ctx.getChild(1).getText()
        infix = InfixOperator(op)
        oce = OperationCallExpression(name="Operation", operation=op, arguments=[left, infix, right])
        return oce

    # --- Comparison ---
    def visitComparisonExpr(self, ctx: BOCLParser.ComparisonExprContext):
        left = self.visit(ctx.expression(0))
        right = self.visit(ctx.expression(1))
        op = ctx.getChild(1).getText()
        infix = InfixOperator(op)
        oce = OperationCallExpression(name="Operation", operation=op, arguments=[left, infix, right])
        return oce

    # --- Logical ---
    def visitAndExpr(self, ctx: BOCLParser.AndExprContext):
        left = self.visit(ctx.expression(0))
        right = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="AND_BINARY", operation="and", arguments=[left, right])
        return oce

    def visitOrExpr(self, ctx: BOCLParser.OrExprContext):
        left = self.visit(ctx.expression(0))
        right = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="OR_BINARY", operation="or", arguments=[left, right])
        return oce

    def visitXorExpr(self, ctx: BOCLParser.XorExprContext):
        left = self.visit(ctx.expression(0))
        right = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="XOR_BINARY", operation="xor", arguments=[left, right])
        return oce

    def visitImpliesExpr(self, ctx: BOCLParser.ImpliesExprContext):
        left = self.visit(ctx.expression(0))
        right = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="IMPLIES_BINARY", operation="implies", arguments=[left, right])
        return oce

    # --- Let ---
    def visitLetExpr(self, ctx: BOCLParser.LetExprContext):
        """``let a = <value> in <body>``: the body with the value in place of ``a``, so the tree has no ``let``."""
        outer = dict(self.iterators_context)
        values = []
        for variable in ctx.letVar():
            name, value = variable.ID().getText(), self._let_value(variable.expression())
            declared = self._get_class_by_name(variable.typeRef().getText()) if variable.typeRef() else None
            values.append((name, value, {v.name for v in walk(value) if isinstance(v, VariableExp)} & set(outer)))
            self.iterators_context[name] = declared or self._receiver_type(value)
        body = self.visit(ctx.expression())
        self.iterators_context = outer
        for name, value, free in reversed(values):
            nodes = list(walk(body))
            hidden = free & {it.name for node in nodes if isinstance(node, LoopExp) for it in node.iterator}
            if hidden:
                raise BOCLSyntaxError([f"The variable '{sorted(hidden)[0]}' is declared twice, and the 'let' of "
                                       f"'{name}' uses the first one: give one of them another name"])
            body = substitute(body, name, value)
            if sum(1 for _ in walk(body)) > _MAX_LET_NODES:
                raise BOCLSyntaxError([f"The 'let' of '{name}' makes the rule too large: split it into several rules"])
        return body

    def _let_value(self, ctx):
        return self.visit(ctx)

    # --- If-then-else ---
    def visitIfThenElseExpr(self, ctx: BOCLParser.IfThenElseExprContext):
        condition = self.visit(ctx.expression(0))
        then_expr = self.visit(ctx.expression(1))
        else_expr = self.visit(ctx.expression(2))
        if_exp = IfExp("IfExp", "IfExpression")
        if_exp.ifCondition = condition
        if_exp.thenExpression = then_expr
        if_exp.elseCondition = else_expr
        return if_exp

    # --- Primary pass-through ---
    def visitPrimaryExpr(self, ctx: BOCLParser.PrimaryExprContext):
        return self.visit(ctx.primaryExpression())

    # ------------------------------------------------------------------
    # Primary expression alternatives
    # ------------------------------------------------------------------
    def visitSelfExpr(self, ctx: BOCLParser.SelfExprContext):
        return VariableExp("self", None)

    def visitStringLiteral(self, ctx: BOCLParser.StringLiteralContext):
        raw = ctx.STRING_LITERAL().getText()
        value = raw[1:-1]
        if raw.startswith('"'):  # "it's" is 'it\'s': the tree keeps the escapes of the single-quoted form
            value = value.replace('\\"', '"').replace("\\'", "'").replace("'", "\\'")
        return StringLiteralExpression("str", value)

    def visitNumberLiteral(self, ctx: BOCLParser.NumberLiteralContext):
        text = ctx.NUMBER().getText()
        if not text.isdigit():
            return RealLiteralExpression("NP", float(text))
        return IntegerLiteralExpression("NP", int(text))

    def visitBooleanLiteral(self, ctx: BOCLParser.BooleanLiteralContext):
        text = ctx.BOOLEAN_LITERAL().getText()
        return BooleanLiteralExpression("NP", text == "true")

    def visitNullLiteral(self, ctx: BOCLParser.NullLiteralContext):
        return None

    def visitAllInstancesExpr(self, ctx: BOCLParser.AllInstancesExprContext):
        type_exp = self._type_exp(ctx.ID().getText())
        oce = OperationCallExpression(name="ALLInstances", operation="ALLInstances", arguments=[])
        oce.referredOperation = OperationCallExpression(
            name="ALLInstances", operation="ALLInstances", arguments=[]
        )
        oce.source = type_exp
        return oce

    def visitEnumLiteralExpr(self, ctx: BOCLParser.EnumLiteralExprContext):
        """``Enumeration::LITERAL``, resolved against the domain model's enumerations."""
        return self._enum_literal(ctx.ID(0).getText(), ctx.ID(1).getText())

    def visitCollectionLiteral(self, ctx: BOCLParser.CollectionLiteralContext):
        """``Set{1, 2}`` or ``Sequence{1..5}``."""
        kind = ctx.getChild(0).getText()
        literal = CollectionLiteralExp(kind, kind)
        for item in ctx.collectionItem():
            values = [self.visit(e) for e in item.expression()]
            if len(values) == 1:
                literal.add(CollectionItem("item", values[0]))
            else:
                part = CollectionRange("range")
                part.first, part.last = values
                literal.add(part)
        return literal

    def _enum_literal(self, enum_name, literal_name):
        enumerations = self.dm.get_enumerations() if self.dm is not None else set()
        enumeration = next((e for e in enumerations if e.name == enum_name), None)
        if enumeration is None:
            raise BOCLSyntaxError(
                [f"Enumeration '{enum_name}' not found in the domain model"],
                missing_element=enum_name,
            )
        literal = next((lit for lit in enumeration.literals if lit.name == literal_name), None)
        if literal is None:
            raise BOCLSyntaxError(
                [f"Enumeration '{enum_name}' has no literal '{literal_name}'. It has: "
                 + ", ".join(sorted(lit.name for lit in enumeration.literals))],
                missing_element=f"{enum_name}.{literal_name}",
            )
        return EnumLiteralExpression("enum", literal)

    def visitDateFuncExpr(self, ctx: BOCLParser.DateFuncExprContext):
        func_name = ctx.ID().getText()
        date_str = f"Date::{func_name}()"
        return DateLiteralExpression("date", date_str)

    def visitFunctionCallExpr(self, ctx: BOCLParser.FunctionCallExprContext):
        name = ctx.ID().getText()
        args = []
        if ctx.argList():
            args = [self.visit(e) for e in ctx.argList().expression()]
        oce = OperationCallExpression(name=name, operation=name, arguments=args)
        return oce

    def visitParenExpr(self, ctx: BOCLParser.ParenExprContext):
        return self.visit(ctx.expression())

    def visitIdExpr(self, ctx: BOCLParser.IdExprContext):
        name = ctx.ID().getText()
        # Check if it's a known iterator variable
        if name in self.iterators_context:
            return VariableExp(name, None)
        # Try to resolve as a property
        prop = self._resolve_property(name)
        if prop is not None:
            return prop
        prop = self._resolve_property_in_iterators(name)
        if prop is not None:
            return prop
        # Return as variable expression
        return VariableExp(name, None)
