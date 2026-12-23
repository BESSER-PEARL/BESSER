from besser.BUML.metamodel.ocl.ocl import (
    OperationCallExpression, LoopExp, IfExp, IteratorExp,
    IntegerLiteralExpression, RealLiteralExpression,
    BooleanLiteralExpression, StringLiteralExpression,
    DateLiteralExpression, EnumLiteralExpression, InfixOperator,
    PropertyCallExpression, TypeExp, VariableExp,
)
from besser.BUML.metamodel.structural.structural import Property
from .error_handling import BOCLSyntaxError
from .BOCLVisitor import BOCLVisitor
from .BOCLParser import BOCLParser


#: Collection operations whose result holds elements of the source collection's type.
_KEEP_ELEMENT_TYPE = {
    "ASSET", "First", "Last", "INTERSECTION", "SUBSEQUENCE", "SUBORDEREDSET", "APPEND", "PREPEND",
}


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
        for end in context_class.all_association_ends():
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
            if receiver.name in ("select", "reject", "closure"):
                return self._receiver_type(receiver.source)
            if receiver.name == "collect":
                body = receiver.body[0]
                if isinstance(body, VariableExp) and body.name in {it.name for it in receiver.iterator}:
                    return self._receiver_type(receiver.source)
                return self._receiver_type(body)
            return None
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
        if target_type is None:
            raise BOCLSyntaxError([f"{message}: the type of the expression it is navigated from is not known"])
        owner_name = getattr(target_type, "name", target_type)
        if target_type is not self.context_class:
            message += f": it is navigated from '{owner_name}', which has no such property"
        raise BOCLSyntaxError([message], missing_element=f"{owner_name}.{name}")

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

    def visitPreCondition(self, ctx: BOCLParser.PreConditionContext):
        self.context_name = ctx.ID(0).getText()
        return self.visit(ctx.expression())

    def visitPostCondition(self, ctx: BOCLParser.PostConditionContext):
        self.context_name = ctx.ID(0).getText()
        return self.visit(ctx.expression())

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

    def visitDotSizeNavigation(self, ctx: BOCLParser.DotSizeNavigationContext):
        """Resolve ``self.size`` as a property when no parens follow.

        ``size`` is a reserved OCL keyword for the ``->size()`` / ``.size()``
        collection op, so the lexer always tokenizes it as ``SIZE`` and the
        plain ``dotNavigation`` rule (which expects ``ID``) never matches.
        Without this fallback, any domain model with an attribute literally
        named ``size`` fails to parse even though the metamodel allows it
        (see BESSER-PEARL/BESSER#198).
        """
        return self._navigate_keyword_property(ctx, "size")

    def visitDotDateNavigation(self, ctx: BOCLParser.DotDateNavigationContext):
        """Resolve ``self.date`` as a property when no parens follow.

        Same collision as ``size`` above: ``date`` is a reserved keyword (it
        opens ``Date::now()``), so the lexer always tokenizes it as ``DATE``
        and ``dotNavigation`` (which expects ``ID``) never matches. BUML's own
        ``DateType`` is named ``date``, and ontologies routinely declare a
        ``date`` property, so without this fallback neither can be navigated.
        """
        return self._navigate_keyword_property(ctx, ctx.DATE().getText())

    def visitDotClosureNavigation(self, ctx: BOCLParser.DotClosureNavigationContext):
        """Resolve ``self.closure`` as a property: ``closure`` is the iterator keyword."""
        return self._navigate_keyword_property(ctx, "closure")

    def _navigate_keyword_property(self, ctx, name: str):
        """Resolve ``<expression>.<name>`` where ``name`` is a lexer keyword.

        Shared by :meth:`visitDotSizeNavigation` and :meth:`visitDotDateNavigation`,
        which differ only in which keyword token they were reached through.
        """
        receiver = self.visit(ctx.expression())
        prop = self._navigated_property(receiver, name)
        if isinstance(receiver, VariableExp):
            return prop
        pce = PropertyCallExpression(prop.name, prop)
        pce.source = receiver
        return pce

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

    def visitDotOclIsTypeOf(self, ctx: BOCLParser.DotOclIsTypeOfContext):
        source = self.visit(ctx.expression())
        type_name = ctx.typeRef().getText()
        type_exp = TypeExp(type_name, type_name)
        oce = OperationCallExpression(name="OCLISTYPEOF", operation="OCLISTYPEOF", arguments=[type_exp])
        oce.source = source
        return oce

    def visitDotOclAsType(self, ctx: BOCLParser.DotOclAsTypeContext):
        source = self.visit(ctx.expression())
        type_name = ctx.typeRef().getText()
        type_exp = TypeExp(type_name, type_name)
        oce = OperationCallExpression(name="OCLASTYPE", operation="OCLASTYPE", arguments=[type_exp])
        oce.source = source
        return oce

    def visitDotOclIsKindOf(self, ctx: BOCLParser.DotOclIsKindOfContext):
        source = self.visit(ctx.expression())
        type_name = ctx.typeRef().getText()
        type_exp = TypeExp(type_name, type_name)
        oce = OperationCallExpression(name="OCLISKINDOF", operation="OCLISKINDOF", arguments=[type_exp])
        oce.source = source
        return oce

    # --- Arrow postfix ---
    def visitArrowIterator(self, ctx: BOCLParser.ArrowIteratorContext):
        source = self.visit(ctx.expression(0))
        op_name = ctx.iteratorOp().getText()
        loop = LoopExp(op_name, None)
        loop.source = source

        # The variables are visible in the body only, where they may hide outer ones.
        outer_iterators = dict(self.iterators_context)
        # Parse iterator variable declarations
        var_decl = ctx.iteratorVarDecl()
        ids = var_decl.ID()
        i = 0
        while i < len(ids):
            var_name = ids[i].getText()
            var_type = None
            # Check if next token is a type (COLON ID pattern)
            if i + 1 < len(ids):
                # Check if there's a colon between them in the original text
                type_name = ids[i + 1].getText()
                var_type = self._get_class_by_name(type_name)
                if var_type is not None:
                    self.iterators_context[var_name] = var_type
                    it = IteratorExp(var_name, var_type)
                    loop.addIterator(it)
                    i += 2
                    continue
            # No type annotation: the variable ranges over the source's elements.
            it = IteratorExp(var_name, "NotMentioned")
            loop.addIterator(it)
            self.iterators_context[var_name] = self._receiver_type(source)
            i += 1

        # Visit the body expression
        body = self.visit(ctx.expression(1))
        loop.add_body(body)

        self.iterators_context = outer_iterators
        return loop

    def visitArrowIteratorShort(self, ctx: BOCLParser.ArrowIteratorShortContext):
        source = self.visit(ctx.expression(0))
        op_name = ctx.iteratorOp().getText()
        loop = LoopExp(op_name, None)
        loop.source = source

        body = self.visit(ctx.expression(1))
        loop.add_body(body)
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
        source = self.visit(ctx.expression(0))
        arg = self.visit(ctx.expression(1))
        oce = OperationCallExpression(name="ISUNIQUE", operation="ISUNIQUE", arguments=[arg])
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
        op = ctx.compOp().getText()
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

    # --- If-then-else ---
    def visitIfThenElseExpr(self, ctx: BOCLParser.IfThenElseExprContext):
        condition = self.visit(ctx.expression(0))
        then_expr = self.visit(ctx.expression(1))
        else_expr = self.visit(ctx.expression(2))
        if_exp = IfExp("if", "IfExpression")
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
        # Remove surrounding single quotes
        value = raw[1:-1]
        return StringLiteralExpression("str", value)

    def visitNumberLiteral(self, ctx: BOCLParser.NumberLiteralContext):
        text = ctx.NUMBER().getText()
        if '.' in text:
            return RealLiteralExpression("NP", float(text))
        return IntegerLiteralExpression("NP", int(text))

    def visitBooleanLiteral(self, ctx: BOCLParser.BooleanLiteralContext):
        text = ctx.BOOLEAN_LITERAL().getText()
        return BooleanLiteralExpression("NP", text == "true")

    def visitNullLiteral(self, ctx: BOCLParser.NullLiteralContext):
        return None

    def visitAllInstancesExpr(self, ctx: BOCLParser.AllInstancesExprContext):
        class_name = ctx.ID().getText()
        type_exp = TypeExp(class_name, class_name)
        oce = OperationCallExpression(name="ALLInstances", operation="ALLInstances", arguments=[])
        oce.referredOperation = OperationCallExpression(
            name="ALLInstances", operation="ALLInstances", arguments=[]
        )
        oce.source = type_exp
        return oce

    def visitEnumLiteralExpr(self, ctx: BOCLParser.EnumLiteralExprContext):
        """``Enumeration::LITERAL``, resolved against the domain model's enumerations."""
        enum_name, literal_name = ctx.ID(0).getText(), ctx.ID(1).getText()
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
                [f"Enumeration '{enum_name}' has no literal '{literal_name}'"],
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
