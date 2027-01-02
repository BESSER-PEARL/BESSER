from besser.BUML.metamodel.action_language.action_language import Condition, Block, ConditionalBranch, DoWhile, While, \
    CondLoop, Iterator, RangeLiteral, SequenceLiteral, EnumLiteral, NullLiteral, RealLiteral, BoolLiteral, \
    StringLiteral, IntLiteral, Literal, Reference, InstanceOf, Concatenation, Minus, Plus, Mult, Remain, Div, \
    BinaryArithmetic, UnaryMinus, Arithmetic, Ternary, NullCoalessing, Cast, ArrayAccess, FieldAccess, This, \
    ProcedureCall, StandardLibCall, MethodCall, New, Call, Not, GreaterEq, Unequal, Less, Greater, Equal, Or, And, \
    LessEq, BinaryBoolean, Boolean, Expression, Return, For, ImplicitDecl, ExplicitDecl, NameDecl, Statement, \
    Assignment, BoolType, EnumType, IntType, StringType, RealType, Type, FunctionType, SequenceType, ObjectType, \
    Multiplicity, AnyType, OptionalType, FunctionDefinition, Parameter, AssignTarget, Nothing
from besser.BUML.metamodel.action_language.visitors import BALVisitor
from besser.BUML.metamodel.structural import (
    Class, DomainModel, Enumeration, MethodImplementationType, Property, ValidationIssue,
)
from besser.BUML.notations.action_language.ActionLanguageASTBuilder import parse_bal
from besser.generators.action_language.ActionLanguageTypeChecker import BALTypeChecker, TypeCheckingContext, \
    check_bal, constructor_attributes
from besser.generators.default_literals import enum_default
from besser.generators.structural_utils import is_many_valued, is_tableless, key_attribute


def bal_to_rest(method: FunctionDefinition, class_name:str) -> str:
    try:
        warning, errors = check_bal(method)
    except Exception as exc:  # a checker defect still names the method instead of a bare 500
        raise ValueError(f"Method {class_name}.{method.name} could not be checked; look for a misspelled "
                         f"attribute, method or variable name in its code ({type(exc).__name__}: {exc})") from exc
    if errors:
        msgs = [error.message() for error in errors]
        # ValueError: the editor shows it to the user (HTTP 400) instead of a bare 500
        raise ValueError(f"Method {class_name}.{method.name} has errors in its code:\n" + "\n".join(msgs))
    generator = BALRESTGenerator(class_name)
    return generator.generate(method)

def method_issues(model: DomainModel) -> list[ValidationIssue]:
    """One issue for each BAL method of ``model`` that :func:`bal_to_rest` refuses, about that method."""
    issues = []
    for cls in sorted(model.get_classes(), key=lambda c: c.name):
        for method in sorted(cls.methods, key=lambda m: m.name):
            if method.implementation_type != MethodImplementationType.BAL:
                continue
            try:
                bal_to_rest(parse_bal(model, cls, method.code or ""), cls.name)
            except Exception as exc:  # also a defect of the parser: it must not fail the whole validation
                issues.append(ValidationIssue(
                    f"The Backend and Web Application generators refuse this diagram. {exc}", method, cls))
    return issues


def _create_value(attribute: Property, value: str) -> str:
    """``value`` as ``<Class>Create`` takes it: an enumeration by name, the schemas have enums of their own."""
    if isinstance(attribute.type, Enumeration):
        if is_many_valued(attribute):
            return f"([_literal.name for _literal in _literals] if (_literals := {value}) is not None else None)"
        return f"(_literal.name if (_literal := {value}) is not None else None)"
    return value


def _key(clazz: Class) -> str:
    """The attribute that holds the identifier of a record of ``clazz``, which its routes take."""
    key = key_attribute(clazz)
    return key.name if key else "id"


def _record(clazz: Class, record: str) -> str:
    """What a route function of ``clazz`` finds ``record`` by: its identifier, or the record itself for an abstract
    class without a table, where records of several subclasses can have the same identifier."""
    return record if is_tableless(clazz) else f"{record}.{_key(clazz)}"


def _is_link_list(node) -> bool:
    """Whether ``node`` reads an association end that holds several records."""
    return isinstance(node, FieldAccess) and isinstance(node.field.type, Class) and node.field.multiplicity.max > 1


class RESTGenerationContext:
    def __init__(self):
        self.loops = 0  # numbers each for loop's sequence variables

def indent(lines):
    out = []
    for line in lines:
        out.append('    '+line)
    return out

class BALRESTGenerator(BALVisitor[RESTGenerationContext, list[str]]):

    def __init__(self, class_name:str):
        self.class_name = class_name
        self.root_function = True

    def generate(self, node: FunctionDefinition):
        lines = node.accept(self, RESTGenerationContext())
        return "\n".join(lines)

    def visit_AssignTarget(self, node: AssignTarget, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_Parameter(self, node: Parameter, context: RESTGenerationContext) -> list[str]:
        if node.declared_type is None:
            return [node.name]
        param_type = node.declared_type.accept(self, context)[0]
        expr = ""
        if node.default is not None:
            expr = node.default.accept(self, context)[0]
            expr = " = " + expr
        return [f"{node.name}: {param_type}{expr}"]

    def visit_FunctionDefinition(self, node: FunctionDefinition, context: RESTGenerationContext) -> list[str]:
        lines = []

        params = []
        for param in node.parameters:
            params.extend(param.accept(self, context))

        if self.root_function:
            lines.append(f"async def {node.name}({', '.join(params)}) -> {node.return_type.accept(self, context)[0]} :")
            self.root_function = False
        else:
            lines.append(f"async def {node.name}({', '.join(params)}) -> {node.return_type.accept(self, context)[0]} :")

        body = node.body.accept(self, context)
        lines.extend(indent(body))

        return lines


    def visit_AnyType(self, node: AnyType, context: RESTGenerationContext) -> list[str]:
        return ["Any"]

    def visit_Multiplicity(self, node: Multiplicity, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_ObjectType(self, node: ObjectType, context: RESTGenerationContext) -> list[str]:
        return [node.clazz.name]

    def visit_SequenceType(self, node: SequenceType, context: RESTGenerationContext) -> list[str]:
        return [f"list[{node.elementsType.accept(self, context)[0]}]"]

    def visit_OptionalType(self, node: OptionalType, context: RESTGenerationContext) -> list[str]:
        return node.type.accept(self, context)

    def visit_FunctionType(self, node: FunctionType, context: RESTGenerationContext) -> list[str]:
        return ["Any"]

    def visit_Type(self, node: Type, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_RealType(self, node: RealType, context: RESTGenerationContext) -> list[str]:
        return ["float"]

    def visit_StringType(self, node: StringType, context: RESTGenerationContext) -> list[str]:
        return ["str"]

    def visit_IntType(self, node: IntType, context: RESTGenerationContext) -> list[str]:
        return ["int"]

    def visit_EnumType(self, node: EnumType, context: RESTGenerationContext) -> list[str]:
        return [node.enum.name]

    def visit_BoolType(self, node: BoolType, context: RESTGenerationContext) -> list[str]:
        return ["bool"]

    def visit_Nothing(self, node: Nothing, context: RESTGenerationContext) -> list[str]:
        return ["None"]

    def _update(self, clazz: Class, field: Property, value: str) -> str:
        """The update of the record ``inst_to_update`` that sets ``field`` and keeps the rest. ``value`` is what
        ``<Class>Create`` takes: ids for related records."""
        mapping = []
        for attr in sorted(clazz.all_attributes(), key=lambda a: a.name):
            kept = _create_value(attr, f"inst_to_update.{attr.name}")
            mapping.append(f"{attr.name} = {value if attr.name == field.name else kept}")

        # <Class>Create takes related ids, not ORM objects
        for end in sorted(clazz.all_association_ends(), key=lambda e: e.name):
            key = _key(end.type)
            if end.name == field.name:
                mapping.append(f"{end.name} = {value}")
            elif end.multiplicity.max > 1:
                mapping.append(f"{end.name} = [x.{key} for x in inst_to_update.{end.name}]")
            else:
                mapping.append(f"{end.name} = (inst_to_update.{end.name}.{key} "
                               f"if inst_to_update.{end.name} is not None else None)")

        # the route of an abstract class without a table has a parameter before the session
        database = "database=database" if is_tableless(clazz) else "database"
        return (f"await update_{clazz.name.lower()}({_record(clazz, 'inst_to_update')}, "
                f"{clazz.name}Create({', '.join(mapping)}), {database})")

    def visit_Assignment(self, node: Assignment, context: RESTGenerationContext) -> list[str]:

        target = node.target
        assignee = node.assignee.accept(self, context)[0]
        list_update = None

        if isinstance(target, ArrayAccess) and isinstance(target.receiver, FieldAccess):
            items = target.receiver.accept(self, context)[0]
            index = target.index.accept(self, context)[0]
            target = target.receiver
            if isinstance(target.field.type, Class):
                key = _key(target.field.type)
                list_update = [f"list_update = {items}", f"list_update = [x.{key} for x in list_update]",
                               f"list_update[{index}] = {assignee}.{key}"]
            else:
                list_update = [f"list_update = list({items})", f"list_update[{index}] = {assignee}"]

        if isinstance(target, FieldAccess):
            field = target.field
            receiver = target.receiver.accept(self, context)[0]
            out = [f"inst_to_update = {receiver}"]

            # We use the typechecker to know the type of the object on which we access the field
            type = target.receiver.accept(BALTypeChecker(), TypeCheckingContext())
            if not isinstance(type, ObjectType):
                return []

            if list_update is not None:
                out.extend(list_update)
                value = "list_update" if isinstance(field.type, Class) else _create_value(field, "list_update")
            elif _is_link_list(target):
                out.append(f"list_update = {assignee}")
                value = f"[x.{_key(field.type)} for x in list_update]"
            elif isinstance(field.type, Class):
                value = f"{assignee}.{_key(field.type)}"
            else:
                value = _create_value(field, assignee)
            return [*out, self._update(type.clazz, field, value)]
        else:
            target = node.target.accept(self, context)[0]
            return [f"{target} = {assignee}"]

    def _link_change(self, node: StandardLibCall, context: RESTGenerationContext) -> list[str]:
        """``add`` or ``remove`` on an association end: the list read from the database is a copy, so the record
        is updated with it."""
        ends = node.receiver
        elem = node.arguments[0].accept(self, context)[0]
        clazz = ends.receiver.accept(BALTypeChecker(), TypeCheckingContext()).clazz
        return [f"inst_to_update = {ends.receiver.accept(self, context)[0]}",
                f"list_update = {self._linked(ends, 'inst_to_update')}",
                f"await BAL_{node.function}(list_update, {elem})",
                self._update(clazz, ends.field, f"[x.{_key(ends.field.type)} for x in list_update]")]

    def visit_Statement(self, node: Statement, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_NameDecl(self, node: NameDecl, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_ExplicitDecl(self, node: ExplicitDecl, context: RESTGenerationContext) -> list[str]:
        return [f"{node.name}: {node.declared_type.accept(self, context)[0]}"]

    def visit_ImplicitDecl(self, node: ImplicitDecl, context: RESTGenerationContext) -> list[str]:
        return [f"{node.name}"]

    def visit_For(self, node: For, context: RESTGenerationContext) -> list[str]:
        lines = []
        body = []
        context.loops += 1
        loop = context.loops
        lengths = []
        for iterator in node.iterators:
            expr = iterator.sequence.accept(self, context)[0]
            sequence = f"_{iterator.var_name.name}_seq{loop}"
            lines.append(f"{sequence} = {expr}")
            lengths.append(f"len({sequence})")
            body.append(f"{iterator.var_name.name} = {sequence}[_i{loop}]")

        # the shortest sequence ends the loop
        count = lengths[0] if len(lengths) == 1 else f"min({', '.join(lengths)})"
        lines.append(f"for _i{loop} in range(0, {count}):")
        body.extend(node.body.accept(self, context))
        lines.extend(indent(body))

        return lines

    def visit_Return(self, node: Return, context: RESTGenerationContext) -> list[str]:
        expr = node.expr.accept(self, context)[0]
        return [f"return {expr}"]

    def visit_Expression(self, node: Expression, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_Boolean(self, node: Boolean, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_BinaryBoolean(self, node: BinaryBoolean, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_LessEq(self, node: LessEq, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} <= {right})"]

    def visit_And(self, node: And, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} and {right})"]

    def visit_Or(self, node: Or, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} or {right})"]

    def visit_Equal(self, node: Equal, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} == {right})"]

    def visit_Greater(self, node: Greater, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} > {right})"]

    def visit_Less(self, node: Less, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} < {right})"]

    def visit_Unequal(self, node: Unequal, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} != {right})"]

    def visit_GreaterEq(self, node: GreaterEq, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} >= {right})"]

    def visit_Not(self, node: Not, context: RESTGenerationContext) -> list[str]:
        expr = node.expr.accept(self, context)[0]
        return [f"(not {expr})"]

    def visit_Call(self, node: Call, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_New(self, node: New, context: RESTGenerationContext) -> list[str]:
        param_mapping_str = []
        name = node.clazz.clazz.name
        for param, arg in zip(constructor_attributes(node.clazz.clazz), node.arguments):
            expr = arg.accept(self, context)[0]
            param_mapping_str.append(f"{param.name} = {_create_value(param, expr)}")

        created = f"await create_{name.lower()}({name}Create({', '.join(param_mapping_str)}), database)"
        # create_<class> of a class with to-many ends answers {"<class>": obj, "<end>_ids": [...]}
        return [f"(_created['{name.lower()}'] if isinstance(_created := {created}, dict) else _created)"]

    def visit_MethodCall(self, node: MethodCall, context: RESTGenerationContext) -> list[str]:
        param_dict_str = []
        for param, arg in zip(node.method.parameters, node.arguments):
            expr = arg.accept(self, context)[0]
            param_dict_str.append(f"'{param.name}': {expr}")

        receiver = node.receiver.accept(self, context)[0]
        # the endpoint belongs to the receiver's class, not necessarily this one
        owner = node.method.owner

        # the route answers with the result as text, and leaves the value itself in the session
        return [f"(await execute_{owner.name.lower()}_{node.method.name}({_record(owner, receiver)}, "
                f"{{ {', '.join(param_dict_str)} }}, database=database), database.info.pop('result'))[1]"]

    def visit_StandardLibCall(self, node: StandardLibCall, context: RESTGenerationContext) -> list[str]:
        args = [node.receiver.accept(self, context)[0]]
        for arg in node.arguments:
            args.append(arg.accept(self, context)[0])
        return [f"(await BAL_{node.function}({', '.join(args)}))"]

    def visit_ProcedureCall(self, node: ProcedureCall, context: RESTGenerationContext) -> list[str]:
        args = []
        for arg in node.arguments:
            args.append(arg.accept(self, context)[0])
        return [f"(await {node.function.name}({', '.join(args)}))"]

    def visit_This(self, node: This, context: RESTGenerationContext) -> list[str]:
        return ['_' + self.class_name.lower() + '_object']

    def _linked(self, node: FieldAccess, receiver: str) -> str:
        """The records of the association end ``node`` reads, of the record ``receiver``."""
        other_end = [end for end in node.field.owner.ends if end is not node.field][0]
        return (f"(await get_{node.field.name.lower()}_of_{other_end.type.name.lower()}"
                f"({receiver}.{_key(other_end.type)}, database))['{node.field.name}']")

    def visit_FieldAccess(self, node: FieldAccess, context: RESTGenerationContext) -> list[str]:
        receiver = node.receiver.accept(self, context)[0]
        if not isinstance(node.field.type, Class):
            return [f"{receiver}.{node.field.name}"]
        elif node.field.multiplicity.max > 1:
            return [self._linked(node, receiver)]
        else:
            # get_<class> wraps the instance as {"<class>": obj, "<end>_ids": [...]}
            target = node.field.type.name.lower()
            return [f"(await get_{target}({receiver}.{node.field.name}.{_key(node.field.type)}, "
                    f"database))['{target}']"]

    def visit_ArrayAccess(self, node: ArrayAccess, context: RESTGenerationContext) -> list[str]:
        receiver = node.receiver.accept(self, context)[0]
        index = node.index.accept(self, context)[0]
        return [f"{receiver}[{index}]"]

    def visit_Cast(self, node: Cast, context: RESTGenerationContext) -> list[str]:
        return node.instance.accept(self, context)

    def visit_NullCoalessing(self, node: NullCoalessing, context: RESTGenerationContext) -> list[str]:
        nullable = node.nullable.accept(self, context)[0]
        elze = node.elze.accept(self, context)[0]
        # bound to a name, so a call on the left runs once
        return [f"(_nullable if (_nullable := {nullable}) is not None else {elze})"]

    def visit_Ternary(self, node: Ternary, context: RESTGenerationContext) -> list[str]:
        expr = node.expr.accept(self, context)[0]
        then = node.then.accept(self, context)[0]
        elze = node.elze.accept(self, context)[0]
        return [f"({then} if {expr} else {elze})"]

    def visit_Arithmetic(self, node: Arithmetic, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_UnaryMinus(self, node: UnaryMinus, context: RESTGenerationContext) -> list[str]:
        expr = node.expr.accept(self, context)[0]
        return [f"(- {expr})"]

    def visit_BinaryArithmetic(self, node: BinaryArithmetic, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_Div(self, node: Div, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} / {right})"]

    def visit_Remain(self, node: Remain, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} % {right})"]

    def visit_Mult(self, node: Mult, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} * {right})"]

    def visit_Plus(self, node: Plus, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} + {right})"]

    def visit_Minus(self, node: Minus, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"({left} - {right})"]

    def visit_Concatenation(self, node: Concatenation, context: RESTGenerationContext) -> list[str]:
        left = node.left.accept(self, context)[0]
        right = node.right.accept(self, context)[0]
        return [f"(str({left}) + str({right}))"]

    def visit_InstanceOf(self, node: InstanceOf, context: RESTGenerationContext) -> list[str]:
        instance = node.instance.accept(self, context)[0]
        the_type = node.type.accept(self, context)[0]
        return [f"isinstance({instance}, {the_type})"]

    def visit_Reference(self, node: Reference, context: RESTGenerationContext) -> list[str]:
        return [node.definition.name]

    def visit_Literal(self, node: Literal, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_IntLiteral(self, node: IntLiteral, context: RESTGenerationContext) -> list[str]:
        return [f"{node.value}"]

    def visit_StringLiteral(self, node: StringLiteral, context: RESTGenerationContext) -> list[str]:
        return [repr(node.value)]

    def visit_BoolLiteral(self, node: BoolLiteral, context: RESTGenerationContext) -> list[str]:
        return [f"{'True' if node.value else 'False'}"]

    def visit_RealLiteral(self, node: RealLiteral, context: RESTGenerationContext) -> list[str]:
        return [f"{node.value}"]

    def visit_NullLiteral(self, node: NullLiteral, context: RESTGenerationContext) -> list[str]:
        return ["None"]

    def visit_EnumLiteral(self, node: EnumLiteral, context: RESTGenerationContext) -> list[str]:
        return [enum_default(node.name, node.enumeration.enum.name)]

    def visit_SequenceLiteral(self, node: SequenceLiteral, context: RESTGenerationContext) -> list[str]:
        elems = []
        for elem in node.values:
            elems += elem.accept(self, context)
        return [f"[{', '.join(elems)}]"]

    def visit_RangeLiteral(self, node: RangeLiteral, context: RESTGenerationContext) -> list[str]:
        first = node.first.accept(self, context)[0]
        last = node.last.accept(self, context)[0]
        return [f"list(range({first}, 1+{last}))"]

    def visit_Iterator(self, node: Iterator, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_CondLoop(self, node: CondLoop, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_While(self, node: While, context: RESTGenerationContext) -> list[str]:
        cond = node.condition.accept(self, context)[0]
        lines = [f"while {cond}:"]
        lines += indent(node.body.accept(self, context))
        return lines

    def visit_DoWhile(self, node: DoWhile, context: RESTGenerationContext) -> list[str]:
        cond = node.condition.accept(self, context)[0]
        body = node.body.accept(self, context)
        body += [f"if not ({cond}):", "\tbreak"]
        lines = ["while True:"]
        lines += indent(body)
        return lines

    def visit_ConditionalBranch(self, node: ConditionalBranch, context: RESTGenerationContext) -> list[str]:
        pass

    def visit_Block(self, node: Block, context: RESTGenerationContext) -> list[str]:
        statements = []
        for statement in node.statements:
            if isinstance(statement, StandardLibCall) and statement.function in ("add", "remove") \
                    and _is_link_list(statement.receiver):
                statements += self._link_change(statement, context)
            else:
                statements += statement.accept(self, context)

        if len(statements) > 0:
            return statements
        else:
            return ["pass"]

    def visit_Condition(self, node: Condition, context: RESTGenerationContext) -> list[str]:
        cond = node.condition.accept(self, context)[0]
        lines = [f"if {cond}:"]
        then = node.then.accept(self, context)
        lines += indent(then)

        if isinstance(node.elze, Condition):
            elseif = node.elze.accept(self, context)
            elseif[0] = "el" + elseif[0]
            lines += elseif
        elif isinstance(node.elze, Block):
            elze = node.elze.accept(self, context)
            lines.append("else:")
            lines += indent(elze)

        return lines

