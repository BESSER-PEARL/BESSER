import json
import re

from besser.BUML.metamodel.structural import AssociationClass, BinaryAssociation, Class, DomainModel, Enumeration, \
    EnumerationLiteral, Generalization, IntegerType, Method, Multiplicity, Parameter, PrimitiveDataType, Property, Type
from .normalizer import AttributeDetails, Normalized, TypeUse
from .PlantUMLParser import PlantUMLParser
from .PlantUMLListener import PlantUMLListener

# Other names of the primitive types, in lower case. A class or enumeration of that name comes first.
_TYPE_ALIASES = {
    "string": "str", "text": "str", "char": "str", "varchar": "str",
    "integer": "int", "biginteger": "int", "long": "int", "short": "int", "byte": "int",
    "double": "float", "decimal": "float", "bigdecimal": "float", "real": "float", "number": "float",
    "boolean": "bool",
    "localdate": "date", "localtime": "time",
    "timestamp": "datetime", "localdatetime": "datetime",
    "duration": "timedelta",
    "object": "any",
}


class BUMLGenerationListener(PlantUMLListener):
    """
       This listener class generates a B-UML structural model from a parse-tree that
       representing a plantUML textual model

       ``source`` is the normalized text the tree was parsed from: it says what the grammar has no place for.
       ``line`` is the line of the diagram being read, for the message of an error.
    """

    VISIBILITY = {"+": "public", "-": "private", "#": "protected", "~": "package"}

    def __init__(self, source: Normalized):
        self.__source = source
        self.__buml_model = None
        self.line = 1
        self.warnings: list[str] = []

    def get_buml_model(self):
        """DomainModel: Retrieves the B-UML model instance."""
        return self.__buml_model

    def enterEveryRule(self, ctx):
        self.line = self.__source.lines[ctx.start.line - 1]

    def __name(self, node) -> str:
        """The name a token of the normalized text stands for."""
        text = node.getText()
        return self.__source.names.get(text, text)

    def __type(self, name: str, used_by: str) -> Type:
        """The type called ``name``: of the model, or a primitive one under any of its usual names."""
        name = self.__source.references.get(name, name)
        found = self.__buml_model.get_type_by_name(name) \
            or self.__buml_model.get_type_by_name(name.lower()) \
            or self.__buml_model.get_type_by_name(_TYPE_ALIASES.get(name.lower(), ""))
        if found is None and name in self.__source.type_parameters.get(used_by.split(".")[0], ()):
            self.warnings.append(f"the type parameter '{name}' of {used_by} was read as any (line {self.line})")
            return self.__buml_model.get_type_by_name("any")
        unknown = found is None or (found.name != name and not isinstance(found, PrimitiveDataType))
        if unknown and self.__source.unknown_types_as_text:
            self.warnings.append(f"the type '{name}' of {used_by} is not in the diagram, read as text (line {self.line})")
            return self.__buml_model.get_type_by_name("str")
        if unknown:
            raise ValueError(f"the type '{name}' of '{used_by}' is neither a primitive type nor a class or "
                             "enumeration of the diagram")
        return found

    def __value(self, text: str | None, type_: Type, used_by: str):
        """The value ``text`` writes: a quoted text, a number, true or false, or a bare word."""
        if text is None or text in ("null", "None"):
            return None
        if text[0] == text[-1] == '"' and len(text) > 1:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return text[1:-1]
        if text[0] == text[-1] == "'" and len(text) > 1:
            return text[1:-1]
        if type_.name == "bool" and text.lower() in ("true", "false"):
            return text.lower() == "true"
        if type_.name in ("int", "float", "any") and re.fullmatch(r"[-+]?\d+", text):
            return int(text)
        if type_.name in ("float", "any") and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", text):
            return float(text)
        if type_.name in ("int", "float", "bool"):
            self.warnings.append(f"a value of {used_by} was left out, '{text}' is not of the type {type_.name} "
                                 f"(line {self.line})")
            return None
        return text

    def enterDomainModel(self, ctx: PlantUMLParser.DomainModelContext):
        self.__buml_model = DomainModel(name=self.__source.model_name or "DomainModel")
        association_classes = {link.name for link in self.__source.association_classes}
        # Every type exists before any member is read: a member can have a type declared below it.
        # A class declared twice is one class, with the members of both.
        for cl in self.find_descendant_nodes_by_type(node=ctx, target_type=PlantUMLParser.ClassContext):
            name = self.__declared_name(cl)
            new_class = self.__buml_model.get_class_by_name(name)
            if new_class is None:
                new_class = AssociationClass(name, set(), None) if name in association_classes else Class(name)
                self.__buml_model.add_type(new_class)
            new_class.is_abstract = new_class.is_abstract or bool(cl.abstract())

        for enum in self.find_descendant_nodes_by_type(node=ctx, target_type=PlantUMLParser.EnumerationContext):
            name = self.__declared_name(enum)
            if self.__buml_model.get_type_by_name(name) is None:
                self.__buml_model.add_type(Enumeration(name=name))

    def __declared_name(self, ctx) -> str:
        """The name a class or an enumeration is declared with."""
        self.line = self.__source.lines[ctx.start.line - 1]
        name = self.__name(ctx.ID())
        if isinstance(self.__buml_model.get_type_by_name(name), PrimitiveDataType):
            raise ValueError(f"'{name}' is the name of a primitive type: give the class or enumeration another name")
        return name

    def exitDomainModel(self, ctx: PlantUMLParser.DomainModelContext):
        for link in self.__source.association_classes:
            self.line = link.line
            between = [association for association in self.__buml_model.associations
                       if sorted(end.type.name for end in association.ends) == sorted((link.left, link.right))]
            if len(between) != 1:
                raise ValueError(f"the association class '{link.name}' needs one association between '{link.left}' "
                                 f"and '{link.right}', and the diagram has {len(between)}")
            association_class = self.__buml_model.get_class_by_name(link.name)
            if association_class is None:
                raise ValueError(f"'{link.name}' is an enumeration, which cannot be an association class")
            if association_class.association is not None:
                raise ValueError(f"'{link.name}' is the class of two associations")
            association_class.association = between[0]

    def find_descendant_nodes_by_type(self, node, target_type):
        """
        Recursively finds and returns all descendant nodes of a specified type.

        Args:
            node: The node to search for descendants. This can be any node in the parse tree.
            target_type: The type of node to match against. This should be a class type that
                        the nodes are expected to be instances of.

        Returns:
            A list of nodes that are instances of the specified target type.
            If no matching nodes are found, an empty list is returned.
        """
        matching_nodes = []

        if isinstance(node, target_type):
            matching_nodes.append(node)

        for i in range(node.getChildCount()):
            child = node.getChild(i)
            matching_nodes.extend(self.find_descendant_nodes_by_type(child, target_type))

        return matching_nodes

    def enterAttribute(self, ctx: PlantUMLParser.AttributeContext):
        cl = self.__buml_model.get_class_by_name(self.__name(ctx.parentCtx.ID()))
        attr_name = self.__name(ctx.ID())
        label = f"{cl.name}.{attr_name}"
        attr_type = self.__type(self.__name(ctx.dType()), label)
        details = self.__source.attributes.get(ctx.start.line, AttributeDetails())
        cl.add_attribute(Property(
            name=attr_name, type=attr_type,
            visibility=self.VISIBILITY[ctx.visibility().getText()] if ctx.visibility() else "public",
            multiplicity=Multiplicity(*details.multiplicity) if details.multiplicity else None,
            default_value=self.__value(details.default, attr_type, label),
            is_derived=details.is_derived,
            is_id="id" in details.properties,
            is_external_id="externalId" in details.properties,
            is_read_only="readOnly" in details.properties,
            min_value=self.__value(details.properties.get("min"), attr_type, f"{label} (min)"),
            max_value=self.__value(details.properties.get("max"), attr_type, f"{label} (max)"),
            max_length=self.__value(details.properties.get("maxLength"), IntegerType, f"{label} (maxLength)"),
            precision=self.__value(details.properties.get("precision"), IntegerType, f"{label} (precision)"),
            scale=self.__value(details.properties.get("scale"), IntegerType, f"{label} (scale)"),
        ))

    def enterMethod(self, ctx: PlantUMLParser.MethodContext):
        cl = self.__buml_model.get_class_by_name(self.__name(ctx.parentCtx.ID()))
        method_name = self.__name(ctx.ID())
        label = f"{cl.name}.{method_name}"
        type_name = self.__name(ctx.dType()) if ctx.dType() else None
        if type_name in ("void", "None") and self.__buml_model.get_type_by_name(type_name) is None:
            type_name = None
        cl.add_method(Method(
            name=method_name,
            visibility=self.VISIBILITY[ctx.visibility().getText()] if ctx.visibility() else "public",
            is_abstract=bool(ctx.modifier()) and ctx.modifier().getText() == "{abstract}",
            type=self.__type(type_name, label) if type_name else None,
            parameters=[self.__parameter(parameter.name, parameter.type, parameter.default, label)
                        for parameter in self.__source.parameters.get(ctx.start.line, [])],
        ))

    def __parameter(self, name: str, type_use: TypeUse, default: str | None, method: str) -> Parameter:
        label = f"{method}({name})"
        type_ = self.__type(type_use.name, label)
        return Parameter(name=name, type=type_, default_value=self.__value(default, type_, label))

    def enterInheritance(self, ctx: PlantUMLParser.InheritanceContext):
        general, specific = (self.__buml_model.get_class_by_name(self.__name(node)) for node in ctx.ID())
        if not ctx.inh_left.text.startswith("<"):
            general, specific = specific, general
        self.__buml_model.add_generalization(Generalization(general=general, specific=specific))

    def enterAssociation(self, ctx: PlantUMLParser.AssociationContext):
        left, right, name = (self.__name(node) for node in ctx.ID())
        cl_left = self.__buml_model.get_class_by_name(left)
        cl_right = self.__buml_model.get_class_by_name(right)
        similar = next((type_.name for type_ in sorted(self.__buml_model.types, key=lambda type_: type_.name)
                        if type_.name.lower() == name.lower()), None)
        if similar:
            self.warnings.append(f"the association '{name}' has the name of the type '{similar}', which may cause "
                                 f"issues with some code generators (line {self.line})")

        arrow = next(kind for kind in (ctx.bidirectional(), ctx.unidirectional(), ctx.aggregation(), ctx.composition())
                     if kind).getText()
        head_left, head_right = re.split("-+", arrow)
        # Without an arrow head both ends are navigable.
        directed = "<" in arrow or ">" in arrow

        details_left, details_right = self.__source.ends[ctx.start.line]
        # Two ends of the same class need two names.
        default_left, default_right = (f"{left}_source", f"{right}_target") if left == right else (left, right)
        ends = {
            Property(name=details.role or self.__end_name(default, opposite, name), type=cl,
                     multiplicity=self.get_cardinality(cardinality) if cardinality else Multiplicity(1, 1),
                     visibility=self.VISIBILITY[details.visibility or "+"],
                     is_composite=head == "*",
                     is_navigable=not directed or head in ("<", ">"))
            for cl, opposite, default, details, cardinality, head in (
                (cl_left, cl_right, default_left, details_left, ctx.c_left, head_left),
                (cl_right, cl_left, default_right, details_right, ctx.c_right, head_right),
            )
        }
        self.__buml_model.add_association(BinaryAssociation(name=name, ends=ends))

    @staticmethod
    def __end_name(default: str, opposite: Class, association: str) -> str:
        """The name of an end without a role: ``default``, unless a class reaches another end of that name."""
        reached = {end.name for cl in {opposite} | opposite.all_specializations() for end in cl.all_association_ends()}
        return f"{default}_{association}" if default in reached else default

    def get_cardinality(self, ctx: PlantUMLParser.CardinalityContext):
        """
        Extracts and constructs the cardinality from the given context.

        Args:
            ctx (PlantUMLParser.CardinalityContext): The context object that
                contains the cardinality values to be parsed.

        Returns:
            Multiplicity: An B-UML Multiplicity object representing the minimum
            and maximum cardinality derived from the context.
        """
        low, high = (value.getText() for value in ctx.cardinalityVal())
        return Multiplicity(int(low), "*" if high == "*" else int(high))

    def enterEnumLiteral(self, ctx: PlantUMLParser.EnumLiteralContext):
        enum = self.__buml_model.get_type_by_name(self.__name(ctx.parentCtx.ID()))
        enum.add_literal(EnumerationLiteral(name=self.__name(ctx.ID())))
