import re
import warnings
from besser.BUML.metamodel.structural import DomainModel, Class, Multiplicity, Property, \
    BinaryAssociation, Generalization, Enumeration, EnumerationLiteral, Method, Parameter
from .PlantUMLParser import PlantUMLParser
from .PlantUMLListener import PlantUMLListener

class BUMLGenerationListener(PlantUMLListener):
    """
       This listener class generates a B-UML structural model from a parse-tree that
       representing a plantUML textual model
    """

    VISIBILITY = {"+": "public", "-": "private", "#": "protected", "~": "package"}
    TYPE_ALIASES = {"string": "str", "integer": "int", "boolean": "bool"}
    #: ``1``, ``*``, ``n``, ``0..1`` or ``1..*``, standing apart from the words of an end label.
    MULTIPLICITY = re.compile(r"(?<![\w.])(\d+|[*nNmM])(?:\s*\.{2,}\s*(\d+|[*nNmM]))?(?![\w.])")

    def __init__(self):
        self.__buml_model = None
        #: The class or enumeration whose body is being walked.
        self.__owner = None
        #: What was not imported, as ``(line, text)``.
        self.unread: list[tuple[int, str]] = []

    def get_buml_model(self):
        """DomainModel: Retrieves the B-UML model instance."""
        return self.__buml_model

    def enterDomainModel(self, ctx: PlantUMLParser.DomainModelContext):
        self.__buml_model = DomainModel(name="DomainModel")
        if ctx.stop.type != PlantUMLParser.End:
            self.unread.append((ctx.stop.line, "the closing @enduml is missing"))
        classes = self.find_descendant_nodes_by_type(node=ctx,
                                                target_type=PlantUMLParser.ClassHeaderContext)
        for cl in classes:
            abstract = True if cl.abstract() else False
            new_class: Class = Class(name=cl.typeName().ID().getText(), is_abstract=abstract)
            self.__buml_model.add_type(new_class)

        enums = self.find_descendant_nodes_by_type(node=ctx,
                                                target_type=PlantUMLParser.EnumHeaderContext)
        for enum in enums:
            new_enum: Enumeration = Enumeration(name=enum.typeName().ID().getText())
            self.__buml_model.add_type(new_enum)

        # Generalizations need every class, and the names of association ends need every generalization.
        for cl in classes:
            if cl.extends():
                self.__add_generalization(general=cl.extends().typeName().ID().getText(),
                                          specific=cl.typeName().ID().getText())
        for inheritance in self.find_descendant_nodes_by_type(node=ctx,
                                                target_type=PlantUMLParser.InheritanceContext):
            left, right = (name.ID().getText() for name in inheritance.typeName())
            general, specific = (left, right) if inheritance.inh_left else (right, left)
            if self.__joins_an_enumeration(inheritance):
                continue
            self.__add_generalization(general=general, specific=specific)

    def __joins_an_enumeration(self, ctx) -> bool:
        """Whether an end of the relationship is an enumeration, which B-UML cannot relate; reports it if so."""
        enumerations = {enum.name for enum in self.__buml_model.get_enumerations()}
        if enumerations.isdisjoint(name.ID().getText() for name in ctx.typeName()):
            return False
        self.__report_unread(ctx)
        return True

    def __get_or_add_class(self, name: str) -> Class:
        """The class called ``name``; like PlantUML, a class that is only mentioned is declared."""
        cls = self.__buml_model.get_class_by_name(class_name=name)
        if cls is None:
            cls = Class(name=name)
            self.__buml_model.add_type(cls)
        return cls

    def __add_generalization(self, general: str, specific: str):
        self.__buml_model.add_generalization(Generalization(
            general=self.__get_or_add_class(general), specific=self.__get_or_add_class(specific)))

    def __get_type(self, ctx: PlantUMLParser.DTypeContext):
        """The B-UML type a ``dType`` names, ``None`` when the model has none of that name."""
        name = ctx.getText()
        return self.__buml_model.get_type_by_name(self.TYPE_ALIASES.get(name, name))

    @staticmethod
    def __get_value(ctx: PlantUMLParser.ValueContext):
        """The default value written in ``ctx``: a number, or a text without its quotes."""
        if ctx.D_QUOTE(0):
            text = ctx.start.getInputStream().getText(ctx.start.start, ctx.stop.stop)
            return text[1:-1]
        if ctx.INT():
            return int(ctx.getText())
        if ctx.FLOAT():
            return float(ctx.getText())
        return ctx.getText()

    def __report_unread(self, ctx):
        text = ctx.start.getInputStream().getText(ctx.start.start, ctx.stop.stop)
        self.unread.append((ctx.start.line, re.sub(r"\s*\n\s*", " ", text.strip())))

    def enterUnreadText(self, ctx: PlantUMLParser.UnreadTextContext):
        self.__report_unread(ctx)

    def enterUnclosed(self, ctx: PlantUMLParser.UnclosedContext):
        header = ctx.classHeader() or ctx.enumHeader()
        self.unread.append((ctx.start.line, f"{header.typeName().getText()} has no closing brace"))

    def enterCodeBlock(self, ctx: PlantUMLParser.CodeBlockContext):
        if isinstance(ctx.parentCtx, PlantUMLParser.MethodContext):
            self.__report_unread(ctx)

    def enterUnreadHeader(self, ctx: PlantUMLParser.UnreadHeaderContext):
        self.__report_unread(ctx)

    def enterUnreadTail(self, ctx: PlantUMLParser.UnreadTailContext):
        self.__report_unread(ctx)

    def enterUnreadWord(self, ctx: PlantUMLParser.UnreadWordContext):
        self.__report_unread(ctx)

    def enterBraceLine(self, ctx: PlantUMLParser.BraceLineContext):
        if isinstance(ctx.parentCtx, PlantUMLParser.DomainModelContext):
            self.__report_unread(ctx)

    def enterUnreadLine(self, ctx: PlantUMLParser.UnreadLineContext):
        self.__report_unread(ctx)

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

    def enterClassHeader(self, ctx: PlantUMLParser.ClassHeaderContext):
        self.__owner = self.__buml_model.get_class_by_name(class_name=ctx.typeName().ID().getText())

    def enterEnumHeader(self, ctx: PlantUMLParser.EnumHeaderContext):
        self.__owner = self.__buml_model.get_type_by_name(ctx.typeName().ID().getText())

    def enterAttribute(self, ctx: PlantUMLParser.AttributeContext):
        attr_name = ctx.memberName().getText()

        visibility = self.VISIBILITY[ctx.visibility().getText()] if ctx.visibility() \
            else "public"

        attr_type = self.__get_type(ctx.dType())
        if attr_type is None:
            raise ValueError("Use a valid type for the \"" + attr_name +  "\" attribute")

        new_attr: Property = Property(name=attr_name, type=attr_type, visibility=visibility,
                                      default_value=self.__get_value(ctx.value()) if ctx.value() else None)
        self.__owner.add_attribute(attribute=new_attr)


    def enterMethod(self, ctx: PlantUMLParser.MethodContext):
        method_name = ctx.memberName().getText()

        visibility = self.VISIBILITY[ctx.visibility().getText()] if ctx.visibility() \
            else "public"
        abstract = False
        if ctx.modifier():
            abstract = True if ctx.modifier().getText() == "{abstract}" else False

        method_type = None
        if ctx.dType():
            method_type = self.__get_type(ctx.dType())
            if method_type is None:
                raise ValueError("Use a valid type for the \"" + method_name +  "\" method")

        new_method: Method = Method(name=method_name,
                                    visibility=visibility,
                                    is_abstract=abstract,
                                    type=method_type)

        self.__owner.add_method(method=new_method)

    def enterParameter(self, ctx: PlantUMLParser.ParameterContext):
        method_name = ctx.parentCtx.memberName().getText()
        param_name = ctx.memberName().getText()

        param_type = self.__get_type(ctx.dType())
        if param_type is None:
            raise ValueError("Use a valid type for the \"" + param_name +  "\" parameter")

        default_value = self.__get_value(ctx.value()) if ctx.value() else None

        new_param: Parameter = Parameter(name=param_name,
                                        type= param_type,
                                        default_value=default_value)
        for method in self.__owner.methods:
            if method.name == method_name:
                method.add_parameter(new_param)

    def __free_end_name(self, name: str, owner: Class, association_name: str) -> str:
        """``name``, extended with the association's when ``owner`` already reaches an end called ``name``."""
        taken = {end.name for cls in [owner, *owner.all_specializations()] for end in cls.all_association_ends()}
        return self.__free_name(name, taken, f"{name}_{association_name}")

    @staticmethod
    def __free_name(name: str, taken: set[str], alternative: str) -> str:
        """``name`` if it is free, else ``alternative``, numbered when that is taken too."""
        candidate, counter = name, 1
        while candidate in taken:
            candidate = alternative if counter == 1 else f"{alternative}_{counter}"
            counter += 1
        return candidate

    def enterAssociation(self, ctx: PlantUMLParser.AssociationContext):
        if self.__joins_an_enumeration(ctx):
            return
        cl_left = self.__get_or_add_class(ctx.typeName(0).ID().getText())
        cl_right = self.__get_or_add_class(ctx.typeName(1).ID().getText())
        navigation = [True, True]
        mult_left: Multiplicity = Multiplicity(min_multiplicity=1, max_multiplicity=1)
        mult_right: Multiplicity = Multiplicity(min_multiplicity=1, max_multiplicity=1)
        composition = [False, False]

        if ctx.label() is None:
            default_name = cl_left.name + "_" + cl_right.name
            assoc_name = self.__free_name(
                default_name, {a.name for a in self.__buml_model.associations}, default_name)
            warnings.warn(
                f"No name was provided for the association between '{cl_left.name}' and "
                f"'{cl_right.name}'. A default name '{assoc_name}' will be auto-assigned.",
                UserWarning
            )
        else:
            assoc_name = "_".join(word.getText() for word in ctx.label().memberName())
            for type_ in self.__buml_model.types:
                if type_.name.lower() == assoc_name.lower():
                    warnings.warn(
                        f"The association name '{assoc_name}' is identical or similar to "
                        f"the class/enumeration/type '{type_.name}', which may cause issues "
                        f"with some code generators.", UserWarning
                    )

        if ctx.unidirectional():
            unidirectional_ctx = ctx.unidirectional()
            navigation[0] = bool(unidirectional_ctx.nav_l)
            navigation[1] = bool(unidirectional_ctx.nav_r)

        if ctx.composition():
            composition_ctx = ctx.composition()
            composition[0] = bool(composition_ctx.comp_l)
            composition[1] = bool(composition_ctx.comp_r)

        if ctx.c_left:
            mult_left = self.get_cardinality(ctx.c_left)
        if ctx.c_right:
            mult_right = self.get_cardinality(ctx.c_right)

        left_name = ctx.typeName(0).ID().getText()
        right_name = ctx.typeName(1).ID().getText()

        if left_name == right_name:
            # Avoid duplicate end names in self-associations
            left_name = f"{left_name}_source"
            right_name = f"{right_name}_target"
        left_name = self.__free_end_name(left_name, cl_right, assoc_name)
        right_name = self.__free_end_name(right_name, cl_left, assoc_name)

        end_left: Property = Property(name=left_name,
                                    type=cl_left,
                                    multiplicity=mult_left,
                                    is_composite=composition[0],
                                    is_navigable=navigation[0])
        end_right: Property = Property(name=right_name,
                                    type=cl_right,
                                    multiplicity=mult_right,
                                    is_composite=composition[1],
                                    is_navigable=navigation[1])
        new_association:BinaryAssociation = BinaryAssociation(name=assoc_name,
                                    ends={end_left, end_right})

        self.__buml_model.add_association(new_association)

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
        text = ctx.start.getInputStream().getText(ctx.start.start, ctx.stop.stop)[1:-1]
        found = self.MULTIPLICITY.search(text)
        words = text[:found.start()] + text[found.end():] if found else text
        if words.strip():
            self.unread.append((ctx.start.line, " ".join(words.split())))
        lower, upper = found.groups() if found else ("*", None)
        min_cardinality = int(lower) if lower.isdigit() else 0
        if upper is None:
            upper = lower
        max_cardinality = int(upper) if upper.isdigit() else "*"

        multiplicity: Multiplicity = Multiplicity(min_multiplicity=min_cardinality,
                                                  max_multiplicity=max_cardinality)
        return multiplicity

    def enterEnumLiteral(self, ctx: PlantUMLParser.EnumLiteralContext):
        name = (ctx.plainName() or ctx.memberName()).getText()
        self.__owner.add_literal(literal=EnumerationLiteral(name=name))

    def enterEnumKeyword(self, ctx: PlantUMLParser.EnumKeywordContext):
        self.__owner.add_literal(literal=EnumerationLiteral(name=ctx.getText()))
