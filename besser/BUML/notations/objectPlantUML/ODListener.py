# Generated from OD.g4 by ANTLR 4.13.1
from antlr4 import *
if "." in __name__:
    from .ODParser import ODParser
else:
    from ODParser import ODParser
from besser.BUML.metamodel.object.object import *
from datetime import datetime
from besser.BUML.metamodel.structural import (
    BooleanType, Class, DateType, FloatType, IntegerType, StringType
)


def parse_property_value(text: str):
    """Return the typed Python value and primitive type of a propertyValue token."""
    if text.startswith('"') and text.endswith('"'):
        return text[1:-1], StringType
    if text in ("true", "false"):
        return text == "true", BooleanType
    if text.isdigit():
        return int(text), IntegerType
    try:
        return float(text), FloatType
    except ValueError:
        pass
    try:
        # DATE is the grammar's only N/N/N token; PlantUML fixes no format, day first.
        return datetime.strptime(text, "%d/%m/%Y").date(), DateType
    except ValueError:
        return text, StringType

# This class defines a complete listener for a parse tree produced by ODParser.
class ODListener(ParseTreeListener):

    def __init__(self,objs):
        self.objs = objs
        self.classes = {}  # name -> the class of the objects written with it

    # Enter a parse tree produced by ODParser#objectDiagram.
    def enterObjectDiagram(self, ctx:ODParser.ObjectDiagramContext):
        pass

    # Exit a parse tree produced by ODParser#objectDiagram.
    def exitObjectDiagram(self, ctx:ODParser.ObjectDiagramContext):
        pass


    # Enter a parse tree produced by ODParser#objectDeclaration.
    def enterObjectDeclaration(self, ctx:ODParser.ObjectDeclarationContext):
        pass

    # Exit a parse tree produced by ODParser#objectDeclaration.
    def exitObjectDeclaration(self, ctx:ODParser.ObjectDeclarationContext):
        pass


    # Enter a parse tree produced by ODParser#objectName.
    def enterObjectName(self, ctx:ODParser.ObjectNameContext):

        class_name = ctx.parentCtx.className()
        classifier = "not found"
        if class_name is not None:
            classifier = self.classes.setdefault(class_name.getText(), Class(class_name.getText()))
        self.obj = Object(name = ctx.getText(),classifier= classifier, slots = [])
        self.objs.append(self.obj)

        # print(ctx.getText())

        #

        pass

    # Exit a parse tree produced by ODParser#objectName.
    def exitObjectName(self, ctx:ODParser.ObjectNameContext):

        pass


    # Enter a parse tree produced by ODParser#className.
    def enterClassName(self, ctx:ODParser.ClassNameContext):
        pass

    # Exit a parse tree produced by ODParser#className.
    def exitClassName(self, ctx:ODParser.ClassNameContext):
        pass


    # Enter a parse tree produced by ODParser#propertiesBlock.
    def enterPropertiesBlock(self, ctx:ODParser.PropertiesBlockContext):
        pass

    # Exit a parse tree produced by ODParser#propertiesBlock.
    def exitPropertiesBlock(self, ctx:ODParser.PropertiesBlockContext):
        pass


    # Enter a parse tree produced by ODParser#property.
    def enterProperty(self, ctx:ODParser.PropertyContext):

        pass

    # Exit a parse tree produced by ODParser#property.
    def exitProperty(self, ctx:ODParser.PropertyContext):
        pass


    # Enter a parse tree produced by ODParser#propertyName.
    def enterPropertyName(self, ctx:ODParser.PropertyNameContext):
        self.property = Property(name = ctx.getText(),type='NP')
        pass

    # Exit a parse tree produced by ODParser#propertyName.
    def exitPropertyName(self, ctx:ODParser.PropertyNameContext):
        pass


    # Enter a parse tree produced by ODParser#propertyValue.
    def enterPropertyValue(self, ctx:ODParser.PropertyValueContext):

        value, value_type = parse_property_value(ctx.getText())
        self.property.type = value_type
        prop = AttributeLink(value = DataValue(classifier=value_type, value=value),attribute= self.property )
        self.obj.add_slot(prop)
        pass

    # Exit a parse tree produced by ODParser#propertyValue.
    def exitPropertyValue(self, ctx:ODParser.PropertyValueContext):
        pass


    # Enter a parse tree produced by ODParser#linkDeclaration.
    def enterLinkDeclaration(self, ctx:ODParser.LinkDeclarationContext):

        pass

    # Exit a parse tree produced by ODParser#linkDeclaration.
    def exitLinkDeclaration(self, ctx:ODParser.LinkDeclarationContext):
        ends = [end.getText() for end in ctx.linkObjectName()]
        obj1, obj2 = (self.getObject(end) for end in ends)
        for end, found in zip(ends, (obj1, obj2)):
            if found is None:
                raise ValueError(f"Line {ctx.start.line}: the link '{ends[0]} {self.linkType} {ends[1]}' names the object "
                                 f"'{end}', which is not declared before it. Write: Object {end} : ClassName")
        linkName = ctx.linkName().getText().strip('"').replace(" ", "_") if ctx.linkName() else "_".join(ends)
        prop = Property(name = linkName, type= 'NF')
        linkEndLeft = LinkEnd(linkName,prop, obj1)
        linkEndRight = LinkEnd(linkName,prop, obj2)
        link = Link(linkName, None, [linkEndLeft,linkEndRight])
        obj1._add_link(link)
        obj2._add_link(link)


        pass


    # Enter a parse tree produced by ODParser#linkObjectName.
    def enterLinkObjectName(self, ctx:ODParser.LinkObjectNameContext):
        # print(ctx.getText())
        pass

    # Exit a parse tree produced by ODParser#linkObjectName.
    def exitLinkObjectName(self, ctx:ODParser.LinkObjectNameContext):
        pass


    # Enter a parse tree produced by ODParser#linkType.
    def enterLinkType(self, ctx:ODParser.LinkTypeContext):
        # print(ctx.getText())
        self.linkType = ctx.getText()
        pass

    # Exit a parse tree produced by ODParser#linkType.
    def exitLinkType(self, ctx:ODParser.LinkTypeContext):
        pass


    # Enter a parse tree produced by ODParser#linkName.
    def enterLinkName(self, ctx:ODParser.LinkNameContext):
        pass

    # Exit a parse tree produced by ODParser#linkName.
    def exitLinkName(self, ctx:ODParser.LinkNameContext):
        pass

    def getObject(self, param):
        for object in self.objs:
            # name_ is the object's own identifier; name resolves to a "name" slot.
            if object.name_ == param:
                        return object



del ODParser
