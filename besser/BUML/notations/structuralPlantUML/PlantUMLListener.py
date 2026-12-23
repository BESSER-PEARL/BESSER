# Generated from PlantUML.g4 by ANTLR 4.13.1
from antlr4 import *
if "." in __name__:
    from .PlantUMLParser import PlantUMLParser
else:
    from PlantUMLParser import PlantUMLParser

# This class defines a complete listener for a parse tree produced by PlantUMLParser.
class PlantUMLListener(ParseTreeListener):

    # Enter a parse tree produced by PlantUMLParser#domainModel.
    def enterDomainModel(self, ctx:PlantUMLParser.DomainModelContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#domainModel.
    def exitDomainModel(self, ctx:PlantUMLParser.DomainModelContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#stop.
    def enterStop(self, ctx:PlantUMLParser.StopContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#stop.
    def exitStop(self, ctx:PlantUMLParser.StopContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#statement.
    def enterStatement(self, ctx:PlantUMLParser.StatementContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#statement.
    def exitStatement(self, ctx:PlantUMLParser.StatementContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#skinParam.
    def enterSkinParam(self, ctx:PlantUMLParser.SkinParamContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#skinParam.
    def exitSkinParam(self, ctx:PlantUMLParser.SkinParamContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#class.
    def enterClass(self, ctx:PlantUMLParser.ClassContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#class.
    def exitClass(self, ctx:PlantUMLParser.ClassContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#classHeader.
    def enterClassHeader(self, ctx:PlantUMLParser.ClassHeaderContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#classHeader.
    def exitClassHeader(self, ctx:PlantUMLParser.ClassHeaderContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unclosed.
    def enterUnclosed(self, ctx:PlantUMLParser.UnclosedContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unclosed.
    def exitUnclosed(self, ctx:PlantUMLParser.UnclosedContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#typeName.
    def enterTypeName(self, ctx:PlantUMLParser.TypeNameContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#typeName.
    def exitTypeName(self, ctx:PlantUMLParser.TypeNameContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#classMember.
    def enterClassMember(self, ctx:PlantUMLParser.ClassMemberContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#classMember.
    def exitClassMember(self, ctx:PlantUMLParser.ClassMemberContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#abstract.
    def enterAbstract(self, ctx:PlantUMLParser.AbstractContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#abstract.
    def exitAbstract(self, ctx:PlantUMLParser.AbstractContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#relationship.
    def enterRelationship(self, ctx:PlantUMLParser.RelationshipContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#relationship.
    def exitRelationship(self, ctx:PlantUMLParser.RelationshipContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#association.
    def enterAssociation(self, ctx:PlantUMLParser.AssociationContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#association.
    def exitAssociation(self, ctx:PlantUMLParser.AssociationContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#label.
    def enterLabel(self, ctx:PlantUMLParser.LabelContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#label.
    def exitLabel(self, ctx:PlantUMLParser.LabelContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#bidirectional.
    def enterBidirectional(self, ctx:PlantUMLParser.BidirectionalContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#bidirectional.
    def exitBidirectional(self, ctx:PlantUMLParser.BidirectionalContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unidirectional.
    def enterUnidirectional(self, ctx:PlantUMLParser.UnidirectionalContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unidirectional.
    def exitUnidirectional(self, ctx:PlantUMLParser.UnidirectionalContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#aggregation.
    def enterAggregation(self, ctx:PlantUMLParser.AggregationContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#aggregation.
    def exitAggregation(self, ctx:PlantUMLParser.AggregationContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#composition.
    def enterComposition(self, ctx:PlantUMLParser.CompositionContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#composition.
    def exitComposition(self, ctx:PlantUMLParser.CompositionContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#inheritance.
    def enterInheritance(self, ctx:PlantUMLParser.InheritanceContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#inheritance.
    def exitInheritance(self, ctx:PlantUMLParser.InheritanceContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#extends.
    def enterExtends(self, ctx:PlantUMLParser.ExtendsContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#extends.
    def exitExtends(self, ctx:PlantUMLParser.ExtendsContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#cardinality.
    def enterCardinality(self, ctx:PlantUMLParser.CardinalityContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#cardinality.
    def exitCardinality(self, ctx:PlantUMLParser.CardinalityContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#attribute.
    def enterAttribute(self, ctx:PlantUMLParser.AttributeContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#attribute.
    def exitAttribute(self, ctx:PlantUMLParser.AttributeContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#method.
    def enterMethod(self, ctx:PlantUMLParser.MethodContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#method.
    def exitMethod(self, ctx:PlantUMLParser.MethodContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#otherMark.
    def enterOtherMark(self, ctx:PlantUMLParser.OtherMarkContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#otherMark.
    def exitOtherMark(self, ctx:PlantUMLParser.OtherMarkContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#codeBlock.
    def enterCodeBlock(self, ctx:PlantUMLParser.CodeBlockContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#codeBlock.
    def exitCodeBlock(self, ctx:PlantUMLParser.CodeBlockContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#parameter.
    def enterParameter(self, ctx:PlantUMLParser.ParameterContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#parameter.
    def exitParameter(self, ctx:PlantUMLParser.ParameterContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#value.
    def enterValue(self, ctx:PlantUMLParser.ValueContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#value.
    def exitValue(self, ctx:PlantUMLParser.ValueContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#memberName.
    def enterMemberName(self, ctx:PlantUMLParser.MemberNameContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#memberName.
    def exitMemberName(self, ctx:PlantUMLParser.MemberNameContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#plainName.
    def enterPlainName(self, ctx:PlantUMLParser.PlainNameContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#plainName.
    def exitPlainName(self, ctx:PlantUMLParser.PlainNameContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#elementKeyword.
    def enterElementKeyword(self, ctx:PlantUMLParser.ElementKeywordContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#elementKeyword.
    def exitElementKeyword(self, ctx:PlantUMLParser.ElementKeywordContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unreadText.
    def enterUnreadText(self, ctx:PlantUMLParser.UnreadTextContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unreadText.
    def exitUnreadText(self, ctx:PlantUMLParser.UnreadTextContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unreadPart.
    def enterUnreadPart(self, ctx:PlantUMLParser.UnreadPartContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unreadPart.
    def exitUnreadPart(self, ctx:PlantUMLParser.UnreadPartContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unreadGroup.
    def enterUnreadGroup(self, ctx:PlantUMLParser.UnreadGroupContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unreadGroup.
    def exitUnreadGroup(self, ctx:PlantUMLParser.UnreadGroupContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unreadTail.
    def enterUnreadTail(self, ctx:PlantUMLParser.UnreadTailContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unreadTail.
    def exitUnreadTail(self, ctx:PlantUMLParser.UnreadTailContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unreadHeader.
    def enterUnreadHeader(self, ctx:PlantUMLParser.UnreadHeaderContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unreadHeader.
    def exitUnreadHeader(self, ctx:PlantUMLParser.UnreadHeaderContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unreadWord.
    def enterUnreadWord(self, ctx:PlantUMLParser.UnreadWordContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unreadWord.
    def exitUnreadWord(self, ctx:PlantUMLParser.UnreadWordContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#unreadLine.
    def enterUnreadLine(self, ctx:PlantUMLParser.UnreadLineContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#unreadLine.
    def exitUnreadLine(self, ctx:PlantUMLParser.UnreadLineContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#braceLine.
    def enterBraceLine(self, ctx:PlantUMLParser.BraceLineContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#braceLine.
    def exitBraceLine(self, ctx:PlantUMLParser.BraceLineContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#dType.
    def enterDType(self, ctx:PlantUMLParser.DTypeContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#dType.
    def exitDType(self, ctx:PlantUMLParser.DTypeContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#enumeration.
    def enterEnumeration(self, ctx:PlantUMLParser.EnumerationContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#enumeration.
    def exitEnumeration(self, ctx:PlantUMLParser.EnumerationContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#enumHeader.
    def enterEnumHeader(self, ctx:PlantUMLParser.EnumHeaderContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#enumHeader.
    def exitEnumHeader(self, ctx:PlantUMLParser.EnumHeaderContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#enumPart.
    def enterEnumPart(self, ctx:PlantUMLParser.EnumPartContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#enumPart.
    def exitEnumPart(self, ctx:PlantUMLParser.EnumPartContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#enumSeparator.
    def enterEnumSeparator(self, ctx:PlantUMLParser.EnumSeparatorContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#enumSeparator.
    def exitEnumSeparator(self, ctx:PlantUMLParser.EnumSeparatorContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#enumMark.
    def enterEnumMark(self, ctx:PlantUMLParser.EnumMarkContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#enumMark.
    def exitEnumMark(self, ctx:PlantUMLParser.EnumMarkContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#enumLiteral.
    def enterEnumLiteral(self, ctx:PlantUMLParser.EnumLiteralContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#enumLiteral.
    def exitEnumLiteral(self, ctx:PlantUMLParser.EnumLiteralContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#enumKeyword.
    def enterEnumKeyword(self, ctx:PlantUMLParser.EnumKeywordContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#enumKeyword.
    def exitEnumKeyword(self, ctx:PlantUMLParser.EnumKeywordContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#visibility.
    def enterVisibility(self, ctx:PlantUMLParser.VisibilityContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#visibility.
    def exitVisibility(self, ctx:PlantUMLParser.VisibilityContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#primitiveData.
    def enterPrimitiveData(self, ctx:PlantUMLParser.PrimitiveDataContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#primitiveData.
    def exitPrimitiveData(self, ctx:PlantUMLParser.PrimitiveDataContext):
        pass


    # Enter a parse tree produced by PlantUMLParser#modifier.
    def enterModifier(self, ctx:PlantUMLParser.ModifierContext):
        pass

    # Exit a parse tree produced by PlantUMLParser#modifier.
    def exitModifier(self, ctx:PlantUMLParser.ModifierContext):
        pass



del PlantUMLParser