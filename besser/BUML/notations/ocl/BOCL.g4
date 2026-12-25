grammar BOCL;

// =============================================================
// Top-level rules
// =============================================================
oclFile
    : contextDeclaration EOF
    | initConstraints EOF
    | operationContract EOF
    ;

operationContract
    : CONTEXT ID DOUBLECOLON ID LPAREN paramList? RPAREN (COLON typeRef)? operationCondition+
    ;

operationCondition
    : (PRE | POST) name? COLON expression SEMI?
    ;

initConstraints
    : CONTEXT ID DOUBLECOLON ID COLON typeRef INIT COLON expression
    ;

contextDeclaration
    : CONTEXT ID constraint+
    ;

constraint
    : INV name? COLON expression SEMI?
    ;

paramList
    : param (COMMA param)*
    ;

param
    : name? COLON typeRef
    ;

// =============================================================
// Type system
// =============================================================
typeRef
    : primitiveType
    | collectionType
    // `date` is a keyword token, but it is also BUML's DateType name, so
    // `oclIsTypeOf(date)` must name a type here. See BESSER-PEARL/BESSER#198
    // for the same collision on `size`.
    | DATE
    | ID
    ;

primitiveType
    : BOOLEAN_TYPE | INTEGER_TYPE | REAL_TYPE | STRING_TYPE
    ;

collectionType
    : (SET | BAG | SEQUENCE | ORDEREDSET) LT typeRef GT
    ;

// =============================================================
// Helper rules
// =============================================================
// A keyword where only a name can stand (`self.size`, `inv first: ...`) is that name.
name
    : ID | keyword
    ;

keyword
    : CONTEXT | INIT | INV | PRE | POST | IF | THEN | ELSE | ENDIF | LET | IN | DEF
    | AND | OR | NOT | XOR | IMPLIES
    | FORALL | EXISTS | SELECT | REJECT | COLLECT | CLOSURE | INTERSECTION | ISUNIQUE | ASSET
    | SIZE | ISEMPTY | NOTEMPTY | SUM | INCLUDES | EXCLUDES | UNION | FIRST | LAST | PREPEND | APPEND
    | ALLINSTANCES | SUBSEQUENCE | SUBORDEREDSET | SYMMETRICDIFFERENCE
    | OCLISTYPEOF | OCLASTYPE | OCLISKINDOF
    | BOOLEAN_TYPE | INTEGER_TYPE | REAL_TYPE | STRING_TYPE | SET | BAG | SEQUENCE | ORDEREDSET | DATE
    ;

iteratorVarDecl
    : iteratorVar (COMMA iteratorVar)*
    ;

iteratorVar
    : ID (COLON typeRef)?
    ;

letVar
    : ID (COLON typeRef)? EQUAL expression
    ;

collectionItem
    : expression (DOT DOT expression)?
    ;

iteratorOp
    : FORALL | EXISTS | SELECT | REJECT | COLLECT | CLOSURE
    ;

argList
    : expression (COMMA expression)*
    ;

// =============================================================
// Expression rule with ANTLR4 precedence climbing
// Alternatives listed FIRST have HIGHEST precedence.
// =============================================================
expression
    // --- Postfix: dot navigation and method calls (highest precedence) ---
    : expression DOT SIZE LPAREN RPAREN                                             #dotSize
    | expression DOT OCLISTYPEOF LPAREN typeRef RPAREN                              #dotOclIsTypeOf
    | expression DOT OCLASTYPE LPAREN typeRef RPAREN                                #dotOclAsType
    | expression DOT OCLISKINDOF LPAREN typeRef RPAREN                              #dotOclIsKindOf
    | expression DOT ID LPAREN argList? RPAREN                                      #dotMethodCall
    | expression DOT ID                                                             #dotNavigation
    | expression DOT keyword                                                        #dotKeywordNavigation
    // The value before the operation, in a postcondition: `self.total@pre`.
    | expression AT PRE                                                             #atPre
    | expression DOT ALLINSTANCES LPAREN RPAREN                                     #allInstancesExp

    // --- Postfix: arrow operations ---
    | expression ARROW iteratorOp LPAREN iteratorVarDecl PIPE expression RPAREN     #arrowIterator
    | expression ARROW iteratorOp LPAREN expression RPAREN                          #arrowIteratorShort
    | expression ARROW SIZE LPAREN RPAREN                                           #arrowSize
    | expression ARROW ISEMPTY LPAREN RPAREN                                        #arrowIsEmpty
    | expression ARROW NOTEMPTY LPAREN RPAREN                                       #arrowNotEmpty
    | expression ARROW ASSET LPAREN RPAREN                                        #arrowasSet
    | expression ARROW SUM LPAREN RPAREN                                            #arrowSum
    | expression ARROW INCLUDES LPAREN expression RPAREN                            #arrowIncludes
    | expression ARROW EXCLUDES LPAREN expression RPAREN                            #arrowExcludes
    | expression ARROW UNION LPAREN expression RPAREN                               #arrowUnion
    | expression ARROW FIRST LPAREN RPAREN                                          #arrowFirst
    | expression ARROW LAST LPAREN RPAREN                                           #arrowLast
    | expression ARROW PREPEND LPAREN expression RPAREN                             #arrowPrepend
    | expression ARROW APPEND LPAREN expression RPAREN                              #arrowAppend
    | expression ARROW SYMMETRICDIFFERENCE LPAREN expression RPAREN                 #arrowSymDiff
    | expression ARROW SUBSEQUENCE LPAREN expression COMMA expression RPAREN        #arrowSubSequence
    | expression ARROW SUBORDEREDSET LPAREN expression COMMA expression RPAREN      #arrowSubOrderedSet
    | expression ARROW INTERSECTION LPAREN expression RPAREN                        #intersection
    | expression ARROW ISUNIQUE LPAREN (iteratorVarDecl PIPE)? expression RPAREN    #isunique
    // The operations without a keyword of their own (`count`, `one`, `max`, ...): the visitor knows their names.
    | expression ARROW ID LPAREN iteratorVarDecl PIPE expression RPAREN             #arrowNamedIterator
    | expression ARROW ID LPAREN argList? RPAREN                                    #arrowNamedCall
    // --- Unary ---
    | (NOT | MINUS) expression                                                      #unaryExpr

    // --- Binary: multiplicative ---
    | expression (STAR | DIVIDE) expression                                         #mulDivExpr

    // --- Binary: additive ---
    | expression (PLUS | MINUS) expression                                          #addSubExpr

    // --- Binary: comparison ---
    // `<` binds tighter than `=`, as in the OCL standard: `self.big = self.a > 4` compares a truth value.
    | expression (LT | LE | GT | GE) expression                                     #comparisonExpr
    | expression (EQUAL | NOTEQUAL) expression                                      #comparisonExpr

    // --- Binary: logical (lowest precedence) ---
    | expression AND expression                                                     #andExpr
    | expression XOR expression                                                     #xorExpr
    | expression OR expression                                                      #orExpr
    | expression IMPLIES expression                                                 #impliesExpr

    // --- A let covers everything after its `in` ---
    | LET letVar (COMMA letVar)* IN expression                                      #letExpr

    // --- Non-recursive: if-then-else and primary ---
    | IF expression THEN expression ELSE expression ENDIF                           #ifThenElseExpr
    | primaryExpression                                                             #primaryExpr
    ;

// =============================================================
// Primary expressions (atoms)
// =============================================================
primaryExpression
    : SELF                                                      #selfExpr
    | STRING_LITERAL                                            #stringLiteral
    | NUMBER                                                    #numberLiteral
    | BOOLEAN_LITERAL                                           #booleanLiteral
    | NULL                                                      #nullLiteral
    | ID DOUBLECOLON ALLINSTANCES LPAREN RPAREN                 #allInstancesExpr
    // An enumeration literal, `Enumeration::LITERAL` (OCL 2.4 EnumLiteralExp).
    | ID DOUBLECOLON ID                                         #enumLiteralExpr
    | DATE DOUBLECOLON ID LPAREN RPAREN                         #dateFuncExpr
    | ID LPAREN argList? RPAREN                                 #functionCallExpr
    | LPAREN expression RPAREN                                  #parenExpr
    | (SET | BAG | SEQUENCE | ORDEREDSET) LBRACE (collectionItem (COMMA collectionItem)*)? RBRACE  #collectionLiteral
    | ID                                                        #idExpr
    ;

// =============================================================
// Lexer rules
// =============================================================

// Keywords
CONTEXT    : 'context' ;
INIT       : 'init' ;
INV        : 'inv' ;
PRE        : 'pre' ;
POST       : 'post' ;
SELF       : 'self' ;
IF         : 'if' ;
THEN       : 'then' ;
ELSE       : 'else' ;
ENDIF      : 'endif' ;
LET        : 'let' ;
IN         : 'in' ;
DEF        : 'def' ;

// Boolean operators
AND        : 'and' ;
OR         : 'or' ;
NOT        : 'not' ;
XOR        : 'xor' ;
IMPLIES    : 'implies' ;

// Collection iterators
FORALL     : 'forAll' ;
EXISTS     : 'exists' ;
SELECT     : 'select' ;
REJECT     : 'reject' ;
COLLECT    : 'collect' ;
CLOSURE    : 'closure' ;
INTERSECTION: 'intersection';
ISUNIQUE    : 'isUnique';
ASSET       : 'asSet';

// Collection/type operations
SIZE               : 'size' ;
ISEMPTY            : 'isEmpty' ;
NOTEMPTY           : 'notEmpty' ;
SUM                : 'sum' ;
INCLUDES           : 'includes' ;
EXCLUDES           : 'excludes' ;
UNION              : 'union' ;
FIRST              : 'first' ;
LAST               : 'last' ;
PREPEND            : 'prepend' ;
APPEND             : 'append' ;
ALLINSTANCES       : 'allInstances' ;
SUBSEQUENCE        : 'subSequence' ;
SUBORDEREDSET      : 'subOrderedSet' ;
SYMMETRICDIFFERENCE: 'symmetricDifference' ;
OCLISTYPEOF        : 'oclIsTypeOf' ;
OCLASTYPE          : 'oclAsType' ;
OCLISKINDOF        : 'oclIsKindOf' ;

// Types
BOOLEAN_TYPE : 'Boolean' ;
INTEGER_TYPE : 'Integer' ;
REAL_TYPE    : 'Real' ;
STRING_TYPE  : 'String' | 'str' | 'Str' | 'string' ;
SET          : 'Set' | 'set' ;
BAG          : 'Bag' ;
SEQUENCE     : 'Sequence' ;
ORDEREDSET   : 'OrderedSet' ;
DATE         : 'Date' | 'date' ;
NULL         : 'null' ;

// Symbols (multi-char before single-char to avoid partial matches)
DOUBLECOLON : '::' ;
ARROW       : '->' | '\u2192' ;
NOTEQUAL    : '<>' ;
LE          : '<=' ;
GE          : '>=' ;
DOT         : '.' ;
LPAREN      : '(' ;
RPAREN      : ')' ;
LBRACE      : '{' ;
RBRACE      : '}' ;
SEMI        : ';' ;
COLON       : ':' ;
COMMA       : ',' ;
PIPE        : '|' ;
LT          : '<' ;
GT          : '>' ;
EQUAL       : '=' ;
PLUS        : '+' ;
MINUS       : '-' ;
STAR        : '*' ;
DIVIDE      : '/' ;
AT          : '@' ;

// Literals (before ID so they match first)
BOOLEAN_LITERAL : 'true' | 'false' ;
NUMBER          : [0-9]+ ('.' [0-9]+)? ([eE] [+\-]? [0-9]+)? ;
STRING_LITERAL  : '\'' (~['\\\r\n] | '\\' .)* '\'' | '"' (~["\\\r\n] | '\\' .)* '"' ;

// Identifiers (last so keywords take priority)
ID              : [a-zA-Z_][a-zA-Z0-9_]* ;

// Skip whitespace and comments
WS           : [ \t\r\n]+ -> skip ;
COMMENT      : '/*' .*? '*/' -> skip ;
LINE_COMMENT : '//' ~[\r\n]* -> skip ;
