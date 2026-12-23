grammar PlantUML;

// Parser rules
domainModel         : NL? Start ~NL* (NL braceLine)* NL
                      ((class | enumeration) (NL? braceLine)*
                      | (unclosed (relationship stop)*)+
                        (class | enumeration | (classHeader | enumHeader) stop | End | EOF)
                      | statement stop | unreadLine stop | NL | ';' | End)* EOF
                      ;

stop                : NL | ';' | End | EOF ;

statement           : skinParam | classHeader | enumHeader | relationship ;

skinParam           : 'skinparam' 'groupInheritance' INT ;

class               : (visibility | unreadWord)* classHeader NL? '{' (NL | ';' | ',' | classMember)* '}' ;

classHeader         : (abstract | 'class') typeName extends? unreadHeader? ;

// A body without its closing brace ends where the next element starts, or with the file.
unclosed            : classHeader NL? '{' (NL | ';' | ',' | classMember)*?
                    | enumHeader NL? '{' enumMark? enumPart*? ;

typeName            : ID | D_QUOTE ID D_QUOTE ;

classMember         : attribute | method | unreadText ;

abstract            : 'abstract' 'class'? ;

relationship        : association | inheritance ;

association         : typeName c_left=cardinality?
                      (bidirectional | unidirectional | aggregation | composition)
                      c_right=cardinality? typeName (':' label? unreadTail?)?
                      ;

label               : ('<' | '>')? (memberName+ | D_QUOTE memberName+ D_QUOTE) ('<' | '>')? ;

bidirectional       : ('--' | '-') ;

unidirectional      : nav_l='<'? ('--' | '-') nav_r='>'? ;

aggregation         : (aggr_l='o'? | '<'?) ('--' | '-') ('>'? | aggr_r='o'?) ;

composition         : (comp_l='*'? | '<'?) ('--' | '-') ('>'? | comp_r='*'?) ;

inheritance         : typeName (inh_left='<|--' | '--|>') typeName unreadTail? ;

extends             : 'extends' typeName ;

// The listener finds the multiplicity among the words of the label.
cardinality         : D_QUOTE ~(D_QUOTE | NL | End)* D_QUOTE ;

attribute           : otherMark? (visibility? '{static}'? | '{static}' visibility) memberName ':' dType ('=' value)? ;

method              : otherMark? (visibility? modifier? | modifier visibility) memberName '('
                      (parameter (',' parameter)*)?
                      ')' (':' dType)? (NL? codeBlock)? ;

// A list bullet, or the mark of a derived member.
otherMark           : ASTK | '/' ;

codeBlock           : '{' (~('{' | '}' | End) | codeBlock)* '}' ;

parameter           : memberName ':' dType ('=' value)? ;

value               : D_QUOTE ~(D_QUOTE | NL)* D_QUOTE
                    | '-'? (INT | FLOAT)
                    | memberName ('.' memberName)? ;

// The keywords of this grammar are ordinary names inside a class, an enumeration or a label.
memberName          : plainName | elementKeyword ;

plainName           : ID | primitiveData | 'o' | 'extends' | 'skinparam' | 'groupInheritance' ;

elementKeyword      : 'class' | 'abstract' | 'enum' ;

// What the grammar does not know. The listener reports it. It ends with its line, or at a separator
// outside braces, parentheses, quotes and comments. It does not start like a class or an enumeration.
unreadText          : (unreadGroup | 'abstract' ~('class' | '{' | '}' | ',' | ';' | NL | End)
                      | ~('class' | 'enum' | 'abstract' | '{' | '}' | ',' | ';' | NL | End)) unreadPart* ;

unreadPart          : unreadGroup | ~('{' | '}' | ',' | ';' | NL | End) ;

unreadGroup         : '(' ~(')' | NL | End)* ')'
                    | codeBlock
                    | D_QUOTE ~(D_QUOTE | NL | End)* D_QUOTE
                    | ('\'' | '//') ~('{' | '}' | NL | End)* ;

unreadTail          : ~(';' | NL | End)+ ;

unreadHeader        : ~('{' | NL | End)+ ;

// Before a class or an enumeration, such as 'public'.
unreadWord          : ID ;

// A line that starts with a brace belongs to the line before it. A free one would make the header of
// a class whose brace is on the next line ambiguous.
unreadLine          : ~('{' | NL | End) ~(NL | End)* (NL braceLine)* ;

braceLine           : '{' ~(NL | End)* ;

dType               : primitiveData | ID ;

enumeration         : (visibility | unreadWord)* enumHeader NL? '{' enumMark? enumPart* enumKeyword? '}' ;

enumHeader          : 'enum' typeName unreadHeader? ;

enumPart            : enumLiteral | enumKeyword enumSeparator | enumSeparator | unreadText ;

enumSeparator       : (NL | ',' | ';') enumMark? ;

// A list bullet, or a visibility, which a literal does not have.
enumMark            : visibility | ASTK ;

enumLiteral         : ('/' | '|')? (plainName | D_QUOTE memberName D_QUOTE) ;

enumKeyword         : elementKeyword ;

visibility          : '#' | '-' | '~' | '+' ;

primitiveData       : 'int' | 'integer' | 'float' | 'str' | 'string' | 'bool' | 'boolean' | 'time' | 'date' | 'datetime' | 'timedelta' ;

modifier            : '{static}' | '{abstract}' ;

Start               : '@startuml' ;

// With all that follows it, which is not part of the diagram.
End                 : '@enduml' ~[\u0000]* ;

// Lexer rules
ID              : [\p{L}_][\p{L}\p{Nd}_]* ;
INT             : [0-9]+ ;
FLOAT           : [0-9]+ '.' [0-9]+ ;
ASTK            : '*' ;
WS              : (' ' | '\t')+ -> skip ;
// Blank lines, indented or not, and the lines that hold only a comment.
NL              : ('\r'? '\n' [ \t]* ('\'' ~[\r\n]*)?)+ ;
D_QUOTE         : '"' ;
// Any other character is a token too, so that the parser sees and reports it.
OTHER           : . ;
