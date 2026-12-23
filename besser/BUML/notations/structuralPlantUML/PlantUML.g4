grammar PlantUML;

// Parser rules
domainModel         : NL? Start ~NL* NL
                      element*
                      End
                      ;

element             : (skinParam | class | relationship | enumeration | unreadLine) NL+ ;

skinParam           : 'skinparam' 'groupInheritance' INT ;

class               : (abstract | 'class') ID extends? unreadHeader?
                      ('{' NL* (classMember (NL+ classMember)* NL*)? '}')? ;

classMember         : attribute | method | unreadText ;

abstract            : 'abstract' 'class'? ;

relationship        : association | inheritance ;

association         : ID c_left=cardinality?
                      (bidirectional | unidirectional | aggregation | composition)
                      c_right=cardinality? ID (':' label? unreadText?)?
                      ;

label               : ('<' | '>')? (memberName+ | D_QUOTE memberName+ D_QUOTE) ('<' | '>')? ;

bidirectional       : ('--' | '-') ;

unidirectional      : nav_l='<'? ('--' | '-') nav_r='>'? ;

aggregation         : (aggr_l='o'? | '<'?) ('--' | '-') ('>'? | aggr_r='o'?) ;

composition         : (comp_l='*'? | '<'?) ('--' | '-') ('>'? | comp_r='*'?) ;

inheritance         : ID (inh_left='<|--' | '--|>') ID unreadText? ;

extends             : 'extends' ID ;

cardinality         : D_QUOTE min=cardinalityVal ('..' max=cardinalityVal)? D_QUOTE ;

cardinalityVal      : INT | ASTK | ID ;

attribute           : (visibility? '{static}'? | '{static}' visibility) memberName ':' dType ('=' value)? unreadText? ;

method              : (visibility? modifier? | modifier visibility) memberName '('
                      (parameter (',' parameter)*)?
                      ')' (':' dType)? unreadText? ;

parameter           : memberName ':' dType ('=' value)? ;

value               : D_QUOTE ~(D_QUOTE | NL)* D_QUOTE
                    | '-'? (INT | FLOAT)
                    | memberName ('.' memberName)? ;

// The keywords of this grammar are ordinary names inside a class, an enumeration or a label.
memberName          : ID | primitiveData | 'o' | 'class' | 'abstract' | 'extends' | 'enum'
                    | 'skinparam' | 'groupInheritance' ;

// What the grammar does not know. The listener reports it; it never spans more than one line.
unreadText          : (~('{' | '}' | NL | End) | '{' ~('{' | '}' | NL | End)* '}')+ ;

unreadHeader        : ~('{' | NL | End)+ ;

unreadLine          : ~(NL | End)+ ;

dType               : primitiveData | ID ;

enumeration         : 'enum' ID unreadHeader?
                      '{' NL* (enumMember (NL+ enumMember)* NL*)? '}' ;

enumMember          : enumLiteral | unreadText ;

enumLiteral         : memberName unreadText? ;

visibility          : '#' | '-' | '~' | '+' ;

primitiveData       : 'int' | 'integer' | 'float' | 'str' | 'string' | 'bool' | 'boolean' | 'time' | 'date' | 'datetime' | 'timedelta' ;

modifier            : '{static}' | '{abstract}' ;

Start               : '@startuml' ;

End                 : '@enduml' ;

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
