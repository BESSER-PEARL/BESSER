"""Rewrite a PlantUML class diagram into the subset ``PlantUML.g4`` reads, before it is parsed.

The grammar takes one spelling of each construct and has no place for a role name, a default value or a
third parameter. ``normalize`` reads the diagram line by line, as PlantUML does. It rewrites each line it
knows into the grammar's spelling and keeps what the grammar has no place for beside it, in the
``attributes``, ``parameters``, ``ends`` and ``association_classes`` of ``Normalized``.
A line it does not know goes through as it is, so that the parser reports it with its line and column, or is a
``PlantUMLError`` when the caller asks for that.

Nothing of the diagram is dropped unsaid: what a B-UML model cannot hold is in ``warnings``, or is a
``PlantUMLError``. PlantUML's comments, colours and the direction or style of an arrow say nothing about the model.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Iterable

NAME = r"[^\W\d]\w*"
_REF = rf'(?:"[^"]+"|{NAME})'
_REFS = rf"{_REF}(?:\s*,\s*{_REF})*"
_PAIR = rf"\(\s*{_REF}\s*,\s*{_REF}\s*\)"
_MANY = ("*", "n", "N", "m", "M", "many")
_BOUND = r"(?:\d{1,9}|\*|(?:[nNmM]|many)(?!\w))"
_MULTIPLICITY = rf"{_BOUND}(?:\s*\.\.\s*{_BOUND})?"
_OPTIONAL = r"(?:\?|\s*\|\s*(?:None|null)(?!\w))"
_TYPE = rf"{NAME}(?:\s*<\s*{NAME}\s*>)?(?:\s*\[[^\]]*\])?{_OPTIONAL}?"
_DEFAULT = r"(?:\s*=\s*(?P<default>.+?))?"
# ``{id, min=0} <<PK>>``
_MARKS = r'(?P<marks>(?:\s*(?:\{(?:[^{}"]|"[^"]*")*\}|<<[^<>]*>>))*)'
# ``private static final``, before a member; a member can be called so too (``final : date``).
_WORDS = {"private": "-", "public": "+", "protected": "#", "static": "{static}", "abstract": "{abstract}",
          "final": "{readOnly}", "readonly": "{readOnly}"}
_VISIBILITIES = ("-", "+", "#", "~")
_WORD = rf"(?:{'|'.join(_WORDS)})\s+(?=[^\W\d]|/)"
# What people add after the type of a member (``(10,2)``, ``NOT NULL``): not the rest of a type, as in ``Map<A, B>`` or
# ``java.util.Date``, nor a second attribute, nor the beginning of a block.
_TAIL = rf"(?P<tail>(?!.*[,;]\s*(?:{_WORD})*{NAME}\s*:)(?!.*\{{$)(?:\s+(?![\s:=<\[]|->)|(?=[(,|]|//)).+)"

_CLASSIFIER = re.compile(
    rf"(?:(?P<visibility>[-+#~])|(?P<words>(?:(?:public|private|protected|static|final)\s+)+))?\s*(?P<kind>abstract\s+class|abstract|class|interface|entity|enum)\s+(?P<name>{_REF})"
    rf"(?:\s+as\s+(?P<alias>{_REF}))?(?:\s*(?P<stereotypes><<.*>>))?(?:\s+#\S+)*"
    rf"(?:\s+extends\s+(?P<extends>{_REFS}))?(?:\s+implements\s+(?P<implements>{_REFS}))?"
    r"\s*(?P<body>\{(?:(?P<members>.*)\})?)?"
)
# Where a class whose ``}`` is missing ends: ``class B {``, or ``class B`` alone on its line.
_NEXT_CLASSIFIER = re.compile(rf"(?:abstract|class|interface|entity|enum)\s(?:.*\{{|\s*(?:class\s+)?{_REF})")
# A statement before its body or its label, and the type parameters in it: ``Page<T>``, ``Box<T extends Comparable<T>>``.
_HEAD = re.compile(r'(?:"[^"]*"|[^"{:])*')
_TYPE_PARAMETERS = re.compile(
    rf'"[^"]*"|(?<!\w)(?P<name>{NAME})\s?<(?P<parameters>\s*{NAME}(?:[\w\s,.?&]|<[\w\s,.?&]*>)*)>'
)
# The end of a relationship in crow's foot notation -> its multiplicity.
_CROWS_FOOT = {"||": "1", "|o": "0..1", "o|": "0..1", "}o": "0..*", "o{": "0..*", "}|": "1..*", "|{": "1..*"}
_STYLE_OF_LINE = r"\[[^\]]*\]"
_DIRECTION = r"(?:left|right|up|down|le|ri|do|[lrud])"
_RELATIONSHIP = re.compile(
    rf'(?P<left>{_REF}|{_PAIR})\s*(?P<left_label>"[^"]*")?\s*(?P<left_head>[|}}][|o]|<\||[<*]|(?<=[\s"])o)?'
    rf"(?P<line>[-.]+(?:(?:{_STYLE_OF_LINE}{_DIRECTION}?|{_DIRECTION})(?:{_STYLE_OF_LINE})?[-.]+)?)"
    rf'(?P<right_head>[|o][|{{]|\|>|[>*]|o(?=[\s"]))?\s*(?P<right_label>"[^"]*")?\s*(?P<right>{_REF}|{_PAIR})'
    r"(?:\s*:\s*(?P<label>.*))?"
)
_END_LABEL = re.compile(
    rf"(?P<before>{_MULTIPLICITY})?\s*(?:(?P<visibility>[-+#~])?\s*(?P<role>{NAME}))?\s*(?P<after>{_MULTIPLICITY})?"
)
# What a language model adds to a label: ``"1 customer (buyer)"`` has the multiplicity 1.
_MULTIPLICITY_IN_LABEL = re.compile(rf"(?<![\w.]){_MULTIPLICITY}(?![\w.])")
# Where the next member of a line begins, when no comma says it: at a sign, or at a method after a method.
_NEXT_MEMBER = re.compile(rf"\s+(?=[-+#~]\s*(?:{_WORD})*{NAME}\s*[:(])|(?<=\))\s+(?={NAME}\()")
_MEMBER_OF = re.compile(rf"(?P<owner>{_REF})\s*:\s*(?P<member>.+)")

# ``*`` marks a mandatory attribute, which every one is whose type does not say otherwise.
_MODIFIER = re.compile(
    rf"(?:(?P<mark>\{{[^{{}}]*\}}|<<[^<>]*>>)|(?P<visibility>[-+#~])|(?P<word>{_WORD})|\*(?!\*))\s*"
)
_METHOD = re.compile(
    rf'(?:(?P<type_before>{_TYPE})\s+)?(?P<name>{NAME})\s*\((?P<parameters>(?:"(?:\\.|[^"\\])*"|\([^()]*\)|[^()"])*)\)'
    rf"\s*(?:(?::|->)\s*(?P<type>{_TYPE}))?{_MARKS}{_TAIL}?"
)
# ``name : type``, ``type name`` and ``name``: an attribute, or a parameter.
_TYPED = tuple(re.compile(rf"(?P<derived>/)?\s*{spelling}{_MARKS}") for spelling in (
    rf"(?P<name>{NAME})\s*:\s*(?P<type>{_TYPE}){_DEFAULT}", rf"(?P<type>{_TYPE})\s+(?P<name>{NAME}){_DEFAULT}",
    rf"(?P<name>{NAME}){_DEFAULT}",
)) + (re.compile(rf"(?P<derived>/)?\s*(?P<name>{NAME})\s*:\s*(?P<type>{_TYPE}){_MARKS}(?:{_DEFAULT}|{_TAIL})"),)
_ATTRIBUTE_START = re.compile(rf"(?:[-+#~]\s*)?(?:{_WORD})*{NAME}\s*:")
# What stands between the commas and semicolons of a line that are not in quotes or brackets.
_PARTS = re.compile(r'(?:"(?:\\.|[^"\\])*"|<[^<>]*>|\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}|[^,;])+')
_LITERAL = re.compile(rf'(?P<sign>[-+#~*])?\s*(?P<quote>")?(?P<name>{NAME})(?(quote)")\s*'
                      r"(?P<value>[=:].*|\(.*\)|<<.*>>)?")
_SEPARATOR = re.compile(r"([-.=])\1+(?:.*\1\1|\s[^:(]*)?|__+(?:\s.*)?")
_ELLIPSIS = re.compile(r"\.{3,}|…")
_ENUMERATION = re.compile(r"<<\s*enum(?:eration)?\s*>>", re.IGNORECASE)
_FORMATTING = re.compile(r"\*\*|//|</?[bisuw]>|</?(?:color|size|back|font)\b[^<>]*>", re.IGNORECASE)
# Not PlantUML, which shows them: a comment after a statement, or one that begins with ``//``. ``//text//`` is italics.
_COMMENT = re.compile(r"""("[^"]*")|(?:^|(?<=[^\s:=])\s+)//(?!\S*//).*|(?<=[^\s:=])\s+'\s.*""")

# What only says how the diagram is drawn or captioned.
_STYLE = re.compile(
    r"(skinparam|skin|hide|show|remove|restore|scale|title|caption|(?:(?:left|center|right)\s+)?(?:header|footer|legend)"
    r"|page|newpage|mainframe|sprite|set|allow_?mixing|left to right direction|top to bottom direction"
    r"|!theme|!pragma|<style>)(?![\w])(?P<rest>.*)", re.IGNORECASE
)
_NOTE = re.compile(r"(?:floating\s+)?note\b(?P<rest>.*)", re.IGNORECASE)
_ONE_LINE_NOTE = re.compile(rf'(?:"[^"]*"|[^":]|::)*:(?!:).*|\s*"[^"]*"\s+as\s+(?P<alias>{NAME}).*')
_NOTE_ALIAS = re.compile(rf"\s*as\s+(?P<alias>{NAME})")
_CONTAINER = re.compile(
    r"(?P<kind>package|namespace|rectangle|folder|frame|node|cloud|database|together)\b(?P<name>[^{]*)\{\s*(?P<end>\})?",
    re.IGNORECASE,
)
# The words the grammar's lexer takes for itself: none of them can be a name there.
_RESERVED = frozenset(
    "skinparam groupInheritance class abstract extends enum o int integer float str string bool boolean time date "
    "datetime timedelta".split()
)
# A name the grammar cannot read is written as this and a number; ``Normalized.names`` holds the name.
_STAND_IN = "besser_name_"
# Quoted text, or blanks: a long run of blanks makes the patterns take seconds, so each is read as one.
_BLANKS = re.compile(r'("[^"]*")|\s+')
# The text of a default value; the apostrophe of ``user's`` begins none.
_QUOTED = re.compile(r""""(?:\\.|[^"\\])*"|(?<!\w)'(?:\\.|[^'\\])*'""")
_COLLECTIONS = frozenset(("list", "set", "collection", "sequence", "array"))


class PlantUMLError(ValueError):
    """A PlantUML diagram that cannot be read; ``line`` is the line it fails at, when it is one."""

    def __init__(self, message: str, line: int | None = None):
        super().__init__(f"line {line}: {message}" if line else message)
        self.line = line


@dataclass(frozen=True)
class TypeUse:
    """The type of a member as written: ``List<Book>`` is ``Book``, 0..*."""

    name: str
    # (min, max), max "*" for many; None when the type is written without one.
    multiplicity: tuple[int, int | str] | None = None


@dataclass(frozen=True)
class ParameterDetails:
    name: str
    type: TypeUse
    default: str | None


@dataclass(frozen=True)
class AttributeDetails:
    """What an attribute says beside its visibility, name and type."""

    multiplicity: tuple[int, int | str] | None = None
    # The text after ``=``.
    default: str | None = None
    is_derived: bool = False
    # ``{id, readOnly, min=0}`` -> {"id": "", "readOnly": "", "min": "0"}, with ``PROPERTIES``' names only.
    properties: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EndDetails:
    """The role name and visibility at one end of an association."""

    role: str | None = None
    visibility: str | None = None


@dataclass(frozen=True)
class AssociationClassLink:
    """``(left, right) .. name``."""

    line: int
    left: str
    right: str
    name: str


# The properties in braces after an attribute that B-UML holds; ``min``, ``max``, ``maxLength``, ``precision`` and
# ``scale`` take a value.
PROPERTIES = frozenset(("id", "externalId", "readOnly", "min", "max", "maxLength", "precision", "scale"))


@dataclass
class Normalized:
    """A diagram in the grammar's subset, and what the grammar has no place for."""

    text: str = ""
    # The line of the diagram each line of ``text`` comes from.
    lines: list[int] = field(default_factory=list)
    # The lines of ``text`` that went through as they were, for the parser to report.
    unknown: set[int] = field(default_factory=set)
    names: dict[str, str] = field(default_factory=dict)
    # Line of ``text`` -> what is beside it: attribute, parameters of a method, (left, right) ends.
    attributes: dict[int, AttributeDetails] = field(default_factory=dict)
    parameters: dict[int, list[ParameterDetails]] = field(default_factory=dict)
    ends: dict[int, tuple[EndDetails, EndDetails]] = field(default_factory=dict)
    association_classes: list[AssociationClassLink] = field(default_factory=list)
    # Every name and alias a classifier is declared with -> its name in the model.
    references: dict[str, str] = field(default_factory=dict)
    # Class -> the names in ``<K, V>`` after its name, which its members can have as their type.
    type_parameters: dict[str, set[str]] = field(default_factory=dict)
    # Read an attribute whose type is neither in the diagram nor a primitive one as text, instead of refusing it.
    unknown_types_as_text: bool = False
    model_name: str | None = None
    # What is still open where the diagram ends. A line the parser stops at comes first: it may be the cause.
    unclosed: PlantUMLError | None = None
    warnings: list[str] = field(default_factory=list)


def normalize(text: str, pass_unknown_on: bool = True) -> Normalized:
    """The diagram between ``@startuml`` and ``@enduml`` of ``text``, in the subset the grammar reads.

    Args:
        text: The diagram.
        pass_unknown_on: Leave a line it does not know to the parser. False raises for it, and reads what a language
            model writes beside the syntax: the code of a method, a class whose ``}`` is missing, words at an end.

    Raises:
        PlantUMLError: There is no diagram, or it holds something that cannot be read.
    """
    return _Normalizer(text, pass_unknown_on).run()


def multiplicity_of(text: str) -> tuple[int, int | str]:
    """``0..*`` -> (0, "*"), ``1`` -> (1, 1), ``*`` -> (0, "*").

    Raises:
        ValueError: ``text`` is not a multiplicity.
    """
    low, _, high = (part.strip() for part in text.partition(".."))
    low, high = ("*" if bound in _MANY else bound for bound in (low, high))
    if low == "*" and high in ("", "*"):
        return 0, "*"
    if not low.isdecimal() or not (high in ("", "*") or high.isdecimal()):
        raise ValueError(f"'{text}' is not a multiplicity")
    return int(low), "*" if high == "*" else int(high or low)


def identifier(text: str) -> str:
    """``text`` as a B-UML name: ``Book item`` -> ``Book_item``; empty when nothing of it can be in a name."""
    name = re.sub(r"\W+", "_", text.replace("\\n", " ")).strip("_")
    return f"_{name}" if name[:1].isdecimal() else name


class _Normalizer:
    """One reading of one diagram, line by line."""

    def __init__(self, text: str, pass_unknown_on: bool):
        self._pass_unknown_on = pass_unknown_on
        self._source = text.replace("\r\n", "\n").split("\n")
        self._out = Normalized()
        self._output: list[str] = []
        self._line = 0
        # The classifier whose body is being read ("class" or "enum"), and the lines the open containers begin at.
        self._body: str | None = None
        self._body_name = ""
        # Whether nothing of the body was read yet, and how deep in the code of a method the reading is.
        self._body_begins = False
        self._code_depth = 0
        self._body_line = 0
        self._containers: list[int] = []
        # The packages that are open ("" for what is not one), and those each class was first declared in.
        self._packages: list[str] = []
        self._declared_in: dict[str, list[str]] = {}
        self._kinds: dict[str, str] = {}
        # A name in the model -> the text it stands for.
        self._labels: dict[str, str] = {}
        # What a statement calls a class -> the line of the first one that does.
        self._mentioned: dict[str, int] = {}
        self._note_aliases: set[str] = set()
        # Statements written after every classifier, so that they can name classes declared below them.
        self._members: list[tuple[int, str, str]] = []
        self._generalizations: list[tuple[int, str, str]] = []
        self._associations: list[tuple[int, str, str, re.Match]] = []
        self._association_classes: list[tuple[int, str, str, str]] = []
        # What was left out or read as something else -> where.
        self._reports: dict[str, list[str]] = {}

    def run(self) -> Normalized:
        numbered = self._diagram()
        for self._line, line in numbered:
            line = _COMMENT.sub(self._leave_comment_out, line).rstrip(" ;")
            if not line:
                continue
            if self._code_depth:
                self._code_depth += line.count("{") - line.count("}")
                continue
            if self._body and not self._pass_unknown_on and self._begins_next(line):
                self._report("not closed, ends where the next statement begins", self._body_name)
                self._read_body("}")
            if self._body and _closes_the_body(line):
                self._read_body(line[:-1].rstrip(" ;"))
                self._read_body("}")
            elif self._body:
                self._read_body(line)
            else:
                self._read_statement(line, numbered)
        if self._body:
            self._set_unclosed(f"'{self._body_name}' is not closed: '}}' is missing", self._body_line)
            self._write("}")
        elif self._containers:
            self._set_unclosed("this '{' is not closed: '}' is missing", self._containers[-1])
        self._write_held()
        self._write("@enduml")
        self._out.text = "\n".join(self._output)
        self._out.warnings.extend(f"{what}: {', '.join(where)}" for what, where in self._reports.items())
        return self._out

    def _begins_next(self, line: str) -> bool:
        """Whether ``line``, in a body, is the statement after a body whose ``}`` is missing."""
        compact = _compact(line)
        return bool(_NEXT_CLASSIFIER.fullmatch(compact) or (_RELATIONSHIP.fullmatch(compact) and not _match_member(line)))

    # ── the lines of the diagram ─────────────────────────────────────────────

    def _diagram(self) -> Iterable[tuple[int, str]]:
        """Yield the number and text of each line of the first diagram, without comments and empty lines."""
        started = comment = 0
        ended = False
        for number, line in enumerate(self._source, start=1):
            line = line.strip()
            if ended or not started:
                if re.match(r"@startuml\b", line):
                    if ended:
                        self._report("only the first diagram of the file was read, left out", "the diagram", number)
                        return
                    started = number
                    self._line = number
                    self._read_start(line.removeprefix("@startuml").strip())
                continue
            if comment:
                if "'/" not in line:
                    continue
                comment, line = 0, line.split("'/", 1)[1].strip()
            line = re.sub(r"/'.*?'/", "", line).strip()
            if line.startswith("/'"):
                comment = number
                continue
            if line.startswith("'"):
                continue
            # ``} class B {`` and ``}@enduml`` are two statements on a line
            line, end, _ = re.split(r"(@enduml)\b", line, maxsplit=1) if re.search(r"@enduml\b", line) else (line, "", "")
            while re.match(r"\}\s*[^\s'/;]", line):
                yield number, "}"
                line = line[1:].strip()
            if line:
                yield number, line
            ended = bool(end)
        if not started:
            raise PlantUMLError("line 1: no diagram found: it stands between @startuml and @enduml")
        if comment:
            raise self._error("this comment is not closed: '/ is missing", comment)
        if not ended:
            self._set_unclosed("the diagram is not closed: @enduml is missing", len(self._source))

    def _leave_comment_out(self, match: re.Match) -> str:
        if match[1]:
            return match[1]
        self._report("read as comments, left out", match[0].strip())
        return ""

    def _read_start(self, name: str) -> None:
        self._write("@startuml")
        if re.fullmatch(NAME, name):
            self._out.model_name = name
        elif name:
            self._report("not a name a model can have, left out", f"'{name}'")

    def _skip_to(self, end: str, numbered: Iterable[tuple[int, str]], what: str) -> None:
        """Skip the lines of a block, up to the one that matches ``end``."""
        first = self._line
        for _, line in numbered:
            if re.fullmatch(end, line, re.IGNORECASE):
                return
        raise self._error(f"this {what} is not closed", first)

    # ── statements outside a class ───────────────────────────────────────────

    def _read_statement(self, line: str, numbered: Iterable[tuple[int, str]]) -> None:
        compact = _compact(line)
        # ``#class A`` is a protected class.
        if line.startswith("#") and line[-1] not in "{}" and (line[1:2] in (" ", "#")
                                                              or not _CLASSIFIER.fullmatch(compact)):
            self._report("read as comments, left out", line)
            return
        head = _HEAD.match(compact)[0]
        generic = {match["name"]: match["parameters"] for match in _TYPE_PARAMETERS.finditer(head) if match["name"]}
        body = compact[len(head):]
        head = _TYPE_PARAMETERS.sub(self._leave_type_parameters_out, head)
        compact = head + body
        # A relationship comes first: a class can be named like a keyword (``page -- book``).
        if match := _RELATIONSHIP.fullmatch(compact):
            self._read_relationship(match)
        elif (match := _CLASSIFIER.fullmatch(compact)) and not _is_open(match["body"] or ""):
            self._read_classifier(match, generic.get(match["name"], ""))
        elif body.startswith("{") and (match := _CLASSIFIER.fullmatch(head + "{")):
            # ``class A { x : int``, with the other members on the next lines
            self._read_classifier(match, generic.get(match["name"], ""), body[1:].strip())
            self._read_body(body[1:].strip())
        elif match := _NOTE.fullmatch(compact):
            self._read_note(match["rest"], numbered)
        elif match := _CONTAINER.fullmatch(compact):
            self._read_container(match)
        elif line == "}" and self._containers:
            self._containers.pop()
            self._packages.pop()
        elif match := _STYLE.fullmatch(compact):
            self._read_style(match, numbered)
        elif line.startswith("!"):
            self._read_directive(line)
        elif match := _MEMBER_OF.fullmatch(line):
            self._members.append((self._line, self._refer(match["owner"]), match["member"].strip()))
        elif not self._read_filler(line):
            self._write_unknown(line)

    def _leave_type_parameters_out(self, match: re.Match) -> str:
        if not match["name"]:
            return match[0]
        self._report("type parameters were left out", match[0])
        return match["name"]

    def _read_style(self, match: re.Match, numbered: Iterable[tuple[int, str]]) -> None:
        keyword, rest = match[1].lower(), match["rest"].strip()
        self._report("only about how the diagram is drawn, left out", keyword)
        word = keyword.split()[-1]
        if word == "<style>":
            self._skip_to("</style>", numbered, "<style>")
        elif word == "skinparam" and rest.endswith("{"):
            self._skip_to(r"\}", numbered, "skinparam")
        elif word == "legend" or (word in ("title", "header", "footer", "caption") and not rest):
            self._skip_to(rf"end\s?{word}", numbered, word)

    def _read_note(self, rest: str, numbered: Iterable[tuple[int, str]]) -> None:
        self._report("notes were left out", "a note")
        one_line = _ONE_LINE_NOTE.fullmatch(rest)
        alias = one_line or _NOTE_ALIAS.match(rest)
        if alias and alias["alias"]:
            self._note_aliases.add(alias["alias"])
        if not one_line:
            self._skip_to(r"end\s?note", numbered, "note")

    def _read_container(self, match: re.Match) -> None:
        package = ""
        if match["kind"].lower() == "together":
            self._report("only about how the diagram is drawn, left out", "together")
        else:
            package = f"{match['kind']} {match['name'].strip()}".strip()
            self._report("left out, what they hold is in the model", package)
        if not match["end"]:
            self._containers.append(self._line)
            self._packages.append(package)

    def _read_directive(self, line: str) -> None:
        if not line.startswith("!include"):
            raise self._error(f"PlantUML's preprocessor is not supported ('{line}'): write what it produces")
        self._report("not read, what these files declare is not in the model", f"'{line}'")

    def _read_classifier(self, match: re.Match, type_parameters: str, first_members: str = "") -> None:
        kind, stereotypes = " ".join(match["kind"].split()), match["stereotypes"] or ""
        next_line = first_members or next((line for line in map(str.strip, self._source[self._line:])
                          if line and not line.startswith("'")), "")
        # ``<<enumeration>>`` stands after the name, or on the first line of the body.
        if kind == "class" and (_ENUMERATION.search(stereotypes) or _ENUMERATION.fullmatch(next_line)):
            kind = "enum"
        if kind == "enum":
            stereotypes = _ENUMERATION.sub("", stereotypes).strip()
        name = self._declare(match["name"], match["alias"])
        self._out.type_parameters.setdefault(name, set()).update(
            found[0] for found in map(re.compile(NAME).match, _parts(type_parameters)) if found)
        if kind in ("interface", "entity"):
            self._report("read as abstract classes" if kind == "interface" else "read as classes", f"{kind} {name}")
        if match["visibility"] not in (None, "+"):
            self._report("the visibility of classes was left out", f"{match['visibility']} of {name}")
        if match["words"] and match["words"].split() != ["public"]:
            self._report("the visibility of classes was left out", f"{match['words'].strip()} of {name}")
        packages = list(filter(None, self._packages))
        if packages and self._declared_in.setdefault(name, packages) != packages:
            self._report("declared in several packages, read as one class", name)
        if stereotypes:
            self._report("stereotypes were left out", f"{stereotypes} of {name}")
        for general in re.findall(_REF, ",".join(filter(None, (match["extends"], match["implements"])))):
            self._generalizations.append((self._line, self._refer(general), self._refer(match["name"])))
        body = "enum" if kind == "enum" else "class"
        if self._kinds.setdefault(name, body) != body:
            raise self._error(f"'{name}' is declared as a class and as an enumeration")
        prefix = "abstract " if kind.startswith("abstract") or kind == "interface" else ""
        self._write(f"{prefix}{body} {self._token(name)} {{")
        self._body, self._body_name, self._body_line, self._body_begins = body, name, self._line, True
        if match["body"] != "{" and (match["body"] or next_line != "{"):
            for member in _parts(match["members"] or ""):
                self._read_body(member)
            self._read_body("}")

    def _read_relationship(self, match: re.Match) -> None:
        sides = [match["left"], match["right"]]
        if any(side.strip('"') in self._note_aliases for side in sides):
            return  # the line from a note to what it is about: the note is reported
        pairs = [side.startswith("(") for side in sides]
        if any(pairs):
            self._read_association_class(match, pairs)
            return
        if "hidden" in match["line"]:
            self._report("only about how the diagram is drawn, left out", "a hidden line")
            return
        left, right = (self._refer(side) for side in sides)
        heads = match["left_head"] or "", match["right_head"] or ""
        if heads in (("<|", ""), ("", "|>")):
            if said := " ".join(filter(None, (match["left_label"], match["right_label"], match["label"]))):
                self._report("the text at an inheritance was left out", said)
            self._generalizations.append((self._line, left, right) if heads[0] else (self._line, right, left))
        elif "<|" in heads or "|>" in heads:
            raise self._error(f"'{match[0]}' is an inheritance and something else")
        elif "." in re.sub(_STYLE_OF_LINE, "", match["line"]) and not {"*", "o", *_CROWS_FOOT} & set(heads):
            self._report("dependencies were left out", f"{left} to {right}")
        else:
            if "o" in heads:
                self._report("aggregations were read as plain associations", f"{left} and {right}")
            self._associations.append((self._line, left, right, match))

    def _read_association_class(self, match: re.Match, pairs: list[bool]) -> None:
        if all(pairs) or match["left_head"] or match["right_head"]:
            raise self._error(f"'{match[0]}' is not read: an association class is written (A, B) .. C")
        pair, name = (match["left"], match["right"]) if pairs[0] else (match["right"], match["left"])
        left, right = (self._refer(side) for side in re.findall(_REF, pair))
        if match["label"]:
            self._report("the text at an association class was left out", match["label"])
        self._association_classes.append((self._line, left, right, self._refer(name)))

    # ── the body of a class or an enumeration ────────────────────────────────

    def _read_body(self, line: str) -> None:
        begins, self._body_begins = self._body_begins, False
        if line == "}":
            self._body = None
            self._write("}")
        elif self._read_filler(line) or (line == "{" and begins):
            pass
        elif not self._pass_unknown_on and self._read_loosely(line):
            pass
        elif re.fullmatch(r"<<[^<>]*>>", line):
            if self._body != "enum" or not _ENUMERATION.fullmatch(line):
                self._report("stereotypes were left out", f"{line} of {self._body_name}")
        elif self._body == "enum":
            for literal in _parts(line):
                self._read_literal(literal)
        else:
            self._read_member(line.rstrip(" ,"), self._body_name)

    def _read_loosely(self, line: str) -> bool:
        """Read a line of a body as a language model writes some: the code of a method, several members or literals
        without the commas between them, a ``}`` at the end."""
        if self._body == "class":
            if line == "{" and len(self._output) in self._out.parameters:
                method = ""
            elif line.endswith("{") and _match_member(line[:-1].strip()) and ")" in line:
                method = line[:-1].strip()
            else:
                members = _NEXT_MEMBER.split(line) if '"' not in line else [line]
                if len(members) == 1 or not all(map(_match_member, members)):
                    return False
                for member in members:
                    self._read_member(member, self._body_name)
                return True
            if method:
                self._read_member(method, self._body_name)
            self._report("the code of methods was left out", self._body_name)
            self._code_depth = 1
            return True
        text, closes = (line[:-1].strip(), True) if line.endswith("}") and "{" not in line else (line, False)
        literals = re.split(r"\s*[|/]\s*|\s+", text)
        if not all(re.fullmatch(NAME, literal) for literal in literals) or (len(literals) == 1 and not closes):
            return False
        for literal in literals:
            self._read_literal(literal)
        if len(literals) > 1:
            self._report("read as one enumeration literal for each word", f"'{text}'")
        if closes:
            self._read_body("}")
        return True

    def _read_filler(self, line: str) -> bool:
        """Whether ``line`` is a separator or the ``...`` of a diagram that does not show everything."""
        if _ELLIPSIS.fullmatch(line):
            self._report("what an ellipsis stands for is not in the model", line)
        elif _SEPARATOR.fullmatch(line):
            self._report("only about how the diagram is drawn, left out", "a separator")
        else:
            return False
        return True

    def _read_literal(self, line: str) -> None:
        match = _LITERAL.fullmatch(_compact(line))
        if not match:
            self._write_unknown(line)
            return
        if match["sign"]:
            self._report("signs before enumeration literals were left out",
                         f"{match['sign']} of {self._body_name}.{match['name']}")
        if match["value"]:
            self._report("the values of enumeration literals were left out", f"{self._body_name}.{match['name']}")
        self._write(self._token(match["name"]))

    def _read_member(self, line: str, owner: str) -> None:
        member = _match_member(line)
        if not member and (member := _match_member(_FORMATTING.sub("", line))):
            self._report("only about how the diagram is drawn, left out", "bold, underlined or coloured text")
        if not member:
            parts = _parts(line)
            if len(parts) > 1 and all(map(_ATTRIBUTE_START.match, parts)):
                for part in parts:
                    self._read_member(part, owner)
            else:
                self._write_unknown(line)
            return
        match, visibility, marks = member
        name = f"{owner}.{match['name']}"
        is_method = "parameters" in match.re.groupindex
        properties, modifiers = self._read_marks(marks + match["marks"], name, is_method)
        self._report_tail(match, name)
        if is_method:
            self._write_method(match, visibility, "abstract" in modifiers, name)
        else:
            self._write_attribute(match, visibility, properties, name)

    def _read_marks(self, marks: str, name: str, is_method: bool) -> tuple[dict[str, str], set[str]]:
        """The properties of ``{id, min=0} <<PK>>`` that B-UML holds, and the modifiers, such as ``static``."""
        properties, modifiers = {}, set()
        for stereotype in re.findall(r"<<[^<>]*>>", marks):
            self._report("stereotypes were left out", f"{stereotype} of {name}")
        entries = ",".join(re.findall(r"\{([^{}]*)\}", marks)).split(",")
        for entry in filter(None, (part.strip() for part in entries)):
            key, _, value = (part.strip() for part in entry.partition("="))
            if key in ("static", "classifier", "abstract", "field", "method"):
                modifiers.add(key)
            elif key in PROPERTIES and not is_method:
                properties[key] = value
            else:
                self._report("properties B-UML does not have were left out", f"{{{entry}}} of {name}")
        if modifiers & {"static", "classifier"}:
            self._report("B-UML has no static members, read as ordinary ones", name)
        if "abstract" in modifiers and not is_method:
            self._report("properties B-UML does not have were left out", f"{{abstract}} of {name}")
        return properties, modifiers

    def _report_tail(self, match: re.Match, name: str) -> None:
        if tail := match.groupdict().get("tail"):
            self._report("the text after a member was left out", f"'{tail.strip()}' of {name}")

    def _write_attribute(self, match: re.Match, visibility: str, properties: dict[str, str], name: str) -> None:
        type_ = self._typed(match, name)
        if type_.multiplicity and type_.multiplicity[1] not in (0, 1):
            self._report("hold several values, of which the Java, Supabase and Flutter generators store one (a class "
                         "for the value and an association to it hold them all)", name)
        self._write(f"{visibility} {self._token(match['name'])} : {self._token(type_.name)}")
        self._out.attributes[len(self._output)] = AttributeDetails(
            multiplicity=type_.multiplicity, default=match["default"], is_derived=bool(match["derived"]),
            properties=properties,
        )

    def _write_method(self, match: re.Match, visibility: str, is_abstract: bool, name: str) -> None:
        if match["type"] and match["type_before"]:
            raise self._error(f"'{name}' has two return types")
        written = match["type"] or match["type_before"]
        returns = f" : {self._token(self._single(self._type(written, name), name).name)}" if written else ""
        modifier = "{abstract} " if is_abstract else ""
        parameters = []
        for text in _parts(match["parameters"]):
            if self._read_filler(text):
                continue
            parameter = _first_match(_TYPED, text)
            if not parameter or parameter["derived"]:
                raise self._error(f"the parameter '{text}' of '{name}' is not read: write name : type = default")
            label = f"{name}({parameter['name']})"
            if parameter["marks"]:
                self._report("properties and stereotypes of parameters were left out",
                             f"{parameter['marks'].strip()} of {label}")
            self._report_tail(parameter, label)
            type_ = self._single(self._typed(parameter, label), label)
            parameters.append(ParameterDetails(parameter["name"], type_, parameter["default"]))
        self._write(f"{visibility} {modifier}{self._token(match['name'])}(){returns}")
        self._out.parameters[len(self._output)] = parameters

    def _typed(self, match: re.Match, name: str) -> TypeUse:
        if written := match.groupdict().get("type"):
            return self._type(written, name)
        self._report("written without a type, read as str", name)
        return TypeUse("str")

    def _single(self, type_: TypeUse, name: str) -> TypeUse:
        """``type_`` as the type of a parameter or a method, which has no multiplicity in B-UML."""
        if type_.multiplicity is not None:
            self._report("parameters and return types have no multiplicity in B-UML, left out",
                         "{}..{} of {}".format(*type_.multiplicity, name))
        return TypeUse(type_.name)

    def _type(self, text: str, name: str) -> TypeUse:
        match = re.fullmatch(rf"({NAME})(?:\s*<\s*({NAME})\s*>)?(?:\s*\[([^\]]*)\])?({_OPTIONAL})?", text)
        type_name, argument, bounds, optional = match.groups()
        if not argument and re.fullmatch(NAME, bounds or "") and bounds not in _MANY:
            if type_name.lower() in (*_COLLECTIONS, "optional"):  # Python's ``List[str]``
                argument = bounds
            else:
                self._report("the text after a member was left out", f"'[{bounds}]' of {name}")
            bounds = None
        multiplicity = None
        if argument:
            if type_name.lower() not in (*_COLLECTIONS, "optional"):
                raise self._error(f"the type '{text}' of '{name}' is not read: write List<{argument}>, Set<{argument}>, "
                                  f"Optional<{argument}> or a type without <>")
            multiplicity = (0, 1) if type_name.lower() == "optional" else (0, "*")
            type_name = argument
        if bounds is not None:
            multiplicity = self._multiplicity(bounds or "*")
        if optional:
            multiplicity = (0, multiplicity[1] if multiplicity else 1)
        return TypeUse(type_name, multiplicity)

    # ── the statements written after the classifiers ─────────────────────────

    def _write_held(self) -> None:
        names = {}
        for reference, self._line in self._mentioned.items():
            names[reference] = self._out.references.get(reference) or self._model_name(reference)
        for self._line, reference, member in self._members:
            owner = names[reference]
            if self._kinds.get(owner) == "enum":
                raise self._error(f"'{owner}' is an enumeration: write its literals between its braces")
            self._write(f"class {self._token(owner)} {{")
            self._read_member(member, owner)
            self._write("}")
            self._kinds.setdefault(owner, "class")
        for reference, self._line in self._mentioned.items():
            name = names[reference]
            if name not in self._kinds:
                self._report("declared nowhere, added as classes with no attribute", name)
                self._write(f"class {self._token(name)} {{}}")
        written = set()
        for self._line, *ends in self._generalizations:
            general, specific = (names[end] for end in ends)
            if (general, specific) not in written and not self._involves_enumeration(general, specific):
                written.add((general, specific))
                self._write(f"{self._token(general)} <|-- {self._token(specific)}")
        self._write_associations(names)
        self._out.association_classes = [AssociationClassLink(line, *(names[reference] for reference in references))
                                         for line, *references in self._association_classes]

    def _write_associations(self, references: dict[str, str]) -> None:
        names = set()
        for self._line, *ends, match in self._associations:
            left, right = (references[end] for end in ends)
            if self._involves_enumeration(left, right):
                continue
            label = re.sub(r"^[<>]\s+|\s+[<>]$", "", (match["label"] or "").strip())
            name = identifier(label)
            if not name:
                name = f"{left}_{right}"
                self._report("associations without a name were named", name)
            elif name != label:
                self._report("labels that are not a name were changed", f"'{label}' to {name}")
            if name in names:
                unique = next(f"{name}_{number}" for number in itertools.count(2) if f"{name}_{number}" not in names)
                self._report("names of two associations were made unique", f"{name} to {unique}")
                name = unique
            names.add(name)
            ends = [self._end(match[f"{side}_label"], match[f"{side}_head"]) for side in ("left", "right")]
            heads = [head if head in ("*", "<", ">") else "" for head in (match["left_head"], match["right_head"])]
            near, far = ('"{}..{}"'.format(*bounds) if bounds else "" for bounds, _ in ends)
            self._write(f"{self._token(left)} {near} {heads[0]}--{heads[1]} {far} {self._token(right)} "
                        f": {self._token(name)}")
            self._out.ends[len(self._output)] = (ends[0][1], ends[1][1])

    def _involves_enumeration(self, *names: str) -> bool:
        enumeration = next((name for name in names if self._kinds.get(name) == "enum"), None)
        if enumeration:
            self._report("relationships with an enumeration were left out (an attribute of that type says it)",
                         " and ".join(names))
        return enumeration is not None

    def _end(self, label: str | None, head: str | None) -> tuple[tuple[int, int | str] | None, EndDetails]:
        """``"0..* books"`` -> its multiplicity and its role; both are optional, in either order. A crow's foot
        at the end (``o{``) is its multiplicity too, when the text gives none."""
        text = " ".join((label or "").strip('"').replace("\\n", " ").split())
        match = _END_LABEL.fullmatch(text)
        if not self._pass_unknown_on and not (_is_one_end(match) and _is_possible(match["before"] or match["after"])):
            written = self._multiplicity_in(text)
            self._report("only the multiplicity of these ends was read" if written else
                         "the labels of these ends were not read", f'"{text}"')
            match = _END_LABEL.fullmatch(written)
        if not _is_one_end(match):
            raise self._error(f'the end "{text}" is not read: write a multiplicity, a role name or both ("0..* books")')
        written, drawn = match["before"] or match["after"], _CROWS_FOOT.get(head)
        if written and drawn and self._multiplicity(written) != self._multiplicity(drawn):
            self._report("ends with two multiplicities, the one in quotes was read", f'"{written}" and {head}')
        written = written or drawn
        return (self._multiplicity(written) if written else None), EndDetails(match["role"], match["visibility"])

    # ── names, output and reports ────────────────────────────────────────────

    def _declare(self, name: str, alias: str | None) -> str:
        """The model's name of the class ``"Book item" as Item`` or ``Item as "Book item"`` declares."""
        label = name.strip('"')
        if alias and alias.startswith('"') and not name.startswith('"'):
            label = alias.strip('"')
        declared = self._model_name(label)
        for reference in filter(None, (name, alias)):
            self._out.references[reference.strip('"')] = declared
        return declared

    def _refer(self, reference: str) -> str:
        """What a statement calls a class, which can be declared further down, under another name, or nowhere."""
        reference = reference.strip('"')
        self._mentioned.setdefault(reference, self._line)
        return reference

    def _model_name(self, label: str) -> str:
        name = identifier(label) if not re.fullmatch(NAME, label) else label
        if not name:
            raise self._error(f'the class "{label}" cannot be named: a name holds letters, digits and _')
        if self._labels.setdefault(name, label) != label:
            raise self._error(f'the classes "{self._labels[name]}" and "{label}" would both be named {name}')
        if name != label:
            self._report("labels that are not a name were changed", f"'{label}' to {name}")
        return name

    @staticmethod
    def _multiplicity_in(text: str) -> str:
        """The multiplicity among the words of a label, a number before a word such as ``many``; empty without one."""
        found = _MULTIPLICITY_IN_LABEL.findall(_ELLIPSIS.sub("..", text))
        for written in sorted(found, key=lambda one: not re.search(r"[\d*]", one)):
            if _is_possible(written):
                return written
        return ""

    def _multiplicity(self, text: str) -> tuple[int, int | str]:
        try:
            return multiplicity_of(text.strip())
        except ValueError as exc:
            raise self._error(str(exc)) from exc

    def _token(self, name: str) -> str:
        """``name`` as the grammar's lexer reads it."""
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name) and name not in _RESERVED and not name.startswith(_STAND_IN):
            return name
        token = f"{_STAND_IN}{len(self._out.names)}"
        self._out.names[token] = name
        return token

    def _write(self, line: str) -> None:
        self._output.append(line)
        self._out.lines.append(self._line)

    def _write_unknown(self, line: str) -> None:
        """Pass a line on as it is, indentation included, for the parser to say what it stops at."""
        if not self._pass_unknown_on:
            raise self._error(f"'{line}' is not read")
        original = self._source[self._line - 1]
        self._write(original if line in original else line)
        self._out.unknown.add(len(self._output))

    def _report(self, what: str, where: str, line: int | None = None) -> None:
        entry = f"{where} (line {line or self._line})"
        if entry not in self._reports.setdefault(what, []):
            self._reports[what].append(entry)

    def _set_unclosed(self, message: str, line: int) -> None:
        self._out.unclosed = self._out.unclosed or self._error(message, line)

    def _error(self, message: str, line: int | None = None) -> PlantUMLError:
        return PlantUMLError(message, line or self._line)


def _is_possible(multiplicity: str | None) -> bool:
    """Whether an end can have it, as it can have none: ``5..2`` and ``*..1`` say nothing."""
    try:
        low, high = multiplicity_of(multiplicity or "1")
    except ValueError:
        return False
    return high == "*" or 0 < high >= low


def _is_one_end(label: re.Match | None) -> bool:
    """Whether ``label``, a match of ``_END_LABEL``, holds at most one multiplicity."""
    return label is not None and not (label["before"] and label["after"])


def _compact(line: str) -> str:
    """``line`` with one space for each run of blanks outside quotes."""
    return _BLANKS.sub(lambda match: match[1] or " ", line)


def _is_open(body: str) -> bool:
    """Whether the ``}`` at the end of ``{ x : int {id}`` ends a mark, and the class goes on."""
    unquoted = _QUOTED.sub("", body)
    return unquoted.endswith("}") and unquoted.count("{") > unquoted.count("}")


def _closes_the_body(line: str) -> bool:
    """Whether the ``}`` that ends a class stands after its last member: ``x : int }``, not ``x : int {id}``."""
    unquoted = _QUOTED.sub("", line)
    return line != "}" and unquoted.endswith("}") and unquoted.count("}") > unquoted.count("{")


def _first_match(patterns: Iterable[re.Pattern], text: str) -> re.Match | None:
    return next(filter(None, (pattern.fullmatch(text) for pattern in patterns)), None)


def _parts(text: str) -> list[str]:
    return [part.strip() for part in _PARTS.findall(text) if part.strip()]


def _match_member(text: str) -> tuple[re.Match, str, str] | None:
    """The match of the method or attribute ``text`` writes, its visibility, and the marks before its name."""
    marks = visibility = ""
    while match := _MODIFIER.match(text):
        # ``private`` or ``static`` is the sign or the property that says the same.
        said = _WORDS.get((match["word"] or "").strip()) or match["mark"] or match["visibility"] or ""
        if said in _VISIBILITIES:
            if visibility and not (match["word"] and said == visibility):  # ``- private name`` says it twice
                break
            visibility = said
        else:
            marks += said
        text = text[match.end():]
    found = (None if "{field}" in marks else _METHOD.fullmatch(text)) or _first_match(_TYPED, text)
    return (found, visibility, marks) if found else None
