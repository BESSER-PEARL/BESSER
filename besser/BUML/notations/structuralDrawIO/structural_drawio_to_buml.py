"""B-UML models from class diagrams drawn with draw.io.

The boxes and lines of a drawing say what a PlantUML class diagram says: a name, members written as
``+ name: type``, arrows with labels at their ends. ``read_drawio`` writes them as one and leaves the rest to the
PlantUML reader, so a member, a type or a multiplicity means the same in both, and what cannot be read is named.
"""

from __future__ import annotations

import base64
import re
import urllib.parse
import warnings
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser

from besser.BUML.metamodel.structural import DomainModel
from besser.BUML.notations.left_out import LeftOut
from besser.BUML.notations.structuralPlantUML import read_plantuml_leniently
from besser.utilities import domain_model_to_code

__all__ = ["DrawIOError", "read_drawio", "read_drawio_file", "structural_drawio_to_buml"]

#: Pages can be compressed; all of them together may unpack to this much.
_MAX_UNPACKED = 10 * 1024 * 1024

_MULTIPLICITY = re.compile(r"\[?\s*((?:\d+|[*nN])(?:\s*\.\.\s*(?:\d+|[*nN]))?)\s*\]?")
_LABEL_WITH_MULTIPLICITY = re.compile(r"(.*?)\s*\[\s*([^\[\]]*)\]")
#: A word of the text at an end that states how many: a number, ``0..*``, or an N or M alone.
_COUNTS = re.compile(r"(?<!\S)\[?(?:[\d*]|[nNmM]\]?(?!\S))")
_ABSTRACT = re.compile(r"\s*\{abstract\}\s*", re.IGNORECASE)
_MARKUP = re.compile(r"</|<br|&#?\w+;")
_ENUMERATION = re.compile(r"(?:<<\s*)?enum(?:eration)?(?:\s*>>)?", re.IGNORECASE)
# The name of a class in a plain rectangle; anything longer is a text.
_NAME = re.compile(r"(?:[^\W\d][\w.<>-]*)(?:\s+[\w.<>-]+){0,3}")

_NOT_READ = "Shapes that are no class were left out"
_LOOSE = "Lines that do not connect two classes were left out"
_PAGES = "Pages that cannot be read were left out"

# The arrow heads of draw.io's crow's foot notation -> the multiplicity they stand for.
_CROWS_FEET = {"ERone": "1", "ERmandOne": "1", "ERzeroToOne": "0..1", "ERmany": "0..*", "ERzeroToMany": "0..*",
               "ERoneToMany": "1..*"}
_ARROWS = ("open", "openThin", "openAsync", "classic", "classicThin", "block", "blockThin")
# Shapes that hold a text and are drawn beside a class diagram.
_NO_BOX = ("text", "edgeLabel", "ellipse", "rhombus", "image", "note", "line", "actor", "umlActor")


class DrawIOError(ValueError):
    """The text is not a draw.io drawing with a class diagram; the message says why."""


class _TooLarge(DrawIOError):
    """The compressed pages unpack to more than a class diagram has."""


@dataclass
class _Cell:
    id: str
    parent: str
    value: str
    style: dict[str, str]
    is_edge: bool
    is_vertex: bool
    source: str
    target: str
    #: Where a label stands on its line, from -1 (the source) to 1 (the target); below that, the place in a box.
    x: float
    y: float
    children: list[_Cell] = field(default_factory=list)

    @property
    def lines(self) -> list[str]:
        """The lines of its text."""
        return _lines(_text_of(self.value).text if self._is_html else self.value)

    @property
    def italic_lines(self) -> list[str]:
        """What of its lines the text itself sets in italics."""
        return _lines(_text_of(self.value).italic) if self._is_html else []

    @property
    def _is_html(self) -> bool:
        return self.style.get("html") == "1" or _MARKUP.search(self.value) is not None

    @property
    def is_swimlane(self) -> bool:
        return "swimlane" in self.style


def structural_drawio_to_buml(drawio_file_path: str, buml_file_path: str = None) -> DomainModel:
    """Read a class diagram drawn with draw.io as a B-UML model.

    What the model does not hold of the drawing is a ``UserWarning``; :func:`read_drawio` returns it.

    Args:
        drawio_file_path: Path to the ``.drawio`` or ``.xml`` file.
        buml_file_path: Path of a Python file to write with the code that builds the model (None: no file).

    Raises:
        DrawIOError: The file is no drawing, or it holds no class.
    """
    model, messages = read_drawio_file(drawio_file_path)
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    if buml_file_path:
        domain_model_to_code(model, buml_file_path)
    return model


def read_drawio_file(path: str) -> tuple[DomainModel, list[str]]:
    """:func:`read_drawio` of the file at ``path``."""
    try:
        with open(path, encoding="utf-8-sig") as file:
            text = file.read()
    except UnicodeDecodeError as exc:
        raise DrawIOError("The file is not UTF-8 text.") from exc
    return read_drawio(text)


def read_drawio(text: str) -> tuple[DomainModel, list[str]]:
    """Read the class diagrams on the pages of a draw.io file as one B-UML model.

    Args:
        text: The content of a ``.drawio`` or ``.xml`` file, compressed or not.

    Returns:
        The model, and a message for each kind of thing the drawing has and the model does not.

    Raises:
        DrawIOError: The text is no drawing, or it holds no class.
    """
    left_out = LeftOut()
    pages = [_Page(root, left_out) for root in _pages(text, left_out)]
    diagram = [line for page in pages for line in (*page.classes(), *page.links())]
    if not diagram:
        raise DrawIOError("No class was found in the drawing: classes are drawn with the shapes of the UML library.")
    try:
        model, messages = read_plantuml_leniently("\n".join(["@startuml", *diagram, "@enduml"]),
                                                   unknown_types_as_text=True)
    except ValueError as exc:
        raise DrawIOError(f"No class of the drawing can be read: {_without_lines(str(exc))}") from exc
    return model, left_out.messages() + [_without_lines(message) for message in messages]


def _without_lines(message: str) -> str:
    """A message of the PlantUML reader without the lines it names: those of a text written here, which nobody sees."""
    return re.sub(r"\s*\((?:with its block, up to )?line \d+\)|\bline \d+(?:, column \d+)?: ?", "", message)


# -- the file ---------------------------------------------------------------------------------------------------


def _pages(text: str, left_out: LeftOut) -> Iterator[ET.Element]:
    """The ``mxGraphModel`` of each page."""
    root = _parse(text)
    if root.tag == "mxGraphModel":
        yield root
        return
    if root.tag != "mxfile":
        raise DrawIOError(f"The file is XML, but no draw.io drawing: it begins with <{root.tag}>.")
    room = _MAX_UNPACKED
    for number, page in enumerate(root.iter("diagram"), start=1):
        graph = page.find("mxGraphModel")
        if graph is None and (page.text or "").strip():
            try:
                xml = _unpacked(page.text, room)
                room -= len(xml)
                graph = _parse(xml)
            except _TooLarge:
                raise
            except (ValueError, zlib.error):
                left_out.add(_PAGES, page.get("name") or str(number))
        if graph is not None:
            yield graph


def _parse(xml: str) -> ET.Element:
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml:  # entities can grow without bound; draw.io writes none
        raise DrawIOError("The file declares a DOCTYPE, which no draw.io drawing has.")
    try:
        return ET.fromstring(xml)
    except (ET.ParseError, ValueError) as exc:
        raise DrawIOError(f"The file is not a draw.io drawing: {exc}") from exc


def _unpacked(text: str, room: int) -> str:
    """The XML of a compressed page: draw.io URL-encodes, deflates and base64-encodes it."""
    packed = base64.b64decode(text.strip(), validate=True)
    unpacker = zlib.decompressobj(wbits=-zlib.MAX_WBITS)
    data = unpacker.decompress(packed, max(room, 1))
    if unpacker.unconsumed_tail:
        raise _TooLarge("The drawing is too large.")
    return urllib.parse.unquote(data.decode("utf-8"))


class _TextLines(HTMLParser):
    """The lines of a label: draw.io lays them out with ``<br>``, ``<div>``, ``<p>`` and ``<hr>``."""

    _BREAKS = ("br", "div", "p", "hr", "li", "tr", "h1", "h2", "h3")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text = ""
        #: The part of the text that is in italics.
        self.italic = ""
        self._open: list[tuple[str, bool]] = []  # the elements around the text, and whether each sets it in italics

    def _break(self, tag: str) -> None:
        if tag in self._BREAKS:
            self.text += "\n"
            self.italic += "\n"

    def handle_starttag(self, tag, attrs):
        self._break(tag)
        if tag not in ("br", "hr"):
            self._open.append((tag, tag in ("i", "em") or "italic" in (dict(attrs).get("style") or "")))

    def handle_endtag(self, tag):
        self._break(tag)
        if tag in (name for name, _ in self._open):
            while self._open.pop()[0] != tag:
                pass

    def handle_data(self, data):
        self.text += data
        if any(is_italic for _, is_italic in self._open):
            self.italic += data


def _text_of(value: str) -> _TextLines:
    parser = _TextLines()
    parser.feed(value)
    parser.close()
    return parser


def _lines(value: str) -> list[str]:
    value = value.replace("\u00ab", "<<").replace("\u00bb", ">>").replace("\xa0", " ")
    return [line for line in (" ".join(line.split()) for line in value.split("\n")) if line]


# -- the drawing --------------------------------------------------------------------------------------------------


class _Page:
    def __init__(self, graph: ET.Element, left_out: LeftOut):
        self.left_out = left_out
        self.cells = {cell.id: cell for cell in _cells(graph)}
        for cell in self.cells.values():
            if cell.parent in self.cells and cell.parent != cell.id:
                self.cells[cell.parent].children.append(cell)
        self.names: dict[str, str] = {}  # the id of a box -> the name of its class

    def classes(self) -> list[str]:
        """The boxes, as PlantUML classes and enumerations."""
        written = []
        for cell in self.cells.values():
            if not cell.is_vertex or not cell.lines or self._is_part(cell):
                continue
            rows = sorted(cell.children, key=lambda row: row.y) if cell.is_swimlane else []
            if any(self._is_box(row) for row in rows):
                self.left_out.add("Frames were left out, the classes in them are in the model", " ".join(cell.lines))
                for text in (" ".join(row.lines) for row in rows if row.is_vertex and not self._is_box(row)):
                    if text:
                        self.left_out.add(_NOT_READ, _shortened(text))
                continue
            if not self._is_box(cell):
                self.left_out.add(_NOT_READ, _shortened(" ".join(cell.lines)))
                continue
            written += self._class(cell, [line for row in rows for line in row.lines])
        return written

    def _is_part(self, cell: _Cell) -> bool:
        """Whether the text belongs to a line, or is a row of a class."""
        parent = self.cells.get(cell.parent)
        return parent is not None and (parent.is_edge or parent.is_swimlane and not self._is_box(cell)
                                       or parent.is_vertex and not parent.is_swimlane and self._is_box(parent))

    @staticmethod
    def _is_box(cell: _Cell) -> bool:
        """Whether a shape is drawn as a class: a lane with rows, a box with sections, or a rectangle with a name."""
        if not cell.is_vertex or not cell.lines or any(shape in cell.style for shape in _NO_BOX):
            return False
        if cell.is_swimlane or "<hr" in cell.value:
            return True
        name = next((line for line in cell.lines if not line.startswith("<<")), "")
        return "shape" not in cell.style and _NAME.fullmatch(name) is not None

    def _class(self, cell: _Cell, rows: list[str]) -> list[str]:
        # The property of an abstract class can have a line of its own.
        head = [line for line in cell.lines if not _ABSTRACT.fullmatch(line)] or cell.lines
        is_abstract = len(head) < len(cell.lines)
        stereotypes = [head.pop(0)] if len(head) > 1 and (
            head[0].startswith("<<") or _ENUMERATION.fullmatch(head[0])) else []
        name = head.pop(0)
        if match := re.fullmatch(r"(<<.*?>>)\s*(.+)", name):
            stereotypes, name = [match[1]], match[2]
        is_abstract = is_abstract or _ABSTRACT.search(name) is not None or _is_italic(cell, name)
        name = _ABSTRACT.sub("", name).replace('"', "'")
        members = head + rows
        if members and _ENUMERATION.fullmatch(members[0]):
            stereotypes.append(members.pop(0))
        words = {stereotype.strip("<> ").lower() for stereotype in stereotypes}
        kind = "enum" if words & {"enum", "enumeration"} else "interface" if "interface" in words \
            else "abstract class" if "abstract" in words or is_abstract else "class"
        for stereotype in stereotypes:
            if stereotype.strip("<> ").lower() not in ("enum", "enumeration", "interface", "abstract"):
                self.left_out.add("Stereotypes were left out", f"{stereotype} of {name}")
        self.names[cell.id] = name
        if kind == "enum":  # one literal a line, or several with commas
            members = [member.strip(" -+") for line in members for member in line.split(",")]
        return [f'{kind} "{name}" {{', *(f"  {member}" for member in members), "}"]

    # -- lines ----------------------------------------------------------------------------------------------------

    def links(self) -> list[str]:
        """The lines between the boxes, as PlantUML relationships."""
        written = []
        for cell in self.cells.values():
            if not cell.is_edge:
                continue
            labels = _Labels(cell, self.left_out)
            left, right = self._class_at(cell.source), self._class_at(cell.target)
            if left and right:
                written.append(self._link(cell, left, right, labels))
            elif (pair := self._pair_at(cell)) is not None:
                written.append(pair)
            else:
                self.left_out.add(_LOOSE, " ".join(filter(None, (labels.source, labels.name, labels.target)))
                                  or " and ".join(filter(None, (left, right))) or "without a text")
        return written

    def _class_at(self, cell_id: str) -> str | None:
        """The class a line ends at; it often ends at one of its rows."""
        seen = set()
        while cell_id in self.cells and cell_id not in seen:
            if cell_id in self.names:
                return self.names[cell_id]
            seen.add(cell_id)
            cell_id = self.cells[cell_id].parent
        return None

    def _pair_at(self, cell: _Cell) -> str | None:
        """An association class: a line from a class to the line between two others."""
        for end, other in ((cell.source, cell.target), (cell.target, cell.source)):
            name, line = self._class_at(end), self.cells.get(other)
            if name and line is not None and line.is_edge:
                left, right = self._class_at(line.source), self._class_at(line.target)
                if left and right:
                    return f'("{left}", "{right}") .. "{name}"'
        return None

    @staticmethod
    def _link(cell: _Cell, left: str, right: str, labels: _Labels) -> str:
        style = cell.style
        # An end without a word about its head: draw.io draws none at the source, an arrow at the target.
        heads = [style.get("startArrow", "none"), style.get("endArrow", "classic")]
        filled = [style.get("startFill") != "0", style.get("endFill") != "0"]
        marks = ["", ""]
        for side, (head, is_filled) in enumerate(zip(heads, filled)):
            if head in ("block", "blockThin") and not is_filled:
                marks[side] = ("<|", "|>")[side]
            elif head.startswith("diamond"):
                marks[side] = "*" if is_filled else "o"
            elif head in _ARROWS:
                marks[side] = ("<", ">")[side]
        if any(mark in ("*", "o") for mark in marks):  # the arrow at the other end of a whole says nothing more
            marks = [mark if mark in ("*", "o") else "" for mark in marks]
        ends = [labels.source, labels.target]
        for side, head in enumerate(heads):
            if head in _CROWS_FEET and not _COUNTS.search(ends[side]):
                ends[side] = f"{_CROWS_FEET[head]} {ends[side]}".strip()
        is_dependency = style.get("dashed") == "1" and not set(marks) & {"*", "o", "<|", "|>"}
        arrow = f'{marks[0]}{".." if is_dependency else "--"}{marks[1]}'
        parts = [f'"{left}"', f'"{ends[0]}"' if ends[0] else "", arrow, f'"{ends[1]}"' if ends[1] else "",
                 f'"{right}"', f": {labels.name}" if labels.name else ""]
        return " ".join(filter(None, parts))


class _Labels:
    """The texts at a line: at its source, at its target, and the name of the association."""

    def __init__(self, edge: _Cell, left_out: LeftOut):
        ends: tuple[list[str], list[str]] = ([], [])
        names = []
        for label in (edge, *edge.children):  # a line has a text of its own, which can stand at an end too
            text = " ".join(label.lines).replace('"', "'")
            # By the convention of this importer a word with a capital names the association, wherever it stands;
            # an N or M alone at an end is "many".
            if label.x == 0 and _MULTIPLICITY.fullmatch(text):
                left_out.add("Multiplicities in the middle of a line were left out, they are for no end", text)
            elif label.x == 0 or text[:1].isupper() and text not in ("N", "M"):
                names.append(text)
            elif text:
                ends[label.x >= 0].append(_end_label(text))
        self.source, self.target = (" ".join(sorted(texts, key=lambda text: text[:1].isalpha())) for texts in ends)
        self.name = " ".join(filter(None, names))


def _end_label(text: str) -> str:
    """``lines [0..*]`` and ``[0..*]`` as PlantUML writes them, without the brackets."""
    if match := _MULTIPLICITY.fullmatch(text):
        return match[1]
    if (match := _LABEL_WITH_MULTIPLICITY.fullmatch(text)) and _MULTIPLICITY.fullmatch(match[2].strip()):
        return f"{match[2].strip()} {match[1]}"
    return text


def _cells(graph: ET.Element) -> Iterator[_Cell]:
    # A shape with properties of its own is wrapped in an element that has its id and its text.
    wrapped = {id(element.find("mxCell")): element for element in graph.iter()
               if element.tag in ("object", "UserObject")}
    for element in graph.iter("mxCell"):
        wrapper = wrapped.get(id(element))
        geometry = element.find("mxGeometry")
        place = geometry.attrib if geometry is not None else {}
        yield _Cell(
            id=(element if wrapper is None else wrapper).get("id", ""), parent=element.get("parent", ""),
            value=(element.get("value") if wrapper is None else wrapper.get("label")) or "",
            style=_style(element.get("style", "")), is_edge=element.get("edge") == "1",
            is_vertex=element.get("vertex") == "1", source=element.get("source", ""), target=element.get("target", ""),
            x=_number(place.get("x")), y=_number(place.get("y")))


def _style(text: str) -> dict[str, str]:
    """``swimlane;fontStyle=1;`` -> its entries; a word alone, or a ``shape=``, is an entry of its name too."""
    style = {key.strip(): value for key, _, value in (part.partition("=") for part in text.split(";")) if key.strip()}
    return {**dict.fromkeys(filter(None, (style.get("shape"),)), ""), **style}


def _number(text: str | None) -> float:
    try:
        return float(text or 0)
    except ValueError:
        return 0.0


def _is_italic(cell: _Cell, name: str) -> bool:
    """UML writes the name of an abstract class in italics: a style of the shape, or of the text."""
    font = cell.style.get("fontStyle", "0")
    return font.isdigit() and int(font) & 2 != 0 or name in (
        re.sub(r"^<<.*?>>\s*", "", line) for line in cell.italic_lines)


def _shortened(text: str) -> str:
    return text if len(text) <= 60 else f"{text[:60]}..."
