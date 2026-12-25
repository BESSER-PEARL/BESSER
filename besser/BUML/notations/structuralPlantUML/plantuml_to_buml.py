import re
import warnings

from antlr4 import CommonTokenStream, InputStream, ParseTreeWalker
from antlr4.error.ErrorListener import ErrorListener

from besser.BUML.metamodel.structural import DomainModel
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from .normalizer import Normalized, PlantUMLError, normalize
from .plantUML_buml_listener import BUMLGenerationListener
from .PlantUMLLexer import PlantUMLLexer
from .PlantUMLParser import PlantUMLParser

# A file with one mistake often reports many: the first ones are where to look.
_MAX_SYNTAX_ERRORS_SHOWN = 5
# The end of a line that opens a block, a comment after it included.
_OPENS_BLOCK = re.compile(r"\{\s*(?:(?:'|//).*)?$")


class _SyntaxErrors(ErrorListener):
    """Keeps the first syntax error of each line, at its place in the diagram; ANTLR would print them."""

    def __init__(self, source: Normalized):
        super().__init__()
        self.__lines = source.lines
        self.__text = source.text.split("\n")
        self.__unknown = source.unknown
        self.__found: dict[int, str] = {}

    @property
    def messages(self) -> list[str]:
        """The errors of the lines the reader does not know; the others follow from those."""
        causes = [line for line in self.__found if line in self.__unknown]
        return [self.__found[line] for line in causes or self.__found]

    @property
    def line(self) -> int:
        """The line of the diagram the first of ``messages`` is about."""
        return self.__lines[next((line for line in self.__found if line in self.__unknown), next(iter(self.__found))) - 1]

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):  # noqa: N802 (ANTLR's name)
        self.__found.setdefault(line, f"line {self.__lines[line - 1]}, column {column + 1}: "
                                      f"'{self.__text[line - 1].strip()}' is not read ({msg})")


def read_plantuml(plantUML_model_path: str) -> tuple[DomainModel, list[str]]:
    """Read a PlantUML class diagram as a B-UML model.

    Args:
        plantUML_model_path (str): The path to the file containing the PlantUML code (UTF-8).

    Returns:
        The B-UML model, and a message for each thing of the diagram that is not in it or was read as
        something else, with its line.

    Raises:
        PlantUMLError: The file is not a PlantUML class diagram BESSER reads; the message says the line.
    """
    return _read(normalize(_text_of(plantUML_model_path)))


def _text_of(path: str) -> str:
    try:
        with open(path, encoding="utf-8-sig") as file:
            return file.read()
    except UnicodeDecodeError as exc:
        raise PlantUMLError("the file is not UTF-8 text: save it with that encoding") from exc


def read_plantuml_leniently(text: str, unknown_types_as_text: bool = False) -> tuple[DomainModel, list[str]]:
    """Read what can be read of a PlantUML class diagram its user did not write, such as a language model's answer.

    A line that cannot be read is left out, with its block when it opens one (``class a.B {``).

    Args:
        text (str): The PlantUML code.
        unknown_types_as_text (bool): Keep an attribute whose type is not in the diagram, as text, with a message.
            Otherwise its line is left out.

    Returns:
        The B-UML model, and the messages of :func:`read_plantuml`, after one for each line left out.

    Raises:
        PlantUMLError: There is no diagram, or no class or enumeration is left of it.
    """
    lines = text.replace("\r\n", "\n").split("\n")
    left_out: list[tuple[int, str]] = []
    while True:
        try:
            source = normalize("\n".join(lines), pass_unknown_on=False)
            unclosed, source.unclosed = source.unclosed, None
            source.unknown_types_as_text = unknown_types_as_text
            model, messages = _read(source)
            break
        except PlantUMLError as exc:
            if exc.line is None or not lines[exc.line - 1].strip():
                raise
            start, end = exc.line - 1, _end_of_block(lines, exc.line - 1)
            lines[start:end + 1] = [""] * (end + 1 - start)
            left_out.append((exc.line, str(exc) + (f" (with its block, up to line {end + 1})" if end > start else "")))
    messages_left_out = [message for _, message in sorted(left_out)]
    if left_out and not (model.get_classes() or model.get_enumerations()):
        raise PlantUMLError(_first(messages_left_out))
    return model, ([f"left out, {message}" for message in messages_left_out] + ([str(unclosed)] if unclosed else [])
                   + messages)


def _end_of_block(lines: list[str], start: int) -> int:
    """The index of the line that closes the block the line ``start`` opens, there or with a ``{`` on the next line;
    ``start`` when it opens none."""
    following = next((index for index in range(start + 1, len(lines)) if lines[index].strip()), start)
    if not _OPENS_BLOCK.search(lines[start]) and lines[following].strip() == "{":
        return _end_of_block(lines, following)
    depth = 0
    for index in range(start, len(lines)):
        depth += bool(_OPENS_BLOCK.search(lines[index])) - lines[index].lstrip().startswith("}")
        if depth <= 0:  # below 0: the line ``start`` is a '}' itself
            return index
    return start


def _first(messages: list[str]) -> str:
    more = len(messages) - _MAX_SYNTAX_ERRORS_SHOWN
    return "; ".join(messages[:_MAX_SYNTAX_ERRORS_SHOWN]) + (f" (and {more} more)" if more > 0 else "")


def _read(source: Normalized) -> tuple[DomainModel, list[str]]:
    errors = _SyntaxErrors(source)
    lexer = PlantUMLLexer(InputStream(source.text))
    parser = PlantUMLParser(CommonTokenStream(lexer))
    for recognizer in (lexer, parser):
        recognizer.removeErrorListeners()
        recognizer.addErrorListener(errors)
    parse_tree = parser.domainModel()
    if errors.messages:
        error = PlantUMLError(_first(errors.messages))
        error.line = errors.line  # the messages say it, with the column
        raise error
    if source.unclosed:
        raise source.unclosed
    listener = BUMLGenerationListener(source)
    try:
        ParseTreeWalker().walk(listener, parse_tree)
    except ValueError as exc:  # what the metamodel refuses
        raise PlantUMLError(str(exc), listener.line) from exc
    return listener.get_buml_model(), source.warnings + listener.warnings


def plantuml_to_buml(plantUML_model_path:str, buml_file_path:str = None):
    """Transforms a PlantUML model into a B-UML model.

    What cannot be read of the diagram is left out, line by line (see :func:`read_plantuml_leniently`), and is a
    ``UserWarning`` with its line, as is what the model cannot hold. Use :func:`read_plantuml` to refuse such a diagram.

    Args:
        plantUML_model_path (str): The path to the file containing the PlantUML code.
        buml_file_path (str, optional): the path of the file produced with the base
                code to build the B-UML model (None as default).

    Returns:
        BUML_model (DomainModel): the B-UML model object.

    Raises:
        PlantUMLError: The file holds no PlantUML class diagram, or nothing of it can be read.
    """
    domain_model, messages = read_plantuml_leniently(_text_of(plantUML_model_path))
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    if buml_file_path is not None:
        domain_model_to_code(model=domain_model, file_path=buml_file_path)
    return domain_model
