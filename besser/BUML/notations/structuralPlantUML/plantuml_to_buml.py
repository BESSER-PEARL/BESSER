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
    try:
        with open(plantUML_model_path, encoding="utf-8-sig") as file:
            text = file.read()
    except UnicodeDecodeError as exc:
        raise PlantUMLError("the file is not UTF-8 text: save it with that encoding") from exc
    source = normalize(text)
    errors = _SyntaxErrors(source)
    lexer = PlantUMLLexer(InputStream(source.text))
    parser = PlantUMLParser(CommonTokenStream(lexer))
    for recognizer in (lexer, parser):
        recognizer.removeErrorListeners()
        recognizer.addErrorListener(errors)
    parse_tree = parser.domainModel()
    if errors.messages:
        more = len(errors.messages) - _MAX_SYNTAX_ERRORS_SHOWN
        raise PlantUMLError("; ".join(errors.messages[:_MAX_SYNTAX_ERRORS_SHOWN])
                            + (f" (and {more} more)" if more > 0 else ""))
    if source.unclosed:
        raise source.unclosed
    listener = BUMLGenerationListener(source)
    try:
        ParseTreeWalker().walk(listener, parse_tree)
    except ValueError as exc:  # what the metamodel refuses
        raise PlantUMLError(f"line {listener.line}: {exc}") from exc
    return listener.get_buml_model(), source.warnings + listener.warnings


def plantuml_to_buml(plantUML_model_path:str, buml_file_path:str = None):
    """Transforms a PlantUML model into a B-UML model.

    What the model cannot hold of the diagram is a ``UserWarning``.

    Args:
        plantUML_model_path (str): The path to the file containing the PlantUML code.
        buml_file_path (str, optional): the path of the file produced with the base
                code to build the B-UML model (None as default).

    Returns:
        BUML_model (DomainModel): the B-UML model object.

    Raises:
        PlantUMLError: The file is not a PlantUML class diagram BESSER reads; the message says the line.
    """
    domain_model, messages = read_plantuml(plantUML_model_path)
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    if buml_file_path is not None:
        domain_model_to_code(model=domain_model, file_path=buml_file_path)
    return domain_model
