import warnings

from antlr4 import CommonTokenStream, FileStream, ParseTreeWalker, PredictionMode
from antlr4.error.ErrorListener import ErrorListener
from besser.utilities.buml_code_builder.domain_model_builder import domain_model_to_code
from besser.BUML.metamodel.structural import DomainModel
from .PlantUMLLexer import PlantUMLLexer
from .PlantUMLParser import PlantUMLParser
from .plantUML_buml_listener import BUMLGenerationListener


class _SyntaxErrors(ErrorListener):
    """Collects the syntax errors ANTLR recovers from, as ``(line, message)``."""

    def __init__(self):
        self.errors: list[tuple[int, str]] = []

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.errors.append((line, msg))


def plantuml_to_buml(plantUML_model_path:str, buml_file_path:str = None):
    """Transforms a PlantUML model into a B-UML model.

    Args:
        plantUML_model_path (str): The path to the file containing the PlantUML code.
        buml_file_path (str, optional): the path of the file produced with the base
                code to build the B-UML model (None as default).

    Returns:
        BUML_model (DomainModel): the B-UML model object.

    Warns:
        UserWarning: names the lines that were not imported, or only in part, because the
            grammar does not support them.
    """
    source = FileStream(plantUML_model_path, encoding="utf-8-sig")
    # ANTLR's fast mode reads a valid file the same way; only an error needs the full one.
    for mode in (PredictionMode.SLL, PredictionMode.LL):
        syntax_errors = _SyntaxErrors()
        source.seek(0)
        parser = PlantUMLParser(CommonTokenStream(PlantUMLLexer(source)))
        parser._interp.predictionMode = mode
        parser.removeErrorListeners()
        parser.addErrorListener(syntax_errors)
        parse_tree = parser.domainModel()
        if not syntax_errors.errors:
            break
    listen = BUMLGenerationListener()
    walker = ParseTreeWalker()
    walker.walk(listen, parse_tree)
    skipped = sorted(syntax_errors.errors + listen.unread)
    if skipped:
        warnings.warn(
            "The PlantUML import skipped what it does not support: "
            + "; ".join(f"line {line}: {text}" for line, text in skipped),
            UserWarning, stacklevel=2,
        )
    domain_model: DomainModel = listen.get_buml_model()
    if buml_file_path is not None:
        domain_model_to_code(model=domain_model, file_path=buml_file_path)
    return domain_model
