import logging
import os
import re
from besser.BUML.metamodel.structural import DomainModel
from besser.generators import GeneratorInterface
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import traced_environment
from besser.utilities.template_escaping import register_escaping_filters

logger = logging.getLogger(__name__)

# What Turtle allows in a local name as it is (PN_CHARS); the characters of _NOT_FIRST may not start one.
_LETTERS = ("A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u02FF\u0370-\u037D\u037F-\u1FFF\u200C-\u200D\u2070-\u218F"
            "\u2C00-\u2FEF\u3001-\uD7FF\uF900-\uFDCF\uFDF0-\uFFFD\U00010000-\U000EFFFF")
_NOT_FIRST = "\u00B7\u0300-\u036F\u203F-\u2040.-"
_NOT_IN_LOCAL_NAME = re.compile(rf"[^{_LETTERS}0-9_{_NOT_FIRST}]|^[{_NOT_FIRST}]|\.$")
_NOT_IN_IRI = re.compile(r'[\x00-\x20<>"{}|^`\\]')


def _percent_encode(match: re.Match) -> str:
    return "".join(f"%{byte:02X}" for byte in match.group().encode("utf-8"))


def _local_name(name: str) -> str:
    """str: ``name`` as the local part of a prefixed Turtle name (``ex:<name>``)."""
    return _NOT_IN_LOCAL_NAME.sub(_percent_encode, name)


def _iri(uri: str) -> str:
    """str: ``uri`` as the inside of a Turtle ``<...>``."""
    return _NOT_IN_IRI.sub(_percent_encode, uri)


class RDFGenerator(GeneratorInterface):
    """
    RDFGenerator is a class that implements the GeneratorInterface and produces the vocabulary spec in RDF Turtle format
    for a structural model defined with B-UML.

    Args:
        model (DomainModel): An instance of the DomainModel class representing the B-UML model.
        output_dir (str, optional): The output directory where the generated code will be saved. Defaults to None.
    """

    TYPES = {
        "int": "integer",
        "str": "string",
        "float": "float",
        "bool": "boolean",
        "time": "time",
        "date": "date",
        "datetime": "dateTime",
        "timedelta": "duration",
    }

    regenerable = True

    def __init__(self, model: DomainModel, output_dir: str = None):
        super().__init__(model, output_dir)

    def generate(self):
        """
        Generates RDF vocabulary on the provided B-UML model and saves it to the specified output directory.
        If the output directory was not specified, the code generated will be stored in the <current directory>/output
        folder.

        Returns:
            None, but store the generated code as a file named vocabulary.ttl
        """
        templates_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "templates")
        env = traced_environment(templates_path, trim_blocks=True, lstrip_blocks=True)
        env.globals["sort_by_timestamp"] = sort_by_timestamp
        register_escaping_filters(env)
        env.filters.update(ttl_local=_local_name, ttl_iri=_iri)
        template = env.get_template('rdf_template.j2')
        generated_code = template.render(model=self.model, types=self.TYPES)
        self._write_traced("vocabulary.ttl", generated_code)
        logger.info("Code generated in the location: %s", self.build_generation_path(file_name="vocabulary.ttl"))
