from functools import lru_cache
import logging
import os
from jinja2 import Environment

from besser.BUML.metamodel.structural import DomainModel
from besser.generators.default_literals import register_default_literals
from besser.generators import GeneratorInterface
from besser.generators.generator_interface import require_valid_identifiers
from besser.generators.python_names import annotated_type_names
from besser.generators.structural_utils import normalize_method_code
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import traced_environment

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _template_environment() -> Environment:
    """Reuse compiled templates. Keep all model-specific data in render arguments."""
    templates_path = os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "templates")
    env = traced_environment(templates_path)
    env.globals.update(normalize_code=normalize_method_code)
    register_default_literals(env)
    return env


class PythonGenerator(GeneratorInterface):
    """
    PythonGenerator is a class that implements the GeneratorInterface and is responsible
    for generating the Python domain model code based on the input B-UML model.

    Args:
        model (DomainModel): An instance of the DomainModel class representing the B-UML model.
        output_dir (str, optional): The output directory where the generated code will be
            saved. Defaults to None.
    """
    regenerable = True

    def __init__(self, model: DomainModel, output_dir: str = None):
        super().__init__(model, output_dir)

    def generate(self, *args):
        """
        Generates Python domain model code based on the provided B-UML model and saves it to
        the specified output directory.
        If the output directory was not specified, the code generated will be stored in the
        <current directory>/output folder.

        Returns:
            None, but store the generated code as a file named classes.py
        """
        require_valid_identifiers(self.model)
        env = _template_environment()
        template = env.get_template('python_classes_template.py.j2')
        rendered = template.render(domain=self.model, sort_by_timestamp=sort_by_timestamp,
                                   uses_timedelta="timedelta" in annotated_type_names(self.model))
        self._write_traced("classes.py", rendered)
        logger.info("Code generated in the location: %s", self.build_generation_path(file_name="classes.py"))
