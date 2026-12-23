from functools import lru_cache
import logging
import os
from jinja2 import Environment

from besser.BUML.metamodel.structural import Class, DomainModel, Property
from besser.generators.association_classes import (
    LinkAssociation, class_links, link_owners, linked_rows, method_name, unused_name, with_association_class_links,
)
from besser.generators.default_literals import register_default_literals
from besser.generators import GeneratorInterface
from besser.generators.generator_interface import require_valid_identifiers
from besser.generators.python_names import annotated_type_names
from besser.generators.structural_utils import normalize_method_code
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import traced_environment

logger = logging.getLogger(__name__)


def _navigable_ends(cls: Class, inherited: bool = False) -> set[Property]:
    """The association ends ``cls`` holds as properties, with those of all its parents when ``inherited``.
    The ends of an association class's links are not among them: they have code of their own."""
    ends = cls.all_association_ends() if inherited else cls.association_ends()
    return {end for end in ends if end.is_navigable and not isinstance(end.owner, LinkAssociation)}


def _constructor_names(cls: Class) -> list[str]:
    """The names of the parameters of the constructor of ``cls``, passed to it by keyword."""
    linked = {link.role for link in class_links(cls, inherited=True)}
    return [member.name for members in (cls.all_attributes(), linked, _navigable_ends(cls, inherited=True))
            for member in sort_by_timestamp(members)]


@lru_cache(maxsize=1)
def _template_environment() -> Environment:
    """Reuse compiled templates. Keep all model-specific data in render arguments."""
    templates_path = os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "templates")
    env = traced_environment(templates_path)
    env.globals.update(normalize_code=normalize_method_code, navigable_ends=_navigable_ends,
                       constructor_names=_constructor_names, class_links=class_links, linked_rows=linked_rows,
                       link_owners=link_owners, method_name=method_name, unused_name=unused_name)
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
        rendered = template.render(domain=with_association_class_links(self.model), sort_by_timestamp=sort_by_timestamp,
                                   uses_timedelta="timedelta" in annotated_type_names(self.model))
        self._write_traced("classes.py", rendered)
        logger.info("Code generated in the location: %s", self.build_generation_path(file_name="classes.py"))
