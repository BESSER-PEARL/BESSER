from collections.abc import Callable
import copy
from functools import lru_cache
import logging
import os
from jinja2 import Environment

from besser.BUML.metamodel.structural import Class, DomainModel, Property
from besser.generators.association_classes import (
    LinkAssociation, class_links, link_owners, linked_rows, method_name, unused_name, with_association_class_links,
)
from besser.generators.attribute_defaults import default_source
from besser.generators.default_literals import register_default_literals
from besser.generators import GeneratorInterface
from besser.generators.generator_interface import require_valid_identifiers
from besser.generators.python_names import _rename_in_code, annotated_type_names, free_name, is_reserved_word
from besser.generators.structural_utils import is_many_valued, normalize_method_code
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import traced_environment

logger = logging.getLogger(__name__)


def with_usable_members(model: DomainModel, is_unusable: Callable[[str], bool]) -> tuple[DomainModel, dict[str, str]]:
    """``model`` with a trailing underscore on every attribute and association end whose name ``is_unusable``.

    Returns:
        ``model`` itself and ``{}`` when every name is usable; otherwise a renamed copy, and
        ``{written name: model name}`` for each renamed member.
    """
    def members(of: DomainModel) -> list[Property]:
        return ([attribute for cls in of.get_classes() for attribute in cls.attributes]
                + [end for association in of.associations for end in association.ends])

    names = {member.name for member in members(model)}
    taken = names | {method.name for cls in model.get_classes() for method in cls.methods}
    renames = {name: free_name(name, taken) for name in names if is_unusable(name)}
    if not renames:
        return model, {}
    renamed = copy.deepcopy(model)
    for member in members(renamed):
        if member.name in renames:
            member.name = renames[member.name]
    _rename_in_code(renamed, renames)
    return renamed, {written: name for name, written in renames.items()}


def _is_unusable(name: str) -> bool:
    """Whether a member cannot have this name: a keyword, or ``self``, the first parameter of every method."""
    return is_reserved_word(name) or name == "self"


def _navigable_ends(cls: Class, inherited: bool = False) -> set[Property]:
    """The association ends ``cls`` holds as properties, with those of all its parents when ``inherited``.
    The ends of an association class's links are not among them: they have code of their own."""
    ends = cls.all_association_ends() if inherited else cls.association_ends()
    return {end for end in ends if end.is_navigable and not isinstance(end.owner, LinkAssociation)}


def _may_be_left_out(attribute: Property) -> bool:
    """Whether an object can be made without a value for ``attribute``."""
    return attribute.is_optional or attribute.is_derived or default_source(attribute) is not None


def _can_be_none(attribute: Property) -> bool:
    """Whether ``attribute`` may have no value. One that holds several is an empty list then."""
    return (attribute.is_optional or attribute.is_derived) and not is_many_valued(attribute)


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
                       may_be_left_out=_may_be_left_out, can_be_none=_can_be_none,
                       constructor_names=_constructor_names, class_links=class_links, linked_rows=linked_rows,
                       link_owners=link_owners, method_name=method_name, unused_name=unused_name)
    env.tests["many_valued"] = is_many_valued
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
        model, _ = with_usable_members(self.model, _is_unusable)
        rendered = template.render(domain=with_association_class_links(model), sort_by_timestamp=sort_by_timestamp,
                                   uses_timedelta="timedelta" in annotated_type_names(self.model))
        self._write_traced("classes.py", rendered)
        logger.info("Code generated in the location: %s", self.build_generation_path(file_name="classes.py"))
