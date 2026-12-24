from functools import lru_cache
import logging
import os

from jinja2 import Environment

from besser.BUML.metamodel.structural import Class, DomainModel, Property
from besser.generators import GeneratorInterface
from besser.generators.association_classes import (
    class_links, linked_rows, method_name, unused_name, with_association_class_links,
)
from besser.generators.generator_interface import require_valid_identifiers
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import trace_source, traced_environment

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _template_environment() -> Environment:
    """Reuse compiled templates. Keep all model-specific data in render arguments."""
    templates_path = os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "templates")
    env = traced_environment(templates_path, trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.do'])
    env.globals.update(sort_by_timestamp=sort_by_timestamp, class_links=class_links, linked_rows=linked_rows,
                       method_name=method_name, unused_name=unused_name)
    return env


def _constructor_members(classes: list[Class]) -> tuple[list[Property], list[Property]]:
    """The attributes and the ends of association classes that the constructor of a class takes, given ``[cls]``:
    its own and then those of its parents. Given the parents, what ``super(...)`` passes, so in the order the
    parent's constructor takes them."""
    lineage = []

    def collect(cls: Class) -> None:
        if cls not in lineage:
            lineage.append(cls)
            for parent in _parents(cls):
                collect(parent)

    for cls in classes:
        collect(cls)
    return ([attribute for cls in lineage for attribute in sort_by_timestamp(cls.attributes)],
            [link.role for cls in lineage for link in class_links(cls)])


def _parents(cls: Class) -> list[Class]:
    return sorted(cls.parents(), key=lambda parent: parent.name)


class JavaGenerator(GeneratorInterface):

    regenerable = True

    def __init__(self, model: DomainModel, output_dir: str = None, package_name: str = None):
        super().__init__(model, output_dir)
        self.package_name = package_name

    def generate(self):
        require_valid_identifiers(self.model)
        env = _template_environment()
        package_name = self.package_name

        for enum_obj in self.model.get_enumerations():
            file_name = enum_obj.name + ".java"
            template = env.get_template('java_enum_template.py.j2')
            self._write_traced(file_name, template.render(enum_obj=enum_obj, package_name=package_name),
                               trace_source(enum_obj, "java_enum_template.py.j2#file"))
            logger.info("Code generated in the location: %s", self.build_generation_path(file_name=file_name))

        processed_associations = []
        for class_obj in with_association_class_links(self.model).classes_sorted_by_inheritance():
            file_name = class_obj.name + ".java"
            template = env.get_template('java_template.py.j2')
            generated_code = template.render(class_obj=class_obj,
                                             members=_constructor_members([class_obj]),
                                             parent_members=_constructor_members(_parents(class_obj)),
                                             processed_associations=processed_associations,
                                             package_name=package_name)
            self._write_traced(file_name, generated_code, trace_source(class_obj, "java_template.py.j2#file"))
            logger.info("Code generated in the location: %s", self.build_generation_path(file_name=file_name))
