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


def _inherited_attributes(cls: Class) -> list[Property]:
    """The attributes of every ancestor of ``cls``, in the order the constructor of its parent takes them."""
    attributes, visited = [], {cls}

    def collect(child: Class) -> None:
        for parent in sorted(child.parents() - visited, key=lambda c: c.name):
            visited.add(parent)
            attributes.extend(sort_by_timestamp(parent.attributes))
            collect(parent)

    collect(cls)
    return attributes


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
                                             inherited=_inherited_attributes(class_obj),
                                             processed_associations=processed_associations,
                                             package_name=package_name)
            self._write_traced(file_name, generated_code, trace_source(class_obj, "java_template.py.j2#file"))
            logger.info("Code generated in the location: %s", self.build_generation_path(file_name=file_name))
