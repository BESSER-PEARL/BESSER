from functools import lru_cache
import logging
import os

from jinja2 import Environment

from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Property
from besser.generators import GeneratorInterface
from besser.generators.association_classes import (
    class_links, linked_rows, method_name, unused_name, with_association_class_links,
)
from besser.generators.generator_interface import InvalidIdentifierError, require_valid_identifiers
from besser.generators.java_names import qualify_library_types
from besser.generators.python_classes.python_classes_generator import with_usable_members
from besser.generators.python_names import UnusableModelError
from besser.generators.spring.java_types import java_visibility, validate_java_package
from besser.generators.structural_utils import is_many_valued
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import trace_source, traced_environment

logger = logging.getLogger(__name__)

#: What the Java language specification (3.9 and 3.10) reserves. Words with a meaning in some places only
#: (``record``, ``var``) are field names like any other.
_RESERVED_WORDS = frozenset("""
    abstract assert boolean break byte case catch char class const continue default do double else enum extends final
    finally float for goto if implements import instanceof int interface long native new package private protected
    public return short static strictfp super switch synchronized this throw throws transient try void volatile while
    _ true false null
""".split())


def _is_reserved_word(name: str) -> bool:
    return name in _RESERVED_WORDS


def _require_usable_getters(model: DomainModel) -> None:
    """Refuse a member whose getter would be ``getClass()``, which every Java object has and none can replace.

    Raises:
        InvalidIdentifierError: With every such member and what to rename, one per line.
    """
    problems = [f"Attribute '{attribute.name}' of '{cls.name}' cannot be used in Java. "
                "Rename it, for example 'category'."
                for cls in sorted(model.get_classes(), key=lambda cls: cls.name)
                for attribute in sort_by_timestamp(cls.attributes) if attribute.name in ("class", "Class")]
    # An association class has a getter for both ends, navigable or not: getLinked_class() for ``class``.
    linked = {cls.association for cls in model.get_classes() if isinstance(cls, AssociationClass)}
    problems += [f"Association end '{end.name}' of '{association.name}' cannot be used in Java. "
                 "Rename it, for example 'linked_class'."
                 for association in sorted(model.associations, key=lambda association: association.name)
                 for end in sort_by_timestamp(association.ends)
                 if (end.name in ("class", "Class") and end.is_navigable)
                 or (end.name == "Class" and association in linked)]
    if problems:
        raise InvalidIdentifierError("\n".join(problems))


def _require_one_parent(model: DomainModel) -> None:
    """Refuse a class with several parents: ``extends A, B`` does not compile."""
    problems = [f"Class '{cls.name}' specializes {' and '.join(repr(parent.name) for parent in _parents(cls))}, and a "
                "Java class can only extend one of them. Keep one generalization and make the others associations."
                for cls in sorted(model.get_classes(), key=lambda cls: cls.name) if len(cls.parents()) > 1]
    if problems:
        raise UnusableModelError("\n".join(problems))


@lru_cache(maxsize=1)
def _template_environment() -> Environment:
    """Reuse compiled templates. Keep all model-specific data in render arguments."""
    templates_path = os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "templates")
    env = traced_environment(templates_path, trim_blocks=True, lstrip_blocks=True, extensions=['jinja2.ext.do'])
    env.globals.update(sort_by_timestamp=sort_by_timestamp, class_links=class_links, linked_rows=linked_rows,
                       method_name=method_name, unused_name=unused_name)
    env.filters["java_visibility"] = java_visibility
    env.tests["reserved_word"] = _is_reserved_word
    env.tests["many_valued"] = is_many_valued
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
        self.package_name = validate_java_package(package_name) if package_name else None

    def generate(self):
        require_valid_identifiers(self.model)
        _require_usable_getters(self.model)
        _require_one_parent(self.model)
        types = {type_.name for type_ in (*self.model.get_classes(), *self.model.get_enumerations())}
        # An end ``class`` that is left has no getter of that name, and gets its own from association_classes.py.
        model, model_names = with_usable_members(
            self.model, lambda name: _is_reserved_word(name) and name != "class")
        env = _template_environment()
        package_name = self.package_name

        for enum_obj in self.model.get_enumerations():
            file_name = enum_obj.name + ".java"
            template = env.get_template('java_enum_template.py.j2')
            self._write_traced(file_name, template.render(enum_obj=enum_obj, package_name=package_name),
                               trace_source(enum_obj, "java_enum_template.py.j2#file"))
            logger.info("Code generated in the location: %s", self.build_generation_path(file_name=file_name))

        processed_associations = []
        for class_obj in with_association_class_links(model).classes_sorted_by_inheritance():
            file_name = class_obj.name + ".java"
            template = env.get_template('java_template.py.j2')
            generated_code = template.render(class_obj=class_obj,
                                             members=_constructor_members([class_obj]),
                                             parent_members=_constructor_members(_parents(class_obj)),
                                             processed_associations=processed_associations,
                                             model_names=model_names,
                                             model_types=types, package_name=package_name)
            generated_code = qualify_library_types(generated_code, types)
            self._write_traced(file_name, generated_code, trace_source(class_obj, "java_template.py.j2#file"))
            logger.info("Code generated in the location: %s", self.build_generation_path(file_name=file_name))
