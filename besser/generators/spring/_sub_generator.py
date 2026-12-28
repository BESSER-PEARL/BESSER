"""Internal base class shared by the Spring sub-generators.

The entity, repository, service, controller and HTTP writers are *not* stand-alone
generators: they are never registered in ``SUPPORTED_GENERATORS`` and they only
make sense inside the directory layout that
:class:`~besser.generators.spring.spring_backend_generator.SpringBackendGenerator`
lays out. They therefore deliberately do not implement ``GeneratorInterface`` —
they are plain helpers composed by the public generator, in the same way
``WebAppGenerator`` composes its own writers.
"""

from functools import cached_property, lru_cache
import logging
import os
from pathlib import Path

from jinja2 import Environment

from besser.BUML.metamodel.structural import (
    Class,
    DateTimeType,
    DateType,
    DomainModel,
    Enumeration,
    Property,
    TimeType,
)
from besser.generators.association_classes import LinkAssociation
from besser.generators.java_names import qualify_library_types
from besser.generators.structural_utils import get_deferred_fk_associations, get_foreign_keys
from besser.utilities.generation_trace import (
    FileTrace, TraceSource, extract_trace_regions, traced_environment,
)
from besser.generators.spring.java_types import (
    finder_needs_query,
    is_many,
    java_type_for,
    java_type_import,
    to_java_accessor_suffix,
    to_java_class_name,
    to_java_field_name,
)

logger = logging.getLogger(__name__)

TEMPLATES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")

#: B-UML types that get an extra ``findAllBy<Attribute>Between`` range finder.
RANGE_FINDER_TYPES = (DateType.name, DateTimeType.name, TimeType.name)


@lru_cache(maxsize=2)
def build_environment(**options) -> Environment:
    """Share the default and whitespace-trimming environments across renders.

    Callers must pass per-run values to render(), never to environment globals.
    """
    return traced_environment(TEMPLATES_PATH, **options)


class SpringSubGenerator:
    """Common plumbing for the Spring sub-generators (internal helper)."""

    def __init__(self, model: DomainModel, output_dir: str | Path):
        self.model: DomainModel = model
        self.output_dir: Path = Path(output_dir)
        #: What each file written so far was rendered from, by path relative to ``output_dir``.
        self.traced_files: dict[str, FileTrace] = {}
        #: What the generated code leaves out of the model, one message each (logged as well).
        self.warnings: list[str] = []
        self.enumerations: set[Enumeration] = model.get_enumerations()
        self.classes: list[Class] = model.classes_sorted_by_inheritance()
        # Names of every user-defined type, used to tell a class/enum reference
        # apart from a primitive type when mapping to Java.
        self.model_type_names: set[str] = (
            {cls.name for cls in self.classes} | {enum.name for enum in self.enumerations}
        )

    def warn(self, message: str) -> None:
        """Log ``message`` at warning level and keep it for the project's ``GENERATION_WARNINGS.md``."""
        logger.warning(message)
        self.warnings.append(message)

    def concrete_classes(self) -> list[Class]:
        """list[Class]: The non-abstract classes, in a deterministic order."""
        return [cls for cls in self.classes if not cls.is_abstract]

    @cached_property
    def required_ends(self) -> frozenset[Property]:
        """The ends a record cannot be saved without: the column of the foreign key is ``NOT NULL``.

        One end of a circle of classes that require each other stays optional, as nobody could save a first record,
        and so does an end of a subclass that shares the table of its parent, where other records have no value.
        """
        foreign_keys, deferred = get_foreign_keys(self.model), get_deferred_fk_associations(self.model)
        required = set()
        for association in self.model.associations:
            if (association.name not in foreign_keys or association.name in deferred
                    or isinstance(association, LinkAssociation)):
                continue
            role = foreign_keys[association.name][1]
            end, holder = sorted(association.ends, key=lambda end: end.name != role)
            if (end.is_navigable and end.multiplicity.min > 0
                    and all(parent.is_abstract for parent in holder.type.all_parents())):
                required.add(end)
        return frozenset(required)

    def derived_finder_methods(self, cls: Class, entity_package_name: str,
                               imports: set[str]) -> list[dict]:
        """Build the ``findAllBy<Attribute>`` query methods derived from a class.

        The repository interface, the service interface and the service
        implementation all render the very same list, so that the delegation in
        the implementation always matches the repository signature. ``imports``
        is extended in place with whatever the signatures need. ``query`` is the
        JPQL of a method whose name Spring Data does not read as the attribute.
        """
        class_name = to_java_class_name(cls.name)
        methods: list[dict] = []

        for attr in sorted(cls.attributes, key=lambda a: a.name):
            if is_many(attr.multiplicity) or attr.is_id:
                continue

            parameter_type = java_type_for(attr.type, self.model_type_names)
            if attr.type.name in self.model_type_names:
                imports.add(f"{entity_package_name}.{parameter_type}")
            type_import = java_type_import(parameter_type)
            if type_import:
                imports.add(type_import)

            finder_suffix = to_java_accessor_suffix(attr.name)
            field = to_java_field_name(attr.name)
            ranged = attr.type.name in RANGE_FINDER_TYPES
            # Quoted, as a class can be called From and an attribute Null.
            query = (f"select e from `#{{#entityName}}` e where e.`{field}`"
                     if finder_needs_query(attr.name, ranged) else None)

            if ranged:
                methods.append({
                    "return_value": f"ArrayList<{class_name}>",
                    "name": f"findAllBy{finder_suffix}Between",
                    "parameter": f"{parameter_type} start, {parameter_type} end",
                    "query": query and f"{query} between ?1 and ?2",
                    "element": attr,
                })

            methods.append({
                "return_value": f"ArrayList<{class_name}>",
                "name": f"findAllBy{finder_suffix}",
                "parameter": f"{parameter_type} {field}",
                "query": query and f"{query} = ?1",
                "element": attr,
            })

        if methods:
            imports.add("java.util.ArrayList")

        return sorted(methods, key=lambda method: method["name"])

    def write(self, relative_path: str | Path, content: str, *sources: TraceSource | None) -> str:
        """str: Write ``content`` under the output directory, creating parents.

        ``content`` is a template render: its trace markers are removed and the regions they delimit
        are recorded in ``traced_files`` (with ``sources``, the elements the whole file is generated from).
        """
        content = qualify_library_types(content, set(map(to_java_class_name, self.model_type_names)),
                                        getattr(self, "entity_package_name", None))
        code, regions = extract_trace_regions(content)
        file_path = self.output_dir / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n" keeps the generated Java byte-identical across platforms.
        with open(file_path, mode="w", encoding="utf-8", newline="\n") as file:
            file.write(code)
        self.traced_files[Path(relative_path).as_posix()] = FileTrace(
            tuple(regions), tuple(source for source in sources if source is not None))
        return str(file_path)
