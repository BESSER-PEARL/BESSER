import logging
import os
from collections.abc import Callable
from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Property, UNLIMITED_MAX_MULTIPLICITY
from besser.generators.association_classes import with_association_class_links
from besser.generators.default_literals import register_default_literals
from besser.generators import GeneratorInterface
from besser.generators.generator_interface import require_valid_identifiers
from besser.generators.pk_types import pk_python_types
from besser.generators.python_names import (
    attribute_type_names, python_safe_model, with_own_members_in_links,
)
from besser.generators.structural_utils import (
    ascii_identifier,
    end_key,
    get_demanded_ends,
    get_foreign_keys,
    is_many_valued,
    is_server_owned_attribute,
    is_shadowed_by_association_end,
)
from besser.generators.pydantic_classes.ocl_utils import (
    COMPUTED_AT_COMMIT_TEMPLATE, ENFORCED_AT_COMMIT_TEMPLATE, ENFORCED_BY_UNIQUE_COLUMN_TEMPLATE, build_constraints_map,
    format_enforced_at_commit_comment, rule_attributes, skip_rules_on_server_owned_attributes,
)
from besser.generators.template_names import TemplateNames
from besser.utilities.utils import sort_by_timestamp
from besser.utilities.generation_trace import traced_environment

logger = logging.getLogger(__name__)

_TEMPORAL_TYPES = ("date", "datetime", "time", "timedelta")


def _list_bounds(attribute: Property) -> str:
    """The arguments of ``Field`` that hold an attribute of several values to its multiplicity."""
    least, most = attribute.multiplicity.min, attribute.multiplicity.max
    return ", ".join([*([f"min_length={least}"] if least else []),
                      *([f"max_length={most}"] if most < UNLIMITED_MAX_MULTIPLICITY else [])])


def _bounded_ends(cls: Class, least_too: Callable[[Property], bool], most_too: bool = True) -> list[tuple[str, int, int | None]]:
    """The lists of linked records of ``cls`` that its association ends limit, as ``(name, least, most)``. ``most`` is
    None without a limit. ``least`` counts only for an end that passes ``least_too``, ``most`` with ``most_too``."""
    ends = []
    for end in sorted(cls.association_ends(), key=lambda end: end.name):
        least = end.multiplicity.min if least_too(end) else 0
        most = end.multiplicity.max if most_too and end.multiplicity.max < UNLIMITED_MAX_MULTIPLICITY else None
        if end.multiplicity.max > 1 and (least or most):
            ends.append((end.name, least, most))
    return ends


class PydanticGenerator(GeneratorInterface):
    """
    PydanticGenerator is a class that implements the GeneratorInterface and is responsible for generating
    the Python domain model code based on the input B-UML model.

    Args:
        model (DomainModel): An instance of the DomainModel class representing the B-UML model.
        backend (bool, optional): A boolean flag indicating whether the generator should generate code for a backend API.
        nested_creations (bool, optional): This parameter determines how entities are linked in the API request.
                                            If set to True, both nested creations and linking by the ID of the entity
                                            are enabled. If set to False, only the ID of the linked entity will be used.
                                            The default value is False.
        output_dir (str, optional): The output directory where the generated code will be saved. Defaults to None.

    Attributes:
        traced_files (dict[str, FileTrace]): After ``generate()``, ``pydantic_classes.py`` with the lines rendered
            from each class and enumeration that has an ``id``.
    """
    regenerable = True

    def __init__(self, model: DomainModel, backend: bool = False, nested_creations: bool = False, output_dir: str = None,
                 rules_checked_at_commit: bool = False):
        super().__init__(model, output_dir)
        self.backend = backend
        # Set by BackendGenerator, whose database.py checks the rules collect_invariants translates.
        self.rules_checked_at_commit = rules_checked_at_commit
        self.nested_creations = nested_creations

    def _note_rules_checked_at_commit(self, constraints_map: dict) -> None:
        """Replace the TODO of each skipped rule the backend's database.py checks before a commit,
        or a unique column of its tables enforces."""
        # Imported here: the backend package imports this generator.
        from besser.generators.backend.ocl_invariants import collect_computed, collect_invariants
        from besser.generators.sql_alchemy import SQLAlchemyGenerator
        checked = {inv["name"] for inv in collect_invariants(self.domain_model)}
        computed = {rule["name"] for rule in collect_computed(self.domain_model)}
        unique = {constraint.name for constraint, _ in SQLAlchemyGenerator(self.domain_model).get_unique_invariants()}
        for entries in constraints_map.values():
            for entry in entries:
                name = entry.get("constraint_name")
                if name in computed:
                    entry["comment_lines"] = format_enforced_at_commit_comment(
                        name, " ".join(entry["constraint"].expression.split()), COMPUTED_AT_COMMIT_TEMPLATE)
                elif entry.get("skipped") and not entry.get("server_owned") and name in checked | unique:
                    entry["comment_lines"] = format_enforced_at_commit_comment(
                        name, " ".join(entry["constraint"].expression.split()),
                        ENFORCED_BY_UNIQUE_COLUMN_TEMPLATE if name in unique else ENFORCED_AT_COMMIT_TEMPLATE)

    @property
    def domain_model(self) -> DomainModel:
        """DomainModel: The model being generated. It is ``model``, not a copy of it, so that the model
        a run uses (without the "..." placeholders) is the one the generator reads."""
        return self.model

    @domain_model.setter
    def domain_model(self, model: DomainModel):
        self.model = model

    def generate(self):
        """
        Generates Python domain model code based on the provided B-UML model and saves it to the specified output directory.
        If the output directory was not specified, the code generated will be stored in the <current directory>/output
        folder.

        Returns:
            None, but store the generated code as a file named pydantic_classes.py
        """
        require_valid_identifiers(self.model)
        model = self.model
        self.model, model_names = python_safe_model(with_own_members_in_links(model) if self.backend else model)
        if not self.backend:  # the schemas of a backend carry the links as ids and <AssocClass>LinkCreate
            self.model = with_association_class_links(self.model, keep_direct=True)
        try:
            self._render(model_names)
        finally:
            self.model = model

    def _render(self, model_names: dict[str, str]) -> None:
        """Write ``pydantic_classes.py``; ``model_names`` has the JSON key of each field with another name."""
        templates_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "templates")
        env = traced_environment(
            templates_path,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
            extensions=['jinja2.ext.do'],
        )
        env.filters["ascii_identifier"] = ascii_identifier
        env.globals["list_bounds"] = _list_bounds
        env.tests["many_valued"] = is_many_valued
        env.globals["is_server_owned_attribute"] = is_server_owned_attribute
        env.globals["is_shadowed_by_association_end"] = is_shadowed_by_association_end
        demanded = get_demanded_ends(self.domain_model)
        env.tests["demanded"] = lambda end: end_key(end) in demanded
        # The router of a backend counts the least, with the links the record has already. Of two classes that need
        # each other one has to be made first. Its database.py counts the most, from both sides of a link.
        env.globals["bounded_ends"] = lambda cls: _bounded_ends(
            cls, lambda end: not self.backend and end.opposite_end() and end.opposite_end().multiplicity.min == 0,
            most_too=not self.rules_checked_at_commit)
        register_default_literals(env)
        # Use DomainModel's built-in method to sort classes by inheritance (parents before children)
        sorted_classes = self.domain_model.classes_sorted_by_inheritance()

        # In a backend the classes are written <Class>Create, so only the enumerations can take a template's name.
        types = [*self.domain_model.get_enumerations(), *(() if self.backend else sorted_classes)]
        names = TemplateNames(env, {type_.name for type_ in types} - {"id"})
        template = env.get_template('pydantic_classes_template.py.j2')

        # Build constraints map for OCL validation. The Pydantic template can
        # render model-level validators and leave a NOTE comment for the
        # constraints it cannot enforce, so it asks for both.
        constraints_map = build_constraints_map(
            self.domain_model, include_model_level=True, include_skipped=True, from_tree=not self.rules_checked_at_commit
        )
        if self.backend:
            skip_rules_on_server_owned_attributes(constraints_map, self.domain_model)
        if self.rules_checked_at_commit:
            self._note_rules_checked_at_commit(constraints_map)

        class_names = {cls.name for cls in sorted_classes}

        # Associations that carry an association class exchange their links as
        # <AssocClass>LinkCreate payloads (target id + association attributes),
        # mirroring the shapes the REST API generator consumes.
        assoc_by_association = {}
        assoc_link_meta = []
        assoc_end_fields = {}
        pk_types = pk_python_types(self.domain_model)
        for cls in sorted_classes:
            if not isinstance(cls, AssociationClass):
                continue
            link_class = f"{cls.name}LinkCreate"
            assoc_by_association[cls.association.name] = link_class
            target_types = sorted({
                pk_types.get(end.type.name, "int") for end in cls.association.ends
            })
            link_attributes = [attr for attr in sort_by_timestamp(cls.attributes) if not is_server_owned_attribute(attr)]
            # A rule that reads an end is left to <AssocClass>Create: a link payload has a target, not the two ends.
            carried = {attr.name for attr in link_attributes}
            link_rules = [rule for rule in constraints_map.get(cls.name, ())
                          if rule_attributes(rule) and rule_attributes(rule) <= carried]
            assoc_link_meta.append({
                "link_class": link_class,
                "target_type": (target_types[0] if len(target_types) == 1
                                else "Union[" + ", ".join(target_types) + "]"),
                "owner": cls.name,
                "attributes": link_attributes,
                "rules": link_rules,
            })
            assoc_end_fields[cls.name] = [
                {"name": end.name, "type_name": end.type.name}
                for end in sorted(cls.association.ends, key=lambda e: e.name)
            ]

        rendered = template.render(
            domain=self.domain_model,
            sorted_classes=sorted_classes,
            backend=self.backend,
            nested_creations=self.nested_creations,
            constraints_map=constraints_map,
            fkeys=get_foreign_keys(self.domain_model),
            class_names=class_names,
            pk_types=pk_types,
            assoc_by_association=assoc_by_association,
            assoc_link_meta=assoc_link_meta,
            assoc_end_fields=assoc_end_fields,
            sort_by_timestamp=sort_by_timestamp,
            model_names=model_names,
            temporal_types=_TEMPORAL_TYPES,
            uses_temporal_default=any(attribute.default_value is not None and attribute.type.name in _TEMPORAL_TYPES
                                      for cls in sorted_classes for attribute in cls.attributes),
            uses_timedelta="timedelta" in attribute_type_names(self.domain_model),
        )
        # The files of a backend take every name with "import *", so that one keeps them all.
        write = self._write_traced if self.backend else self._write_python
        write("pydantic_classes.py", names.resolve(rendered))
        logger.info("Code generated in the location: %s", self.build_generation_path(file_name="pydantic_classes.py"))
