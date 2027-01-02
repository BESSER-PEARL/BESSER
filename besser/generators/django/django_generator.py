"""
This module generates Django code using Jinja2 templates based on BUML models.
"""
import copy
import importlib.util
import keyword
import logging
import os
import re
import subprocess
import sys
from besser.BUML.metamodel.gui import GUIModel, Module, Button, DataList, DataSourceElement
from besser.BUML.metamodel.gui.dashboard import login_components
from besser.BUML.metamodel.structural import (
    AssociationClass, Class, Constraint, DomainModel, Enumeration, Method, PrimitiveDataType, Property,
    UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators.association_classes import (
    _member_names, class_links, linked_rows, unused_name, with_association_class_links,
)
from besser.generators.attribute_defaults import TEMPORAL_TYPES, has_default, temporal_default
from besser.generators.default_literals import enum_member, register_default_literals
from besser.generators import GeneratorInterface
from besser.generators.generator_interface import require_valid_identifiers
from besser.generators.pydantic_classes.ocl_utils import build_constraints_map, rule_attributes
from besser.generators.python_names import _rename_in_code, free_name, is_reserved_word
from besser.generators.regeneration import name_on_disk, overwrite_output
from besser.generators.sql_alchemy.ocl_check_constraints import constraint_name, get_unique_invariants
from besser.generators.structural_utils import external_id_key, is_many_valued, normalize_method_code
from besser.utilities import sort_by_timestamp
from besser.utilities.generation_trace import traced_environment, trace_source
from besser.utilities.subprocess_env import safe_subprocess_env

logger = logging.getLogger(__name__)

##############################
#    Django Generator
##############################
# One plain literal, as startproject writes it (in double quotes when black is on PATH, as startproject
# then formats its files): the record is a file, so it must not supply code.
_SECRET_KEY_LINE = re.compile(rb"""^SECRET_KEY = (?:'[^'\\\r\n]*'|"[^"\\\r\n]*")(?=\r?$)""", re.MULTILINE)
_RECORDED_SECRET_KEY = b"SECRET_KEY = 'not-in-the-record'"

#: The Django field of each B-UML primitive type.
_FIELD_CLASSES = {
    "str": "CharField", "int": "IntegerField", "float": "FloatField", "bool": "BooleanField", "date": "DateField",
    "datetime": "DateTimeField", "time": "TimeField", "timedelta": "DurationField", "any": "JSONField",
}

#: Attributes that say what a record is, best first: ``__str__`` returns one of them.
_LABEL_NAMES = ("name", "title", "label", "email")


def _check_names(project_name: str, app_name: str) -> None:
    """Refuse names Django cannot create a project and an app from.

    Raises:
        ValueError: Saying which name to change.
    """
    for kind, name in (("project", project_name), ("app", app_name)):
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f"The Django {kind} cannot be named {name!r}. Use letters, digits and underscores, "
                             "start with a letter, and avoid the words Python reserves, for example 'class'.")
    if project_name == app_name:
        raise ValueError(f"The Django project and its app cannot both be named {app_name!r}.")


def _is_model_member(name: str) -> bool:
    """Whether every Django model has a member of this name, such as ``save``, ``check`` or ``pk``."""
    from django.db import models  # Django is an extra; it is there when this generator runs

    return hasattr(models.Model, name)


def _field_renames(model: DomainModel) -> dict[str, str]:
    """``{"from": "from_field"}`` for the attributes and association ends with a name that Python or Django keeps for
    itself, or that Django forbids: it ends with an underscore, or has two in a row. An end is ``linked_from``, as
    in ``with_association_class_links``; one name has one new name, because the code of the model uses it as well."""
    attributes = {attribute.name for cls in model.get_classes() for attribute in cls.attributes}
    ends = {end.name for association in model.associations for end in association.ends}
    taken = attributes | ends | {method.name for cls in model.get_classes() for method in cls.methods}
    renames = {}
    for name in sorted(attributes | ends):
        if not (is_reserved_word(name) or name == "objects" or name.endswith("_") or "__" in name
                or _is_model_member(name)):
            continue
        base = re.sub("_+", "_", name).strip("_")
        field = first = f"{base}_field" if name in attributes else f"linked_{base}"
        number = 2
        while field in taken:
            field, number = f"{first}_{number}", number + 1
        renames[name] = field
        taken.add(field)
    return renames


def _literal_member(literal: str, enumeration: Enumeration) -> str:
    """The name of ``literal`` in its ``TextChoices`` class: ``values_`` for one that Python or Django uses there. The
    stored value is the literal."""
    from django.db import models

    if is_reserved_word(literal) or hasattr(type(models.TextChoices), literal):
        return free_name(literal, {other.name for other in enumeration.literals})
    return literal


def _enum_default(attribute: Property, *, owner: str = "") -> str:
    enumeration = attribute.type
    member = enum_member(attribute.default_value, enumeration.name, members=enumeration.literals, owner=owner)
    return f"{enumeration.name}.{_literal_member(member, enumeration)}"


def _is_only_reverse(end: Property) -> bool:
    """Whether ``end`` belongs to an association of a class with itself and gets no field: the class has both ends, so
    the other one is the field and this one its ``related_name``. The field is the end with one object, else the end of
    the whole, whose parts are deleted with it, else the one that demands more, else the first by name."""
    ends = end.owner.ends
    if any(other.type is not end.type for other in ends):
        return False
    return end is not min(ends, key=lambda other: (other.multiplicity.max > 1, not other.is_composite,
                                                   -other.multiplicity.min, other.name))


def _meets(cls: Class, has_same_name) -> bool:
    """Whether a class extends ``cls`` together with a class whose key ``has_same_name``. Django gives a class the
    fields of all its ancestors and refuses two of one name. Only these keys get another name, because a key that is
    renamed cuts the records of an existing database from their links."""
    return any(has_same_name(other) for child in cls.all_specializations()
               for other in (child, *child.all_parents()) if other is not cls)


def _has_id(cls: Class) -> bool:
    """Whether the key of ``cls`` is called ``id``: the one that Django adds, or an identifier of that name."""
    keys = [attribute.name for attribute in cls.attributes if attribute.is_id]
    return "id" in keys if keys else not cls.parents()


def _own_key(cls: Class) -> str | None:
    """The name of the key that the model of ``cls`` writes itself instead of Django's ``id``."""
    if cls.parents() or any(attribute.is_id for attribute in cls.attributes) or not _meets(cls, _has_id):
        return None
    return unused_name(f"{cls.name.lower()}_id", _member_names(cls))


def _parent_links(cls: Class) -> list[tuple[str, Class, bool]]:
    """The links to its parents that the model of ``cls`` writes itself: the name, the parent, and whether the parent
    has its reverse.

    Django adds the link, and gives the parent the lower-case name of ``cls`` as an attribute (``person.student``). It
    refuses the model when a member of the parent, or of a class that extends it, has that name, or every model has.
    """
    links = []
    for parent in sorted(cls.parents(), key=lambda parent: parent.name):
        members = _member_names(parent)
        shared = _meets(cls, lambda other, parent=parent: parent in other.parents())
        has_reverse = cls.name.lower() not in members and not _is_model_member(cls.name.lower())
        if shared or not has_reverse:
            prefix = f"{cls.name.lower()}_" if shared else ""
            links.append((unused_name(f"{prefix}{parent.name.lower()}_ptr", members), parent, has_reverse))
    return links


def _label_attribute(cls: Class) -> str | None:
    """The attribute ``__str__`` returns when ``cls`` has no external id: a well-known one, own or inherited, else the
    first of its own."""
    attributes = [attribute for attribute in sort_by_timestamp(cls.all_attributes())
                  if isinstance(attribute.type, PrimitiveDataType) and not is_many_valued(attribute)]
    known = [attribute for name in _LABEL_NAMES for attribute in attributes if attribute.name.lower() == name]
    own = [attribute for attribute in attributes if attribute in cls.attributes]
    return next((attribute.name for attribute in known + own), None)


def _field_class(attribute: Property) -> str:
    """The class of the model field that stores ``attribute``, as models.py names it.

    Raises:
        ValueError: The attribute's type is a class: a model field cannot hold one.
    """
    if isinstance(attribute.type, Enumeration):
        return "models.CharField"
    if attribute.precision is not None:
        return "_DecimalField"
    if attribute.type.name not in _FIELD_CLASSES:
        raise ValueError(f"Attribute '{attribute.owner.name}.{attribute.name}' has type '{attribute.type.name}', "
                         "which no Django field stores: draw an association to that class instead.")
    return f"models.{_FIELD_CLASSES[attribute.type.name]}"


def _temporal_literal(raw, type_name: str, *, owner: str = "") -> str:
    """The default of a date, time or duration as a Python expression, with ``datetime`` imported as ``_datetime``:
    a field of the model may be called ``datetime``."""
    return repr(temporal_default(raw, type_name, owner=owner)).replace("datetime.", "_datetime.")


def _needs_arguments(method: Method) -> bool:
    """Whether ``method`` cannot be called without a value: an admin action has none to give."""
    return any(parameter.default_value is None for parameter in method.parameters)


def _signature_types(model: DomainModel) -> list[str]:
    """The names of ``datetime`` types that the parameters and results of the methods use."""
    methods = [method for cls in model.get_classes() for method in cls.methods]
    types = [method.type for method in methods] + [param.type for method in methods for param in method.parameters]
    return sorted(TEMPORAL_TYPES & {type_.name for type_ in types if type_ is not None})


def _has_field_default(attribute: Property) -> bool:
    """Whether the field of ``attribute`` gets its default: a field holds one value, so it cannot take the default
    of an attribute with several."""
    return has_default(attribute) and attribute.multiplicity.max <= 1


def _list_default_name(attribute: Property) -> str:
    """The function that returns the default of an attribute of several values: Django takes no list as one."""
    return f"_{attribute.owner.name}_{attribute.name}_default".lower()


def _has_temporal_default(model: DomainModel) -> bool:
    return any(attribute.type.name in TEMPORAL_TYPES and has_default(attribute)
               for cls in model.get_classes() for attribute in cls.attributes)


def _rules_of(model: DomainModel, enforced: set[Constraint]) -> dict[str, list[dict]]:
    """Class name -> its OCL rules, for ``models.py.j2``: those ``clean()`` checks, then a notice for each of the
    others, except the ``enforced`` ones."""
    rules = build_constraints_map(model, include_model_level=True, include_skipped=True, text_enumerations=True,
                                  from_tree=True)
    found = {}
    for cls in model.get_classes():
        attributes = {attribute.name for attribute in cls.all_attributes()}
        checked, notices = [], []
        for rule in rules.get(cls.name, []):
            name = rule["constraint_name"]
            if not (rule.get("skipped") or rule.get("rejected")) and rule_attributes(rule) <= attributes:
                checked.append(rule)
            elif rule.get("constraint") not in enforced:
                expression = rule["expression"] if rule.get("rejected") else rule["constraint"].expression
                reason = rule.get("reason", "it needs more than a comparison of the fields of one record")
                logger.warning("The OCL constraint '%s' of %s is not checked by the Django project: %s.",
                               name, cls.name, reason)
                text = (f"TODO: the OCL constraint '{name}' is NOT checked in this project.\nOCL: {expression}\n"
                        f"Reason: {reason}\nFix: check it in clean() of this class.")
                notices.append({"notice": [f"# {line}".rstrip() for line in text.splitlines()],
                                "constraint_name": name, "reason": reason})
        if checked or notices:
            found[cls.name] = checked + notices
    return found


class DjangoGenerator(GeneratorInterface):
    """
    DjangoGenerator is responsible for generating Django executable code based on
    input B-UML and GUI models. It implements the GeneratorInterface and facilitates
    the creation of a Django web application structure.

    Args:
        model (DomainModel): The B-UML model representing the application's domain.
        project_name (str): The name of the Django project.
        app_name (str): The name of the Django application.
        gui_model (GUIModel): The GUI model instance containing necessary configurations.
        main_page (Screen): The main page of the web application.
        containerization (bool, optional): Whether to enable containerization
        support. Defaults to False.
        module (Module, optional): Represents a specific module within the application,
          typically grouping related screens and functionalities.
        output_dir (str, optional): Directory where generated code will be saved. Defaults to None.
    """

    regenerable = True

    def __init__(self, model: DomainModel, project_name: str, app_name: str,
                 gui_model: GUIModel = None, containerization: bool = False,
                 module: Module = None, output_dir: str = None):
        super().__init__(model, output_dir)
        _check_names(project_name, app_name)
        self.project_name: str = project_name
        self.app_name: str = app_name
        self.containerization: bool = containerization
        self.gui_model: GUIModel = gui_model
        self.module: Module = module
        self.one_to_one = {}
        self.fkeys = {}
        self.many_to_many = {}
        # Many-to-many association held by an association class -> the class with its field
        self.through = {}
        # Jinja environment configuration
        templates_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        self.env = traced_environment(templates_path, trim_blocks=True,
                                      lstrip_blocks=True, extensions=['jinja2.ext.do'])
        self.env.globals.update(normalize_code=normalize_method_code, sort_by_timestamp=sort_by_timestamp,
                                linked_rows=linked_rows)
        self.env.globals.update(TEMPORAL_TYPES=TEMPORAL_TYPES, field_class=_field_class,
                                temporal_literal=_temporal_literal, has_temporal_default=_has_temporal_default,
                                signature_types=_signature_types, label_attribute=_label_attribute,
                                list_default_name=_list_default_name, UNLIMITED=UNLIMITED_MAX_MULTIPLICITY,
                                parent_links=_parent_links, own_key=_own_key,
                                is_model_member=_is_model_member, literal_member=_literal_member,
                                field_enum_default=_enum_default)
        register_default_literals(self.env)
        # Register custom Jinja2 tests once for all methods
        self.env.tests['is_Button'] = self.is_button
        self.env.tests['is_List'] = self.is_list
        self.env.tests['is_ModelElement'] = self.is_model_element
        self.env.tests['is_primitive_data_type'] = self.is_primitive_data_type
        self.env.tests['is_enumeration'] = self.is_enumeration
        self.env.tests['has_field_default'] = _has_field_default
        self.env.tests['many_valued'] = is_many_valued
        self.env.tests['needing_arguments'] = _needs_arguments
        self.env.tests['only_reverse'] = _is_only_reverse

    def _linked_model(self) -> DomainModel:
        """The model with the foreign keys of its association classes and the field names of ``_field_renames``. The GUI
        model keeps referring to the classes of ``self.model``: the templates find a class by its name."""
        model, renames = self.model, _field_renames(self.model)
        if renames:
            model = copy.deepcopy(model)
            for cls in model.get_classes():
                for attribute in cls.attributes:
                    if attribute.name in renames:
                        attribute.traced_as = copy.copy(attribute)  # keeps the name of the model, for the column
                        attribute.name = renames[attribute.name]
            for end in [end for association in model.associations for end in association.ends]:
                end.name = renames.get(end.name, end.name)
            _rename_in_code(model, renames)
        return with_association_class_links(model, keep_direct=True, key_fields=True)

    def _linked_gui(self) -> GUIModel:
        """The GUI model with the field names of ``_field_renames``."""
        renames = _field_renames(self.model)
        if not renames:
            return self.gui_model
        gui = copy.deepcopy(self.gui_model)
        for field in {field for module in gui.modules for screen in module.screens
                      for component in screen.view_elements if self.is_list(component)
                      for source in component.list_sources if self.is_model_element(source)
                      for field in source.fields}:
            field.name = renames.get(field.name, field.name)
        return gui

    @property
    def gui_model(self) -> GUIModel:
        """GUIModel: Get the instance of the GUIModel class representing the GUI model."""
        return self.__gui_model

    @gui_model.setter
    def gui_model(self, gui_model: GUIModel):
        """GUIModel: Set the instance of the GUIModel class representing the GUI model."""
        self.__gui_model = gui_model

    @property
    def module(self) -> Module:
        """Module: Get the instance of the Module class representing
             the module of the Django application."""
        return self.__module

    @module.setter
    def module(self, module: Module):
        """Module: Set the instance of the Module class representing the
               module of the Django application."""
        self.__module = module

    def _base_dir(self) -> str:
        """Absolute directory anchoring every filesystem effect of this generator.

        The whole generated project tree is placed under this directory,
        regardless of the caller's current working directory. When no
        output_dir was provided, it falls back to the caller's working
        directory, preserving the historical default layout
        (<cwd>/<project_name>).
        """
        if self.output_dir is not None:
            base = os.path.abspath(self.output_dir)
        else:
            base = os.getcwd()
        os.makedirs(base, exist_ok=True)
        return base

    def _project_dir(self) -> str:
        """Absolute path of the generated Django project directory."""
        return os.path.join(self._base_dir(), self.project_name)

    def _app_dir(self) -> str:
        """Absolute path of the generated Django app directory."""
        return os.path.join(self._project_dir(), self.app_name)

    def _write_rendered(self, file_path: str, rendered: str, *sources) -> None:
        """Write a render (without its trace markers) and record what it was rendered from."""
        base = self._base_dir()
        write = self._write_python if file_path.endswith(".py") else self._write_traced
        write(os.path.relpath(file_path, base), rendered, *sources, output_dir=base)

    def _write_page(self, file_path: str, rendered: str, source: DataSourceElement, screen, template: str) -> None:
        """Write the page of a class listed on a screen: it is generated from both."""
        self._write_rendered(file_path, rendered, trace_source(source.dataSourceClass, f"{template}#class"),
                             trace_source(screen, f"{template}#screen"))

    def _templates_dir(self) -> str:
        """Absolute path of the app templates directory (created on demand)."""
        path = os.path.join(self._app_dir(), "templates")
        os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def is_button(value):
        """Check if the given value is an instance of Button class."""
        return isinstance(value, Button)

    @staticmethod
    def is_list(value):
        """Check if the given value is an instance of DataList class."""
        return isinstance(value, DataList)

    @staticmethod
    def is_model_element(value):
        """Check if the given value is an instance of DataSourceElement class."""
        return isinstance(value, DataSourceElement)

    @staticmethod
    def is_primitive_data_type(value):
        """Check if the given value is an instance of PrimitiveDataType class."""
        return isinstance(value, PrimitiveDataType)

    @staticmethod
    def is_enumeration(value):
        """Check if the given value is an instance of Enumeration class."""
        return isinstance(value, Enumeration)

    @classmethod
    def _placing_options(cls, paths, read):
        found = []
        for project in sorted(path.split("/")[0] for path in paths if re.fullmatch(r"[^/]+/manage\.py", path)):
            if f"{project}/{project}/settings.py" in paths:
                apps = sorted(path.split("/")[1] for path in paths
                              if re.fullmatch(rf"{re.escape(project)}/[^/]+/apps\.py", path))
                found.extend({"project_name": project, "app_name": app} for app in apps)
        return found

    def _settings_path(self) -> str:
        return f"{self.project_name}/{self.project_name}/settings.py"

    def _keep_generated_values(self, previous: dict[str, bytes], generated: dict[str, bytes]) -> dict[str, bytes]:
        """``startproject`` draws a new ``SECRET_KEY`` each run; rotating it would log every user out.

        Once a record exists this carries over its placeholder, so the merge leaves the file's own line alone.
        """
        generated = super()._keep_generated_values(previous, generated)
        settings = self._settings_path()
        key = _SECRET_KEY_LINE.search(previous[settings]) if settings in previous else None
        if not key or settings not in generated:
            return generated
        return {**generated, settings: _SECRET_KEY_LINE.sub(lambda _: key.group(0), generated[settings], count=1)}

    def _without_secrets(self, files: dict[str, bytes]) -> dict[str, bytes]:
        settings = self._settings_path()
        if settings not in files:
            return files
        return {**files, settings: _SECRET_KEY_LINE.sub(lambda _: _RECORDED_SECRET_KEY, files[settings], count=1)}

    ## DjangoGeneratorModelsFile:
    @staticmethod
    def _foreign_key_ends(cls: Class, fkeys: dict, one_to_one: dict) -> list[Property]:
        """The association ends for which the model of ``cls`` has a foreign key or one-to-one field."""
        return [end for end in cls.association_ends()
                if (fkeys.get(end.owner.name) == cls.name and end.multiplicity.max <= 1)
                or (one_to_one.get(end.owner.name) == cls.name and not _is_only_reverse(end))]

    @staticmethod
    def get_external_id_keys(model: DomainModel, fkeys: dict, one_to_one: dict) -> dict:
        """Class name -> (fields of its external-id key, see ``external_id_key``; the
        ``UniqueConstraint`` name when there are two or more fields, else ``None``).

        A key field may be a foreign key or one-to-one field the class holds.
        """
        keys, used_names = {}, set()
        for cls in sorted(model.get_classes(), key=lambda c: c.name):
            fk_ends = {end.name for end in DjangoGenerator._foreign_key_ends(cls, fkeys, one_to_one)}
            fields = [member.name for member in external_id_key(cls, fk_ends)]
            name = constraint_name(cls.name, "_".join(fields), used_names, prefix="uq") if len(fields) > 1 else None
            keys[cls.name] = (fields, name)
        return keys

    @staticmethod
    def get_link_keys(model: DomainModel, external_id_keys: dict) -> dict:
        """Class name -> the ``(fields, UniqueConstraint name)`` that allow one link between two objects.

        A foreign key of an object that has one link at most is unique by itself, which covers the pair.
        """
        keys, used_names = {}, {name for _, name in external_id_keys.values() if name}
        for cls in sorted(model.get_classes(), key=lambda c: c.name):
            links = class_links(cls)
            fields = [[link.role.name] for link in links if link.is_unique] or [[link.role.name for link in links]]
            keys[cls.name] = [(key, constraint_name(cls.name, "_".join(key), used_names, prefix="uq"))
                              for key in fields if links]
        return keys

    def generate_models(self):

        """
        Generates Django models code based on the provided B-UML model
        and saves it to the specified output directory.
        If the output directory was not specified, the code generated
        will be stored in the <current directory>/output
        folder.

        Returns:
            None, but stores the generated code as a file named models.py.
        """
        model = self._linked_model()
        link_classes = {cls.association: cls for cls in model.get_classes() if isinstance(cls, AssociationClass)}
        for association in model.associations:
            ends = sorted(association.ends, key=lambda e: e.name)  # stable side choice
            many_to_many = self.many_to_many
            if association in link_classes:  # the foreign keys of the association class hold these links
                if any(end.multiplicity.max == 1 for end in ends):
                    continue
                many_to_many = self.through

            # One-to-one
            if ends[0].multiplicity.max == 1 and ends[1].multiplicity.max == 1:
                if ends[1].is_navigable and not ends[0].is_navigable:
                    self.one_to_one[association.name] = ends[0].type.name
                elif not ends[1].is_navigable and ends[0].is_navigable:
                    self.one_to_one[association.name] = ends[1].type.name
                elif ends[1].multiplicity.min == 0:
                    self.one_to_one[association.name] = ends[1].type.name
                else:
                    self.one_to_one[association.name] = ends[0].type.name

            # Foreign Keys
            elif ends[0].multiplicity.max > 1 and ends[1].multiplicity.max <= 1:
                self.fkeys[association.name] = ends[0].type.name

            elif ends[0].multiplicity.max <= 1 and ends[1].multiplicity.max > 1:
                self.fkeys[association.name] = ends[1].type.name

            # Many to many
            elif ends[0].multiplicity.max > 1 and ends[1].multiplicity.max > 1:
                if ends[1].is_navigable and not ends[0].is_navigable:
                    many_to_many[association.name] = ends[0].type.name
                elif not ends[1].is_navigable and ends[0].is_navigable:
                    many_to_many[association.name] = ends[1].type.name
                elif ends[0].multiplicity.min >= 1:
                    many_to_many[association.name] = ends[1].type.name
                else:
                    many_to_many[association.name] = ends[0].type.name

        file_path = os.path.join(self._app_dir(), "models.py")
        template = self.env.get_template('models.py.j2')

        # Build constraints map for OCL validation (reuses the same OCL parser
        # as PydanticGenerator; see ocl_utils.py for the extraction logic).
        # Every class has a table of its own (multi-table inheritance).
        unique_fields = {}
        unique_rules = get_unique_invariants(model, list(model.get_classes()))
        for _, attribute in unique_rules:
            unique_fields.setdefault(attribute.owner.name, set()).add(attribute.name)
        constraints_map = _rules_of(model, {rule for rule, _ in unique_rules})

        external_id_keys = self.get_external_id_keys(model, self.fkeys, self.one_to_one)
        generated_code = template.render(model=model,
                                         lists=[attribute for cls in model.get_classes()
                                                for attribute in cls.attributes if is_many_valued(attribute)],
                                         has_decimals=any(attribute.precision for cls in model.get_classes()
                                                          for attribute in cls.attributes),
                                         through=self.through,
                                         link_keys=self.get_link_keys(model, external_id_keys),
                                         sort_by_timestamp=sort_by_timestamp,
                                         one_to_one = self.one_to_one,
                                         many_to_many = self.many_to_many,
                                         fkeys = self.fkeys,
                                         constraints_map = constraints_map,
                                         unique_fields=unique_fields,
                                         external_id_keys=external_id_keys)
        self._write_rendered(file_path, generated_code)

    ## DjangoGeneratorAdminFile:
    def _admin_options(self, model: DomainModel) -> dict[str, dict]:
        """Class name -> the options of its ``ModelAdmin``. An abstract class has none and is not registered."""
        type_names = {type_.name for type_ in model.types}

        def admin_name(name: str) -> str:
            return free_name(name, type_names) if name in type_names else name

        def is_text(attribute: Property) -> bool:
            return (isinstance(attribute.type, PrimitiveDataType) and attribute.type.name == "str"
                    and not is_many_valued(attribute))

        def searchable_links(cls: Class) -> list[str]:
            # Django refuses the search of a class that is not registered or has no search_fields.
            return sorted(end.name.replace(" ", "_") for owner in {cls, *cls.all_parents()}
                          for end in self._foreign_key_ends(owner, self.fkeys, self.one_to_one)
                          if not end.type.is_abstract and any(map(is_text, end.type.all_attributes())))

        options = {}
        for cls in model.get_classes():
            if cls.is_abstract:
                continue
            # What names a record comes first: that column links to it.
            label = _label_attribute(cls)
            attributes = sorted(sort_by_timestamp(cls.all_attributes()), key=lambda attribute: attribute.name != label)
            lineage = [cls, *sorted(cls.all_parents(), key=lambda parent: parent.name)]
            links = [link for owner in lineage for link in linked_rows(owner) if not link.link_class.is_abstract]
            # The actions of an abstract class have no list of their own to be offered in.
            actions = {}
            for owner in lineage:
                if owner is cls or owner.is_abstract:
                    for method in sort_by_timestamp(owner.methods):
                        if _needs_arguments(method):
                            continue
                        actions.setdefault(method.name, f"{owner.name.lower()}_{method.name}_action")
            options[cls.name] = {
                "name": admin_name(f"{cls.name}Admin"),
                "lists": {
                    "list_display": [attribute.name for attribute in attributes],
                    "search_fields": [attribute.name for attribute in attributes if is_text(attribute)],
                    "list_filter": [attribute.name for attribute in attributes
                                    if not is_many_valued(attribute)
                                    and (isinstance(attribute.type, Enumeration)
                                         or attribute.type.name in ("bool", "date", "datetime"))],
                    "autocomplete_fields": searchable_links(cls),
                },
                "actions": list(actions.values()),
                "keys": tuple(attribute.name for attribute in attributes if attribute.is_id),
                "inlines": [{
                    "name": admin_name(cls.name + "".join(word[:1].upper() + word[1:]
                                                          for word in link.rows.name.split("_")) + "Inline"),
                    "model": link.link_class.name,
                    "fk_name": link.role.name,
                    "autocomplete_fields": [name for name in searchable_links(link.link_class)
                                            if name != link.role.name],
                } for link in links],
            }
        return options

    def generate_admin(self):
        """Generate ``admin.py``. Call ``generate_models`` first: it decides which class holds each foreign key."""
        model = self._linked_model()
        generated_code = self.env.get_template("admin.py.j2").render(
            app_name=self.app_name, model=model, admin_options=self._admin_options(model), sort=sort_by_timestamp,
            actions=any(not _needs_arguments(method) for cls in model.get_classes() for method in cls.methods))
        self._write_rendered(os.path.join(self._app_dir(), "admin.py"), generated_code)

    ## DjangoGeneratorURLsFile:
    def generate_urls(self):

        """
        Generates the Django URLs file for a web application based on
        the provided B-UML and GUI models and saves it
        to the specified output directory.
        If the output directory was not specified, the code generated will be
        stored in the <current directory>/output folder.

        Returns:
            None, but stores the generated code as a file named urls.py.
        """

        file_path = os.path.join(self._app_dir(), "urls.py")
        template = self.env.get_template('urls.py.j2')

        if self.module is None:
            # User did not specify a module, so select the first module from the set of modules
            self.module = sort_by_timestamp(self.gui_model.modules)[0]

        screens = sort_by_timestamp(self.module.screens)

        # Identify the main screen
        main_page = None
        for scr in screens:
            if scr.is_main_page:
                main_page = scr
                break

        if main_page in screens:
            screens.remove(main_page)
        else:
            logger.warning("No main page found.")

        generated_code = template.render(
            app=self.gui_model,
            screens=screens,
            screen=main_page,
            model=self.model,
        )
        self._write_rendered(file_path, generated_code)


    ## DjangoGeneratorFormsFile:
    def generate_forms(self, one_to_one, many_to_many, fkeys):

        """
        Generates the Django Forms file for a web application based on
        the provided B-UML and GUI models and saves it
        to the specified output directory.
        If the output directory was not specified, the code generated will be
        stored in the <current directory>/output folder.

        Returns:
            None, but stores the generated code as a file named forms.py.
        """

        file_path = os.path.join(self._app_dir(), "forms.py")
        template = self.env.get_template('forms.py.j2')
        if self.module is None:
            # User did not specify a module, so select the first module from the set of modules
            self.module = sort_by_timestamp(self.gui_model.modules)[0]

        screens = sort_by_timestamp(self.module.screens)


        # Identify the main screen
        main_page = None
        for scr in screens:
            if scr.is_main_page:
                main_page = scr
                break

        if main_page in screens:
            screens.remove(main_page)
        else:
            logger.warning("No main page found.")
            screens = list(screens)  # Convert set to list

        model = self._linked_model()
        generated_code = template.render(
            app=self._linked_gui(),
            sort_by_timestamp=sort_by_timestamp,
            screens=screens,
            screen=main_page,
            model=model,
            associations=model.associations,
            one_to_one = one_to_one,
            many_to_many = many_to_many,
            fkeys = fkeys
        )
        self._write_rendered(file_path, generated_code)


    ##  views Generator:
    def generate_views(self):

        """
        Generates the Django views file for a web application based on
        the provided B-UML and GUI models and saves it
        to the specified output directory.
        If the output directory was not specified, the code generated will be
        stored in the <current directory>/output folder.

        Returns:
            None, but stores the generated code as a file named views.py.
        """
        file_path = os.path.join(self._app_dir(), "views.py")
        template = self.env.get_template('views.py.j2')
        if self.module is None:
            # User did not specify a module, so select the first module from the set of modules
            self.module = sort_by_timestamp(self.gui_model.modules)[0]

        screens = sort_by_timestamp(self.module.screens)

        # Identify the main screen
        main_page = None
        for scr in screens:
            if scr.is_main_page:
                main_page = scr
                break

        if main_page in screens:
            screens.remove(main_page)
        else:
            logger.warning("No main page found.")
            screens = list(screens)  # Convert set to list

        generated_code = template.render(
            app=self.gui_model,
            screens=screens,
            screen=main_page,
            BUMLClasses=self.model.get_classes(),
            model=self.model,
            associations=self.model.associations
        )
        self._write_rendered(file_path, generated_code)


  ##  Home Page Template Generator:
    def generate_home_page(self):

        """
        Generates the Home Page Template code for a Django application based on
        the provided GUI model and saves it
        to the specified output directory.
        If the output directory was not specified, the code generated will be
        stored in the <current directory>/output folder.

        Returns:
            None, but stores the generated code as a file named main.dart.
        """
        file_path = os.path.join(self._templates_dir(), "home.html")
        template = self.env.get_template('home_page.py.j2')
        if self.module is None:
            # User did not specify a module, so select the first module from the set of modules
            self.module = sort_by_timestamp(self.gui_model.modules)[0]

        screens = sort_by_timestamp(self.module.screens)

        # Identify the main screen
        main_page = None
        for scr in screens:
            if scr.is_main_page:
                main_page = scr
                break

        if main_page in screens:
            screens.remove(main_page)
        else:
            logger.warning("Main page not found in the screens list.")
            screens = list(screens)  # Convert set to list

        generated_code = template.render(
            app=self.gui_model,
            screens=screens,
            screen=main_page,
        )
        self._write_rendered(file_path, generated_code, trace_source(main_page, "home_page.py.j2#screen"))

    ## base Pages Template Generator:
    def generate_base_pages(self):
        """
        Generate HTML files for each screen in the module, using a Jinja template.
        Each HTML file is saved in the output directory, named based on the screen's name.
        """

        templates_dir = self._templates_dir()

        # Load the Jinja template
        template = self.env.get_template('basePageFile.py.j2')

        # Select the first module if none was specified
        if self.module is None:
            self.module = sort_by_timestamp(self.gui_model.modules)[0]

        screens = self.module.screens

        # Generate HTML files for each screen in screens
        for module in sort_by_timestamp(self.gui_model.modules):
            for screen in sort_by_timestamp(module.screens):
            # Loop through view elements to find `source_name`
                for component in sort_by_timestamp(screen.view_elements):
                    if self.is_list(component):  # Ensure it's a List component
                        for source in sort_by_timestamp(component.list_sources):
                            if self.is_model_element(source):
                                # Format the file name based on `source.dataSourceClass.name`
                                source_name = source.dataSourceClass.name
                                file_name = f"{source_name[0].lower() + source_name[1:]}.html"
                                file_path = os.path.join(templates_dir, file_name)
                                # Render the HTML with specific screen data
                                rendered_html = template.render(
                                    app=self.gui_model,
                                    screens=screens,
                                    screen=screen,
                                    source_name=source_name,
                                )


                                # Write to the HTML file
                                self._write_page(file_path, rendered_html, source, screen, "basePageFile.py.j2")


    # List Pages Template Generator
    def generate_list_html_pages(self, one_to_one, many_to_many, fkeys):
        """
        Generate List HTML files for each screen in the module, using a Jinja template.
        Each HTML file is saved in the output directory, named based on the screen's name_list.
        """
        templates_dir = self._templates_dir()

        # Load the Jinja template
        template = self.env.get_template('list_page.py.j2')

        # Select the first module if none was specified
        if self.module is None:
            self.module = sort_by_timestamp(self.gui_model.modules)[0]

        screens = self.module.screens
        model, gui = self._linked_model(), self._linked_gui()

        # Generate HTML files for each screen in screens
        for module in sort_by_timestamp(gui.modules):
            for screen in sort_by_timestamp(module.screens):
                # Loop through view elements to find `source_name`
                for component in sort_by_timestamp(screen.view_elements):
                    if self.is_list(component):  # Ensure it's a List component
                        for source in sort_by_timestamp(component.list_sources):
                            if self.is_model_element(source):
                                # Format the file name based on `source.dataSourceClass.name`
                                source_name = source.dataSourceClass.name
                                file_name = f"{source_name[0].lower() + source_name[1:]}_list.html"
                                file_path = os.path.join(templates_dir, file_name)

                                # Render the HTML with specific screen data
                                rendered_html = template.render(
                                    app=gui,
                                    sort_by_timestamp=sort_by_timestamp,
                                    model=model,
                                    screens=screens,
                                    screen=screen,
                                    source_name=source_name,
                                    one_to_one= one_to_one,
                                    many_to_many = many_to_many,
                                    fkeys = fkeys
                                )

                                # Write to the HTML file
                                self._write_page(file_path, rendered_html, source, screen, "list_page.py.j2")


    ## Form Pages Template Generator:
    def generate_form_html_pages(self, one_to_one, many_to_many, fkeys):


        """
        Generate HTML files for each screen in the module, using a Jinja template.
        Each HTML file is saved in the output directory, named based on the screen's name_form.
        """
        templates_dir = self._templates_dir()

        # Load the Jinja template
        template = self.env.get_template('form_page.py.j2')

        # Select the first module if none was specified
        if self.module is None:
            self.module = sort_by_timestamp(self.gui_model.modules)[0]

        screens = self.module.screens
        model, gui = self._linked_model(), self._linked_gui()

        # Generate HTML files for each screen in screens
        for module in sort_by_timestamp(gui.modules):
            for screen in sort_by_timestamp(module.screens):
                # Loop through view elements to find `source_name`
                for component in sort_by_timestamp(screen.view_elements):
                    if self.is_list(component):  # Ensure it's a List component
                        for source in sort_by_timestamp(component.list_sources):
                            if self.is_model_element(source):
                                # Format the file name based on `source.dataSourceClass.name`
                                source_name = source.dataSourceClass.name
                                file_name = f"{source_name[0].lower() + source_name[1:]}_form.html"
                                file_path = os.path.join(templates_dir, file_name)

                                # Render the HTML with specific screen data
                                rendered_html = template.render(
                                    app=gui,
                                    sort_by_timestamp=sort_by_timestamp,
                                    model=model,
                                    screens=screens,
                                    screen=screen,
                                    source_name=source_name,
                                    one_to_one = one_to_one,
                                    many_to_many = many_to_many,
                                    fkeys = fkeys
                                )

                                # Write to the HTML file
                                self._write_page(file_path, rendered_html, source, screen, "form_page.py.j2")


    ## project urls file Generator:
    def generate_project_urls(self):

        """
        Generates the Django project URLs file based on the provided GUI model and saves it
        to the specified output directory.
        If the output directory was not specified, the code generated will be
        stored in the <current directory>/output folder.

        Returns:
            None, but stores the generated code as a file named project_urls.py.
        """

        project_pkg_dir = os.path.join(self._project_dir(), self.project_name)
        os.makedirs(project_pkg_dir, exist_ok=True)
        file_path = os.path.join(project_pkg_dir, "urls.py")
        template = self.env.get_template('project_urls.py.j2')

        generated_code = template.render(app=self.app_name)
        self._write_rendered(file_path, generated_code)

    def _has_pages(self) -> bool:
        """Whether a screen of the GUI model has a ``DataList`` with a source: the pages are made for nothing else.
        The card list of the editor has a data binding and no source."""
        return self.gui_model is not None and any(
            self.is_model_element(source) for module in self.gui_model.modules for screen in module.screens
            for component in screen.view_elements if self.is_list(component) for source in component.list_sources)

    def open_on_the_admin(self):
        """Send ``/`` to the admin in the ``urls.py`` of ``startproject``, which has no page there. The two additions
        stay away from the lines a project edits, so that generating it again merges them."""
        file_path = os.path.join(self._project_dir(), self.project_name, "urls.py")
        with open(file_path, encoding="utf-8") as file:
            content = file.read()
        admin_import = "from django.contrib import admin\n"
        content = content.replace(admin_import, "from django.views.generic import RedirectView\n" + admin_import, 1)
        content += ("\n# The site opens on the admin. A home page in the list above comes before this line.\n"
                    "urlpatterns += [path('', RedirectView.as_view(pattern_name='admin:index'))]\n")
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(content)

    def create_file_from_template(self, template_name, output_name):
        """Create a file from a Jinja2 template."""
        template = self.env.get_template(template_name)
        file_path = os.path.join(self._project_dir(), output_name)
        self._write_rendered(file_path, template.render(app_name=self.app_name,
                                                        project_name=self.project_name,
                                                        containerization=self.containerization,
                                                        has_pages=self._has_pages(),
                                                        model=self.model,
                                                        sort=sort_by_timestamp))

    def update_settings(self):
        """Update the configuration in settings.py."""
        settings_file_path = os.path.join(self._project_dir(), self.project_name, 'settings.py')
        new_database_config = ""
        if self.containerization is True:
            new_database_config = """
DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.postgresql',
        'NAME': os.environ.get('POSTGRES_NAME'),
        'USER': os.environ.get('POSTGRES_USER'),
        'PASSWORD': os.environ.get('POSTGRES_PASSWORD'),
        'HOST': 'db',
        'PORT': 5432,
    }
}
"""
        static_settings = """
# Where 'manage.py collectstatic' puts the style sheets of the admin. Django serves them itself only under
# 'manage.py runserver' in debug mode, otherwise WhiteNoise does.
STATIC_ROOT = os.environ.get('DJANGO_STATIC_ROOT') or BASE_DIR / 'staticfiles'
if not DEBUG or importlib.util.find_spec('whitenoise'):
    MIDDLEWARE.insert(1, 'whitenoise.middleware.WhiteNoiseMiddleware')
"""
        jazzmin_settings = f"""
# Admin template configuration
JAZZMIN_SETTINGS = {{
    # title of the window (Will default to current_admin_site.site_title if absent or None)
    "site_title": "{self.project_name} - Admin",

    # Title on the login screen (19 chars max) (defaults to current_admin_site.site_header if absent or None)
    "site_header": "{self.project_name}",

    # Title on the brand (19 chars max) (defaults to current_admin_site.site_header if absent or None)
    "site_brand": "{self.project_name}",

    # Logo to use for your site, must be present in static files, used for brand on top left
    # "site_logo": "img/logo.png",

    # Links to put along the top menu
    "topmenu_links": [

        # Url that gets reversed (Permissions can be added)
        {{"name": "Home",  "url": "admin:index", "permissions": ["auth.view_user"]}},

        # App with dropdown menu to all its models pages (Permissions checked against models)
        {{"app": "{self.app_name}"}},

        # model admin to link to (Permissions checked against model)
        {{"model": "auth.User"}},
    ],
}}
"""
        # I/O errors propagate: generate() reports and re-raises them.
        with open(settings_file_path, 'r', encoding='utf-8') as file:
            content = file.readlines()

        # Ensure the modules used below are imported
        for module in ('os', 'importlib.util'):
            if any(line.startswith(f'import {module}') for line in content):
                continue
            for index, line in enumerate(content):
                if line.strip() and not line.strip().startswith('#'):
                    content.insert(index, f'import {module}\n')
                    break

        if self.containerization is True:
            # Replace the DATABASES section
            start_index, end_index = None, None
            for index, line in enumerate(content):
                if 'DATABASES' in line and '=' in line:
                    start_index = index
                if start_index is not None and line.strip() == '}':
                    end_index = index
                    break

            if start_index is not None and end_index is not None:
                content = (
                       content[:start_index]
                       + [new_database_config]
                       + content[end_index + 2:]
                    )

        # Read what differs on a server from the environment. The line with the generated key stays as it is, for
        # _SECRET_KEY_LINE, and so does the line below it: a change there conflicts with the key of an existing
        # project when it is generated again.
        for index, line in enumerate(content):
            if line.startswith('DEBUG ='):
                content[index] = ("DEBUG = os.environ.get('DJANGO_DEBUG', '1').strip().lower() "
                                  "in ('1', 'true', 'yes', 'on')\n")
            elif line.startswith('ALLOWED_HOSTS ='):
                content[index] = ("# Without debug mode Django answers only to these names, separated by commas.\n"
                                  "ALLOWED_HOSTS = [host.strip() for host in "
                                  "os.environ.get('DJANGO_ALLOWED_HOSTS', '').split(',') if host.strip()]\n"
                                  "\n# DJANGO_SECRET_KEY, when set, replaces the key above.\n"
                                  "SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY') or SECRET_KEY\n")

        # Add the app to INSTALLED_APPS
        for index, line in enumerate(content):
            if line.strip().startswith('INSTALLED_APPS') and '=' in line:
                # Find the start of the list
                open_bracket_index = index
                while '[' not in content[open_bracket_index]:
                    open_bracket_index += 1

                # Find the end of the list
                close_bracket_index = open_bracket_index
                while ']' not in content[close_bracket_index]:
                    close_bracket_index += 1

                # Add the app if not already in the list
                apps_section = content[open_bracket_index:close_bracket_index + 1]
                if f"'{self.app_name}'," not in ''.join(apps_section):
                    # Insert the app just before the closing bracket
                    content.insert(close_bracket_index, f"    '{self.app_name}',\n")
                if f"'{'jazzmin'}'," not in ''.join(apps_section):
                    # Insert the jazzmin app just before the closing bracket
                    content.insert(open_bracket_index + 1, "    'jazzmin',\n")
                break

        content.append(static_settings)

        # Add the JAZZMIN_SETTINGS block at the end of the file
        if jazzmin_settings.strip() not in ''.join(content):
            content.append(f"\n{jazzmin_settings}\n")

        # Write the updated settings back to the file
        with open(settings_file_path, 'w', encoding='utf-8') as file:
            file.writelines(content)



    def generate(self, *args):
        """Generates the Django project, app, and necessary configurations.

        In a project that exists, it writes the generated files again and leaves every other file as it is: the
        database, the migrations and the user's own.
        """
        require_valid_identifiers(self.model)
        if login_components(self.gui_model):
            logger.warning("The Django project leaves out the login component of the GUI model: its pages are open to "
                           "everybody, and only its admin asks people to sign in.")

        try:
            # Everything is anchored on the output directory; the caller's cwd is never touched.
            base_dir = self._base_dir()
            project_dir = os.path.abspath(self._project_dir())

            # Never create anything outside the output directory.
            if project_dir == base_dir or os.path.commonpath([base_dir, project_dir]) != base_dir:
                raise ValueError(f"Invalid Django project name: {self.project_name!r}")

            # Only a folder with manage.py is a project to generate again: anything else is the user's.
            if os.path.exists(project_dir):
                if not os.path.isdir(project_dir):
                    raise ValueError(
                        f"Cannot generate the Django project: {project_dir!r} "
                        f"already exists and is not a directory."
                    )
                looks_generated = os.path.isfile(os.path.join(project_dir, "manage.py"))
                if not looks_generated and os.listdir(project_dir):
                    raise ValueError(
                        f"Refusing to overwrite {project_dir!r}: it already "
                        f"exists, is not empty, and does not look like a "
                        f"generated Django project (no manage.py). Move it "
                        f"aside, choose a different output directory, or pick "
                        f"a different project name."
                    )
                # The files would go into the package of the old name, where Python does not find them.
                for name in (self.project_name, self.app_name):
                    found = name_on_disk(project_dir, name)
                    if found != name:
                        raise ValueError(
                            f"Cannot generate {name!r}: {project_dir!r} has {found!r}, which differs in upper and "
                            f"lower case only. Generate with the name {found!r}, or into another folder."
                        )
        except Exception as e:
            logger.error("Unexpected error: %s", e)
            raise

        if os.path.exists(project_dir):
            # startproject refuses a folder that exists. This calls generate() again, with an empty output folder.
            overwrite_output(self, base_dir)
            return

        try:
            # Step 1: Initialize Django project and app.
            # The children get an allowlisted environment, never the server's
            # secrets (provider keys, OAuth secrets). It also sets
            # PYTHONDONTWRITEBYTECODE: startapp imports the new settings
            # module; keep its .pyc files out of the generated tree.
            subprocess_env = safe_subprocess_env()
            # `python -m django` is django-admin run by this interpreter, so it
            # works when the environment's scripts directory is not on PATH. -P keeps
            # the output folder off sys.path, so a "django" package in it is not run.
            if importlib.util.find_spec('django') is None:
                raise RuntimeError(
                    'The Django generator needs Django: pip install "besser[django]"'
                )
            from besser.generators.settings import subprocess_timeout  # pydantic-settings is slow to load

            subprocess.run([sys.executable, '-P', '-m', 'django', 'startproject', self.project_name],
                           cwd=base_dir, check=True, env=subprocess_env, stderr=subprocess.PIPE, text=True,
                           timeout=subprocess_timeout())
            subprocess.run([sys.executable, 'manage.py', 'startapp',
                                self.app_name], cwd=project_dir, check=True, stderr=subprocess.PIPE, text=True,
                           env=subprocess_env, timeout=subprocess_timeout())

            # Step 2: Update settings.py
            self.update_settings()

            # Step 3: Create requirements.txt and the instructions
            requirements = self.env.get_template('requirements.txt.j2')
            packages = requirements.render(containerization=self.containerization)
            self._write_rendered(os.path.join(project_dir, 'requirements.txt'), packages)
            if not self.containerization:
                self._packages_left_out(f'{self.project_name}/requirements.txt', packages,
                                        requirements.render(containerization=True))
            self.create_file_from_template('readme.md.j2', 'README.md')

            # Step 4: Generate containerization files if enabled
            if self.containerization:
                self.create_file_from_template('docker_compose.j2', 'docker-compose.yml')
                self.create_file_from_template('dockerfile.j2', 'Dockerfile')
                self.create_file_from_template('dockerignore.j2', '.dockerignore')
                self.create_file_from_template('entrypoint.sh.j2', 'entrypoint.sh')

            # Step 5: Generate models

            self.generate_models()
            self.generate_admin()

            # Step 6: Generate either admin panel or GUI-based components
            if self._has_pages():
                self.generate_urls()
                self.generate_forms(one_to_one=self.one_to_one,
                                    many_to_many=self.many_to_many,
                                    fkeys=self.fkeys)
                self.generate_views()
                self.generate_home_page()
                self.generate_base_pages()
                self.generate_list_html_pages(one_to_one=self.one_to_one,
                                              many_to_many=self.many_to_many,
                                              fkeys=self.fkeys)
                self.generate_form_html_pages(one_to_one=self.one_to_one,
                                              many_to_many=self.many_to_many,
                                              fkeys=self.fkeys)
                self.generate_project_urls()
            else:
                if self.gui_model:
                    logger.warning("No screen of the GUI model has a DataList with a data source: the Django project "
                                   "gets its admin only.")
                self.open_on_the_admin()

            logger.info("Django project generation completed successfully!")

        except subprocess.CalledProcessError as e:
            refusal = re.search(r"CommandError: (.+)", e.stderr or "")
            if refusal:  # e.g. the name of an installed Python module
                raise ValueError(f"Django refused the project or app name: {refusal[1]}") from e
            # Re-raised so callers never package a half-written project as success.
            logger.error("Error during project generation: %s", e)
            raise
        except Exception as e:
            logger.error("Unexpected error: %s", e)
            raise
