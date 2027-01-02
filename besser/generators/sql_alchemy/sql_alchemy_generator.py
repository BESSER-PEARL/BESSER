import logging
import os
import re
from functools import partial
from besser.generators.default_literals import register_default_literals, server_default
from besser.generators.structural_utils import is_server_stamped
from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Property
from besser.generators import GeneratorInterface
from besser.generators.generator_interface import require_database_file_name, require_valid_identifiers
from besser.generators.sql_alchemy.ocl_check_constraints import (
    constraint_name, get_check_constraints, get_unique_invariants,
)
from besser.generators.python_names import (
    UnusableModelError, discriminator_name, free_name, python_safe_model, register_table_names,
    require_mappable_inheritance, share_objects, with_own_members_in_links,
)
from besser.utilities.generation_trace import traced_environment
from besser.utilities.utils import sort_by_timestamp
from besser.generators.structural_utils import (
    end_hidden_by_attribute,
    external_id_key,
    get_deferred_fk_associations,
    get_foreign_keys,
    is_alternate_key,
    is_many_valued,
    is_shadowed_by_association_end,
    is_tableless,
    key_attribute,
    normalize_method_code,
    get_pk_py_types,
    get_table_keys,
)

logger = logging.getLogger(__name__)

#: Names a class of SQLAlchemy's declarative base cannot map: the non-dunder members of
#: ``DeclarativeBase`` (2.0.29 and 2.1.9). 2.0 refuses ``metadata``, 2.1 warns on ``metadata`` and
#: ``registry``, and ``_sa_registry`` breaks the mapping on both.
DECLARATIVE_RESERVED_NAMES = ("metadata", "registry", "_sa_registry")

_ALIASED = ("List", "Optional", "Boolean", "Column", "Date", "DateTime", "Float", "ForeignKey", "Integer", "Interval",
            "PickleType", "String", "Table", "Text", "Time", "Mapped")
#: Imported by every generated file, used or not: who edits it uses either spelling (see the template).
_NAMES_FOR_EDITS = frozenset({
    *_ALIASED, *(f"{name}_" for name in _ALIASED), "Enum", "mapped_column", "relationship",
    "dt_date", "dt_datetime", "dt_time", "dt_timedelta",
})


def orm_attribute_names(model: DomainModel) -> dict[str, str]:
    """The mapped attribute name of each model attribute named like ``DECLARATIVE_RESERVED_NAMES``.

    The mapped attribute takes a trailing underscore, or more while that name is used in the model
    (by an attribute, an association end or a lowercased class, the keys an answer of the API can
    carry), so a backend can rename it back in every answer. The column keeps the model's name.
    """
    attributes = {attribute.name for cls in model.get_classes() for attribute in cls.attributes
                  if not is_shadowed_by_association_end(attribute)}
    taken = ({attribute.name for cls in model.get_classes() for attribute in cls.attributes}
             | {end.name for association in model.associations for end in association.ends}
             | {cls.name.lower() for cls in model.get_classes()})
    names = {}
    for name in DECLARATIVE_RESERVED_NAMES:
        if name in attributes:
            mapped = name + "_"
            while mapped in taken:
                mapped += "_"
            names[name] = mapped
            taken.add(mapped)
    return names


class SQLAlchemyGenerator(GeneratorInterface):
    """
    SQLAlchemyGenerator is a class that implements the GeneratorInterface and is responsible for generating
    SQLAlchemy code based on B-UML models.

    Args:
        model (DomainModel): An instance of the DomainModel class representing the B-UML model.
        output_dir (str, optional): The output directory where the generated code will be saved. Defaults to None.
        dbms (str, optional): The default for ``generate``'s ``dbms``, and what ``regenerate`` uses.
            Defaults to "sqlite".
        ocl_check_constraints (bool, optional): The default for ``generate``'s ``ocl_check_constraints``,
            and what ``regenerate`` uses. Defaults to False.

        api_names (bool, optional): Map attributes under the names the generated API uses for them, which
            differ from the model's where Pydantic or a route cannot use those. Columns keep the model's
            names. Set by BackendGenerator. Defaults to False.

    Attributes:
        traced_files (dict[str, FileTrace]): After ``generate()``, ``sql_alchemy.py`` with the lines rendered
            from each class, enumeration and association that has an ``id``.
    """

    TYPES = {
        "int": "Integer_",
        # Oracle's TEXT is a CLOB, which CHECK constraints, equality filters and ORDER BY cannot compare.
        "str": 'Text_().with_variant(String_(4000), "oracle")',
        "float": "Float_",
        "bool": "Boolean_",
        "time": "Time_",
        "date": "Date_",
        "datetime": "DateTime_",
        "timedelta": "Interval_",
        "any": "PickleType_",
    }

    # Primary-key and unique ``str`` columns: MySQL, SQL Server and Oracle cannot index TEXT.
    KEY_STRING_TYPE = "String_(255)"

    # The longest VARCHAR(n) written for a ``max_length``; a database left out has no limit in practice.
    # MySQL and MariaDB take 16383, but the columns of a row share 65535 bytes, up to 4 for a character.
    MAX_STRING_LENGTH = {"mysql": 4000, "mariadb": 4000, "mssql": 8000, "oracle": 4000}
    # The same for a primary-key or unique column: the longest one the database can index.
    MAX_KEY_LENGTH = {"mysql": 768, "mariadb": 768, "mssql": 900, "oracle": 4000}

    # The most digits a DECIMAL can have, and the most of them after the point; SQLite has no limit.
    MAX_DIGITS = {"postgresql": (1000, 1000), "mysql": (65, 30), "mariadb": (65, 38), "mssql": (38, 38),
                  "oracle": (38, 38)}

    VALID_DBMS = {"sqlite", "postgresql", "mysql", "mssql", "mariadb", "oracle"}
    # Databases that tell the quoted column "ID" from id.
    CASE_SENSITIVE_DBMS = {"postgresql", "oracle"}
    
    # Reserved names that conflict with template imports and definitions.
    # These names cannot be used for classes or enumerations. An attribute with one
    # is mapped under another name (python_safe_model).
    RESERVED_NAMES = {
        # Core template definitions
        "Base",              # Defined in template as DeclarativeBase subclass
        "Enum",              # SQLAlchemy Enum class (required by SQL generator's isinstance check)
        "enum",              # Python enum module imported at top of generated code
        "os",                # Python os module imported at top of generated code

        # SQLAlchemy import aliases (underscore suffix)
        "Table_",           # sqlalchemy.Table
        "Column_",          # sqlalchemy.Column
        "ForeignKey_",      # sqlalchemy.ForeignKey
        "Mapped_",          # sqlalchemy.orm.Mapped
        
        # SQLAlchemy type aliases (underscore suffix)
        "Boolean_",         # sqlalchemy.Boolean
        "String_",          # sqlalchemy.String
        "Integer_",         # sqlalchemy.Integer
        "Float_",           # sqlalchemy.Float
        "Date_",            # sqlalchemy.Date
        "Time_",            # sqlalchemy.Time
        "DateTime_",        # sqlalchemy.DateTime
        "Interval_",        # sqlalchemy.Interval
        "PickleType_",      # sqlalchemy.PickleType
        "Text_",            # sqlalchemy.Text

        # Typing module aliases (underscore suffix)
        "List_",            # typing.List
        "Optional_",        # typing.Optional
    }

    regenerable = True

    def __init__(self, model: DomainModel, output_dir: str = None, dbms: str = "sqlite",
                 ocl_check_constraints: bool = False, api_names: bool = False):
        super().__init__(model, output_dir)
        self.dbms = dbms
        self.ocl_check_constraints = ocl_check_constraints
        self.api_names = api_names
        # Work on an instance-level copy so per-model enum entries never leak
        # into the class-level mapping (and never mask validation errors for
        # other models generated in the same process).
        self.TYPES = dict(type(self).TYPES)
        # Add enums to TYPES dictionary
        for enum in model.get_enumerations():
            self.TYPES[enum.name] = f"Enum('{enum.name}')"

    def get_pk_py_types(self):
        """Class name -> python type of its primary key (default 'int').

        A ForeignKey column must use the SAME python type as the primary
        key it references — a ``Mapped_[int]`` FK pointing at a
        ``String`` PK breaks joins at runtime even though it imports.
        Delegates to the shared ``structural_utils.get_pk_py_types`` so
        this generator and the backend's path parameters can never
        disagree about a primary key's type.
        """
        return get_pk_py_types(self.model)

    def get_ids(self):
        """
        Returns a dictionary with the class names as keys and the id attributes as values
        (see ``structural_utils.key_attribute``); a class without one is left out.
        """
        keys = {cls.name: key_attribute(cls) for cls in self.model.get_classes()}
        return {name: key.name for name, key in keys.items() if key}

    def separate_classes(self):
        """
        Separates regular classes from association classes in the model.

        Returns:
            tuple: A tuple containing two lists (regular_classes, association_classes)
        """
        classes_list = self.model.classes_sorted_by_inheritance()
        classes = []
        asso_classes = []

        # Separate regular classes and association classes
        for class_item in classes_list:
            if isinstance(class_item, AssociationClass):
                asso_classes.append(class_item)
            else:
                classes.append(class_item)

        return classes, asso_classes

    def get_referenced_association_classes(self, asso_classes: list[AssociationClass]) -> set[str]:
        """Association classes another association points at.

        Such a link needs a single-column key for the foreign key to target;
        the endpoint pair alone cannot be referenced as ``<table>.id``.
        """
        names = {asso.name for asso in asso_classes}
        return {
            end.type.name
            for association in self.model.associations
            for end in association.ends
            if end.type.name in names and end.type.association is not association
        }

    def get_concrete_table_inheritance(self):
        """
        Determines if the model uses concrete table inheritance.

        Returns:
            list: A list of class parents that use concrete table inheritance.
        """
        return [class_.name for class_ in self.model.get_classes() if is_tableless(class_)]

    def get_deep_unions(self) -> dict[str, dict[str, list[str]]]:
        """The abstract classes without a table whose records are not one table per descendant.

        ``specialized``: the direct subclasses that have subclasses. ``elsewhere``: those that also extend a class
        with a table, and their subclasses. Each by the name its rows carry (``polymorphic_identity``).
        """
        unions = {}
        for cls in self.model.get_classes():
            if not is_tableless(cls):
                continue
            children = sorted(cls.specializations(), key=lambda child: child.name)
            specialized = [child.name.lower() for child in children if child.specializations()]
            elsewhere = {name.lower() for child in children if len(child.parents()) > 1
                         for name in (child.name, *(below.name for below in child.all_specializations()))}
            if specialized or elsewhere:
                unions[cls.name] = {"specialized": specialized, "elsewhere": sorted(elsewhere)}
        return unions

    def get_columns_beside_the_key(self, dbms: str) -> dict[str, str]:
        """The column of each attribute that differs only in case from the generated key ``id`` of its table
        (``ID``: ``ID_``), for a database that does not tell the two columns apart."""
        if dbms in self.CASE_SENSITIVE_DBMS:
            return {}
        names = {attribute.name for cls in self.model.get_classes() for attribute in cls.attributes}
        keys, tableless = self.get_ids(), self.get_concrete_table_inheritance()
        return {attribute.name: free_name(attribute.name, names)
                for cls in self.model.get_classes() for attribute in cls.attributes
                if attribute.name != "id" and attribute.name.lower() == "id"
                and (cls.name not in keys or any(parent.name not in tableless for parent in cls.parents()))}

    def get_string_type(self, attribute: Property, is_key: bool, dbms: str) -> str:
        """The column type of a ``str`` attribute: ``String(max_length)``, with a variant for each database that
        cannot hold it, because the module can be used with another database than ``dbms``."""
        length = attribute.max_length
        if length is None:
            return self.KEY_STRING_TYPE if is_key else self.TYPES["str"]
        column = f"String_({length})"
        limits = self.MAX_KEY_LENGTH if is_key else self.MAX_STRING_LENGTH
        for database, limit in limits.items():
            if length > limit:
                # Oracle's TEXT is a CLOB, which cannot be compared.
                variant = f"String_({limit})" if is_key or database == "oracle" else "Text_()"
                column += f'.with_variant({variant}, "{database}")'
        if length > limits.get(dbms, length):
            logger.warning("The max_length of %s.%s is %d, more than a %s %s holds: %s.",
                           attribute.owner.name, attribute.name, length, dbms,
                           "key column" if is_key else "VARCHAR column",
                           f"the column gets {limits[dbms]} characters" if is_key or dbms == "oracle"
                           else "the column gets no length")
        return column

    def get_classes_linked_to_an_ancestor(self) -> set[str]:
        """Classes with a foreign key to or from the table of an ancestor (a folder that contains items and is
        one): SQLAlchemy must be told which of the two foreign keys is the inheritance."""
        classes = {cls.name: cls for cls in self.model.get_classes()}
        linked = set()
        for association in self.model.associations:
            if association.name in get_foreign_keys(self.model) and len(association.ends) == 2:
                first, second = (end.type for end in association.ends)
                linked |= {cls.name for cls, other in ((first, second), (second, first))
                           if cls.name in classes and other in cls.all_parents()}
        return linked

    @staticmethod
    def get_external_id_keys(classes: list, concrete_parents: list, fkeys: dict, ids: dict) -> tuple[dict, dict]:
        """The external-id key of each class, as column names, and the tables that need a composite constraint.

        Returns ``(keys, composite_keys)``: ``keys`` maps a class name to the columns of its
        key (see ``external_id_key``; a one-column key is written as ``unique=True``), and
        ``composite_keys`` maps the name of a class with a table to ``(columns, constraint name)``
        for each key of two or more columns its table holds: its own, and that of a tableless
        (``AbstractConcreteBase``) parent, whose columns are copied into each direct child's table.
        An association end in a key is its foreign-key column; the primary key is left out.
        """
        keys = {}
        for cls in classes:
            fk_ends = {end.name for end in cls.association_ends() if fkeys.get(end.owner.name) == [cls.name, end.name]}
            keys[cls.name] = [
                member.name if member.owner is cls else f"{member.name}_id"
                for member in external_id_key(cls, fk_ends)
                if not (member.owner is cls and member.name == ids.get(cls.name))
            ]
        composite_keys, used_names = {}, set()
        for cls in sorted(classes, key=lambda c: c.name):
            if cls.name in concrete_parents:
                continue
            owners = [cls] + sorted((p for p in cls.parents() if p.name in concrete_parents), key=lambda p: p.name)
            composite = [keys[owner.name] for owner in owners if len(keys[owner.name]) > 1]
            if composite:
                composite_keys[cls.name] = [
                    (columns, constraint_name(cls.name, "_".join(columns), used_names, prefix="uq"))
                    for columns in composite
                ]
        return keys, composite_keys

    def get_unique_invariants(self) -> list:
        """The OCL invariants this generator enforces as a unique column, as ``(constraint, attribute)``
        pairs (see ``ocl_check_constraints.get_unique_invariants``). A tableless parent's are left out."""
        classes, asso_classes = self.separate_classes()
        concrete_parents = self.get_concrete_table_inheritance()
        return get_unique_invariants(self.model, [cls for cls in classes if cls.name not in concrete_parents]
                                     + asso_classes)

    def validate_model(self):
        """
        Validates that the model doesn't use reserved names for classes or enumerations.
        
        Raises:
            ValueError: If any reserved names are found in the model.
        """
        conflicts = []
        
        # Check class names
        for cls in self.model.get_classes():
            if cls.name in self.RESERVED_NAMES:
                conflicts.append(f"Class name '{cls.name}' is reserved and cannot be used.")
        
        # Check enumeration names
        for enum in self.model.get_enumerations():
            if enum.name in self.RESERVED_NAMES:
                conflicts.append(f"Enumeration name '{enum.name}' is reserved and cannot be used.")
        
        if conflicts:
            error_message = "SQLAlchemy code generation failed due to reserved name conflicts:\n" + "\n".join(
                f"  - {conflict}" for conflict in conflicts
            )
            error_message += (
                f"\n\nReserved names that cannot be used: {', '.join(sorted(self.RESERVED_NAMES))}."
            )
            raise ValueError(error_message)

    def validate_attribute_types(self):
        """
        Validates that every attribute type in the model maps to a known SQLAlchemy type.

        Without this check, an unknown type would render as an empty string in the
        template and produce a generated file that crashes on import.

        Raises:
            ValueError: If any attribute uses a type not present in TYPES.
        """
        unsupported = []
        for cls in self.model.get_classes():
            for attr in cls.attributes:
                if attr.type.name not in self.TYPES:
                    unsupported.append(
                        f"  - Attribute '{cls.name}.{attr.name}' has unsupported type '{attr.type.name}'."
                    )
        if unsupported:
            raise ValueError(
                "SQLAlchemy code generation failed: unsupported attribute types found:\n"
                + "\n".join(sorted(unsupported))
                + f"\n\nSupported types: {', '.join(sorted(self.TYPES))}."
            )

    def validate_digits(self, dbms: str) -> None:
        """Refuse a precision or scale that ``dbms`` takes for no column.

        Raises:
            UnusableModelError: Naming each such attribute.
        """
        most, most_after = self.MAX_DIGITS.get(dbms, (None, None))
        problems = [f"The attribute {cls.name}.{attribute.name} is a float({attribute.precision},{attribute.scale}), and a "
                    f"column of {dbms} has at most {most} digits, {most_after} of them after the point: give it fewer."
                    for cls in sorted(self.model.get_classes(), key=lambda cls: cls.name)
                    for attribute in sorted(cls.attributes, key=lambda attribute: attribute.name)
                    if most and attribute.precision and not is_many_valued(attribute)
                    and (attribute.precision > most or attribute.scale > most_after)]
        if problems:
            raise UnusableModelError("\n".join(problems))

    def generate(self, dbms: str = None, ocl_check_constraints: bool = None, methods: bool = True):
        """
        Generates SQLAlchemy code based on the provided B-UML model and saves it to the specified
        output directory.
        If the output directory was not specified, the code generated will be stored in the
        <current directory>/output
        folder.

        Args:
            dbms (str, optional): The database management system to be used. Values allowed:
            "sqlite", "postgresql", "mysql", "mssql", "mariadb", or "oracle". Defaults to the generator's ``dbms``.
            ocl_check_constraints (bool, optional): Translate simple OCL invariants of the model
            (comparisons of an attribute with a literal, joined by ``and``) into ``CheckConstraint``
            table arguments. Untranslatable constraints are skipped. Defaults to the generator's option.
            methods (bool, optional): Write the code of the model's methods into the classes. ``SQLGenerator``
            turns it off: it runs the module to print the tables, and must not run code taken from the model.
            Off also accepts a class with several abstract parents, which has a table but cannot be mapped.
            An invariant ``<Class>.allInstances()->isUnique(<attribute>)`` makes a unique column either way.

        Returns:
            None, but stores the generated code as a file named sql_alchemy.py

        Raises:
            UnusableModelError: If the table of a class cannot extend that of its parents, as with two parents
                that both have a table, or both have none; or if an attribute has more digits than a column of
                ``dbms`` can.
        """
        require_valid_identifiers(self.model)
        dbms = self.dbms if dbms is None else dbms
        if ocl_check_constraints is None:
            ocl_check_constraints = self.ocl_check_constraints
        if dbms not in self.VALID_DBMS:
            raise ValueError(f"Invalid DBMS. Valid options are {', '.join(self.VALID_DBMS)}.")
        if dbms == "sqlite" and methods:  # without methods only its tables are read
            require_database_file_name(self.model)

        # Validate the model for reserved name conflicts
        self.validate_model()

        # Validate that every attribute type can be mapped to a SQLAlchemy type
        self.validate_attribute_types()
        self.validate_digits(dbms)
        require_mappable_inheritance(self.model, tables_only=not methods)

        # Read from the model itself: a constraint names columns, which keep the model's names.
        check_constraints = {}
        if ocl_check_constraints:
            concrete_parents = self.get_concrete_table_inheritance()
            table_classes = [cls for cls in self.model.get_classes() if cls.name not in concrete_parents]
            check_constraints = get_check_constraints(self.model, self.TYPES, table_classes)

        model = self.model
        self.model, model_names = python_safe_model(with_own_members_in_links(model), api=self.api_names)
        try:
            self._render(dbms, check_constraints, methods, model_names)
        finally:
            self.model = model

    def _render(self, dbms: str, check_constraints: dict, methods: bool, model_names: dict[str, str]) -> None:
        """Write ``sql_alchemy.py``; ``model_names`` has the column of each member mapped under another name."""
        beside_key = self.get_columns_beside_the_key(dbms)

        def column(name: str) -> str:
            return beside_key.get(name) or model_names.get(name, name)

        def on_delete(end: Property) -> str:
            """What a key to the whole of a composition adds in a script: the classes delete the parts themselves.
            SQL Server refuses a table that two such keys can reach."""
            return ', ondelete="CASCADE"' if end.is_composite and not methods and dbms != "mssql" else ""

        foreign_keys = get_foreign_keys(self.model)

        def on_delete_of_parent(parent: Class) -> str:
            """What the key of a subclass to the table of ``parent`` adds: the row of a part that is deleted with its
            whole takes the rows of its subclasses with it."""
            return next(filter(None, (
                on_delete(end) for cls in (parent, *parent.all_parents()) for end in cls.association_ends()
                if foreign_keys.get(end.owner.name) == [cls.name, end.name])), "")

        index_names = set()

        def has_free_index_name(table: str, column_name: str) -> bool:
            """Whether SQLAlchemy's name for the index of a column is not taken yet: a database holds each name once."""
            name = f"ix_{table}_{column_name}".lower()
            free = name not in index_names
            index_names.add(name)
            return free

        classes, asso_classes = self.separate_classes()
        concrete_parents = self.get_concrete_table_inheritance()
        external_id_keys, composite_keys = self.get_external_id_keys(
            classes + asso_classes, concrete_parents, foreign_keys, self.get_ids())
        unique_attributes = {}
        for _, attribute in self.get_unique_invariants():
            unique_attributes.setdefault(attribute.owner.name, set()).add(attribute.name)

        templates_path = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "templates")
        orm_names = orm_attribute_names(self.model)
        env = traced_environment(templates_path)
        env.globals.update(normalize_code=normalize_method_code,
                           is_shadowed_by_association_end=is_shadowed_by_association_end,
                           is_alternate_key=is_alternate_key,
                           end_hidden_by_attribute=end_hidden_by_attribute,
                           has_free_index_name=has_free_index_name,
                           on_delete=on_delete, on_delete_of_parent=on_delete_of_parent, tables_only=not methods,
                           string_type=partial(self.get_string_type, dbms=dbms),
                           orm_names=orm_names,
                           share_objects=share_objects)
        # The mapped attribute name of a model attribute (see orm_attribute_names)
        env.tests['many_valued'] = is_many_valued
        env.filters['orm'] = lambda name: orm_names.get(name, name)
        env.filters['column'] = column
        env.filters['discriminator_name'] = discriminator_name
        register_table_names(env, self.model)
        # default_value reaches the metamodel unvalidated from request JSON and
        # used to be interpolated raw into the generated module — which
        # SQLGenerator then EXECUTES. These emit literals, never expressions.
        register_default_literals(env)
        env.globals['is_server_stamped'] = is_server_stamped
        # A modelled default is also written as a DEFAULT clause of the DDL, for the target database
        env.filters['server_default'] = partial(server_default, dbms=dbms)
        template = env.get_template('sql_alchemy_template.py.j2')
        rendered = template.render(
            classes=classes,
            asso_classes=asso_classes,
            referenced_asso=self.get_referenced_association_classes(asso_classes),
            types=self.TYPES,
            has_floats=any(attribute.type.name == "float" for cls in self.model.get_classes()
                           for attribute in cls.attributes),
            has_decimals=any(attribute.precision and not is_many_valued(attribute)
                             for cls in self.model.get_classes() for attribute in cls.attributes),
            associations=self.model.associations,
            enumerations=self.model.get_enumerations(),
            mapper_name=free_name("_Mapper", {type_.name for type_ in self.model.types}),
            model_name=self.model.name,
            dbms=dbms,
            ids=self.get_ids(),
            pk_types=self.get_pk_py_types(),
            table_keys=get_table_keys(self.model),
            fkeys=get_foreign_keys(self.model),
            deferred_fks=get_deferred_fk_associations(self.model),
            sort=sort_by_timestamp,
            concrete_parents=concrete_parents,
            deep_unions=self.get_deep_unions(),
            linked_to_ancestor=self.get_classes_linked_to_an_ancestor(),
            check_constraints=check_constraints,
            methods=methods,
            external_id_keys=external_id_keys,
            composite_keys=composite_keys,
            unique_attributes=unique_attributes,
        )
        # A method of the model is written into the files that take the names of this one with "import *".
        in_methods = {word for cls in self.model.get_classes() for method in cls.methods
                      for word in re.findall(r"\w+", method.code or "")}
        self._write_python("sql_alchemy.py", rendered, keep=_NAMES_FOR_EDITS | in_methods, helpers={"_new_str_id"})
        logger.info("Code generated in the location: %s", self.build_generation_path(file_name="sql_alchemy.py"))
