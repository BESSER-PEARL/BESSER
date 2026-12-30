"""Writes the JPA entity and enumeration classes of a generated Spring Boot project."""

import re
from collections import defaultdict
from typing import List, Tuple

from besser.BUML.metamodel.structural import (
    BinaryAssociation,
    Class,
    DomainModel,
    Enumeration,
    Method,
    MethodImplementationType,
    Property,
)
from besser.generators.association_classes import LinkAssociation, class_links, linked_rows
from besser.generators.attribute_defaults import has_default
from besser.generators.structural_utils import get_foreign_keys
from besser.utilities.generation_trace import trace_source
from besser.generators.spring._sub_generator import SpringSubGenerator, build_environment
from besser.generators.spring.state_machine_method import prepare_state_machine
from besser.generators.spring.java_types import (
    java_default,
    java_type_for,
    java_type_import,
    java_visibility,
    is_many,
    pluralize,
    to_java_accessor_suffix,
    to_java_class_name,
    to_java_field_name,
    to_java_identifier,
    to_json_name,
    to_snake_case,
    validate_java_package,
)

#: An association seen from one of its two sides: (association, source end, target end).
AssociationView = Tuple[BinaryAssociation, Property, Property]

#: Java types Hibernate can auto-generate an identity value for.
GENERATED_ID_TYPES = ("Integer", "Long")



# The editor stores a method's Python code with its header: "def name(self, ...):".
_PYTHON_DEF = re.compile(r"\s*(async\s+)?def\s+\w+\s*\(")

class SpringEntityGenerator(SpringSubGenerator):
    """Generates the ``entity`` package of a Spring Boot project (internal helper)."""

    def __init__(self, model: DomainModel,
                 output_dir: str = "./generated/entity",
                 package_name: str = "com.example.entity"):
        super().__init__(model, output_dir)

        self.package_name: str = validate_java_package(package_name)
        self.association_views: dict[str, List[AssociationView]] = self._build_association_views(model)
        self.relation_owners: dict[BinaryAssociation, str] = self._get_relation_owner_map(model)
        # Class name -> the entities whose tables store its fields, and each of these -> the columns of its table.
        self._tables: defaultdict[str, set[str]] = defaultdict(set)
        self._columns: defaultdict[str, set[str]] = defaultdict(set)
        # The end of an association class -> its column; a table -> the columns of its unique keys.
        self._link_columns: dict[Property, str] = {}
        self._link_keys: defaultdict[str, List[List[str]]] = defaultdict(list)
        self._links_in_json: dict[str, List[AssociationView]] = {}

    def generate(self):
        self._map_tables()
        for enum in sorted(self.enumerations, key=lambda e: e.name):
            self._generate_enum_file(enum)

        for cls in self.classes:
            self._generate_class_file(cls, self.association_views.get(cls.name, []))

    # ------------------------------------------------------------------
    # Associations
    # ------------------------------------------------------------------

    @staticmethod
    def _build_association_views(model: DomainModel) -> dict[str, List[AssociationView]]:
        """Index every navigable association side by the class that owns the field.

        Each binary association yields up to two *directed* views. Handling the
        two ends separately is what makes self-associations come out right: both
        views land in the same class, but with the two distinct role names
        instead of the same one twice.
        """
        views: defaultdict[str, List[AssociationView]] = defaultdict(list)

        for assoc in sorted(model.associations, key=lambda a: a.name):
            ends = sorted(assoc.ends, key=lambda end: (end.name, end.type.name))
            if len(ends) != 2:
                continue
            first, second = ends
            # A field only exists on a side when the opposite end is navigable.
            if second.is_navigable:
                views[first.type.name].append((assoc, first, second))
            if first.is_navigable:
                views[second.type.name].append((assoc, second, first))

        for class_name in views:
            views[class_name].sort(key=lambda view: (view[0].name, view[2].name, view[1].name))

        return dict(views)

    @staticmethod
    def _get_relation_owner_map(model: DomainModel) -> dict[BinaryAssociation, str]:
        """Pick the owning side of the associations where JPA leaves a choice.

        One-to-one and many-to-many bidirectional associations have no natural
        owner, so one has to be elected: without it both sides would emit a
        ``@JoinTable``/``@JoinColumn`` and neither a ``mappedBy``. A one-to-one that
        requires an object belongs to the side that needs it, so that its column
        can be mandatory: the side ``get_foreign_keys`` gives the SQL table. Else
        the end whose role name sorts first wins, which keeps the choice stable
        across runs and works for self-associations too (where both ends share a
        type name but never a role name).
        """
        foreign_keys = get_foreign_keys(model)
        owners: dict[BinaryAssociation, str] = {}

        for assoc in model.associations:
            ends = sorted(assoc.ends, key=lambda end: (end.name, end.type.name))
            if len(ends) != 2:
                continue
            first, second = ends
            first_many = is_many(first.multiplicity)
            second_many = is_many(second.multiplicity)
            ambiguous = (first_many and second_many) or (not first_many and not second_many)
            if ambiguous and first.is_navigable and second.is_navigable:
                owners[assoc] = first.name
                if not first_many and (first.multiplicity.min > 0 or second.multiplicity.min > 0):
                    target = foreign_keys[assoc.name][1]
                    owners[assoc] = first.name if target == second.name else second.name

        return owners

    def _map_tables(self):
        """Find the table of each class: JPA stores an entity and all its subclasses in one table, and the fields
        of an abstract class in the tables of its subclasses."""
        self._tables.clear()
        self._columns.clear()
        for cls in self.concrete_classes():
            line = [cls]
            while parents := line[-1].parents() - set(line):
                line.append(min(parents, key=lambda parent: parent.name))  # the one the Java class extends
            table = [member.name for member in line if not member.is_abstract][-1]
            for member in line:
                self._tables[member.name].add(table)
                self._columns[table].update(to_snake_case(attr.name) for attr in member.attributes)
        self._map_links()

    def _map_links(self):
        """Name the foreign keys of the association classes and find the table with the unique key of each: the
        same two objects are linked once, and an object whose opposite end holds one object is linked once."""
        self._link_columns.clear()
        self._link_keys.clear()
        for cls in self.classes:
            links = class_links(cls)
            for link in links:
                self._link_columns[link.role] = self._foreign_key_column(cls, link.role)
            for table in self._tables[cls.name] if links else ():
                self._link_keys[table].extend(
                    [[self._link_columns[link.role]] for link in links if link.is_unique]
                    or [[self._link_columns[link.role] for link in links]])

    def _has_table(self, cls: Class) -> bool:
        """Whether the entity ``cls`` names its table: Hibernate 6.6 refuses ``@Table`` on the subclass of an entity."""
        return cls.name in self._tables[cls.name]

    def _foreign_key_column(self, holder: Class, role: Property) -> str:
        """The column of the table of ``holder`` that stores the end ``role``.

        It is named after the role, as two associations may lead to the same class (the origin and the
        destination of a flight), and gives way to any other column of that name in the table.
        """
        tables = [self._columns[table] for table in self._tables[holder.name]]
        column = f"{to_snake_case(role.name)}_id"
        while any(column in columns for columns in tables):
            column += "_fk"
        for columns in tables:
            columns.add(column)
        return column

    def _shown_links(self, cls: Class) -> List[AssociationView]:
        """The links the JSON of an object of type ``cls`` can show: those of the class, of its parents and, as the
        object may be of a subclass, of its subclasses."""
        if cls.name not in self._links_in_json:
            family = {cls, *cls.all_parents(), *cls.all_specializations()}
            self._links_in_json[cls.name] = [
                view for member in sorted(family, key=lambda c: c.name)
                for view in self.association_views.get(member.name, [])
                # The rows of an association class are @JsonIgnore
                if not isinstance(view[0], LinkAssociation) or view[2] is view[0].role]
        return self._links_in_json[cls.name]

    def _links_that_lead_back(self, cls: Class) -> List[str]:
        """The JSON names of the links of ``cls`` that can lead back to themselves, sorted: an object that is shown
        as the link of another one leaves them out, or the answer would never end."""
        def leads_back(link: AssociationView) -> bool:
            reached = [link[2].type]
            for linked in reached:  # grows while it is read
                for view in self._shown_links(linked):
                    if view is link:
                        return True
                    if view[2].type not in reached:
                        reached.append(view[2].type)
            return False

        return sorted({to_json_name(link[2].name) for link in self._shown_links(cls) if leads_back(link)})

    def _prepare_relations(self, views: List[AssociationView]) -> List[dict]:
        relations: List[dict] = []

        for assoc, source, target in views:
            bidirectional: bool = source.is_navigable and target.is_navigable
            source_many: bool = is_many(source.multiplicity)
            target_many: bool = is_many(target.multiplicity)

            relation: str | None = None
            mapped_by: str | None = None
            owning: bool = True

            if not source_many and not target_many:
                relation = "OneToOne"
                if bidirectional and self.relation_owners.get(assoc) != source.name:
                    owning = False
                    mapped_by = to_java_field_name(source.name)
            elif not source_many and target_many:
                relation = "OneToMany"
                if bidirectional:
                    owning = False
                    mapped_by = to_java_field_name(source.name)
            elif source_many and not target_many:
                relation = "ManyToOne"
            else:
                relation = "ManyToMany"
                if bidirectional and self.relation_owners.get(assoc) != source.name:
                    owning = False
                    mapped_by = to_java_field_name(source.name)

            target_type: str = to_java_class_name(target.type.name)
            join_table: str = to_snake_case(assoc.name)

            required: bool = target in self.required_ends
            settings = f'(mappedBy = "{mapped_by}")' if mapped_by else "(optional = false)" if required else ""
            annotations: List[str] = [f"@{relation}{settings}"]
            if isinstance(assoc, LinkAssociation):
                if target is assoc.role:
                    annotations = ["@ManyToOne(optional = false)",
                                   f'@JoinColumn(name = "{self._link_columns[target]}", nullable = false)']
                else:
                    # A link goes with the objects it links. It shows them in JSON; they do not show it.
                    annotations = [f'@OneToMany(mappedBy = "{mapped_by}", cascade = CascadeType.REMOVE)', "@JsonIgnore"]
            elif owning and relation != "ManyToMany":
                # A unidirectional @OneToMany puts the foreign key in the target
                # table, pointing back at the source.
                join_column = (self._foreign_key_column(target.type, source) if relation == "OneToMany"
                               else self._foreign_key_column(source.type, target))
                annotations.append(f'@JoinColumn(name = "{join_column}"{", nullable = false" if required else ""})')
            elif relation == "ManyToMany" and owning:
                annotations.append(
                    f'@JoinTable(name = "{join_table}",\n'
                    f'        joinColumns = @JoinColumn(name = "{to_snake_case(source.name)}_id"),\n'
                    f'        inverseJoinColumns = @JoinColumn(name = "{to_snake_case(target.name)}_id"))'
                )

            hidden_in_json = ([] if isinstance(assoc, LinkAssociation) and target is not assoc.role
                              else self._links_that_lead_back(target.type))

            relations.append({
                "element": assoc,
                "hidden_in_json": hidden_in_json,
                "assoc": join_table,
                "source_property": to_java_field_name(source.name),
                "target_property": to_java_field_name(target.name),
                "annotations": annotations,
                "relation": relation,
                "mapped_by": mapped_by,
                "owning": owning,
                "is_list": target_many,
                "type": f"List<{target_type}>" if target_many else target_type,
                "accessor": to_java_accessor_suffix(target.name),
            })

        return relations

    @staticmethod
    def _prepare_linked(cls: Class) -> List[dict]:
        """The objects at the other ends of the association classes that link ``cls``, read from the links."""
        return [{
            "element": link.other.end,
            "accessor": to_java_accessor_suffix(link.other.end.name),
            "type": to_java_class_name(link.other.end.type.name),
            "is_list": is_many(link.other.end.multiplicity),
            "rows": to_java_field_name(link.rows.name),
            "link_type": to_java_class_name(link.link_class.name),
            "link_accessor": to_java_accessor_suffix(link.other.role.name),
        } for link in linked_rows(cls) if link.other.end.is_navigable]

    # ------------------------------------------------------------------
    # Classes
    # ------------------------------------------------------------------

    def _generate_class_file(self, cls: Class, views: List[AssociationView]):
        class_name: str = to_java_class_name(cls.name)
        env = build_environment(trim_blocks=True, lstrip_blocks=True)
        entity_template = env.get_template("entity.java.j2")

        relations: List[dict] = self._prepare_relations(views)
        linked: List[dict] = self._prepare_linked(cls)
        attributes: List[dict] = sorted(
            self._prepare_attributes(cls),
            key=lambda a: (not a["is_id"], not a["is_enum"], not a["is_list"], a["name"]),
        )
        imports: set[str] = self._get_mapping_imports(cls, attributes).union(
            self._get_specific_imports_for_class(cls, relations)
        )
        parents = sorted(cls.parents(), key=lambda parent: parent.name)
        if len(parents) > 1:
            self.warn(f"{cls.name} extends {parents[0].name} only: a Java class has one parent. The attributes, "
                      f"links and methods of {' and '.join(parent.name for parent in parents[1:])} are left out")
        methods: List[dict] = self._without_accessors(cls, self._prepare_methods(cls), attributes, relations, linked)
        machines: List[dict] = [method["machine"] for method in methods if method["machine"]]
        if machines:
            imports |= {"jakarta.persistence.Column", "jakarta.persistence.EnumType", "jakarta.persistence.Enumerated"}
        # Jackson serializes every getter-shaped method of an entity the controllers return: a method that
        # throws or fires a transition must not run on each GET.
        if any(method["unsupported"] or method["machine"] for method in methods):
            imports.add("com.fasterxml.jackson.annotation.JsonIgnore")

        if linked_rows(cls):
            imports |= {"com.fasterxml.jackson.annotation.JsonIgnore", "jakarta.persistence.CascadeType"}
        unique_keys = self._link_keys.get(cls.name, [])
        if unique_keys:
            imports.add("jakarta.persistence.UniqueConstraint")

        context = {
            "class_name": class_name,
            "package_name": self.package_name,
            "imports": sorted(imports),
            "is_abstract": cls.is_abstract,
            "table_name": pluralize(to_snake_case(cls.name)) if self._has_table(cls) else None,
            "parent": to_java_class_name(parents[0].name) if parents else None,
            "attributes": attributes,
            "methods": methods,
            "machines": machines,
            "relations": relations,
            "linked": linked,
            "unique_keys": unique_keys,
        }

        self.write(f"{class_name}.java", entity_template.render(**context),
                   trace_source(cls, "entity.java.j2#class"))

    def _prepare_attributes(self, cls: Class) -> List[dict]:
        attributes: List[dict] = []

        for attr in cls.attributes:
            is_enum: bool = isinstance(attr.type, Enumeration) or any(
                attr.type.name == enum.name for enum in self.enumerations
            )
            is_list: bool = is_many(attr.multiplicity)
            attr_type: str = java_type_for(attr.type, self.model_type_names)
            if is_list:
                attr_type = f"List<{attr_type}>"

            attributes.append({
                "element": attr,
                "is_id": attr.is_id,
                # Hibernate can only auto-generate identifiers of an integral
                # type; a natural key such as an ISBN is supplied by the caller.
                "is_generated": attr.is_id and attr_type in GENERATED_ID_TYPES,
                "column_name": to_snake_case(attr.name),
                "is_optional": attr.is_optional,
                # A str column's maximum length (@Column(length = n)); a collection has no single column
                "max_length": attr.max_length if not is_list else None,
                # A float column with a precision is a DECIMAL(p, s); the Java type stays Double
                "decimal": (f"DECIMAL({attr.precision}, {attr.scale})"
                            if attr.precision is not None and not is_list else None),
                "is_enum": is_enum,
                "is_list": is_list,
                # Rendered as a prefix so that package-private access (which has
                # no Java keyword) does not leave a stray space in the declaration.
                "visibility": f"{java_visibility(attr.visibility)} ".lstrip(),
                "type": attr_type,
                "name": to_java_field_name(attr.name),
                "accessor": to_java_accessor_suffix(attr.name),
                "default_value": java_default(attr, self.model_type_names) if has_default(attr) else "",
            })

        return attributes

    def _prepare_methods(self, cls: Class) -> List[dict]:
        methods: List[dict] = []

        for method in sorted(cls.methods, key=lambda m: m.name):
            parameters = [
                {
                    "name": to_java_identifier(parameter.name),
                    "type": java_type_for(parameter.type, self.model_type_names),
                }
                for parameter in method.parameters
            ]

            machine, unsupported = None, self._untranslated_body(method)
            if unsupported is None and method.implementation_type == MethodImplementationType.STATE_MACHINE:
                machine = prepare_state_machine(method, cls.name, self.warn)
            if unsupported:
                self.warn(f"{cls.name}.{method.name}(): {unsupported}; "
                          "the generated method throws UnsupportedOperationException")

            methods.append({
                "element": method,
                "name": to_java_identifier(method.name),
                "visibility": java_visibility(method.visibility) or "public",
                "return_type": java_type_for(method.type, self.model_type_names) if method.type else "void",
                "unsupported": unsupported,
                "machine": machine,
                "code": None if unsupported or machine else (method.code or "").strip() or None,
                "parameters": parameters,
            })

        return methods

    def _without_accessors(self, cls: Class, methods: List[dict], *members: List[dict]) -> List[dict]:
        """``methods`` without those the entity has already as the getter or setter of one of ``members``: Java
        refuses two methods with one name and the same parameter types."""
        accessors = {accessor for group in members for member in group
                     for accessor in ((f"get{member['accessor']}",), (f"set{member['accessor']}", member["type"]))}
        kept = []
        for method in methods:
            if (method["name"], *(parameter["type"] for parameter in method["parameters"])) not in accessors:
                kept.append(method)
            elif method["code"] or method["unsupported"] or method["machine"]:
                self.warn(f"{cls.name}.{method['name']}(): its body in the model is left out, the entity has the "
                          "generated accessor of that name")
        return kept

    def _untranslated_body(self, method: Method) -> str | None:
        """str | None: Why the method's body in the model cannot become Java, or None when it can.

        A body written in Python (the editor's method code, a ``def`` header) or BAL has no translation to Java,
        so it is never copied into the Java source. Any other body is taken as Java and copied as before.
        """
        if method.implementation_type == MethodImplementationType.STATE_MACHINE:
            if method.state_machine is None:
                return "its state machine is not part of the model the project was generated from"
            if not method.state_machine.states:
                return "its state machine has no states"
            return None
        if not (method.code or "").strip():
            return None
        if method.implementation_type == MethodImplementationType.BAL:
            return "its body in the model is BESSER Action Language (BAL) code, which is not translated to Java"
        if _PYTHON_DEF.match(method.code):
            return "its body in the model is Python code, which is not translated to Java"
        return None

    # ------------------------------------------------------------------
    # Enumerations
    # ------------------------------------------------------------------

    def _generate_enum_file(self, enum: Enumeration):
        enum_name: str = to_java_class_name(enum.name)
        env = build_environment()
        enum_template = env.get_template("enum.java.j2")

        context = {
            "package_name": self.package_name,
            "name": enum_name,
            # ``literals`` is a set: sorting keeps consecutive runs identical.
            "literals": sorted(
                (to_java_identifier(literal.name) for literal in enum.literals)
            ),
        }

        self.write(f"{enum_name}.java", enum_template.render(**context),
                   trace_source(enum, "enum.java.j2#enumeration"))

    # ------------------------------------------------------------------
    # Imports
    # ------------------------------------------------------------------

    def _get_mapping_imports(self, cls: Class, attributes: List[dict]) -> set[str]:
        """The ``jakarta.persistence`` imports the class mapping actually uses."""
        if cls.is_abstract:
            imports = {"jakarta.persistence.MappedSuperclass"}
        else:
            imports = {"jakarta.persistence.Entity"}
            if self._has_table(cls):
                imports.add("jakarta.persistence.Table")

        if any(attr["is_id"] for attr in attributes):
            imports.add("jakarta.persistence.Id")
        if any(attr["is_generated"] for attr in attributes):
            imports.add("jakarta.persistence.GeneratedValue")
            imports.add("jakarta.persistence.GenerationType")
        if any(not attr["is_enum"] or not attr["is_optional"] for attr in attributes):
            imports.add("jakarta.persistence.Column")

        return imports

    def _get_specific_imports_for_class(self, cls: Class, relations: List[dict]) -> set[str]:
        imports: set[str] = set()

        if any(isinstance(attr.type, Enumeration) or
               any(attr.type.name == enum.name for enum in self.enumerations)
               for attr in cls.attributes):
            imports.add("jakarta.persistence.Enumerated")
            imports.add("jakarta.persistence.EnumType")

        for attr in cls.attributes:
            type_import = java_type_import(java_type_for(attr.type, self.model_type_names))
            if type_import:
                imports.add(type_import)

            if is_many(attr.multiplicity):
                imports.add("java.util.List")
                imports.add("java.util.ArrayList")
                if has_default(attr):
                    imports.add("java.util.Arrays")

        for method in cls.methods:
            if method.type:
                type_import = java_type_import(java_type_for(method.type, self.model_type_names))
                if type_import:
                    imports.add(type_import)
            for parameter in method.parameters:
                type_import = java_type_import(java_type_for(parameter.type, self.model_type_names))
                if type_import:
                    imports.add(type_import)

        for relation in relations:
            if relation["hidden_in_json"]:
                imports.add("com.fasterxml.jackson.annotation.JsonIgnoreProperties")
            if relation["is_list"]:
                imports.add("java.util.List")
                imports.add("java.util.ArrayList")
            if relation["relation"] == "OneToOne":
                imports.add("jakarta.persistence.OneToOne")
                if relation["owning"]:
                    imports.add("jakarta.persistence.JoinColumn")
            if relation["relation"] == "OneToMany":
                imports.add("jakarta.persistence.OneToMany")
                if relation["owning"]:
                    imports.add("jakarta.persistence.JoinColumn")
            if relation["relation"] == "ManyToOne":
                imports.add("jakarta.persistence.ManyToOne")
                imports.add("jakarta.persistence.JoinColumn")
            if relation["relation"] == "ManyToMany":
                imports.add("jakarta.persistence.ManyToMany")
                if relation["owning"]:
                    imports.add("jakarta.persistence.JoinTable")
                    imports.add("jakarta.persistence.JoinColumn")

        return imports
