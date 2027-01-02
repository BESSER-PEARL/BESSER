import logging
import os
import re
from collections import deque
from datetime import datetime, time, timedelta, timezone

from besser.BUML.metamodel.structural import (
    DomainModel, Class, Enumeration, AssociationClass,
)
from besser.BUML.metamodel.traceability.traceability import model_elements
from besser.generators import GeneratorInterface
from besser.generators.attribute_defaults import TEMPORAL_TYPES, has_default, temporal_default
from besser.generators.default_literals import InvalidDefaultValueError, enum_member, python_default
from besser.generators.structural_utils import external_id_key, get_deferred_fk_associations, get_foreign_keys
from besser.utilities.generation_trace import traced_environment
from besser.utilities.utils import sort_by_timestamp

logger = logging.getLogger(__name__)

NO_USER_CLASS = ("No class of this model is the user class (see user_root): signed-in users can read every table, and "
                 "nobody can write through the API. Add policies to allow it.")


class SupabaseGenerator(GeneratorInterface):
    """
    Generates Supabase-flavored Postgres DDL for a BUML DomainModel.

    Conventions:
      - Every attribute with ``is_id=True`` becomes ``UUID PRIMARY KEY DEFAULT
        gen_random_uuid()`` -- except on the user-root class, where the id
        instead ``REFERENCES auth.users(id) ON DELETE CASCADE`` (no default).
        A class with no ``is_id`` attribute uses its attribute named ``id`` as
        that key, or gets an ``"id"`` key column added when it has none.
      - FK columns are UUIDs that reference the key column of their target.
      - A subclass gets a table of its own, with the columns, the key and the
        FKs it inherits. A foreign key or junction table of a parent class
        refers to the rows of the parent's own table.
      - The user-root class (default: the one named "User") is materialized as
        ``public.<name>`` mirroring ``auth.users`` via a ``handle_new_user``
        trigger. That trigger inserts only the key, so the other columns of
        the table are nullable whatever their multiplicity.
      - Any class reachable from the user-root via associations, own or
        inherited, and every subclass of one or of the user-root gets a
        denormalized ``user_id UUID`` column referencing ``public.<user_root>``,
        and RLS policies keyed on ``auth.uid() = user_id``. That column is the
        association FK pointing AT the user-root as well; a class with several
        has a column for each of the others.
      - A user links their records only to rows they can read: the trigger
        ``check_linked_rows`` asks the policies, which a foreign key does not.
      - Every other table is shared: RLS with one policy, read for signed-in
        users. Without a user-root that is every table, with a warning.
      - A new table gets its RLS, grants and policies in the statement that
        creates it. A table that exists keeps its grants and, when it has RLS,
        its policies: the file stops when they do not fit the model, or when
        the column with the owner of each row is missing.
      - All identifiers are double-quoted in DDL and escaped (``"`` doubled to
        ``""``) before reaching the template, so a malicious model name cannot
        break out of the quoted identifier and inject DDL.
      - Enum literal values are escaped (``'`` doubled to ``''``) for the
        single-quoted ``CREATE TYPE ... AS ENUM`` string.

    Attributes:
        traced_files (dict[str, FileTrace]): After ``generate()``, the migration file with the lines rendered
            from each class, attribute, association (junction table or foreign key), enumeration and literal
            that has an ``id``. The file name carries a timestamp, so it is the key.
    """

    POSTGRES_TYPES = {
        "str": "TEXT",
        "int": "INTEGER",
        "float": "DOUBLE PRECISION",
        "bool": "BOOLEAN",
        "date": "DATE",
        "time": "TIME",
        "datetime": "TIMESTAMPTZ",
        "timedelta": "INTERVAL",
        "any": "JSONB",
    }

    def __init__(self, model: DomainModel, output_dir: str = None, user_root: str = "User"):
        """
        Args:
            model: Source BUML domain model.
            output_dir: Where to write the generated ``.sql`` file. Defaults
                to ``./output``.
            user_root: Name of the class that mirrors ``auth.users``. Pass
                ``None`` for a schema without a user table; every table is
                then readable by signed-in users and writable by nobody.
        """
        super().__init__(model, output_dir)
        self.user_root_name = user_root

    # ---------------- Sanitization helpers ----------------
    #
    # Every name flowing into the SQL template passes through one of these
    # helpers in the generator (not the template), so the template can render
    # values verbatim without re-escaping. ``_safe_ident`` is the boundary for
    # any value that appears inside a double-quoted identifier ("..."), and
    # ``_safe_string`` is the boundary for any value that appears inside a
    # single-quoted string literal ('...'). NUL / CR / LF are rejected outright
    # -- they cannot appear in valid identifiers or single-line literals, and
    # would almost certainly be an injection or a corrupted model.

    @staticmethod
    def _reject_control_chars(value: str, kind: str) -> str:
        if any(c in value for c in ("\0", "\n", "\r")):
            raise ValueError(
                f"Invalid character (NUL/CR/LF) in {kind}: {value!r}"
            )
        return value

    @classmethod
    def _safe_ident(cls, name: str) -> str:
        """Escape ``name`` for inclusion inside a double-quoted Postgres identifier."""
        return cls._reject_control_chars(name, "identifier").replace('"', '""')

    @classmethod
    def _safe_string(cls, value: str) -> str:
        """Escape ``value`` for inclusion inside a single-quoted Postgres string literal."""
        return cls._reject_control_chars(value, "string literal").replace("'", "''")

    def _dollar_quote(self):
        """The mark around the blocks of the file: no name or default in the model contains it, so none can end one."""
        names = " ".join(f"{getattr(element, 'name', None)} {getattr(element, 'default_value', None)}"
                         for element in model_elements(self.model))
        return next(quote for quote in map("$BESSER{}$".format, ["", *range(len(names))]) if quote not in names)

    # ---------------- Model introspection ----------------

    def _find_user_root(self):
        """Return the Class named ``self.user_root_name``, or None."""
        if self.user_root_name is None:
            return None
        for cls in self.model.get_classes():
            if cls.name == self.user_root_name:
                return cls
        return None

    def _per_user_classes(self, user_root):
        """Classes reachable from user_root via associations, with their subclasses (excluding user_root itself)."""
        if user_root is None:
            return set()
        reachable = set()
        seen = {user_root}
        queue = deque([user_root])
        while queue:
            cur = queue.popleft()
            neighbors = [end.type for end in cur.all_association_ends()]
            for neighbor in [*neighbors, *cur.specializations()]:
                if isinstance(neighbor, Class) and neighbor not in seen:
                    seen.add(neighbor)
                    reachable.add(neighbor)
                    queue.append(neighbor)
        return reachable

    def _pg_type(self, attr):
        """Map a BUML attribute to its Postgres type (already safe-quoted for enums)."""
        if isinstance(attr.type, Enumeration):
            return f'"{self._safe_ident(attr.type.name.lower())}"'
        if attr.type.name == "str" and attr.max_length is not None:
            return f"VARCHAR({attr.max_length})"
        if attr.type.name == "float" and attr.precision is not None:
            return f"NUMERIC({attr.precision}, {attr.scale})"
        return self.POSTGRES_TYPES.get(attr.type.name, "TEXT")

    def _default_clause(self, attr):
        """The ``DEFAULT`` of the column of ``attr``. No text, after a warning, when the default has no value in SQL:
        that of ``any``, of a custom type, of several values, or a text such as "now" for a date.

        Raises:
            InvalidDefaultValueError: The default is no value of the type of the attribute.
        """
        if not has_default(attr):
            return ""
        raw, name, owner = attr.default_value, attr.type.name, f"{attr.owner.name}.{attr.name}"
        is_enum = isinstance(attr.type, Enumeration)
        if attr.multiplicity.max > 1 or not is_enum and name not in {"str", "int", "float", "bool", *TEMPORAL_TYPES}:
            logger.warning("Supabase: the default %r of %s cannot be written in SQL, so the column gets none.", raw, owner)
            return ""
        if is_enum:
            text = enum_member(getattr(raw, "name", raw), name, members=attr.type.literals, owner=owner)
        elif name in TEMPORAL_TYPES:
            try:
                text = self._temporal_text(temporal_default(raw, name, owner=owner))
            except InvalidDefaultValueError as error:
                logger.warning("Supabase: %s. The column gets no default.", error)
                return ""
        elif name == "str":
            text = str(raw)
        else:
            literal = python_default(raw, name, owner=owner).lower()
            if literal in ("nan", "inf", "-inf"):
                raise InvalidDefaultValueError(f"default value {raw!r} for {owner} is not a finite number")
            return f" DEFAULT {literal}"
        if "\0" in text:
            raise InvalidDefaultValueError(f"default value {raw!r} for {owner} contains a NUL character")
        return " DEFAULT '{}'".format(text.replace("'", "''"))

    @staticmethod
    def _temporal_text(value):
        """A date, time or duration as PostgreSQL reads it. A moment without a time zone is in UTC."""
        if isinstance(value, timedelta):
            return f"{value.days} days {value.seconds}.{value.microseconds:06} seconds"
        if isinstance(value, datetime):
            return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat(" ")
        return value.replace(tzinfo=None).isoformat() if isinstance(value, time) else value.isoformat()

    def _range_check(self, attr):
        """The ``CHECK`` of the value range of ``attr``, or no text."""
        if attr.multiplicity.max > 1 or attr.is_derived:
            return ""
        name = f'"{self._safe_ident(attr.name)}"'
        bounds = [f"{name} {operator} {bound!r}" for operator, bound in ((">=", attr.min_value), ("<=", attr.max_value))
                  if bound is not None]
        return f" CHECK ({' AND '.join(bounds)})" if bounds else ""

    def _unique_keys(self, cls, is_per_user):
        """The ``UNIQUE`` constraints of the external ids in the table of ``cls``, its own and those it inherits.

        A table of users holds the records of all of them: there an external id is unique among the records of one
        user, who could otherwise neither use nor see why they cannot use a value another user has."""
        for owner in [*sorted(cls.all_parents(), key=lambda parent: parent.name), cls]:
            attributes = external_id_key(owner)
            if not attributes or self._key_attribute(cls) in attributes:
                continue  # a key that holds the primary key is unique already
            columns = [attr.name for attr in attributes if not (is_per_user and attr.name == "user_id")]
            yield 'UNIQUE ("{}")'.format('", "'.join(map(self._safe_ident, ["user_id"] * is_per_user + columns)))

    def _owner_end(self, cls, user_root, fkeys):
        """The end to the user class that the column ``user_id`` of the table of ``cls`` stores, or None. Of several it
        is one the topmost class has, so that a subclass has the same owner; of these the one named ``user``, else a
        required one, else the first by name. A user and its subclasses are users: their links lead to other ones."""
        if cls is user_root or user_root in cls.all_parents():
            return None
        held = [(len(owner.all_parents()), end.name != "user", end.multiplicity.min == 0, end.name, end)
                for owner, end in self._ends_to_user(cls, user_root, fkeys)]
        return min(held, key=lambda link: link[:-1])[-1] if held else None

    @staticmethod
    def _ends_to_user(cls, user_root, fkeys):
        """``(class, end)`` of each foreign key to the user class that ``cls`` has, its own and those it inherits."""
        return [(owner, end) for owner in (cls, *cls.all_parents()) for association in owner.associations
                for end in association.ends
                if end.type is user_root and fkeys.get(association.name) == [owner.name, end.name]]

    def _links_that_wait(self, user_root, fkeys):
        """The associations whose foreign key is nullable although the end is required: in a circle of classes that
        require each other, nobody could save a first row. A circle through the user class is none: signing up
        makes the row of the user, without its links."""
        requires = {}
        for association in self.model.associations:
            holder_name, end_name = fkeys.get(association.name, (None, None))
            for end in association.ends:
                if end.name == end_name and end.multiplicity.min > 0 and end.type is not user_root:
                    holder = self.model.get_class_by_name(holder_name)
                    for cls in {holder, *holder.all_specializations()} - {user_root}:
                        requires.setdefault(cls, {})[association.name] = end.type
        waiting = set()
        for name in get_deferred_fk_associations(self.model):
            holders = {cls for cls, links in requires.items() if name in links}
            reached = [requires[cls][name] for cls in holders]
            for cls in reached:  # grows while it is read
                reached.extend(target for target in requires.get(cls, {}).values() if target not in reached)
            if holders.intersection(reached):
                waiting.add(name)
        return waiting

    def _classes_for_emit(self, user_root):
        """
        Regular classes, user-root first so inline FKs to it resolve.
        Association classes are skipped (not yet supported).
        """
        classes = [
            c for c in self.model.classes_sorted_by_inheritance()
            if not isinstance(c, AssociationClass)
        ]
        if user_root is not None and user_root in classes:
            classes.remove(user_root)
            classes.insert(0, user_root)
        return classes

    def _table_name(self, cls):
        """Pre-escaped, lowercased class name, ready to drop inside ``"..."``."""
        return self._safe_ident(cls.name.lower())

    @classmethod
    def _key_attribute(cls, class_):
        """The attribute that is the primary key of the table of ``class_``: its ``is_id`` attribute, else the one
        named ``id``, else the inherited key, else None (the table then gets an ``"id"`` column of its own)."""
        plain_id = next((attr for attr in class_.attributes if attr.name == "id"), None)
        key = next((attr for attr in class_.attributes if attr.is_id), plain_id)
        inherited = (cls._key_attribute(parent) for parent in sorted(class_.parents(), key=lambda p: p.name))
        return key or next(filter(None, inherited), None)

    @staticmethod
    def _attributes(cls):
        """The attributes that are columns of the table of ``cls``: the inherited ones, then its own."""
        by_name = {}
        for owner in [*sorted(cls.all_parents(), key=lambda parent: (len(parent.all_parents()), parent.name)), cls]:
            by_name.update((attr.name, attr) for attr in sort_by_timestamp(owner.attributes))
        return list(by_name.values())

    def _key_column(self, cls):
        """Pre-escaped name of the primary key column of the table of ``cls``."""
        key = self._key_attribute(cls)
        return self._safe_ident(key.name) if key else "id"

    def _access(self, table, owner):
        """The names the template needs for the grants and policies of ``table``, for an identifier and for a string.
        ``owner`` is the column with the user a row belongs to, None for a shared table.

        PostgreSQL cuts a name after 63 bytes, which would give the policies of a table one name: the table name in
        them (``prefix``) leaves room for the longest ending, ``_select_shared``."""
        prefix = table.encode()[:63 - len("_select_shared")].decode(errors="ignore")
        return {
            "name": self._safe_ident(table), "literal": self._safe_string(table),
            "prefix": self._safe_ident(prefix), "prefix_literal": self._safe_string(prefix),
            "owner": owner and self._safe_ident(owner), "owner_literal": owner and self._safe_string(owner),
        }

    def _references(self, cls, on_delete=" ON DELETE CASCADE"):
        """The ``REFERENCES`` clause of a foreign key to the table of ``cls``."""
        return f'REFERENCES public."{self._table_name(cls)}"("{self._key_column(cls)}"){on_delete}'

    @staticmethod
    def _end_column(end, is_per_user, attributes=()):
        """Name of the column that references the class at ``end``, which is not the owner of the row. In a table of
        the user's records ``user_id`` is the owner: an end ``user`` gets its class in the name. A column named like
        one of the ``attributes`` of the table gets ``_fk`` at the end."""
        name = f"{end.name}_id"
        if is_per_user and name == "user_id":
            name = f"{end.name}_{end.type.name.lower()}_id"
        while any(name == attribute.name for attribute in attributes):
            name += "_fk"
        return name

    def _link_check(self, column, cls):
        """The arguments of the trigger that checks the rows of ``cls`` that ``column`` refers to."""
        key = self._key_attribute(cls)
        return ", ".join(f"'{self._safe_string(name)}'" for name in (column, cls.name.lower(), key.name if key else "id"))

    # ---------------- Column / table builders ----------------

    def _build_table_columns(self, cls, user_root, per_user, fkeys):
        """Return the column-definition strings of a class and, for each, ``(element, trace label)``: the
        attribute it is generated from, or ``(None, ...)`` for a column the generator adds."""
        is_user_root = (user_root is not None and cls is user_root)
        cols = []
        elements = []
        key = self._key_attribute(cls)
        # The attribute that is the denormalized user_id as well, such as the key of a user-root called "user_id" in
        # its subclass.
        owner = next((attr for attr in self._attributes(cls) if cls in per_user and attr.name == "user_id"), None)
        inherited = owner is not None and owner in self._attributes(user_root)
        # As an identifier it would allow one record per user, unless it is the key a subclass has from the user class.
        if owner and (not inherited if owner.is_id else inherited or owner.type.name != "str"):
            raise ValueError(
                f"Attribute 'user_id' of class '{owner.owner.name}' takes the name of the column that holds the owner "
                f"of each record in the table of '{cls.name}'. Rename the attribute."
            )
        user_end = self._owner_end(cls, user_root, fkeys) if cls in per_user else None
        one_for_each_user = " UNIQUE" if user_end and all(
            end.multiplicity.max == 1 for end in user_end.owner.ends) else ""
        if key is not None and not key.is_id:
            logger.warning(
                "Supabase: class %s has no is_id attribute; using its 'id' "
                "attribute as the UUID primary key", cls.name,
            )

        for attr in self._attributes(cls):
            attr_name = self._safe_ident(attr.name)
            if attr is key:
                if is_user_root:
                    cols.append(
                        f'"{attr_name}" UUID PRIMARY KEY '
                        f'REFERENCES auth.users(id) ON DELETE CASCADE'
                    )
                elif attr is owner:
                    cols.append(f'"user_id" UUID PRIMARY KEY {self._references(user_root)}')
                else:
                    cols.append(
                        f'"{attr_name}" UUID PRIMARY KEY DEFAULT gen_random_uuid()'
                    )
            elif attr is owner:
                unique = " UNIQUE" if attr.is_id else one_for_each_user
                cols.append(f'"user_id" UUID NOT NULL{unique} {self._references(user_root)}')
            elif attr.is_id and attr not in cls.attributes:
                cols.append(f'"{attr_name}" UUID NOT NULL UNIQUE DEFAULT gen_random_uuid()')
            else:
                # handle_new_user inserts the key alone: a mandatory column would refuse every sign-up.
                null_clause = "" if attr.is_optional or is_user_root else " NOT NULL"
                cols.append(f'"{attr_name}" {self._pg_type(attr)}{self._default_clause(attr)}{null_clause}'
                            f'{self._range_check(attr)}')
            elements.append((attr, "attribute"))

        # The user-root MUST have an id column referencing auth.users. If the
        # modeler forgot is_id on every attribute, force-emit the canonical id
        # so the auth integration doesn't silently break.
        if is_user_root and key is None:
            cols.insert(
                0,
                '"id" UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE',
            )
            elements.insert(0, (None, "column"))
        # Every FK and junction column references the key of its table, so a
        # class modelled without is_id still needs a surrogate one.
        elif key is None:
            cols.insert(0, '"id" UUID PRIMARY KEY DEFAULT gen_random_uuid()')
            elements.insert(0, (None, "column"))

        # Denormalized user_id for per-user classes (skip the user-root itself)
        if cls in per_user and owner is None:
            cols.append(f'"user_id" UUID NOT NULL{one_for_each_user} {self._references(user_root)}')
            elements.append((None, "column"))

        for unique_key in self._unique_keys(cls, cls in per_user):  # last so constraints follow columns
            cols.append(unique_key)
            elements.append((None, "column"))

        return cols, elements

    def _junction_tables(self, user_root, per_user):
        """
        Yield junction-table specs for each binary M:N association.

        A junction has two FK columns (one per endpoint) forming a composite
        PK. If either endpoint is the user-root or per-user, the junction is
        also per-user and gets a denormalized ``user_id`` (unless one of the
        FK columns is already named ``user_id``, in which case it does
        double duty).
        """
        for assoc in sorted(self.model.associations, key=lambda association: association.name):
            if len(assoc.ends) != 2:
                continue
            ends = sorted(assoc.ends, key=lambda end: end.name)
            if not all(e.multiplicity.max > 1 for e in ends):
                continue  # not M:N
            if any(isinstance(end.type, AssociationClass) for end in ends):
                continue  # no table to refer to (see _left_out)

            is_per_user = any(
                (user_root is not None and e.type is user_root) or e.type in per_user
                for e in ends
            )

            cols = []
            elements = []
            fk_col_names = []
            for end in ends:
                col_name = self._safe_ident(self._end_column(end, is_per_user and end.type is not user_root))
                fk_col_names.append(col_name)
                cols.append(f'"{col_name}" UUID NOT NULL {self._references(end.type)}')
                elements.append((end, "association_end"))

            # Denormalize user_id unless an FK column is already named user_id
            if is_per_user and "user_id" not in fk_col_names:
                cols.append(f'"user_id" UUID NOT NULL {self._references(user_root)}')
                elements.append((None, "column"))

            # Composite PK on the two FK columns (last so constraints follow columns)
            pk_cols = ", ".join(f'"{c}"' for c in fk_col_names)
            cols.append(f"PRIMARY KEY ({pk_cols})")
            elements.append((None, "column"))

            yield {
                **self._access(assoc.name.lower(), "user_id" if is_per_user else None),
                "cls": None,
                "element": assoc,
                "column_elements": elements,
                "columns": cols,
                "is_per_user": is_per_user,
                "fk_col_names": fk_col_names,
                "links": [self._link_check(self._end_column(end, is_per_user), end.type)
                          for end in ends if is_per_user and end.type is not user_root],
            }

    @staticmethod
    def _one_for_each_name(tables):
        """``tables`` without those whose name an earlier one has, and a warning for each that is left out. PostgreSQL
        cuts a name after 63 bytes, and ``CREATE TABLE IF NOT EXISTS`` would silently skip the second table."""
        by_name, warnings = {}, []
        for table in tables:
            first = by_name.setdefault(table["element"].name.lower().encode()[:63], table)
            if first is not table:
                warnings.append(f"'{table['element'].name}' has no table of its own: the table of "
                                f"'{first['element'].name}' has the same name. Rename one of them.")
        return list(by_name.values()), warnings

    def _association_fks(self, user_root, per_user, fkeys):
        """
        Yield ``(table, column, references, nullable, association, unique, waits, class, link check)``
        for each association FK to emit via ALTER TABLE, on the table of the class and of its subclasses.
        Deleting the whole of a composition deletes its parts. A record that is only referred to
        leaves an optional reference empty, and cannot be deleted while a required one is there.
        An account can always be deleted: a required reference to the user deletes the row.
        Suppresses the FK to the user-root that the denormalized ``user_id`` already covers.
        An FK the user-root holds is nullable, like its other columns, and so is one that ``waits``
        (see ``_links_that_wait``).
        """
        waiting = self._links_that_wait(user_root, fkeys)
        for assoc in sorted(self.model.associations, key=lambda association: association.name):
            if len(assoc.ends) != 2:
                continue
            entry = fkeys.get(assoc.name)
            if not entry:
                continue
            fk_class_name, fk_end_name = entry
            target_end = next(
                (e for e in assoc.ends if e.name == fk_end_name), None
            )
            if target_end is None:
                continue
            target_cls = target_end.type
            if isinstance(target_cls, AssociationClass):
                continue  # no table to refer to (see _left_out)
            holder = self.model.get_class_by_name(fk_class_name)
            unique = all(end.multiplicity.max == 1 for end in assoc.ends)
            for cls in [holder, *sorted(holder.all_specializations(), key=lambda subclass: subclass.name)]:
                if isinstance(cls, AssociationClass):
                    continue  # no table (see _classes_for_emit)
                if target_cls is user_root and target_end is self._owner_end(cls, user_root, fkeys):
                    continue
                waits = assoc.name in waiting
                nullable = target_end.multiplicity.min == 0 or cls is user_root or waits
                on_delete = (" ON DELETE CASCADE" if target_end.is_composite or target_cls is user_root and not nullable
                             else " ON DELETE SET NULL" if nullable else "")
                column = self._end_column(target_end, cls in per_user, self._attributes(cls))
                has_owner = cls in per_user or cls is user_root
                yield (
                    self._table_name(cls),
                    self._safe_ident(column),
                    self._references(target_cls, on_delete),
                    nullable,
                    assoc,
                    unique,
                    waits,
                    cls,
                    self._link_check(column, target_cls) if has_owner and target_cls is not user_root else None,
                )

    def _left_out(self, user_root, per_user, fkeys):
        """What the file does not say by itself, one sentence each: the association classes, which have no table, and
        whose rows those of a class with several links to the user are."""
        for cls in sorted(self.model.get_classes(), key=lambda cls: cls.name):
            name = self._reject_control_chars(cls.name, "class name")
            if isinstance(cls, AssociationClass):
                linked = sorted({end.type.name for association in cls.associations for end in association.ends
                                 if end.type is not cls})
                lost = [*(["its attributes"] if cls.attributes else []),
                        *([f"its links to {', '.join(linked)}"] if linked else [])]
                yield (f"The association class '{name}' has no table{': ' if lost else ''}{' and '.join(lost)}"
                       f"{' are left out' if lost else ''}. To keep them, make it a class with an association to each of "
                       "the two classes it links.")
            elif cls in per_user and any(holder is cls for holder, _ in self._ends_to_user(cls, user_root, fkeys)):
                owner = self._owner_end(cls, user_root, fkeys)
                others = sorted({end.name for _, end in self._ends_to_user(cls, user_root, fkeys) if end is not owner})
                if owner and others:
                    yield (f"Each row of '{name}' belongs to its '{owner.name}', stored in user_id: the user at "
                           f"{' or '.join(map(repr, others))} cannot reach it until you add a policy.")

    def _build_safe_enums(self):
        """Pre-sanitize enums for the template. Skips enums with no literals."""
        safe = []
        for enum in sorted(self.model.get_enumerations(), key=lambda e: e.name):
            if not enum.literals:
                continue
            literals = sort_by_timestamp(enum.literals)
            safe.append({
                "element": enum,
                "name": self._safe_ident(enum.name.lower()),
                "literals": [self._safe_string(lit.name) for lit in literals],
                "literal_elements": literals,
            })
        return safe

    # ---------------- Render ----------------

    def generate(self) -> None:
        """Render the SQL file to ``output_dir``. Filename is a Supabase migration-style ``<timestamp>_<slug>.sql``."""
        templates_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
        env = traced_environment(
            templates_path,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
        )
        template = env.get_template("supabase_template.sql.j2")

        # Validate model name now so injection attempts via the comment header
        # surface as a clean ValueError rather than a corrupted SQL file.
        self._reject_control_chars(self.model.name, "model name")

        user_root = self._find_user_root()
        per_user = self._per_user_classes(user_root)
        fkeys = get_foreign_keys(self.model)

        classes = self._classes_for_emit(user_root)
        tables = []
        for cls in classes:
            columns, column_elements = self._build_table_columns(cls, user_root, per_user, fkeys)
            owner = "user_id" if cls in per_user else None
            if user_root is not None and cls is user_root:
                key = self._key_attribute(cls)
                owner = key.name if key else "id"
            tables.append({
                **self._access(cls.name.lower(), owner),
                "cls": cls,
                "element": cls,
                "columns": columns,
                "column_elements": column_elements,
                "is_per_user": cls in per_user,
            })
        tables.extend(self._junction_tables(user_root, per_user))
        tables, warnings = self._one_for_each_name(tables)
        warnings.extend(self._left_out(user_root, per_user, fkeys))
        if user_root is None:
            warnings.insert(0, NO_USER_CLASS)
        for warning in warnings:
            logger.warning(warning)

        fk_alters = list(self._association_fks(user_root, per_user, fkeys))
        for table in tables:
            if table["cls"]:
                table["links"] = [fk[8] for fk in fk_alters if fk[7] is table["cls"] and fk[8]]
        safe_enums = self._build_safe_enums()

        # Migration-ready filename: <YYYYMMDDHHMMSS>_<model_slug>.sql is the
        # naming convention expected by `supabase db reset` (which applies
        # files in supabase/migrations/ in filename order). Works equally well
        # for paste-into-SQL-editor use.
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        slug = re.sub(r"[^a-z0-9]+", "_", self.model.name.lower()).strip("_") or "model"
        filename = f"{timestamp}_{slug}.sql"

        rendered = template.render(
            model=self.model,
            tables=tables,
            user_root=user_root,
            warnings=warnings,
            user_root_tbl=self._table_name(user_root) if user_root else None,
            user_root_key=self._key_column(user_root) if user_root else None,
            fk_alters=fk_alters,
            enums=safe_enums,
            quote=self._dollar_quote(),
            filename=filename,
        )

        self._write_traced(filename, rendered)
        logger.info("Supabase SQL generated at: %s", self.build_generation_path(file_name=filename))
