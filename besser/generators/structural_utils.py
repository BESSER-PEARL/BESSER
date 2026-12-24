from __future__ import annotations

import ast
import builtins
import keyword
import logging
import re
import unicodedata
from typing import Collection, Dict, List, Optional, Set, Tuple

from besser.BUML.metamodel.structural import AssociationClass, Class, DomainModel, Enumeration, Property
from besser.utilities import sort_by_timestamp

logger = logging.getLogger(__name__)

# Last word of an attribute name that marks a stored secret, and the words before a last
# "token" that make it one (an invitation or device token is data a client reads back).
_SECRET_WORDS = frozenset({"password", "passwd", "pwd", "passphrase", "passcode", "secret", "salt"})
_SECRET_TOKEN_KINDS = frozenset({"access", "refresh", "auth", "api", "reset", "session"})

#: The rule of :func:`is_password_name`, also rendered into the generated backend's ``main_api.py``
#: (which cannot import BESSER): the words of a name, the last word that makes it a password, and
#: the one trailing word that may follow it.
NAME_WORDS_PATTERN = r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+"
PASSWORD_WORD_PATTERN = r"(?:hashed|encrypted)?(?:password|passwd|pwd|passphrase|passcode)(?:hash|digest)?"
PASSWORD_TRAILING_WORDS = ("confirm", "confirmation", "digest", "hash", "hashed", "new", "old")
_NAME_WORDS = re.compile(NAME_WORDS_PATTERN)
_PASSWORD_WORD = re.compile(PASSWORD_WORD_PATTERN)


def is_password_name(name: object) -> bool:
    """Whether a field name holds a password or its hash.

    The generated backend never returns such a field and its generic update (PUT) never changes it.

    The name is read as camelCase / snake_case words. Its last word, or the word before one
    trailing ``hash``, ``hashed``, ``digest``, ``confirm``, ``confirmation``, ``new`` or ``old``,
    is ``password``, ``passwd``, ``pwd``, ``passphrase`` or ``passcode``, optionally glued to a
    ``hashed`` / ``encrypted`` prefix or a ``hash`` / ``digest`` suffix (``passwordhash``). So
    ``password``, ``passwordHash``, ``hashed_password``, ``password_digest`` and ``newPassword``
    match. ``password_reset_sent_at``, ``passwordChangedAt``, ``passwordHint``, ``hasPassword``,
    ``passwordless``, ``pass``, ``passport`` and every token or key name do not.
    """
    if not isinstance(name, str):
        return False
    words = [word.lower() for word in _NAME_WORDS.findall(name)]
    if len(words) > 1 and words[-1] in PASSWORD_TRAILING_WORDS:
        words = words[:-1]
    return bool(words) and words[0] not in ("is", "has") and _PASSWORD_WORD.fullmatch(words[-1]) is not None


#: Attribute types whose values are no text; the generated response filter keeps such a value whatever its key.
NON_TEXT_TYPE_NAMES = ("bool", "int", "float")


def is_password_field(name: object, type_name: object) -> bool:
    """Whether a model field holds a password or its hash: a password name (:func:`is_password_name`)
    whose type is not ``bool``, ``int`` or ``float``. A flag or number so named
    (``mustChangePassword: bool``, ``passcode: int``) is returned and updated like any other field."""
    return type_name not in NON_TEXT_TYPE_NAMES and is_password_name(name)


def is_secret_attribute(attribute: Property) -> bool:
    """Whether a text attribute's name marks it as a stored secret, such as a password hash.

    The generated search endpoint does not filter by such an attribute: a partial
    match would let a caller recover the value one character at a time. The name
    is read as camelCase / snake_case words. Its last word, or the word before a
    last ``hash``, is ``password``, ``passwd``, ``pwd``, ``passphrase``,
    ``passcode``, ``secret`` or ``salt`` (``passwordHash``, ``clientSecret``), or
    ``token`` alone or after ``access``, ``refresh``, ``auth``, ``api``, ``reset``
    or ``session``. Any other last word (``passwordHint``, ``tokenCount``) and an
    ``is`` / ``has`` prefix make ordinary data. Only the filters and the order of lists depend
    on this: the attribute is stored and validated like any other, and returned unless
    :func:`is_password_field` holds for it.
    """
    if attribute.type.name not in ("str", "string"):
        return False
    words = [word.lower() for word in re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+", attribute.name)]
    if words and words[-1] == "hash":
        words = words[:-1]
    if not words or words[0] in ("is", "has"):
        return False
    if words[-1] == "token":
        return len(words) == 1 or words[-2] in _SECRET_TOKEN_KINDS
    return words[-1] in _SECRET_WORDS


def is_server_owned_attribute(attribute: Property) -> bool:
    """Whether backend create/update payloads omit this generated attribute.

    Covers the surrogate `id`, audit timestamps (createdAt/updatedAt), any
    attribute the model marks `is_derived=True` -- a value the server computes,
    which the client must never be asked to supply on create/update -- and any
    attribute marked `is_read_only=True`: a value only the server sets (a
    booking's status, an owner id), which is OpenAPI's `readOnly`: absent from
    request bodies, a sent value ignored, the default or server code supplies
    it. A declared primary key (`is_id`) is always client-supplied regardless
    of these checks.
    """
    return not attribute.is_id and (
        attribute.name == "id"
        or attribute.name.lower().replace("_", "") in {"createdat", "updatedat"}
        or attribute.is_derived
        or attribute.is_read_only
    )


def external_id_key(cls: Class, foreign_key_ends: Collection[str] = ()) -> List[Property]:
    """The external ids ``cls`` declares, primary keys left out, sorted by name.

    They form the class's key: one alone is a unique attribute, several are unique
    together. Inherited external ids are the parent's key, not part of this one.

    In a key of several, an external id named like an association end of ``cls``
    has no attribute of its own: the end takes its place when ``cls`` holds its
    foreign key (``foreign_key_ends``, the names of those ends). Otherwise the key
    cannot be enforced and is empty: a part of it would be stricter than the key.
    """
    key = sorted((attr for attr in cls.attributes if attr.is_external_id and not attr.is_id),
                 key=lambda attr: attr.name)
    if len(key) < 2:
        return key
    members = []
    for attr in key:
        if not is_shadowed_by_association_end(attr):
            members.append(attr)
            continue
        end = next((end for end in cls.association_ends() if end.name == attr.name
                    and end.name in foreign_key_ends), None)
        if end is None:
            logger.warning("%s.%s is an external id named like an association end whose foreign key %s does "
                           "not hold, so the key %s gets no unique constraint",
                           cls.name, attr.name, cls.name, [a.name for a in key])
            return []
        members.append(end)
    return members


def is_shadowed_by_association_end(attribute: Property) -> bool:
    """Whether an attribute has the name of a navigable association end its class reaches.

    Generated Python gives a class one member per name. The association is the
    richer fact (the attribute usually repeats it as text), so the SQLAlchemy,
    Pydantic and backend generators emit the association end and leave the
    attribute out. An end that is not navigable from the class is not part of
    its API, so there the attribute stays (see ``end_hidden_by_attribute``).
    ``DomainModel.validate()`` warns about the clash.
    """
    owner = attribute.owner
    return isinstance(owner, Class) and attribute.name in {
        end.name for end in owner.all_association_ends() if end.is_navigable}


def end_hidden_by_attribute(end: Property, cls: Class) -> bool:
    """Whether ``cls`` gets no relationship for ``end`` because an attribute keeps the name.

    The counterpart of ``is_shadowed_by_association_end``: ``end`` is an end
    ``cls`` reaches but cannot navigate, and ``cls`` has an attribute called
    the same. The foreign key column and the other side of the association are
    unaffected.
    """
    return not end.is_navigable and end.name in {attribute.name for attribute in cls.all_attributes()}


def create_schema_accepts_end(end: Property, fkeys: Dict[str, List[str]],
                              link_associations: frozenset = frozenset()) -> bool:
    """Whether the backend ``<Class>Create`` schema has a field for ``end``.

    ``end`` is the far end of an association of the class (as listed by
    ``Class.association_ends()``); ``fkeys`` is ``get_foreign_keys(model)``
    and ``link_associations`` the names of associations that carry an
    association class. Mirrors the pydantic template: a to-many end is a
    list field; a to-one end (N:1 or 1:1) only on the side that holds the
    foreign key, so the non-owning side of a 1:1 has no field and a value
    sent for it is dropped. The backend is generated from the model of
    ``python_names.with_required_ends_navigable``.
    """
    association = end.owner
    ends = list(association.ends)
    if len(ends) != 2:
        return False
    near = ends[0] if ends[1] is end else ends[1]
    if association.name in link_associations or near.type == end.type:
        return True  # links via the association class; self associations get every end
    if not end.is_navigable:
        return False
    if end.multiplicity.max > 1:
        return True
    return fkeys.get(association.name, [""])[0] == near.type.name


def display_attribute(attributes: List[Property]) -> Optional[Property]:
    """The attribute that labels a record among others of its class (a lookup's
    options, a lookup column), or ``None`` when there are no attributes.

    The label has to let someone tell two records apart, so an attribute the
    model marks as a business identifier wins, and an ``email`` outranks a
    ``name``: two people called Jane are indistinguishable in a dropdown, two
    email addresses are not.

    Preference order: an attribute marked ``is_external_id`` (not the key the
    server generates), then one named ``email``, then one named ``name``, then
    the first string attribute that is not the id (one a record must have before
    an optional one), then the first non-id attribute, then the first attribute.
    What a class inherits comes before what it adds (an engineer is known by the
    worker's name, not by the office). The web editor's ``getDisplayAttribute``
    follows the same order; both are tested on ``display_attribute_cases.json``.
    """
    if not attributes:
        return None
    attributes = sorted(attributes, key=lambda attr: len(attr.owner.all_parents()) if attr.owner else 0)

    def is_key(attr: Property) -> bool:
        return attr.is_id or attr.name == "id"

    external_id = next(
        (attr for attr in attributes
         if attr.is_external_id and not attr.is_id and not is_server_owned_attribute(attr)),
        None,
    )
    if external_id is not None:
        return external_id
    for preferred in ("email", "name"):
        named = next((attr for attr in attributes if attr.name == preferred), None)
        if named is not None:
            return named
    texts = [attr for attr in attributes if not is_key(attr) and attr.type.name == "str"]
    return (
        next((attr for attr in texts if not attr.is_optional), None)
        or next(iter(texts), None)
        or next((attr for attr in attributes if not is_key(attr)), None)
        or attributes[0]
    )


#: What names a record, best first, without "_" and capitals. A person's title ("Dr") comes after their name.
_RECORD_NAMES = ("name", "fullname", "displayname", "firstname", "givenname", "middlename", "lastname", "familyname",
                 "surname", "title")
_MEDIA_WORDS = {"url", "uri", "link", "image", "picture", "photo", "avatar", "logo", "icon", "thumbnail"}


def shown_attributes(attributes: List[Property]) -> List[Property]:
    """The attributes of a record in the order someone reads them, without its passwords (the API never sends one).

    What names the record comes first (a name, the ``display_attribute``, a declared key, the email), then the
    others in the given order (inherited ones first), then pictures and links, creation and update time and ``id``.
    The web editor's ``getShownAttributes`` follows the same order; both are tested on ``record_layout_cases.json``.
    """
    shown = [attr for attr in attributes if not is_password_field(attr.name, attr.type.name)]
    display = display_attribute(shown)

    def rank(attr: Property) -> int:
        key = attr.name.replace("_", "").lower()
        if key in _RECORD_NAMES:
            return _RECORD_NAMES.index(key)
        if key in ("id", "createdat", "updatedat"):
            return 101 if key == "id" else 100
        if attr is display and key != "email":
            return 20
        if attr.is_id or key == "email":
            return 21 if attr.is_id else 22
        words = _NAME_WORDS.findall(attr.name)
        return 99 if words and words[-1].lower() in _MEDIA_WORDS else 50

    return sorted(shown, key=lambda attr: (rank(attr), len(attr.owner.all_parents()) if attr.owner else 0))


def heading_attribute(attributes: List[Property]) -> Optional[Property]:
    """The attribute in the heading of a record's page: its name or title, else its ``display_attribute``."""
    shown = shown_attributes(attributes)
    if shown and shown[0].name.replace("_", "").lower() in ("name", "fullname", "displayname", "title"):
        return shown[0]
    return display_attribute(shown)


def required_hidden_ends(model: DomainModel) -> Set[Property]:
    """The ends that are not navigable, but that a new record has to name: a class that holds the foreign key of a
    mandatory end cannot be created without it, whatever the direction the model gives the association. The key left
    nullable to break a cycle is not demanded: neither class could then be stored first."""
    fkeys, deferred = get_foreign_keys(model), get_deferred_fk_associations(model)
    return {end for association in model.associations for end in association.ends
            if not end.is_navigable and end.multiplicity.min > 0 and association.name not in deferred
            and fkeys.get(association.name, ["", ""])[1] == end.name}


def form_parent_ends(domain_class: Class, model: DomainModel) -> List[Property]:
    """The ends through which a new record of ``domain_class`` references exactly
    one record (an order line's order), oldest first: each navigable to-one
    end the ``<Class>Create`` schema has a field for, those it has to name
    although they are not navigable, and both ends of the association an
    association class materializes."""
    linked = set(domain_class.association.ends) if isinstance(domain_class, AssociationClass) else set()
    fkeys = get_foreign_keys(model)
    link_associations = frozenset(
        type_.association.name for type_ in model.types if isinstance(type_, AssociationClass)
    )
    required = required_hidden_ends(model)
    return sort_by_timestamp(linked | {
        end for end in domain_class.all_association_ends()
        if end in required or (end.is_navigable and end.multiplicity.max == 1
                               and create_schema_accepts_end(end, fkeys, link_associations))
    })


def form_ends(domain_class: Class, model: DomainModel) -> List[Property]:
    """The ends a form of ``domain_class`` can set with a choice of records, oldest first: those of
    :func:`form_parent_ends` and each to-many end the ``<Class>Create`` schema has a field for,
    unless its links have attributes of their own (an association class)."""
    parents = form_parent_ends(domain_class, model)
    if isinstance(domain_class, AssociationClass):
        return parents
    fkeys = get_foreign_keys(model)
    linked = {type_.association for type_ in model.types if isinstance(type_, AssociationClass)}
    return [
        end for end in sort_by_timestamp(domain_class.all_association_ends())
        if end in parents or (
            end.is_navigable and end.multiplicity.max > 1 and end.owner not in linked
            and create_schema_accepts_end(end, fkeys)
        )
    ]


def needs_a_value(attribute: Property) -> bool:
    """Whether a new record is refused without a value for ``attribute``."""
    return not (is_server_owned_attribute(attribute) or attribute.is_optional
                or attribute.default_value is not None)


def _sorted_association_ends(association) -> list:
    """Return association ends in a deterministic order."""
    return sorted(association.ends, key=lambda end: (end.type.name, end.name or ""))


def get_foreign_keys(model: DomainModel) -> Dict[str, List[str]]:
    """
    Return a mapping of association name -> [class_name_with_fk, fk_property_name].
    """
    fkeys: Dict[str, List[str]] = {}

    for association in model.associations:
        ends = _sorted_association_ends(association)
        if len(ends) != 2:
            continue

        end0, end1 = ends[0], ends[1]

        # One-to-one
        if end0.multiplicity.max == 1 and end1.multiplicity.max == 1:
            if end0.multiplicity.min > 0 and end1.multiplicity.min == 0:
                fkeys[association.name] = [end1.type.name, end0.name]
            elif end1.multiplicity.min > 0 and end0.multiplicity.min == 0:
                fkeys[association.name] = [end0.type.name, end1.name]
            else:
                fkeys[association.name] = [end0.type.name, end1.name]

        # Many-to-one
        elif end0.multiplicity.max > 1 and end1.multiplicity.max <= 1:
            fkeys[association.name] = [end0.type.name, end1.name]

        elif end0.multiplicity.max <= 1 and end1.multiplicity.max > 1:
            fkeys[association.name] = [end1.type.name, end0.name]

    return fkeys


def get_deferred_fk_associations(model: DomainModel) -> set:
    """Associations whose FK must be created nullable to break a table cycle.

    Two tables that each hold a NOT NULL foreign key to the other cannot be
    created, and neither row can be inserted first. SQLAlchemy says so
    outright — ``Can't sort tables; there are unresolvable cycles between
    tables booking, guest`` — and ``create_all`` raises before the app ever
    serves a request. Example: Booking points at its contact Guest and Guest
    points back at its Booking.

    A cycle needs at least two associations, since a single association
    produces only one FK column (see ``get_foreign_keys``). So one edge of
    each cycle has to give: its FK becomes nullable, the row is inserted
    without it, and the link is set afterwards from the other side.

    Which edge gives is decided by association name, so the choice is
    stable across regenerations — a generator that picked a different edge
    each run would rewrite unrelated files on every run.

    Returns the set of association names whose FK is deferred.
    """
    fkeys = get_foreign_keys(model)
    if len(fkeys) < 2:
        return set()

    required_by_end = _required_association_ends(model)

    # Edge: the table holding the FK depends on the table it points at.
    # Only NOT NULL FKs constrain creation order, so only they can form a
    # blocking cycle — a nullable one is already deferrable.
    edges: Dict[str, List[tuple]] = {}
    for assoc_name, owner in fkeys.items():
        owner_class, fk_end_name = owner[0], owner[1]
        target = required_by_end.get((assoc_name, fk_end_name))
        if target is None:
            continue  # optional FK: no ordering constraint
        edges.setdefault(owner_class, []).append((target, assoc_name))

    deferred: set = set()
    # Iterate to a fixed point: breaking one cycle can leave another.
    while True:
        cycle = _find_cycle(edges, deferred)
        if not cycle:
            return deferred
        deferred.add(max(cycle))


def _required_association_ends(model: DomainModel) -> Dict[tuple, str]:
    """(association name, end name) -> target class, for REQUIRED ends only."""
    required: Dict[tuple, str] = {}
    for association in model.associations:
        ends = _sorted_association_ends(association)
        if len(ends) != 2:
            continue
        for end in ends:
            if end.multiplicity.min > 0:
                required[(association.name, end.name)] = end.type.name
    return required


def _find_cycle(edges: Dict[str, List[tuple]], deferred: set) -> set:
    """Return the association names on one cycle, or an empty set.

    Only the associations actually ON the cycle are returned, not the whole
    search path — deferring an edge that merely leads to a cycle would not
    break it, and would make a second FK nullable for nothing.
    """
    colour: Dict[str, int] = {}  # 0 = on the current path, 1 = finished
    path_nodes: List[str] = []
    path_assocs: List[str] = []  # edge i goes from path_nodes[i] to [i+1]

    def visit(node: str) -> set:
        colour[node] = 0
        path_nodes.append(node)
        for target, assoc_name in sorted(edges.get(node, ()), key=lambda e: e[1]):
            if assoc_name in deferred:
                continue
            state = colour.get(target)
            if state == 0:
                start = path_nodes.index(target)
                return set(path_assocs[start:]) | {assoc_name}
            if state is None:
                path_assocs.append(assoc_name)
                found = visit(target)
                if found:
                    return found
                path_assocs.pop()
        colour[node] = 1
        path_nodes.pop()
        return set()

    for node in sorted(edges):
        if node not in colour:
            found = visit(node)
            if found:
                return found
    return set()


def is_tableless(cls: Class) -> bool:
    """Whether ``cls`` has no table of its own: an abstract class without parents or association ends.

    SQLAlchemy's concrete table inheritance copies its columns into the table of each direct subclass.
    """
    return cls.is_abstract and not cls.parents() and not cls.association_ends()


def _tableless_parent(cls: Class) -> Optional[Class]:
    """The only parent of ``cls`` when it has no table of its own, else None."""
    parents = list(cls.parents())
    return parents[0] if len(parents) == 1 and is_tableless(parents[0]) else None


def _parent_with_table(cls: Class) -> Optional[Class]:
    """The parent whose table the table of ``cls`` extends, else None."""
    return next((parent for parent in sorted(cls.parents(), key=lambda p: p.name) if not is_tableless(parent)), None)


def _declared_key(cls: Class) -> Optional[Property]:
    """The key ``cls`` itself declares: its ``is_id`` attribute, else one literally named ``id``."""
    attributes = sort_by_timestamp(cls.attributes)
    return (next((a for a in attributes if a.is_id), None)
            or next((a for a in attributes if a.name == "id"), None))


def key_attribute(cls: Class) -> Optional[Property]:
    """The attribute that identifies a record of ``cls`` in routes and foreign keys.

    The key of its parent when that has no table (the column is in the table of ``cls``), else the one it
    declares. None for a class identified by an ``id`` column that is no attribute of the model: a surrogate,
    or the foreign key to the table of its parent.
    """
    parent = _tableless_parent(cls)
    return (_declared_key(parent) if parent else None) or _declared_key(cls)


def is_alternate_key(attribute: Property) -> bool:
    """Whether an ``is_id`` attribute is a unique column beside the primary key of its table.

    The table of a class below one with a table is keyed by ``id``, the foreign key to it. A parent without a
    table is read as the union of its subclasses' tables, so these share one primary key: the parent's, else a
    surrogate ``id``. SQLAlchemy leaves the rows of a table keyed differently out of the union. The identifier
    either subclass declares itself is therefore unique, not (a part of) the primary key.
    """
    owner = attribute.owner
    if not attribute.is_id or not isinstance(owner, Class):
        return False
    if _parent_with_table(owner):
        return True
    parent = _tableless_parent(owner)
    if parent is None:
        return False
    parent_key = _declared_key(parent)
    return attribute.name != (parent_key.name if parent_key else "id")


# Model type name -> python type used for primary keys and the foreign keys
# that reference them. Anything not listed keeps the historical integer
# surrogate. Shared by the SQLAlchemy and backend generators so a ForeignKey
# annotation and its path parameter can never disagree about the PK's type.
_PK_PY_TYPES = {"str": "str", "string": "str", "int": "int", "integer": "int", "float": "float",
                "bool": "bool", "boolean": "bool", "date": "date", "datetime": "datetime", "time": "time",
                "timedelta": "timedelta"}


def _key_type(key: Property) -> str:
    """The python type of an identifier; an enumeration keeps its own name."""
    if isinstance(key.type, Enumeration):
        return key.type.name
    return _PK_PY_TYPES.get((getattr(key.type, "name", "") or "").lower(), "int")


def _table_key(cls: Class) -> Tuple[str, Optional[str]]:
    """The primary key of the table of ``cls``: its column, and its python type (None for the integer surrogate)."""
    parent = _parent_with_table(cls)
    if parent:
        return "id", _table_key(parent)[1]
    key = key_attribute(cls)
    if key is None or is_alternate_key(key):
        return "id", None
    return key.name, _key_type(key)


def get_table_keys(model: DomainModel) -> Dict[str, Tuple[str, str]]:
    """Class name -> (column, python type) a subclass's table references to join the class's own table."""
    keys = {cls.name: _table_key(cls) for cls in model.get_classes()}
    return {name: (column, key_type or "int") for name, (column, key_type) in keys.items()}


def get_pk_py_types(model: DomainModel) -> Dict[str, str]:
    """Class name -> python type of the key its records are addressed by (default 'int').

    The key is the one of ``key_attribute``, else the primary key of its table. In joined-table inheritance that
    is the foreign key to the parent's table, so a subclass has the type of the parent's key. Classes with the
    integer surrogate are absent from the mapping (callers use ``.get(name, 'int')``).
    """
    pk_types: Dict[str, str] = {}
    for cls in model.get_classes():
        key = key_attribute(cls)
        key_type = _key_type(key) if key else _table_key(cls)[1]
        if key_type is not None:
            pk_types[cls.name] = key_type
    return pk_types


def ascii_identifier(name: str) -> str:
    """``name`` without its accents and other characters outside ASCII: ``Étudiant`` -> ``Etudiant``."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    ascii_name = re.sub(r"\W", "_", ascii_name)
    return f"_{ascii_name}" if ascii_name[:1].isdigit() else ascii_name


def path_parameters(*names: str) -> List[str]:
    """The names, in the path of one route, of the parameters its handler calls ``names`` (``<something>_id``).

    Starlette reads only an ASCII ``{name}`` as a parameter: ``{étudiant_id}`` is literal text, and no request
    matches it. An ASCII name is unchanged, and the names of one route stay distinct.
    """
    parameters: List[str] = []
    for name in names:
        parameter = ascii_identifier(name)
        while parameter in parameters:
            parameter += "_"
        parameters.append(parameter)
    return parameters


def _quote_types(code: str) -> str:
    """Method code with the types in its signature as text, unless they are builtins: Python reads them while it
    defines the class, when that class and the later ones do not exist yet (``def greet(self, other: Person)``)."""
    source = code.encode()
    line_starts = [0]
    for line in source.split(b"\n"):
        line_starts.append(line_starts[-1] + len(line) + 1)
    types = []
    for function in ast.parse(code).body:
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = function.args
            parameters = [*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg]
            types += [function.returns, *(parameter.annotation for parameter in parameters if parameter)]
    for type_ in sorted(filter(None, types), key=lambda node: (node.lineno, node.col_offset), reverse=True):
        if any(isinstance(node, ast.Name) and not hasattr(builtins, node.id) for node in ast.walk(type_)):
            start = line_starts[type_.lineno - 1] + type_.col_offset
            end = line_starts[type_.end_lineno - 1] + type_.end_col_offset
            source = source[:start] + repr(ast.unparse(type_)).encode() + source[end:]
    return source.decode()


def normalize_method_code(code, method_name="method"):
    """Normalize user-written method code so it can be embedded in generated files.

    The editor's code box lets users mix tabs and spaces, which Python rejects
    with an IndentationError the moment the generated module is imported --
    taking the whole application down with it. Tabs are expanded to 4 spaces
    and whitespace-only lines are blanked; if the result still does not
    compile, a stub carrying the original code as comments is emitted instead,
    so one broken method body can never prevent the generated app from
    starting. The types in a signature are quoted for the same reason.
    """
    if not code or not code.strip():
        return code or ""

    lines = []
    for line in code.splitlines():
        line = line.expandtabs(4).rstrip()
        lines.append(line if line.strip() else "")
    normalized = "\n".join(lines)

    try:
        compile(normalized, f"<{method_name}>", "exec")
        return _quote_types(normalized)
    except SyntaxError:
        pass

    if keyword.iskeyword(method_name):
        method_name += "_"
    commented = "\n".join(
        ("    # " + line) if line else "    #" for line in normalized.splitlines()
    )
    return (
        f"def {method_name}(self):\n"
        f"    # NOTE: the original code of '{method_name}' does not compile and was\n"
        f"    # commented out so the generated application can still start.\n"
        f"    # Fix the method body in the editor and regenerate.\n"
        f"{commented}\n"
        f"    raise NotImplementedError(\"Method '{method_name}' has invalid code\")"
    )
