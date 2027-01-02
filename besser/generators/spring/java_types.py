"""Shared Java type mapping and naming helpers for the Spring Boot generator.

Every sub-generator of the Spring package (entity, repository, service,
controller) resolves B-UML types and B-UML names through this module, so that a
single attribute is never rendered with one Java type in the entity and another
one in the repository signature that reads it.

The naming helpers also act as the security boundary of the generator:
``NamedElement`` only rejects whitespace and hyphens, so a model may legally
contain a class called ``../../evil``. Every B-UML name that ends up as a file
name, a Java type, a field or a SQL identifier is therefore funnelled through
:func:`to_java_identifier` (or one of its wrappers) first.
"""

import re
import sys
from datetime import date, datetime, time, timedelta
from typing import Any

from besser.BUML.metamodel.structural import (
    UNLIMITED_MAX_MULTIPLICITY,
    AnyType,
    BooleanType,
    Class,
    DateTimeType,
    DateType,
    Enumeration,
    FloatType,
    IntegerType,
    Multiplicity,
    Property,
    StringType,
    TimeDeltaType,
    TimeType,
    Type,
)
from besser.generators.attribute_defaults import TEMPORAL_TYPES, default_values, temporal_default
from besser.generators.default_literals import InvalidDefaultValueError, python_default

#: Single source of truth for the B-UML primitive type -> Java type mapping.
#: Shared by the entity, repository, service and controller generators so that
#: a ``time`` attribute is a ``LocalTime`` everywhere it appears.
JAVA_TYPES: dict[str, str] = {
    StringType.name: "String",
    BooleanType.name: "Boolean",
    IntegerType.name: "Integer",
    FloatType.name: "Double",
    DateType.name: "LocalDate",
    DateTimeType.name: "LocalDateTime",
    TimeType.name: "LocalTime",
    TimeDeltaType.name: "Duration",
    AnyType.name: "Object",
}

#: Java type used for any B-UML type that has no explicit mapping.
DEFAULT_JAVA_TYPE: str = "Object"

#: ``java.*`` imports required by the Java types that are not in ``java.lang``.
JAVA_TYPE_IMPORTS: dict[str, str] = {
    "LocalDate": "java.time.LocalDate",
    "LocalDateTime": "java.time.LocalDateTime",
    "LocalTime": "java.time.LocalTime",
    "Duration": "java.time.Duration",
}

#: Reserved words and literals that cannot be used as Java identifiers.
JAVA_KEYWORDS: frozenset[str] = frozenset({
    "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
    "class", "const", "continue", "default", "do", "double", "else", "enum",
    "extends", "final", "finally", "float", "for", "goto", "if", "implements",
    "import", "instanceof", "int", "interface", "long", "native", "new",
    "package", "private", "protected", "public", "return", "short", "static",
    "strictfp", "super", "switch", "synchronized", "this", "throw", "throws",
    "transient", "try", "void", "volatile", "while",
    "true", "false", "null", "_",
})

#: A Java package is a dot-separated list of lowercase identifiers.
JAVA_PACKAGE_PATTERN = re.compile(r"^[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*$")

_ILLEGAL_IDENTIFIER_CHARS = re.compile(r"[^0-9A-Za-z_$]+")
_SNAKE_BOUNDARY_1 = re.compile(r"(.)([A-Z][a-z]+)")
_SNAKE_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")

#: Fallback used when a name sanitizes down to nothing at all (e.g. ``"../.."``).
_FALLBACK_IDENTIFIER = "Unnamed"


def to_java_identifier(name: str, capitalize: bool = False) -> str:
    """Turn an arbitrary B-UML name into a legal Java identifier.

    Every character that Java does not accept in an identifier is replaced by an
    underscore, which is what stops path separators and ``..`` segments from
    escaping the output directory. Identifiers that would start with a digit are
    prefixed with an underscore, and Java keywords get a trailing underscore.

    Args:
        name: The B-UML name to sanitize.
        capitalize: Whether the first character should be upper-cased
            (used for type names).

    Returns:
        A legal, non-empty Java identifier.
    """
    cleaned = _ILLEGAL_IDENTIFIER_CHARS.sub("_", str(name))
    # Underscores introduced by the substitution at the edges carry no meaning
    # (``../../evil`` -> ``_evil``) and only make the generated code noisier.
    cleaned = cleaned.strip("_")
    if not cleaned:
        cleaned = _FALLBACK_IDENTIFIER
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    if capitalize:
        # Capitalizing first is what makes a class called "new" legal as "New";
        # only what is left after it can still collide with a keyword.
        cleaned = cleaned[0].upper() + cleaned[1:]
    if cleaned in JAVA_KEYWORDS:
        cleaned = f"{cleaned}_"
    return cleaned


def to_java_class_name(name: str) -> str:
    """str: The sanitized, capitalized Java type name for a B-UML name."""
    return to_java_identifier(name, capitalize=True)


def to_java_field_name(name: str) -> str:
    """str: The sanitized Java field name for a B-UML name. ``Class`` gets an underscore as ``class`` does: its getter
    would be the ``getClass()`` that every Java object has."""
    field = to_java_identifier(name)
    return f"{field}_" if field == "Class" else field


def to_java_accessor_suffix(name: str) -> str:
    """str: The capitalized suffix of the ``getX``/``setX`` pair for a field."""
    field = to_java_field_name(name)
    return field[0].upper() + field[1:]


def to_json_name(name: str) -> str:
    """str: The JSON name of a field: Jackson reads it from ``getX`` and lower-cases every capital it starts with."""
    suffix = to_java_accessor_suffix(name)
    capitals = len(suffix) - len(suffix.lstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    return suffix[:capitals].lower() + suffix[capitals:]


#: Where Spring Data splits the name of a finder: ``findAllByBrandAndModel`` asks for a ``brand`` and a ``model``.
_FINDER_SPLITS = re.compile(r"(?:And|Or|OrderBy)[A-Z]")
#: The words it reads as a condition: ``findAllByCheckIn`` asks for a ``check`` in a list, ``findAllByLike`` for a
#: pattern. ``Is`` and ``Equals`` alone ask for the attribute of that name.
_FINDER_CONDITIONS = re.compile(
    r"Ignor(?:e|ing)Case|.(?:Is|Equals)$|"
    r"(?:After|Before|Between|Contain(?:s|ing)|Empty|Exists|False|In|Like|(?:Less|Greater)Than(?:Equal)?|Matches|Near|"
    r"Not|Null|Regex|True|Within|(?:Start|End)(?:s|ing)With)$")


def finder_needs_query(name: str, ranged: bool = False) -> bool:
    """bool: Whether Spring Data reads the finder of ``name`` as something else than the field of that name: it reads an
    underscore as a path to a linked object, a keyword as a condition, and ``findAllByAB`` as ``AB``, never as ``aB``.
    An attribute that is ``ranged`` has a ``findAllBy...Between`` as well."""
    field, suffix = to_java_field_name(name), to_java_accessor_suffix(name)
    return ("_" in field or field[0].isupper() != field[1:2].isupper()
            or _FINDER_CONDITIONS.search(suffix) is not None
            or _FINDER_SPLITS.search(f"{suffix}Between" if ranged else suffix) is not None)


def to_snake_case(name: str) -> str:
    """str: The sanitized ``snake_case`` form of a name (column/table names)."""
    sanitized = to_java_identifier(name)
    partial = _SNAKE_BOUNDARY_1.sub(r"\1_\2", sanitized)
    return _SNAKE_BOUNDARY_2.sub(r"\1_\2", partial).lower()


def pluralize(name: str) -> str:
    """str: A naive English plural, used for ``@Table`` names."""
    if name.endswith("y"):
        return name[:-1] + "ies"
    if name.endswith(("s", "x", "z", "ch", "sh")):
        return name + "es"
    return name + "s"


#: B-UML visibility -> Java access modifier. ``package`` is the default access
#: in Java and has no keyword, so it maps to the empty modifier.
JAVA_VISIBILITY: dict[str, str] = {
    "public": "public",
    "private": "private",
    "protected": "protected",
    "package": "",
}


def java_visibility(visibility: str) -> str:
    """str: The Java access modifier for a B-UML visibility."""
    return JAVA_VISIBILITY.get(visibility, "public")


def validate_java_package(package_name: str) -> str:
    """Validate a Java package name and return it unchanged.

    The package name is split into directories, so an unvalidated value would be
    a second way out of the output directory.

    Raises:
        ValueError: If the package name is not a dot-separated list of lowercase
            Java identifiers, or if one of its segments is a Java keyword.
    """
    if not isinstance(package_name, str) or not JAVA_PACKAGE_PATTERN.match(package_name):
        raise ValueError(
            f"Invalid Java package name: {package_name!r}. A package name must be a "
            "dot-separated list of lowercase identifiers, e.g. 'com.example.app'."
        )
    for segment in package_name.split("."):
        if segment in JAVA_KEYWORDS:
            raise ValueError(
                f"Invalid Java package name: {package_name!r}. "
                f"'{segment}' is a reserved Java keyword."
            )
    return package_name


def java_type_for(buml_type: Type, model_type_names: set[str] | None = None) -> str:
    """Map a B-UML type to its Java counterpart.

    User-defined types (classes and enumerations) keep their own, sanitized
    name. Primitive types are looked up in :data:`JAVA_TYPES`, and anything the
    mapping does not know about degrades to ``Object`` rather than raising.

    Args:
        buml_type: The B-UML type to map.
        model_type_names: Names of the classes and enumerations of the model.
            Used so that a type referenced by name only is still recognised as
            user-defined.
    """
    if buml_type is None:
        return "void"
    name = buml_type.name
    if isinstance(buml_type, (Class, Enumeration)) or (model_type_names and name in model_type_names):
        return to_java_class_name(name)
    java_type = JAVA_TYPES.get(name, DEFAULT_JAVA_TYPE)
    if java_type in JAVA_TYPE_IMPORTS and java_type in map(to_java_class_name, model_type_names or ()):
        return JAVA_TYPE_IMPORTS[java_type]  # its full name: the model has a type of that name
    return java_type


def java_type_import(java_type_name: str) -> str | None:
    """str | None: The import required by a Java type name, if any."""
    return JAVA_TYPE_IMPORTS.get(java_type_name)


def is_many(multiplicity: Multiplicity | None) -> bool:
    """bool: Whether a multiplicity denotes "many" (an upper bound above one).

    ``*`` is stored as :data:`UNLIMITED_MAX_MULTIPLICITY` by the metamodel, so
    both the unbounded and the explicitly bounded cases are covered here.
    """
    if multiplicity is None:
        return False
    return multiplicity.max == UNLIMITED_MAX_MULTIPLICITY or multiplicity.max > 1


def get_id_attribute(cls: Class):
    """Property: The identifier attribute of a class, inherited ones included.

    Raises:
        ValueError: If the class has no attribute flagged with ``is_id``.
    """
    id_attributes = [attr for attr in cls.all_attributes() if attr.is_id]
    if not id_attributes:
        raise ValueError(
            f"Class '{cls.name}' has no identifier attribute. The Spring generator maps "
            "every concrete class to a JPA entity, which requires exactly one attribute "
            "marked with 'is_id=True' (directly or inherited)."
        )
    return sorted(id_attributes, key=lambda attr: attr.name)[0]


#: A value of each Java type that the generated controller tests set on a sample entity. Fixed values keep the
#: generated tests byte-identical across runs.
SAMPLE_JAVA_VALUES: dict[str, str] = {
    "String": '"sample"',
    "Boolean": "true",
    "Integer": "1",
    "Double": "1.5",
    "LocalDate": "LocalDate.of(2024, 1, 15)",
    "LocalDateTime": "LocalDateTime.of(2024, 1, 15, 9, 30)",
    "LocalTime": "LocalTime.of(9, 30)",
    "Duration": "Duration.ofMinutes(90)",
}

#: Escapes of the characters a Java string literal cannot hold as they are.
_JAVA_STRING_ESCAPES: dict[str, str] = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def java_string_literal(value: str) -> str:
    """str: ``value`` as a quoted Java string literal.

    Backslashes are doubled, which also keeps a ``\\uXXXX`` in a model name from being read as a
    Unicode escape by the Java compiler; other control characters become octal escapes.
    """
    escaped = "".join(
        _JAVA_STRING_ESCAPES.get(char) or (f"\\{ord(char):03o}" if ord(char) < 0x20 else char)
        for char in str(value)
    )
    return f'"{escaped}"'


#: The largest value of a Java ``int``; a literal beyond it does not compile.
_MAX_INTEGER = 2**31 - 1


def java_default(attribute: Property, model_type_names: set[str] | None = None) -> str:
    """str: The default of ``attribute`` as a Java expression of its type; for an attribute with several
    values, the elements separated by commas. ``model_type_names`` is that of :func:`java_type_for`.

    Raises:
        InvalidDefaultValueError: If the default is no value of the attribute's type.
    """
    java_type = java_type_for(attribute.type, model_type_names)
    return ", ".join(_java_value(attribute, raw, java_type) for raw in default_values(attribute))


def _java_value(attribute: Property, raw: Any, java_type: str) -> str:
    """str: One value ``raw`` of ``attribute`` as a Java expression."""
    type_name = attribute.type.name
    owner = f"{attribute.owner.name}.{attribute.name}" if attribute.owner else attribute.name

    if isinstance(attribute.type, Enumeration):
        constant = to_java_identifier(str(raw).strip().removeprefix(f"{type_name}."))
        if constant not in {to_java_identifier(literal.name) for literal in attribute.type.literals}:
            raise InvalidDefaultValueError(f"enum default {raw!r} for {owner} is not a member of {type_name}")
        return f"{to_java_class_name(type_name)}.{constant}"
    if type_name in TEMPORAL_TYPES:
        return _java_temporal(temporal_default(raw, type_name, owner=owner), java_type)
    if type_name in (StringType.name, AnyType.name):
        return java_string_literal(raw)
    if type_name == BooleanType.name:
        try:
            return python_default(raw, type_name).lower()
        except InvalidDefaultValueError as exc:
            raise InvalidDefaultValueError(f"default value for {owner}: {exc}") from None
    if type_name in (IntegerType.name, FloatType.name):
        literal = python_default(raw, type_name, owner=owner)
        # Written this way, "nan" is refused as well.
        if not abs(float(literal)) <= (_MAX_INTEGER if type_name == IntegerType.name else sys.float_info.max):
            raise InvalidDefaultValueError(f"default value {raw!r} for {owner} does not fit in a Java "
                                           f"{JAVA_TYPES[type_name]}")
        return literal
    raise InvalidDefaultValueError(f"default value {raw!r} for {owner}: an attribute of type {type_name} "
                                   "has no default in Java")


def _java_temporal(value: date | datetime | time | timedelta, java_type: str) -> str:
    """str: The factory call of ``java_type``, a ``java.time`` class, that makes ``value``."""
    if isinstance(value, timedelta):
        seconds, nanos = value.days * 86400 + value.seconds, value.microseconds * 1000
        return f"{java_type}.ofSeconds({seconds}{f', {nanos}' if nanos else ''})"
    parts = [value.year, value.month, value.day] if isinstance(value, date) else []
    if isinstance(value, (datetime, time)):
        parts += [value.hour, value.minute, value.second]
        if value.microsecond:
            parts.append(value.microsecond * 1000)
    return f"{java_type}.of({', '.join(map(str, parts))})"
