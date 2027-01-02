"""Render a modelled ``default_value`` as a safe Python literal.

``default_value`` reaches the metamodel unvalidated from request JSON
(``class_diagram_processor`` passes ``attr.get("defaultValue")`` straight to
``Property``), so a template that interpolates it writes whatever it carries
into executable source. The SQLAlchemy template used to emit
non-``str``/``bool``/enum values UNQUOTED::

    pages: Mapped_[int] = mapped_column(Integer_, default=__import__("os").getcwd())

``SQLGenerator`` runs the generated module in a subprocess to dump DDL, so that
expression executes as the backend user; the ``str`` branch was injectable too.

``python_default`` coerces the value to the attribute's declared type and emits
it through ``repr()``, so the result is always a literal and never an
expression. A value that cannot be coerced raises at generation time.
"""

from __future__ import annotations

import keyword
import logging
import math
import re
from collections.abc import Iterable
from datetime import date, datetime, time
from typing import Any

from jinja2 import Environment

logger = logging.getLogger(__name__)


class InvalidDefaultValueError(ValueError):
    """A modelled default cannot be expressed as a literal of its type."""


#: The declared types ``server_default`` writes as a DEFAULT clause (an enumeration is told by its members).
_SERVER_DEFAULT_TYPES = frozenset({"str", "string", "bool", "boolean", "int", "integer", "float", "double",
                                   "decimal", "date", "datetime", "time"})

_TRUE = {"true", "yes", "1", "on", "t", "y"}
_FALSE = {"false", "no", "0", "off", "f", "n"}


def _as_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise InvalidDefaultValueError(f"{raw!r} is not a boolean")


def python_default(raw: Any, type_name: str, *, owner: str = "") -> str:
    """Return *raw* as a Python literal appropriate for ``type_name``.

    ``owner`` is only used to make the error message locatable.

    Raises:
        InvalidDefaultValueError: when the value is not expressible as a
            literal of that type — which is also what a code-injection attempt
            looks like.
    """
    where = f" for {owner}" if owner else ""
    name = (type_name or "").lower()

    try:
        if name in ("str", "string"):
            return repr(str(raw))
        if name in ("bool", "boolean"):
            return repr(_as_bool(raw))
        if name in ("int", "integer"):
            return repr(int(str(raw).strip()))
        if name in ("float", "double", "decimal"):
            return repr(float(str(raw).strip()))
    except InvalidDefaultValueError:
        raise
    except (TypeError, ValueError) as exc:
        raise InvalidDefaultValueError(
            f"default value {raw!r}{where} is not a valid {type_name}: {exc}"
        ) from None

    # Any other declared type (date, datetime, time, custom): only a plain
    # literal is safe to emit. Reject anything that is not one rather than
    # writing it into source.
    text = str(raw).strip()
    if not text:
        raise InvalidDefaultValueError(f"empty default value{where}")
    return repr(text)


def unreadable_default(attribute: Any, owner: str = "") -> bool:
    """Whether the default of a ``date``, ``datetime`` or ``time`` attribute is text that names no such value
    ("now", "31/01/2026").

    The attribute is then generated without a default: the text is no value the column or the Pydantic field
    can take, so every record that left the field out was refused. With ``owner`` (``Class.attribute``) the
    log says so.
    """
    raw, type_name = attribute.default_value, attribute.type.name
    if raw is None or type_name not in _TEMPORAL or temporal_default(raw, type_name) is not None:
        return False
    if owner:
        logger.warning("The default %r for %s is not a %s in ISO form (such as %s): the attribute is generated "
                       "without a default.", raw, owner, type_name,
                       {"date": "2026-01-31", "datetime": "2026-01-31T10:30:00", "time": "10:30:00"}[type_name])
    return True


_TEMPORAL = {"date": date, "datetime": datetime, "time": time}


def temporal_default(raw: Any, type_name: str) -> date | datetime | time | None:
    """The moment an ISO text (``2024-01-31``, ``10:30``) names, for a ``date``, ``datetime`` or ``time``
    attribute; ``None`` for another type or text.

    A database column takes the object, not its text. A ``date`` is also the day of a moment at midnight
    (``2024-01-31T00:00:00``), as Pydantic reads one.
    """
    if type_name not in _TEMPORAL:
        return None
    text = str(raw).strip()
    try:
        return _TEMPORAL[type_name].fromisoformat(text)
    except ValueError:
        pass
    if type_name == "date":
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            return None
        if moment.time() == time():
            return moment.date()
    return None


def enum_member(raw: Any, enum_name: str, *, members: Any = None, owner: str = "") -> str:
    """Return the member named by an enum default, after checking it is a bare identifier and a known member."""
    where = f" for {owner}" if owner else ""
    member = str(getattr(raw, "name", raw)).strip()  # A model written in Python holds the literal itself
    # Callers disagree about whether the model stores the member qualified.
    # The pydantic template, for one, accepts both "Status.OPEN" and "OPEN".
    # Accept the qualified form, but only with the enum's own name.
    prefix = f"{enum_name}."
    if member.startswith(prefix):
        member = member[len(prefix):].strip()
    if not member.isidentifier():
        raise InvalidDefaultValueError(
            f"enum default {raw!r}{where} is not a valid member name"
        )
    if members is not None:
        known = {str(getattr(m, "name", m)) for m in members}
        if known and member not in known:
            raise InvalidDefaultValueError(
                f"enum default {member!r}{where} is not a member of "
                f"{enum_name} (known: {', '.join(sorted(known))})"
            )
    return member


def enum_default(raw: Any, enum_name: str, *, members: Any = None,
                 owner: str = "") -> str:
    """Return ``EnumName.MEMBER`` after checking MEMBER is a bare identifier.

    Without the identifier check the member name is another injection point:
    the template emits ``{{ type.name }}.{{ default_value }}`` verbatim.
    """
    member = enum_member(raw, enum_name, members=members, owner=owner)
    if keyword.iskeyword(member):
        return f'{enum_name}["{member}"]'
    return f"{enum_name}.{member}"


def server_default(raw: Any, type_name: str, *, dbms: str, owner: str = "", members: Any = None,
                   multi_valued: bool = False) -> str | None:
    """Return the Python source of a SQLAlchemy ``server_default`` argument for a modelled default.

    SQLAlchemy keeps ``mapped_column(default=...)`` in Python and never writes it into ``CREATE TABLE``;
    ``server_default`` is what puts a ``DEFAULT`` clause into the DDL. The value is coerced to the declared type
    and emitted as a literal, never raw, as in ``python_default``.

    ``members`` is the literals of the enumeration when the attribute is typed by one. ``dbms`` is the target
    database: Oracle takes no ISO string for a date, so it gets an ANSI typed literal.

    Returns ``None`` (after a warning) when the default has no portable spelling in SQL: a duration, ``any``,
    an attribute that holds several values, a custom type, or a text such as "now" for a date.

    Raises:
        InvalidDefaultValueError: when the value is not expressible as a literal of that type.
    """
    from besser.generators.attribute_defaults import temporal_default as read_temporal

    where = f" for {owner}" if owner else ""
    name = (type_name or "").lower()
    # An enumeration may be called Any or TimeDelta. A script cannot hold a NUL character or half of a surrogate pair.
    if multi_valued or members is None and (
            name not in _SERVER_DEFAULT_TYPES or re.search("[\0\ud800-\udfff]", str(raw))):
        logger.warning("The default %r%s is not written as a DEFAULT clause in the DDL: SQL has no portable "
                       "default for a %s.", raw, where,
                       "multi-valued attribute" if multi_valued else f"{type_name} attribute")
        return None

    if members is not None:
        return repr(enum_member(raw, type_name, members=members, owner=owner))
    if name in ("str", "string"):
        # In parentheses: MySQL takes no other default for a TEXT column, and every database takes this one.
        return f"_sa_Grouping(_sa_literal({str(raw)!r}))"
    if name in ("bool", "boolean"):
        return "_sa_true()" if _as_bool(raw) else "_sa_false()"
    try:
        if name in ("int", "integer"):
            return f"_text({str(int(str(raw).strip()))!r})"
        if name in ("float", "double", "decimal"):
            number = float(str(raw).strip())
            if not math.isfinite(number):
                raise ValueError("not a finite number")
            return f"_text({repr(number)!r})"
    except (TypeError, ValueError) as exc:
        raise InvalidDefaultValueError(
            f"default value {raw!r}{where} is not a valid {type_name}: {exc}"
        ) from None

    try:
        value = read_temporal(raw, name, owner=owner)
    except InvalidDefaultValueError as exc:  # such as "now": a record that gives its own date is saved without it
        logger.warning("%s. It is not written as a DEFAULT clause in the DDL.", exc)
        return None
    if not isinstance(value, date) or isinstance(value, datetime):
        value = value.replace(tzinfo=None)  # the column has no time zone; MariaDB and SQL Server refuse an offset
    if isinstance(value, datetime):
        text, oracle_type = value.isoformat(sep=" "), "TIMESTAMP"
    elif isinstance(value, date):
        text, oracle_type = value.isoformat(), "DATE"
    else:
        text, oracle_type = value.isoformat(), "TIMESTAMP"
    if dbms == "sqlite" and oracle_type == "TIMESTAMP":
        # SQLite compares text: a filter only finds what is written as SQLAlchemy stores it.
        text = (value.isoformat(" ", "microseconds") if isinstance(value, datetime) else
                value.isoformat("microseconds"))
    if dbms != "oracle":
        return repr(text)
    # Oracle takes no ISO string for a date. It has no time type either, so a time is written on a fixed day.
    if oracle_type == "TIMESTAMP" and not isinstance(value, datetime):
        text = "1970-01-01 " + text
    return f"_text({f'{oracle_type} {chr(39)}{text}{chr(39)}'!r})"


def locals_last(elements: Iterable[Any]) -> list[Any]:
    """Enumerations, or the literals of one, in the given order but with the name ``locals`` last.

    A keyword (``None``, ``class``) cannot be assigned to, so a template defines such a literal with
    ``locals()["None"] = "None"``, which that name would hide.
    """
    return sorted(elements, key=lambda element: element.name == "locals")


def docstring_default(raw: Any, type_name: str, *, owner: str = "") -> str:
    """Render a modelled default for display inside a triple-quoted docstring.

    ``python_default`` alone is not enough: the repr of a string containing a
    triple-double-quote still *contains* that sequence, which closes the
    surrounding docstring and drops what follows into the function body at
    statement indentation. This matters for ``backend/templates/router.py.j2``,
    whose generated routers are executed by ``/besser_api/deploy-app``.

    So coerce through ``python_default`` first, then make the result
    docstring-safe: no double quote survives to form the closing sequence, and
    no newline reaches column 0.
    """
    literal = python_default(raw, type_name, owner=owner)
    flattened = " ".join(literal.splitlines())
    return flattened.replace('"', "'")


def register_default_literals(env: Environment) -> None:
    """Expose ``python_default``, ``temporal_default``, ``enum_default`` and ``default_source`` to a Jinja environment.

    Every template that renders a modelled default must go through these.
    Registering from one place keeps a new generator from quietly reopening
    the sink by interpolating ``default_value`` directly.
    """
    from besser.generators.attribute_defaults import default_source

    env.filters["python_default"] = python_default
    env.filters["docstring_default"] = docstring_default
    env.globals["unreadable_default"] = unreadable_default
    env.filters["locals_last"] = locals_last
    env.tests["python_keyword"] = keyword.iskeyword
    env.globals.update(python_default=python_default, enum_default=enum_default,
                       docstring_default=docstring_default, temporal_default=temporal_default,
                       default_source=default_source)
