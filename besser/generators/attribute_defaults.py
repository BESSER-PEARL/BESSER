"""Read the modelled default of an attribute.

The metamodel keeps a default as it was given: text from the editor, a Python value from a model written
in code. A generator that writes a date or a duration as an expression of its language needs the value.
"""

import logging
import re
from datetime import date, datetime, time, timedelta
from typing import Any

from besser.BUML.metamodel.structural import Enumeration, Property
from besser.generators.default_literals import InvalidDefaultValueError, enum_default, python_default

logger = logging.getLogger(__name__)

_TYPES = {"date": date, "datetime": datetime, "time": time, "timedelta": timedelta}

#: The names of the B-UML types ``temporal_default`` reads.
TEMPORAL_TYPES = frozenset(_TYPES)

# "1 day, 2:30:00" as str(timedelta) writes it, each part optional; and the ISO 8601 form "P1DT2H30M".
_CLOCK = re.compile(r"(?:(?P<days>-?\d+) days?)?(?:(?:^|, ?| )(?P<hours>\d+):(?P<minutes>\d+)"
                    r"(?::(?P<seconds>\d+(?:\.\d+)?))?)?")
_ISO_DURATION = re.compile(r"P(?=.)(?:(?P<days>\d+)D)?(?:T(?=.)(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?"
                           r"(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?")


def has_default(attribute: Property) -> bool:
    """Whether the model gives ``attribute`` a default. Empty text is none: ``0`` and ``False`` are defaults."""
    return attribute.default_value is not None and attribute.default_value != ""


def default_values(attribute: Property) -> list:
    """The default of ``attribute`` as a list: its elements when the attribute holds several values, else the
    default alone. The elements are those of a list, or of ``1, 2`` text when they are numbers or booleans."""
    raw = attribute.default_value
    if attribute.multiplicity.max > 1:
        if isinstance(raw, (list, tuple)):
            return list(raw)
        if isinstance(raw, str) and attribute.type.name in ("int", "float", "bool"):
            return raw.split(",")
    return [raw]


def _duration(text: str) -> timedelta:
    match = _CLOCK.fullmatch(text) or _ISO_DURATION.fullmatch(text)
    if text and match:
        return timedelta(**{unit: float(amount) for unit, amount in match.groupdict().items() if amount})
    return timedelta(seconds=float(text))


def temporal_default(raw: Any, type_name: str, *, owner: str = "") -> date | datetime | time | timedelta:
    """Return the default ``raw`` of an attribute of type ``type_name`` as a Python value.

    ``raw`` is a value of that type, its ISO text, or a dict of its parts (``{"year": 2024, ...}``).
    A duration may also be a number of seconds, or ``HH:MM[:SS]`` text after an optional ``N days,``.
    ``owner`` is only used to make the error message locatable.

    Raises:
        InvalidDefaultValueError: ``raw`` is no value of that type.
    """
    python_type = _TYPES[type_name]
    try:
        if type(raw) is python_type:
            return raw
        if isinstance(raw, dict):
            return python_type(**raw)
        text = str(raw).strip()
        return _duration(text) if python_type is timedelta else python_type.fromisoformat(text)
    except (TypeError, ValueError, OverflowError) as exc:
        where = f" for {owner}" if owner else ""
        raise InvalidDefaultValueError(f"default value {raw!r}{where} is not a valid {type_name}: {exc}") from None


def default_source(attribute: Property, *, owner: str = "", prefix: str = "") -> str | None:
    """The Python expression of the default of ``attribute``: a list when it holds several values.
    ``prefix`` stands before ``date``, ``timedelta``... where the code imports them under another name.

    ``None`` when the model gives none, or gives text that is no value of the type of a date ("now"): the
    attribute is then written as one without a default.

    Raises:
        InvalidDefaultValueError: The default of another type is no value of it.
    """
    if not has_default(attribute):
        return None
    where, type_ = owner or attribute.name, attribute.type

    def source(raw: Any) -> str:
        if isinstance(type_, Enumeration):
            return enum_default(getattr(raw, "name", raw), type_.name, members=type_.literals, owner=where)
        if type_.name not in TEMPORAL_TYPES:
            return python_default(raw, type_.name, owner=where)
        value = temporal_default(raw, type_.name, owner=where)
        if isinstance(value, timedelta):
            return prefix + repr(value).removeprefix("datetime.")
        return f"{prefix}{type_.name}.fromisoformat({value.isoformat()!r})"

    try:
        values = [source(raw) for raw in default_values(attribute)]
    except InvalidDefaultValueError as error:
        if type_.name not in TEMPORAL_TYPES:
            raise
        logger.warning("%s. The attribute is written without a default.", error)
        return None
    return f"[{', '.join(values)}]" if attribute.multiplicity.max > 1 else values[0]
