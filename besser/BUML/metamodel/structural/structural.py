import copy as _copy  # aliased: `from .structural import *` would re-export it
from abc import ABC
from collections import Counter as _Counter  # aliased: `from .structural import *` would re-export it
from datetime import date as _date, time as _time  # aliased: `from .structural import *` would re-export it
from datetime import datetime, timedelta, timezone
from decimal import Decimal as _Decimal  # aliased: `from .structural import *` would re-export it
from enum import Enum
from typing import Any, Union, List, TYPE_CHECKING, Literal
import keyword
import logging
import math as _math  # aliased: `from .structural import *` would re-export it
import threading

from . import _role_names, _validation

if TYPE_CHECKING:
    from besser.BUML.metamodel.state_machine import StateMachine
    from besser.BUML.metamodel.quantum import QuantumCircuit
    from besser.BUML.metamodel.nn import NN

# constant
UNLIMITED_MAX_MULTIPLICITY = 9999

# The editor names a class or enumeration literal "..." to mark that the diagram hides elements. The model
# keeps it (the diagram round-trips); validation and generators ignore it (``DomainModel.without_placeholders``).
PLACEHOLDER_NAME = "..."

_last_timestamp = datetime.min
_timestamp_lock = threading.Lock()


def _next_timestamp() -> datetime:
    """Current time, bumped so each call is strictly later than the previous one.

    The clock often returns the same value for objects created back to back, and
    generators order members by timestamp, so ties made declaration order unstable.
    """
    global _last_timestamp
    with _timestamp_lock:
        now = datetime.now()
        if now <= _last_timestamp:
            now = _last_timestamp + timedelta(microseconds=1)
        _last_timestamp = now
        return now


class ValidationIssue(str):
    """A ``validate()`` message that knows the model elements it is about.

    It is the message itself, so code that reads messages as strings is unaffected. ``element_ids`` holds
    the ``id`` of each of those elements, most specific first (an attribute before its class), leaving out
    the elements that have none.

    Args:
        message (str): The message.
        *elements: The elements, or their ids as strings.
    """

    element_ids: tuple[str, ...]

    def __new__(cls, message: str, *elements):
        issue = super().__new__(cls, message)
        ids = (element if isinstance(element, str) else getattr(element, "id", None) for element in elements)
        issue.element_ids = tuple(dict.fromkeys(i for i in ids if isinstance(i, str) and i))
        return issue


class Element(ABC):
    """Element is the Superclass of all structural model elements.

    Args:
        timestamp (datetime): Object creation datetime (default is current time).
        is_derived (bool): Indicates whether the element is derived (False as default).
        uncertainty (float): Indicates the uncertainty level of the element as a probability between 0 and 1 (0.0 as default).
        id (str): Persistent identifier of the element, such as its editor element id (None as default).

    Attributes:
        timestamp (datetime): Object creation datetime (default is current time).
        is_derived (bool): Indicates whether the element is derived (False as default).
        uncertainty (float): Indicates the uncertainty level of the element as a probability between 0 and 1 (0.0 as default).
        id (str): Persistent identifier of the element, such as its editor element id (None as default).
    """

    def __init__(self, timestamp: datetime = None, is_derived: bool = False, uncertainty: float = 0.0,
                 id: str = None):
        self.timestamp: datetime = timestamp if timestamp is not None else _next_timestamp()
        # Explicit = passed in (or set later), as opposed to the clock default.
        self.__timestamp_explicit: bool = timestamp is not None
        self.is_derived: bool = is_derived
        self.uncertainty: float = uncertainty
        self.id: str = id

    @property
    def id(self) -> str:
        """str: Get the persistent identifier of the element (None when it has none).

        The editor converters keep it across a round trip, so it survives a
        rename. It takes no part in equality or hashing (both stay identity).
        """
        return getattr(self, "_Element__id", None)

    @id.setter
    def id(self, id: str):
        """str: Set the persistent identifier of the element."""
        self.__id = id

    @property
    def timestamp(self) -> datetime:
        """datetime: Get the timestamp of the element."""
        return self.__timestamp

    @timestamp.setter
    def timestamp(self, timestamp: datetime):
        """datetime: Set the timestamp of the element (marks it as explicit).

        A timezone-aware value is stored as naive UTC, as ``parse_iso_timestamp``
        does, since sorting cannot compare it with the naive clock default.
        """
        if isinstance(timestamp, datetime) and timestamp.tzinfo is not None:
            timestamp = timestamp.astimezone(timezone.utc).replace(tzinfo=None)
        self.__timestamp = timestamp
        self.__timestamp_explicit = True

    @property
    def has_explicit_timestamp(self) -> bool:
        """bool: True when the timestamp was given (constructor argument or setter)
        rather than defaulted to the creation time.

        Serializers (code builder, editor JSON) only write explicit timestamps,
        so the same input always gives the same output.
        """
        return getattr(self, "_Element__timestamp_explicit", False)

    @property
    def is_derived(self) -> bool:
        """bool: Get whether the element is derived."""
        return self.__is_derived

    @is_derived.setter
    def is_derived(self, is_derived: bool):
        """bool: Set whether the element is derived."""
        self.__is_derived = is_derived

    @property
    def uncertainty(self) -> float:
        """float: Get the uncertainty level of the element as a probability between 0 and 1."""
        return self.__uncertainty

    @uncertainty.setter
    def uncertainty(self, uncertainty: float):
        """
        float: Set the uncertainty level of the element as a probability between 0 and 1.

        Raises:
            ValueError: If the uncertainty value is not between 0 and 1 inclusive.
        """
        if not 0 <= uncertainty <= 1:
            raise ValueError("Uncertainty must be a probability between 0 and 1 inclusive")
        self.__uncertainty = float(uncertainty)

class Metadata(Element):
    """The Metadata class stores additional information about named elements.

    Args:
        description (str): Description of the element (None as default).
        uri (str): Uniform resource identifier for the element (None as default).
        synonyms (List[str]): List of synonyms of the element (None as default).
        icon (str): Icon representing the element (None as default).
        timestamp (datetime): Object creation datetime (default is current time).

    Attributes:
        description (str): Description of the element (None as default).
        uri (str): Uniform resource identifier for the element (None as default).
        synonyms (List[str]): List of synonyms of the element (None as default).
        icon (str): Icon representing the element (None as default).
        timestamp (datetime): Object creation datetime (default is current time).
    """

    def __init__(self, description: str = None, uri: str = None, synonyms: List[str] = None, icon: str = None,
                 timestamp: datetime = None):
        super().__init__(timestamp)
        self.description: str = description
        self.uri: str = uri
        self.synonyms: List[str] = synonyms
        self.icon: str = icon

    @property
    def description(self) -> str:
        """str: Get the description of the metadata."""
        return self.__description

    @description.setter
    def description(self, description: str):
        """str: Set the description of the metadata."""
        self.__description = description

    @property
    def uri(self) -> str:
        """str: Get the URI of the metadata."""
        return self.__uri

    @uri.setter
    def uri(self, uri: str):
        """str: Set the URI of the metadata."""
        self.__uri = uri

    @property
    def synonyms(self) -> List[str]:
        """List[str]: Get the list of synonyms of the metadata."""
        return self.__synonyms

    @synonyms.setter
    def synonyms(self, synonyms: List[str]):
        """List[str]: Set the list of synonyms of the metadata."""
        self.__synonyms = synonyms

    @property
    def icon(self) -> str:
        """str: Get the icon representing the metadata."""
        return self.__icon

    @icon.setter
    def icon(self, icon: str):
        """str: Set the icon representing the metadata."""
        self.__icon = icon

    def __repr__(self):
        return f"Metadata({self.description}, {self.uri}, {self.synonyms}, {self.icon}, {self.timestamp})"


class NamedElement(Element):
    """NamedElement represent a structural element with a name.

    Args:
        name (str): The name of the named element
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the named element (None as default).
        visibility (str): Determines the kind of visibility of the named element (public as default).
        is_derived (bool): Indicates whether the element is derived (False as default).

    Attributes:
        name (str): The name of the named element
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the named element (None as default).
        visibility: Determines the kind of visibility of the named element (public as default).
        is_derived (bool): Indicates whether the element is derived (False as default).
    """

    # Subclasses whose names are external identifiers (e.g. cloud region ``us-east1``) set this.
    _NAME_ALLOWS_HYPHENS: bool = False

    def __init__(self, name: str, timestamp: datetime = None, metadata: Metadata = None,
                 visibility: str = "public", is_derived: bool = False, uncertainty: float = 0.0,
                 id: str = None):
        super().__init__(timestamp, is_derived, uncertainty, id)
        self.name: str = name
        self.metadata: Metadata = metadata
        self.visibility: str = visibility


    @property
    def name(self) -> str:
        """str: Get the name of the named element."""
        return self.__name

    @name.setter
    def name(self, name: str):
        """
        str: Set the name of the named element.

        Raises:
            ValueError: If the name is None, empty, whitespace-only, or contains spaces, or hyphens
                unless the class sets ``_NAME_ALLOWS_HYPHENS``.
        """
        if name is None:
            raise ValueError("Name cannot be None.")
        if not isinstance(name, str) or name.strip() == "":
            raise ValueError("Name cannot be empty or whitespace-only.")
        if ' ' in name:
            raise ValueError(
                f"'{name}' is invalid. Name cannot contain spaces. Write for example '{'_'.join(name.split())}'."
            )
        if '-' in name and not type(self)._NAME_ALLOWS_HYPHENS:
            raise ValueError(f"'{name}' is invalid. Hyphens are not allowed; use '_' instead.")
        if keyword.iskeyword(name):
            logging.warning(f"'{name}' is a Python keyword. This may cause issues in generated code.")
        self.__name = name

    @property
    def is_placeholder(self) -> bool:
        """bool: True when the element is named ``PLACEHOLDER_NAME`` (``"..."``), the editor's mark for
        elements hidden from the diagram. Validation and generators ignore such elements."""
        return self.__name == PLACEHOLDER_NAME

    @property
    def visibility(self) -> str:
        """str: Get the visibility of the named element."""
        return self.__visibility

    @visibility.setter
    def visibility(self, visibility: str):
        """
        str: Set the visibility of the named element.

        Raises:
            ValueError: If the visibility provided is none of these: public,
            private, protected, or package.
        """
        if visibility not in ['public', 'private', 'protected', 'package']:
            raise ValueError("Invalid value of visibility")
        self.__visibility = visibility

    @property
    def metadata(self) -> Metadata:
        """Metadata: Get the metadata of the named element."""
        return self.__metadata

    @metadata.setter
    def metadata(self, metadata: Metadata):
        """Metadata: Set the metadata of the named element."""
        self.__metadata = metadata

class Type(NamedElement):
    """Type is the Superclass of classes and data types in the model.

    Args:
        name (str): The name of the Type.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the type (None as default).
        is_derived (bool): Indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the Type.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the type (None as default).
        is_derived (bool): Indicates whether the element is derived (False as default).
    """

    def __init__(self, name: str, timestamp: datetime = None, metadata: Metadata = None,
                is_derived: bool = False, uncertainty: float = 0.0, id: str = None):
        super().__init__(name, timestamp, metadata, is_derived=is_derived, uncertainty=uncertainty, id=id)

    def __repr__(self):
        return f"Type({self.name}, {self.timestamp}, {self.metadata})"

class DataType(Type):
    """Represents a data type.

    This class inherits from NamedElement and is used to model data types.

    Args:
        name (str): The name of the data type.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the data type (None as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the data type.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the data type (None as default).
    """

    def __repr__(self):
        return f"DataType({self.name})"

class PrimitiveDataType(DataType):
    """Class representing a primitive data type.

    This class is a subclass of DataType and is used to represent primitive data types
    with a specified name.

    Args:
        name (str): The name of the primitive data type.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the primitive data type (None as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the primitive data type.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the primitive data type (None as default).
    """

    @NamedElement.name.setter
    def name(self, name: str):
        """
        str: Set the name of the PrimitiveDataType.

        Raises:
            ValueError: If an invalid primitive data type is provided.
                        Allowed values are int, float, str, bool, time, date,
                        datetime, timedelta, and any.
        """
        if name not in ['int', 'float', 'str', 'bool', 'time', 'date', 'datetime', 'timedelta', 'any']:
            raise ValueError("Invalid primitive data type")
        super(PrimitiveDataType, PrimitiveDataType).name.fset(self, name)

    # A primitive type is its name: the one of a converted diagram or of a copied model is ``IntegerType`` too.
    def __eq__(self, other):
        if not isinstance(other, PrimitiveDataType):
            return NotImplemented
        return self.name == other.name

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"PrimitiveDataType({self.name}, {self.timestamp}, {self.metadata})"

# Define instances of PrimitiveDataType
StringType = PrimitiveDataType("str")
IntegerType = PrimitiveDataType("int")
FloatType = PrimitiveDataType("float")
BooleanType = PrimitiveDataType("bool")
TimeType = PrimitiveDataType("time")
DateType = PrimitiveDataType("date")
DateTimeType = PrimitiveDataType("datetime")
TimeDeltaType = PrimitiveDataType("timedelta")
AnyType = PrimitiveDataType("any")
data_types = {StringType, IntegerType, FloatType, BooleanType,
              TimeType, DateType, DateTimeType, TimeDeltaType, AnyType}


class MethodImplementationType(Enum):
    """Enumeration representing the type of implementation for a method.

    Attributes:
        NONE: No implementation (abstract method or signature only).
        CODE: Implementation provided as Python code string.
        BAL: Implementation provided as BESSER Action Language code string.
        STATE_MACHINE: Implementation defined by a state machine.
        QUANTUM_CIRCUIT: Implementation defined by a quantum circuit.
        NEURAL_NETWORK: Implementation defined by a neural network.
    """
    NONE = "none"
    CODE = "code"
    BAL = "besser_action_language"
    STATE_MACHINE = "state_machine"
    QUANTUM_CIRCUIT = "quantum_circuit"
    NEURAL_NETWORK = "neural_network"


class EnumerationLiteral(NamedElement):
    """Class representing an enumeration literal.

    This class is a subclass of NamedElement and is used to represent individual
    literals within an enumeration.

    Args:
        name (str): The name of the enumeration literal.
        owner (DataType): The owner data type of the enumeration literal (None as default).
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the literal (None as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the enumeration literal.
        owner (DataType): Represents the owner data type of the enumeration literal (None as default).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the literal (None as default).
    """

    def __init__(self, name: str, owner: DataType=None, timestamp: datetime = None, metadata: Metadata = None, uncertainty: float = 0.0,
                 id: str = None):
        super().__init__(name, timestamp, metadata, uncertainty=uncertainty, id=id)
        self.owner: DataType = owner

    @property
    def owner(self) -> DataType:
        """Datatype: Get the owner."""
        return self.__owner

    @owner.setter
    def owner(self, owner: DataType):
        """
        DataType: Set the owner.

        Raises:
            ValueError: If the owner is not an enumeration.
        """
        if isinstance(owner, PrimitiveDataType):
            raise ValueError("Invalid owner")
        self.__owner = owner

    def __repr__(self):
        return f"EnumerationLiteral({self.name}, {self.owner}, {self.timestamp}, {self.metadata})"

class Enumeration(DataType):
    """Class representing an enumeration.

    This class is a subclass of DataType and is used to represent enumerations
    with a specified name and a set of enumeration literals.

    Args:
        name (str): The name of the enumeration data type.
        literals (set[EnumerationLiteral]): Set of enumeration literals associated with the
                enumeration (None as default).
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the enumeration (None as default).

    Attributes:
        name (str): Inherited from DataType, represents the name of the enumeration.
        literals (set[EnumerationLiteral]): Represents a set of enumeration literals associated
                with the enumeration (None as default).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is
                current time).
        metadata (Metadata): Metadata information for the enumeration (None as default).
    """

    def __init__(self, name: str, literals: set[EnumerationLiteral] = None, timestamp: datetime = None,
                 metadata: Metadata = None, uncertainty: float = 0.0, id: str = None):
        super().__init__(name, timestamp, metadata, uncertainty=uncertainty, id=id)
        self.literals: set[EnumerationLiteral] = literals if literals is not None else set()

    @property
    def literals(self) -> set[EnumerationLiteral]:
        """set[EnumerationLiteral]: Get the set of literals."""
        return self.__literals

    @literals.setter
    def literals(self, literals: set[EnumerationLiteral]):
        """
        DataType: Set the literals.

        Raises:
            ValueError: if two literals have the same name.
        """
        if literals is not None:
            names = [literal.name for literal in literals]
            if len(names) != len(set(names)):
                raise ValueError("An enumeration cannot have two literals with the same name")
            for literal in literals:
                literal.owner = self
            self.__literals = literals
        else:
            self.__literals = set()

    def add_literal(self, literal: EnumerationLiteral):
        """
        Add an enumeration literal to the set.

        Raises:
            ValueError: if the enumeration literal name already exist.
        """
        if any(existing.name == literal.name for existing in self.literals):
            raise ValueError(f"An enumeration cannot have two literals with the same name: '{literal.name}'")
        literal.owner = self
        self.literals.add(literal)

    def __getattr__(self, name):
        try:
            literals = object.__getattribute__(self, "_Enumeration__literals")
        except AttributeError:
            raise AttributeError(name)
        for literal in literals:
            if literal.name == name:
                return literal
        raise AttributeError(f"{name} is not a valid literal of {self.name}")

    def __repr__(self):
        return f"Enumeration({self.name}, {self.literals}, {self.timestamp}, {self.metadata})"

class TypedElement(NamedElement):
    """TypedElement is a subclass of NamedElement and is used to represent elements
    that have a specific type.

    Args:
        name (str): The name of the typed element.
        type (Type, str): The data type of the typed element.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the typed element (None as default).
        visibility (str): Determines the kind of visibility of the typed element (public as default).
        is_derived (bool): Indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the typed element.
        type (Type): The data type of the typed element.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the typed element (None as default).
        visibility (str): Inherited from NamedElement, represents the visibility of the typed element (public as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    type_mapping = {
        "str": StringType,
        "string": StringType,
        "int": IntegerType,
        "float": FloatType,
        "bool": BooleanType,
        "time": TimeType,
        "date": DateType,
        "datetime": DateTimeType,
        "timedelta": TimeDeltaType
    }

    def __init__(self, name: str, type: Union[Type, str], timestamp: datetime = None, metadata: Metadata = None,
                 visibility: str="public", is_derived: bool = False, uncertainty: float = 0.0, id: str = None):
        super().__init__(name, timestamp, metadata, visibility, is_derived, uncertainty, id)
        self.type = self.type_mapping.get(type, type)

    @property
    def type(self) -> Type:
        """Type: Get the type of the typed element."""
        return self.__type

    @type.setter
    def type(self, type: Type):
        """Type: Set the type of the typed element."""
        self.__type = type

class Multiplicity(Element):
    """Represents the multiplicity of a Property.

    It consists of a minimum and maximum value, indicating the allowed range.

    Args:
        min_multiplicity (int): The minimum multiplicity.
        max_multiplicity (int | Literal["*"]): The maximum multiplicity. Use "*" for unlimited.
        is_derived (bool): Indicates whether the element is derived (False as default).

    Attributes:
        min (int): The minimum multiplicity.
        max (int): The maximum multiplicity.
        is_derived (bool): Indicates whether the element is derived (False as default).
    """

    def __init__(self, min_multiplicity: int, max_multiplicity: int | Literal["*"], is_derived: bool = False, uncertainty: float = 0.0):
        super().__init__(is_derived=is_derived, uncertainty=uncertainty)
        self.min: int = min_multiplicity
        self.max: int = max_multiplicity

    @property
    def min(self) -> int:
        """int: Get the minimum multiplicity."""
        return self.__min

    @min.setter
    def min(self, min_multiplicity: int):
        """
        int: Set the minimum multiplicity

        Raises:
            ValueError: (Invalid min multiplicity) if the minimum multiplicity is less than 0.
        """
        if min_multiplicity < 0:
            raise ValueError("Invalid min multiplicity")
        self.__min = min_multiplicity

    @property
    def max(self) -> int:
        """int: Get the maximum multiplicity."""
        return self.__max

    @max.setter
    def max(self, max_multiplicity: int | Literal["*"]):
        """
        int: Set the maximum multiplicity.

        Raises:
            ValueError: (Invalid max multiplicity) if the maximum multiplicity is less than 0 or
            less than minimum multiplicity.
        """
        if max_multiplicity == "*":
            max_multiplicity = UNLIMITED_MAX_MULTIPLICITY
        if max_multiplicity <= 0:
            raise ValueError("Invalid max multiplicity")
        if max_multiplicity < self.min:
            raise ValueError("Invalid max multiplicity")
        self.__max = max_multiplicity

    def __repr__(self):
        return f'Multiplicity({self.min}, {self.max}, is_derived={self.is_derived})'


_RANGE_TYPE_NAMES = ("int", "float")


def _check_range_bound(attr_name: str, type_: Any, bound: Any) -> int | float:
    """Validate one value-range bound against the attribute's type and return it normalised.

    A bound must be a finite int or float (not a bool), the type must be the int or float
    primitive, and an int type only accepts whole numbers (``5.0`` is stored as ``5``).

    Raises:
        ValueError: when the bound or the type does not allow a value range.
    """
    if isinstance(bound, bool) or not isinstance(bound, (int, float)):
        raise ValueError(
            f"The value range of '{attr_name}' needs numeric bounds; got {bound!r}."
        )
    if isinstance(bound, float) and not _math.isfinite(bound):
        raise ValueError(f"The value range of '{attr_name}' needs finite bounds; got {bound!r}.")
    type_name = getattr(type_, "name", None)
    if not isinstance(type_, PrimitiveDataType) or type_name not in _RANGE_TYPE_NAMES:
        raise ValueError(
            f"Only int and float attributes can have a value range; '{attr_name}' is of type "
            f"{type_name if type_name is not None else type_!r}."
        )
    if type_name == "int":
        if isinstance(bound, float):
            if not bound.is_integer():
                raise ValueError(
                    f"The value range of the int attribute '{attr_name}' needs integer bounds; got {bound!r}."
                )
            return int(bound)
    return bound


def _format_range_bound(bound: int | float) -> str:
    """str: A bound written as an OCL numeric literal (never in exponent notation)."""
    if isinstance(bound, int):
        return str(bound)
    text = repr(bound)
    if "e" in text or "E" in text:
        text = format(_Decimal(text), "f")
        if "." not in text:
            text += ".0"
    return text


def _number_from_text(text: str) -> int | float | None:
    """int | float | None: The number ``text`` reads as, or None when it is not a number."""
    for read in (int, float):
        try:
            return read(text)
        except ValueError:
            continue
    return None


def _describe_range(min_value: int | float | None, max_value: int | float | None) -> str:
    """str: A plain-language description of a value range."""
    if min_value is not None and max_value is not None:
        return f"between {_format_range_bound(min_value)} and {_format_range_bound(max_value)}"
    if min_value is not None:
        return f"at least {_format_range_bound(min_value)}"
    return f"at most {_format_range_bound(max_value)}"


def _is_bool_default(value: Any) -> bool:
    return isinstance(value, bool) or str(value).strip().lower() in (
        "true", "yes", "1", "on", "t", "y", "false", "no", "0", "off", "f", "n")


def _is_int_default(value: Any) -> bool:
    try:
        int(str(value).strip())
    except ValueError:
        return False
    return True


def _is_float_default(value: Any) -> bool:
    try:
        return _math.isfinite(float(str(value).strip()))
    except ValueError:
        return False


def _is_iso_default(type_: type):
    """A check for a date or time: any value that is not text, or text in ISO form."""
    def check(value: Any) -> bool:
        if not isinstance(value, str):
            return True
        try:
            type_.fromisoformat(value.strip())
        except ValueError:
            return False
        return True
    return check


#: Primitive type -> (whether a default is a value of it, how a message names such a value).
_DEFAULT_CHECKS = {
    "bool": (_is_bool_default, "true or false"),
    "int": (_is_int_default, "a whole number (for example 5)"),
    "float": (_is_float_default, "a number (for example 2.5)"),
    "date": (_is_iso_default(_date), "a date (for example 2026-01-31)"),
    "datetime": (_is_iso_default(datetime), "a date and time (for example 2026-01-31T08:30)"),
    "time": (_is_iso_default(_time), "a time (for example 08:30)"),
}
_DEFAULT_REFUSED = ("The FastAPI backend, Django, SQLAlchemy, SQL, Pydantic, REST API, JSON Schema and Spring "
                    "generators refuse the model.")
_DEFAULT_KEPT = ("The JSON Schema and Spring generators refuse the model, and the generated Pydantic and "
                 "SQLAlchemy code keeps the text as the default.")


def _check_max_length(attr_name: str, type_: Any, max_length: Any) -> int:
    """Validate the maximum length of a str attribute and return it.

    The length must be a whole number of at least 1 (not a bool) and the type must be the str
    primitive.

    Raises:
        ValueError: when the length or the type does not allow a maximum length.
    """
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError(
            f"The max_length of '{attr_name}' must be a whole number; got {max_length!r}."
        )
    if max_length < 1:
        raise ValueError(
            f"The max_length of '{attr_name}' must be at least 1; got {max_length!r}."
        )
    type_name = getattr(type_, "name", None)
    if not isinstance(type_, PrimitiveDataType) or type_name != "str":
        raise ValueError(
            f"Only str attributes can have a max_length; '{attr_name}' is of type "
            f"{type_name if type_name is not None else type_!r}."
        )
    return max_length


def fits_decimal(value: Any, precision: int, scale: int) -> bool:
    """bool: Whether the number ``value`` has at most ``precision - scale`` digits before the decimal point and
    ``scale`` after it, so that a column with these digits holds it as it is. Of a ``float`` the 15 digits it keeps
    count, as in the generated code: 0.1 + 0.2 is 0.3."""
    number = _Decimal(f"{value:.15g}" if isinstance(value, float) else value)
    before, _, after = format(number, "f").lstrip("-").partition(".")
    return number.is_finite() and len(before.lstrip("0")) <= precision - scale and len(after.rstrip("0")) <= scale


def _check_decimal(attr_name: str, type_: Any, precision: Any, scale: Any) -> tuple[int | None, int | None]:
    """Validate the (precision, scale) pair of a float attribute and return it.

    The precision is a whole number of at least 1 (not a bool) and the scale a whole number from 0
    to the precision. A precision without a scale means scale 0, as in SQL. A scale without a
    precision is refused, and so is any value on a type other than the float primitive. Two None
    values mean no (precision, scale) and are returned as they are.

    Raises:
        ValueError: when the pair or the type does not allow a precision and scale.
    """
    if precision is None and scale is None:
        return None, None
    if precision is None:
        raise ValueError(
            f"The scale of '{attr_name}' needs a precision; got scale {scale!r} without one."
        )
    for label, number in (("precision", precision), ("scale", scale)):
        if number is not None and (isinstance(number, bool) or not isinstance(number, int)):
            raise ValueError(
                f"The {label} of '{attr_name}' must be a whole number; got {number!r}."
            )
    if precision < 1:
        raise ValueError(f"The precision of '{attr_name}' must be at least 1; got {precision!r}.")
    scale = 0 if scale is None else scale
    if scale < 0 or scale > precision:
        raise ValueError(
            f"The scale of '{attr_name}' must be between 0 and its precision ({precision}); got {scale!r}."
        )
    type_name = getattr(type_, "name", None)
    if not isinstance(type_, PrimitiveDataType) or type_name != "float":
        raise ValueError(
            f"Only float attributes can have a precision and scale; '{attr_name}' is of type "
            f"{type_name if type_name is not None else type_!r}."
        )
    return precision, scale


# Properties are owned by a class or an association and point to a type with a multiplicity
class Property(TypedElement):
    """A property can represents an attribute of a class or an end of an association.

    Properties are owned by a class or an association.

    Args:
        name (str): The name of the property.
        type (Type): The type of the property.
        owner (Type): The type that owns the property (None as default).
        multiplicity (Multiplicity): The multiplicity of the property (1..1 as default).
        visibility (str): The visibility of the property (public as default).
        is_composite (bool): Indicates whether the property is a composite (False as default).
        is_navigable (bool): Indicates whether the property is navigable in a relationship (True as default).
        is_id (bool): Indicates whether the property is an id (False as default).
        is_read_only (bool): Indicates whether the property is read only (False as default).
        is_optional (bool): Indicates whether the property is optional/nullable (False as default). A
            multiplicity whose lower bound is 0 makes the property optional as well, unless it is an identifier.
        default_value (Any): The default value of the property (None as default).
        min_value (int | float | None): Optional inclusive lower bound of the attribute's values (None as default).
            Only allowed when the type is int or float; an int property only accepts integer bounds.
        max_value (int | float | None): Optional inclusive upper bound of the attribute's values (None as default).
            Same rules as ``min_value``; it may not be lower than ``min_value``.
        max_length (int | None): Optional maximum number of characters of the attribute's values (None as
            default, meaning unbounded). Only allowed when the type is str; a whole number of at least 1.
        precision (int | None): Optional total number of digits of a float attribute's values (None as
            default). Only allowed when the type is float; a whole number of at least 1.
        scale (int | None): Optional number of digits after the decimal point, from 0 to ``precision``
            (None as default; 0 when only a precision is given). It needs a precision.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the property (None as default).
         is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from TypedElement, represents the name of the property.
        type (Type): Inherited from TypedElement, represents the type of the property.
        owner (Type): The type that owns the property (public as default).
        multiplicity (Multiplicity): The multiplicity of the property (1..1 as default).
        visibility (str): Inherited from TypedElement, represents the visibility of the property (public as default).
        is_composite (bool): Indicates whether the property is a composite (False as default).
        is_navigable (bool): Indicates whether the property is navigable in a relationship (True as default).
        is_id (bool): Indicates whether the property is an id (False as default).
        is_read_only (bool): Indicates whether the property is read only (False as default).
        is_optional (bool): Whether the property is optional/nullable: set with ``is_optional=True``, or by a
            multiplicity whose lower bound is 0 (not for an identifier).
        default_value (Any): The default value of the property (None as default).
        min_value (int | float | None): Optional inclusive lower bound of the values (None when unbounded).
        max_value (int | float | None): Optional inclusive upper bound of the values (None when unbounded).
        max_length (int | None): Optional maximum number of characters of a str attribute (None when unbounded).
        precision (int | None): Optional total number of digits of a float attribute (None when not set).
        scale (int | None): Optional number of digits after the decimal point (None when no precision is set).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the property (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    def __init__(self, name: str, type: Type, owner: Type = None, multiplicity: Multiplicity | None = None,
                 visibility: str = 'public', is_composite: bool = False, is_navigable: bool = True,
                 is_id: bool = False, is_read_only: bool = False, is_optional: bool = False,
                 is_external_id: bool = False,
                 default_value: Any = None,
                 timestamp: datetime = None, metadata: Metadata = None, is_derived: bool = False,
                 uncertainty: float = 0.0, id: str = None,
                 min_value: int | float | None = None, max_value: int | float | None = None,
                 max_length: int | None = None,
                 precision: int | None = None, scale: int | None = None):

        # The bounds exist before the type setter runs, so it can re-check them.
        self.__min_value = None
        self.__max_value = None
        self.__max_length = None
        self.__precision = None
        self.__scale = None
        super().__init__(name, type, timestamp, metadata, visibility, is_derived, uncertainty, id)
        self.owner: Type = owner
        self.multiplicity = multiplicity if multiplicity is not None else Multiplicity(1, 1)
        self.is_composite: bool = is_composite
        self.is_navigable: bool = is_navigable

        self.__is_id = False
        self.__is_optional = False
        self.__is_external_id = False

        self.is_id: bool = is_id
        self.is_read_only: bool = is_read_only
        self.is_optional: bool = is_optional
        self.is_external_id: bool = is_external_id
        self.default_value: Any = default_value
        self.min_value = min_value
        self.max_value = max_value
        self.max_length = max_length
        self.precision = precision
        self.scale = scale

    @property
    def type(self) -> Type:
        """Type: Get the type of the property."""
        return TypedElement.type.fget(self)

    @type.setter
    def type(self, type: Type):
        """
        Type: Set the type of the property.

        Raises:
            ValueError: if the property has a value range the new type cannot hold
                (a type other than int or float, or int with a fractional bound), has a
                max_length and the new type is not str, has a precision and the new type is
                not float, or is an association end
                and the new class already has an end of the same name.
            TypeError: if the property is an association end and the type is not a Class.
        """
        min_value, max_value = (
            None if bound is None else _check_range_bound(self.name, type, bound)
            for bound in (self.__min_value, self.__max_value)
        )
        if self.__max_length is not None:
            _check_max_length(self.name, type, self.__max_length)
        if self.__precision is not None:
            _check_decimal(self.name, type, self.__precision, self.__scale)
        # ``owner`` does not exist yet when __init__ sets the type.
        association = getattr(self, "_Property__owner", None)
        if isinstance(association, Association) and type is not self.type:
            self._move_end(association, type)
        else:
            TypedElement.type.fset(self, type)
        self.__min_value, self.__max_value = min_value, max_value

    def _move_end(self, association: "Association", type: "Class") -> None:
        """Make this end of ``association`` refer to another class, and both classes agree with it."""
        _validation.require_instance(type, Class)
        previous = self.type
        previous._delete_association(association)
        TypedElement.type.fset(self, type)
        try:
            association.ends = association.ends  # checks the end names and registers with every class
        except Exception:
            TypedElement.type.fset(self, previous)
            previous._add_association(association)
            raise

    @property
    def min_value(self) -> int | float | None:
        """int | float | None: Get the inclusive lower bound of the values (None when unbounded)."""
        return self.__min_value

    @min_value.setter
    def min_value(self, min_value: int | float | None):
        """
        int | float | None: Set the inclusive lower bound of the values (None removes it).

        Raises:
            ValueError: if the bound is not a finite number, the type is not int or float,
                the type is int and the bound is fractional, or the bound exceeds ``max_value``.
        """
        if min_value is not None:
            min_value = _check_range_bound(self.name, self.type, min_value)
            if self.__max_value is not None and min_value > self.__max_value:
                raise ValueError(
                    f"The min_value of '{self.name}' ({min_value}) cannot be greater than "
                    f"its max_value ({self.__max_value})."
                )
        self.__min_value = min_value

    @property
    def max_value(self) -> int | float | None:
        """int | float | None: Get the inclusive upper bound of the values (None when unbounded)."""
        return self.__max_value

    @max_value.setter
    def max_value(self, max_value: int | float | None):
        """
        int | float | None: Set the inclusive upper bound of the values (None removes it).

        Raises:
            ValueError: if the bound is not a finite number, the type is not int or float,
                the type is int and the bound is fractional, or the bound is below ``min_value``.
        """
        if max_value is not None:
            max_value = _check_range_bound(self.name, self.type, max_value)
            if self.__min_value is not None and max_value < self.__min_value:
                raise ValueError(
                    f"The max_value of '{self.name}' ({max_value}) cannot be lower than "
                    f"its min_value ({self.__min_value})."
                )
        self.__max_value = max_value

    @property
    def max_length(self) -> int | None:
        """int | None: Get the maximum number of characters of the values (None when unbounded)."""
        return self.__max_length

    @max_length.setter
    def max_length(self, max_length: int | None):
        """
        int | None: Set the maximum number of characters of the values (None removes it).

        Raises:
            ValueError: if the length is not a whole number of at least 1 (a bool is refused),
                or the type is not str.
        """
        if max_length is not None:
            max_length = _check_max_length(self.name, self.type, max_length)
        self.__max_length = max_length

    @property
    def precision(self) -> int | None:
        """int | None: Get the total number of digits of the values (None when not set)."""
        return self.__precision

    @precision.setter
    def precision(self, precision: int | None):
        """
        int | None: Set the total number of digits of the values (None removes it and the scale).

        A precision without a scale gives scale 0.

        Raises:
            ValueError: if the precision is not a whole number of at least 1 (a bool is refused),
                the type is not float, or the current scale is greater than the precision.
        """
        if precision is None:
            self.__precision = None
            self.__scale = None
            return
        self.__precision, self.__scale = _check_decimal(self.name, self.type, precision, self.__scale)

    @property
    def scale(self) -> int | None:
        """int | None: Get the number of digits after the decimal point (None when no precision is set)."""
        return self.__scale

    @scale.setter
    def scale(self, scale: int | None):
        """
        int | None: Set the number of digits after the decimal point (None means 0 when a precision is set).

        Raises:
            ValueError: if the scale is not a whole number from 0 to the precision (a bool is
                refused), or the property has no precision.
        """
        self.__precision, self.__scale = _check_decimal(self.name, self.type, self.__precision, scale)

    def has_value_range(self) -> bool:
        """bool: Whether the property has a lower or an upper bound."""
        return self.__min_value is not None or self.__max_value is not None

    def value_range_constraint(self) -> "Constraint | None":
        """Constraint | None: The OCL invariant equivalent to the property's value range.

        The invariant is ``self.<attr> >= min and self.<attr> <= max`` on the owning class,
        with one side only when one bound is set. It is derived: the model does not store it
        in ``DomainModel.constraints``. Returns None when the property has no range or no
        owning class, and when it is derived or multi-valued: its range is then not enforced
        (a derived value is computed, and the comparison does not apply to a collection).
        """
        if not self.has_value_range() or not isinstance(self.owner, Class):
            return None
        if self.is_derived or self.multiplicity.max > 1:
            return None
        parts = []
        if self.__min_value is not None:
            parts.append(f"self.{self.name} >= {_format_range_bound(self.__min_value)}")
        if self.__max_value is not None:
            parts.append(f"self.{self.name} <= {_format_range_bound(self.__max_value)}")
        name = f"{self.owner.name}_{self.name}_range"
        return Constraint(
            name=name,
            context=self.owner,
            expression=f"context {self.owner.name} inv {name}: {' and '.join(parts)}",
            language="OCL",
            description=f"{self.name} must be {_describe_range(self.__min_value, self.__max_value)}.",
        )

    @property
    def owner(self) -> Type:
        """Type: Get the owner type of the property."""
        return self.__owner

    @owner.setter
    def owner(self, owner: Type):
        """
        Type: Set the owner type of the property.

        Raises:
            ValueError: (Invalid owner) if the owner is instance of DataType.
        """
        if isinstance(owner, DataType):
            raise ValueError("Invalid owner")
        self.__owner = owner

    @property
    def multiplicity(self) -> Multiplicity:
        """Multiplicity: Get the multiplicity of the property."""
        return self.__multiplicity

    @multiplicity.setter
    def multiplicity(self, multiplicity: Multiplicity):
        """Multiplicity: Set the multiplicity of the property."""
        self.__multiplicity = multiplicity

    @property
    def is_composite(self) -> bool:
        """bool: Get whether the property is composite."""
        return self.__is_composite

    @is_composite.setter
    def is_composite(self, is_composite: bool):
        """bool: Set whether the property is composite."""
        self.__is_composite = is_composite

    @property
    def is_navigable(self) -> bool:
        """bool: Get whether the property is navigable."""
        return self.__is_navigable

    @is_navigable.setter
    def is_navigable(self, is_navigable: bool):
        """bool: Set whether the property is navigable."""
        self.__is_navigable = is_navigable

    @property
    def is_id(self) -> bool:
        """bool: Get whether the property is an id."""
        return self.__is_id

    @is_id.setter
    def is_id(self, is_id: bool):
        """bool: Set whether the property is an id."""
        if is_id is True and self.__is_optional is True:
            raise ValueError("A property cannot be both an identifier and optional.")
        self.__is_id = is_id

    @property
    def is_read_only(self) -> bool:
        """bool: Get whether the property is read only."""
        return self.__is_read_only

    @is_read_only.setter
    def is_read_only(self, is_read_only: bool):
        """bool: Set whether the property is read only."""
        self.__is_read_only = is_read_only

    @property
    def is_optional(self) -> bool:
        """bool: Get whether the property is optional: ``is_optional=True``, or a multiplicity whose lower
        bound is 0 (#428 added the flag as the simple way to say ``Multiplicity(0, 1)``). An identifier or
        an external identifier is never optional because of its multiplicity."""
        return self.__is_optional or (self.__multiplicity.min == 0
                                      and not self.__is_id and not self.__is_external_id)

    @is_optional.setter
    def is_optional(self, is_optional: bool):
        """bool: Set whether the property is optional."""
        if is_optional is True and self.__is_id is True:
            raise ValueError("A property cannot be both an identifier and optional.")
        if is_optional is True and self.__is_external_id is True:
            raise ValueError("A property cannot be both an external identifier and optional.")
        self.__is_optional = is_optional

    @property
    def is_external_id(self) -> bool:
        """bool: Get whether the property is an external identifier.

        External identifiers are user-facing keys (e.g. ``name``, ``email``,
        ``sku``) that people outside the system use to locate an object,
        distinct from the internal/surrogate primary key (``is_id``). The
        external ids a class declares together form its key: one alone is a
        unique attribute, several are unique together, and inherited ones are
        the parent's key. A property can be both ``is_id`` and
        ``is_external_id`` when a natural key also serves as the PK.
        """
        return self.__is_external_id

    @is_external_id.setter
    def is_external_id(self, is_external_id: bool):
        """bool: Set whether the property is an external identifier."""
        if is_external_id is True and self.__is_optional is True:
            raise ValueError("A property cannot be both an external identifier and optional.")
        self.__is_external_id = is_external_id

    @property
    def default_value(self) -> Any:
        """Any: Get the default value of the property."""
        return self.__default_value

    @default_value.setter
    def default_value(self, default_value: Any):
        """Any: Set the default value of the property."""
        self.__default_value = default_value

    def opposite_end(self) -> "Property":
        """Property: Get the opposite end of the property if it is an association end."""
        if self.owner and isinstance(self.owner, BinaryAssociation):
            for end in self.owner.ends:
                if end != self:
                    return end
        return None

    def __repr__(self):
        return (
            f'Property({self.name}, {self.visibility}, {self.type}, {self.multiplicity}, '
            f'is_composite={self.is_composite}, is_id={self.is_id}, '
            f'is_read_only={self.is_read_only}, is_optional={self.is_optional}, '
            f'is_external_id={self.is_external_id}, '
            f'default_value={self.default_value}, '
            f'min_value={self.min_value}, max_value={self.max_value}, '
            f'max_length={self.max_length}, '
            f'precision={self.precision}, scale={self.scale}, '
            f'{self.timestamp}, {self.metadata}, '
            f'is_derived={self.is_derived})'
        )

class Parameter(TypedElement):
    """
    Parameter is used to represent a parameter of a method with a specific type.

    Args:
        name (str): The name of the parameter.
        type (Type): The data type of the parameter.
        default_value (Any): The default value of the parameter (None as default).
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the parameter (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the parameter.
        type (Type): Inherited from TypedElement, represents the type of the parameter.
        default_value (Any): The default value of the parameter (None as default).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the parameter (None as default).
    """

    def __init__(self, name: str, type: Type, default_value: Any = None, timestamp: datetime = None,
                 metadata: Metadata = None, is_derived: bool = False, uncertainty: float = 0.0, id: str = None):
        super().__init__(name, type, timestamp, metadata, is_derived=is_derived, uncertainty=uncertainty, id=id)
        self.default_value: Any = default_value
        self.owner: Method | None = None

    @property
    def default_value(self) -> Any:
        """Type: Get the default value of the parameter."""
        return self.__default_value

    @default_value.setter
    def default_value(self, default_value: Any):
        """Type: Set the default value of the parameter."""
        self.__default_value = default_value

    def __repr__(self):
        return (
            f'Parameter({self.name}, {self.type}, {self.default_value}, {self.timestamp}, '
            f'{self.metadata}, is_derived={self.is_derived})'
        )
class Method(TypedElement):
    """
    Method is used to represent a method of a class.

    A method can have different types of implementations:
    - NONE: Abstract method or signature only (UML description)
    - CODE: Python code implementation
    - BAL: BESSER Action Language implementation
    - STATE_MACHINE: Behavior defined by a state machine
    - QUANTUM_CIRCUIT: Behavior defined by a quantum circuit
    - NEURAL_NETWORK: Behavior defined by a neural network (calling the method runs the NN)

    Args:
        name (str): The name of the method.
        visibility (str): Determines the kind of visibility of the method (public as default).
        is_abstract (bool): Indicates if the method is abstract (False as default).
        parameters (list[Parameter]): The list of parameters for the method (list() as default).
        type (Type): The type of the method (None as default).
        owner (Type): The type that owns the method (None as default).
        code (str): code of the method ("" as default).
        implementation_type (MethodImplementationType): The type of implementation (auto-detected as default).
        state_machine (StateMachine): Reference to a state machine that defines the method behavior (None as default).
        quantum_circuit (QuantumCircuit): Reference to a quantum circuit that defines the method behavior (None as default).
        neural_network (NN): Reference to a neural network that defines the method behavior (None as default).
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the method (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
        pre (list[Constraint]): Preconditions of the method (list() as default).
        post (list[Constraint]): Postconditions of the method (list() as default).

    Attributes:
        name (str): Inherited from TypedElement, represents the name of the method.
        visibility (str): Inherited from TypedElement, represents the visibility of the method (public as default).
        is_abstract (bool): Indicates if the method is abstract. (False as default)
        parameters (list[Parameter]): The list of parameters for the method (list() as default).
        type (Type): Inherited from TypedElement, represents the type of the method (None as default).
        owner (Type): The type that owns the property (None as default).
        code (str): code of the method ("" as default).
        implementation_type (MethodImplementationType): The type of implementation.
        state_machine (StateMachine): Reference to a state machine that defines the method behavior (None as default).
        quantum_circuit (QuantumCircuit): Reference to a quantum circuit that defines the method behavior (None as default).
        neural_network (NN): Reference to a neural network that defines the method behavior (None as default).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the method (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
        pre (list[Constraint]): Preconditions of the method (list() as default).
        post (list[Constraint]): Postconditions of the method (list() as default).
    """

    def __init__(self, name: str, visibility: str = "public", is_abstract: bool = False,
                 parameters: list[Parameter] = None, type: Type = None, owner: Type = None,
                 code: str = "", implementation_type: MethodImplementationType = None,
                 state_machine: "StateMachine" = None, quantum_circuit: "QuantumCircuit" = None,
                 neural_network: "NN" = None,
                 timestamp: datetime = None, metadata: Metadata = None, is_derived: bool = False, uncertainty: float = 0.0,
                 pre: list["Constraint"] = None, post: list["Constraint"] = None, id: str = None):
        super().__init__(name, type, timestamp, metadata, visibility, is_derived, uncertainty, id)
        self.is_abstract: bool = is_abstract
        self.__parameters: list[Parameter] = []
        self.parameters = parameters
        self.owner: Type = owner
        self.code: str = code
        self.state_machine: "StateMachine" = state_machine
        self.quantum_circuit: "QuantumCircuit" = quantum_circuit
        self.neural_network: "NN" = neural_network
        self.pre = pre
        self.post = post
        # Auto-detect implementation type if not provided
        if implementation_type is not None:
            self.implementation_type: MethodImplementationType = implementation_type
        elif state_machine is not None:
            self.implementation_type = MethodImplementationType.STATE_MACHINE
        elif quantum_circuit is not None:
            self.implementation_type = MethodImplementationType.QUANTUM_CIRCUIT
        elif neural_network is not None:
            self.implementation_type = MethodImplementationType.NEURAL_NETWORK
        elif code:
            self.implementation_type = MethodImplementationType.CODE
        else:
            self.implementation_type = MethodImplementationType.NONE

    @property
    def is_abstract(self) -> bool:
        """bool: Get whether the method is abstract."""
        return self.__is_abstract

    @is_abstract.setter
    def is_abstract(self, is_abstract: bool):
        """bool: Set whether the method is abstract."""
        self.__is_abstract = is_abstract

    @property
    def parameters(self) -> list[Parameter]:
        """Return the parameters in declaration order."""
        return self.__parameters

    @parameters.setter
    def parameters(self, parameters: list[Parameter] | None) -> None:
        """
        list[Parameter]: Set the parameters of the method.

        Raises:
            ValueError: if two parameters have the same name.
        """
        updated = list(parameters) if parameters is not None else []
        for parameter in updated:
            _validation.require_instance(parameter, Parameter)
        _validation.require_unique_names((p.name for p in updated), "A method cannot have parameters")
        for old in self.__parameters:
            if old.owner is self:
                old.owner = None
        for parameter in updated:
            self._adopt_parameter(parameter)
        self.__parameters = updated

    def _adopt_parameter(self, parameter: Parameter) -> None:
        previous = parameter.owner
        if isinstance(previous, Method) and previous is not self and parameter in previous.parameters:
            previous.parameters.remove(parameter)
        parameter.owner = self

    def add_parameter(self, parameter: Parameter):
        """
        Append a parameter to this method.

        Raises:
            ValueError: if the parameter name already exists.
        """
        _validation.require_instance(parameter, Parameter)
        if any(p.name == parameter.name for p in self.parameters):
            raise ValueError(f"A method cannot have two parameters with the same name: '{parameter.name}'")
        self._adopt_parameter(parameter)
        self.parameters.append(parameter)

    @property
    def pre(self) -> list["Constraint"]:
        """list[Constraint]: Get the preconditions of the method."""
        return self.__pre

    @pre.setter
    def pre(self, pre: list["Constraint"]):
        """
        list[Constraint]: Set the preconditions of the method.

        Raises:
            ValueError: if two preconditions have the same name.
        """
        conditions = list(pre) if pre is not None else []
        _validation.require_unique_names((c.name for c in conditions), "A method cannot have preconditions")
        self.__pre = conditions

    @property
    def post(self) -> list["Constraint"]:
        """list[Constraint]: Get the postconditions of the method."""
        return self.__post

    @post.setter
    def post(self, post: list["Constraint"]):
        """
        list[Constraint]: Set the postconditions of the method.

        Raises:
            ValueError: if two postconditions have the same name.
        """
        conditions = list(post) if post is not None else []
        _validation.require_unique_names((c.name for c in conditions), "A method cannot have postconditions")
        self.__post = conditions

    def add_pre(self, constraint: "Constraint"):
        """
        Constraint: Add a precondition to the method.

        Raises:
            ValueError: if the precondition name already exists on this method.
        """
        if constraint.name in (c.name for c in self.__pre):
            raise ValueError(f"A method cannot have two preconditions with the same name: '{constraint.name}'")
        self.__pre.append(constraint)

    def add_post(self, constraint: "Constraint"):
        """
        Constraint: Add a postcondition to the method.

        Raises:
            ValueError: if the postcondition name already exists on this method.
        """
        if constraint.name in (c.name for c in self.__post):
            raise ValueError(f"A method cannot have two postconditions with the same name: '{constraint.name}'")
        self.__post.append(constraint)

    @property
    def owner(self) -> Type:
        """Type: Get the owner type of the method."""
        return self.__owner

    @owner.setter
    def owner(self, owner: Type):
        """
        Type: Set the owner type of the method.

        Raises:
            ValueError: (Invalid owner) if the owner is instance of DataType.
        """
        if isinstance(owner, DataType):
            raise ValueError("Invalid owner")
        self.__owner = owner

    @property
    def code(self) -> str:
        """str: Get the code of the method."""
        return self.__code

    @code.setter
    def code(self, code: str):
        """str: Set the code of the method."""
        self.__code = code

    @property
    def implementation_type(self) -> MethodImplementationType:
        """MethodImplementationType: Get the implementation type of the method."""
        return self.__implementation_type

    @implementation_type.setter
    def implementation_type(self, implementation_type: MethodImplementationType):
        """MethodImplementationType: Set the implementation type of the method."""
        self.__implementation_type = implementation_type

    @property
    def state_machine(self) -> "StateMachine":
        """StateMachine: Get the state machine that defines the method behavior."""
        return self.__state_machine

    @state_machine.setter
    def state_machine(self, state_machine: "StateMachine"):
        """StateMachine: Set the state machine that defines the method behavior."""
        self.__state_machine = state_machine

    @property
    def quantum_circuit(self) -> "QuantumCircuit":
        """QuantumCircuit: Get the quantum circuit that defines the method behavior."""
        return self.__quantum_circuit

    @quantum_circuit.setter
    def quantum_circuit(self, quantum_circuit: "QuantumCircuit"):
        """QuantumCircuit: Set the quantum circuit that defines the method behavior."""
        self.__quantum_circuit = quantum_circuit

    @property
    def neural_network(self) -> "NN":
        """NN: Get the neural network that defines the method behavior."""
        return self.__neural_network

    @neural_network.setter
    def neural_network(self, neural_network: "NN"):
        """NN: Set the neural network that defines the method behavior."""
        self.__neural_network = neural_network

    def __repr__(self):
        return (
            f'Method({self.name}, {self.visibility}, is_abstract={self.is_abstract}, {self.parameters}, '
            f'{self.type}, {self.owner}, implementation_type={self.implementation_type}, {self.timestamp}, {self.metadata}, '
            f'is_derived={self.is_derived})'
        )


class BehaviorImplementation(NamedElement):
    """A behaviorImplementation represents the body of a behavior associated with a class.

    Args:
        name (str): The name of the behavior implementation.

    Attributes:
        name (str): The name of the behavior implementation.
    """

    def __init__(self, name: str, uncertainty: float = 0.0):
        super().__init__(name, uncertainty=uncertainty)


    def __repr__(self):
        return f'BehaviorImplementation({self.name})'


class BehaviorDeclaration(NamedElement):
    """A BehaviorDeclaration represents the signature of a behavior associated with a class.

    Args:
        name (str): The name of the behavior.
        implementations (set[BehaviorImplementation]): The implementations associated with the behavior.

    Attributes:
        name (str): The name of the behavior.
        implementations (set[BehaviorImplementation]): The implementations associated with the behavior.
    """

    def __init__(self, name: str, implementations: set[BehaviorImplementation], uncertainty: float = 0.0):
        super().__init__(name, uncertainty=uncertainty)
        self.implementations: set[BehaviorImplementation] = implementations


    @property
    def implementations(self) -> set[BehaviorImplementation]:
        """set[BehaviorImplementation]: Get the implementations of the behavior."""
        return self.__implementations


    @implementations.setter
    def implementations(self, implementations: set[BehaviorImplementation]):
        """
        set[BehaviorImplementation]: Set the implementations of the behavior.

        Raises:
            ValueError: if two implementations have the same name.
        """
        if implementations is not None:
            names = [implementation.name for implementation in implementations]
            if len(names) != len(set(names)):
                raise ValueError("A behavior cannot have two implementations with the same name")
            self.__implementations = implementations
        else:
            self.__implementations = set()

    def __repr__(self):
        return f'BehaviorDeclaration({self.name}, {self.implementations})'


class Class(Type):
    """Represents a class in a modeling context.

    A Class is a type that defines a blueprint for objects. It can have attributes, associations,
    and generalizations with other classes.

    Args:
        name (str): The name of the class.
        attributes (set[Property]): The set of attributes associated with the class (None as default).
        methods (set[Method]): The set of methods of the class (None as default).
        is_abstract (bool): Indicates whether the class is abstract (False as default).
        is_read_only (bool): Indicates whether the class is read only (False as default).
        behaviors (set[BehaviorDeclaration]): The set of behaviors associated with the class (None as default).
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the class (None as default).
        is_derived (bool): Indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from Type, represents the name of the class.
        attributes (set[Property]): The set of attributes associated with the class (set() as default).
        methods (set[Method]): The set of methods of the class (set() as default).
        is_abstract (bool): Indicates whether the class is abstract (False as default).
        is_read_only (bool): Indicates whether the class is read only (False as default).
        behaviors (set[BehaviorDeclaration]): The set of behaviors associated with the class (None as default).
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the class (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    """

    def __init__(self, name: str, attributes: set[Property] = None, methods: set[Method] = None,
                 is_abstract: bool= False, is_read_only: bool= False, behaviors: set[BehaviorDeclaration] = None,
                 timestamp: datetime = None, metadata: Metadata = None, is_derived: bool = False, uncertainty: float = 0.0,
                 id: str = None):
        super().__init__(name, timestamp, metadata, is_derived=is_derived, uncertainty=uncertainty, id=id)
        self.is_abstract: bool = is_abstract
        self.is_read_only: bool = is_read_only
        self.behaviors = behaviors
        self.__attributes: set[Property] = set()
        self.__methods: set[Method] = set()
        self.attributes = attributes
        self.methods = methods
        self.__associations: set[Association] = set()
        self.__generalizations: set[Generalization] = set()

    @NamedElement.name.setter
    def name(self, name: str):
        """str: Set the name of the class.

        Beyond the validation inherited from :class:`NamedElement`, this
        setter propagates a class rename to any *role-style* association end
        names that referenced the old class name. Concretely, for every
        association end whose ``type`` is this class and whose name is the
        case-insensitive (possibly pluralised) form of the previous class
        name, the role name is rewritten to the matching form of the new
        class name. Role names that intentionally differ from the class name
        (e.g. ``"borrower"`` pointing to a ``Member`` class) are left alone.

        Skip renames that would conflict with another role on the owning
        class or one of its subclasses.
        """
        # During ``__init__`` neither the name nor the associations exist yet,
        # so both getters raise AttributeError and getattr yields None.
        old_name = getattr(self, "name", None)
        NamedElement.name.fset(self, name)
        if old_name is None or old_name == name:
            return
        associations = getattr(self, "associations", None)
        if not associations:
            return
        for association in associations:
            for end in association.ends:
                if end.type is not self:
                    continue
                new_role = _role_names.renamed_role(end.name, old_name, name)
                if new_role == end.name:
                    continue
                # Renaming in place skips the uniqueness check done on ``ends``
                # assignment: the end belongs to the classes at the other ends,
                # so it must not collide with any end name they already reach.
                taken = {e.name for e in association.ends if e is not end}
                for other in association.ends:
                    if other is not end and isinstance(other.type, Class):
                        # Subclasses inherit the end, so their own ends count too.
                        for cls in {other.type} | other.type.all_specializations():
                            taken |= {e.name for e in cls.all_association_ends() if e is not end}
                if new_role in taken:
                    continue
                end.name = new_role

    @property
    def attributes(self) -> set[Property]:
        """set[Property]: Get the attributes of the class."""
        return self.__attributes

    @attributes.setter
    def attributes(self, attributes: set[Property] | None) -> None:
        """
        set[Property]: Set the attributes of the class.

        Raises:
            ValueError: if two attributes have the same name.
            ValueError: if two attributes are id.
        """
        # A caller can pass another class’s live set. Transfers remove members from that set.
        attributes = _validation.checked_set(attributes, Property).copy()
        _validation.require_unique_names((a.name for a in attributes), "A class cannot have attributes")
        if sum(1 for attr in attributes if attr.is_id) > 1:
            raise ValueError("A class cannot have more than one attribute marked as 'id'")
        for retired in self.__attributes - attributes:
            if retired.owner is self:
                retired.owner = None
        for attribute in attributes:
            self._adopt_attribute(attribute)
        self.__attributes = attributes

    def _adopt_attribute(self, attribute: Property) -> None:
        """Transfer ownership only after all proposed attributes have been validated."""
        if isinstance(attribute.owner, Class) and attribute.owner is not self:
            attribute.owner.attributes.discard(attribute)
        attribute.owner = self

    @property
    def methods(self) -> set[Method]:
        """set[Method]: Get the methods of the class."""
        return self.__methods

    @methods.setter
    def methods(self, methods: set[Method] | None) -> None:
        """
        set[Method]: Set the methods of the class.

        Raises:
            ValueError: if two methods have the same name.
        """
        methods = _validation.checked_set(methods, Method).copy()
        _validation.require_unique_names((m.name for m in methods), "A class cannot have methods")
        for retired in self.__methods - methods:
            if retired.owner is self:
                retired.owner = None
        for method in methods:
            self._adopt_method(method)
        self.__methods = methods

    def _adopt_method(self, method: Method) -> None:
        previous = method.owner
        if isinstance(previous, Class) and previous is not self:
            previous.methods.discard(method)
        method.owner = self

    def add_method(self, method: Method):
        """
        Method: Add a method to the set of class methods.

        Raises:
            ValueError: if the method name already exists.
        """
        _validation.require_instance(method, Method)
        if any(existing.name == method.name for existing in self.methods):
            raise ValueError(f"A class cannot have two methods with the same name: '{method.name}'")
        self._adopt_method(method)
        self.methods.add(method)

    def all_attributes(self, *, ancestors=None) -> set[Property]:
        """set[Property]: Get all attributes, including inherited ones."""
        inherited_attributes: set[Property] = self.inherited_attributes(ancestors=ancestors)
        return self.__attributes | inherited_attributes

    def add_attribute(self, attribute: Property):
        """
        Property: Add an attribute to the set of class attributes.

        Raises:
            ValueError: if the attribute name already exists or a second identifier is added.
        """
        _validation.require_instance(attribute, Property)
        if any(existing.name == attribute.name for existing in self.attributes):
            raise ValueError(f"A class cannot have two attributes with the same name: '{attribute.name}'")
        if attribute.is_id and self.id_attribute() is not None:
            raise ValueError("A class cannot have more than one attribute marked as 'id'")
        self._adopt_attribute(attribute)
        self.attributes.add(attribute)

    @property
    def behaviors(self) -> set[BehaviorDeclaration]:
        """set[BehaviorDeclaration]: Get the behaviors associated with the class."""
        return self.__behaviors

    @behaviors.setter
    def behaviors(self, behaviors: set[BehaviorDeclaration]):
        """
        set[BehaviorDeclaration]: Set the behaviors associated with the class.

        Raises:
            ValueError: if two behaviors have the same name.
        """
        if behaviors is not None:
            names = [behavior.name for behavior in behaviors]
            if len(names) != len(set(names)):
                raise ValueError("A class cannot have two behaviors with the same name")
            self.__behaviors = behaviors
        else:
            self.__behaviors = set()

    @property
    def is_abstract(self) -> bool:
        """bool: Get whether the class is abstract."""
        return self.__is_abstract

    @is_abstract.setter
    def is_abstract(self, is_abstract: bool):
        """bool: Set whether the class is abstract."""
        self.__is_abstract = is_abstract

    @property
    def is_read_only(self) -> bool:
        """bool: Get whether the class is read only."""
        return self.__is_read_only

    @is_read_only.setter
    def is_read_only(self, is_read_only: bool):
        """bool: Set whether the class is read only."""
        self.__is_read_only = is_read_only

    @property
    def associations(self) -> set:
        """set[Association]: Get the set of associations involving the class."""
        return self.__associations

    def _add_association(self, association):
        """Association: Add an association to the set of class associations."""
        self.__associations.add(association)

    def _duplicate_end_names(self, extra_ends=(), *, ancestors=None) -> set[str]:
        """set[str]: Get the names of more than one association end this class reaches.

        The ends counted are ``all_association_ends()`` -- the class's own and
        every ancestor's -- plus ``extra_ends``. They are counted by identity: an
        end reached along two inheritance paths (a diamond) is one end, while two
        distinct ends of the same name are a duplicate.

        This is the one statement of the end-name rule; construction
        (``_validate_unique_end_names``) and ``DomainModel.validate()`` both
        read it.
        """
        names = _Counter(end.name for end in self.all_association_ends(ancestors=ancestors).union(extra_ends))
        return {name for name, count in names.items() if count > 1}

    def _validate_unique_end_names(self, ends):
        """Ensure that reaching ``ends`` gives no class two association ends of the same name.

        ``ends`` become reachable from this class and, through inheritance, from
        every class that specialises it, so each of those is checked against its
        whole inherited set, including what a specialization inherits from its
        *other* parents. Only clashes involving a name in ``ends`` are raised;
        a pre-existing one is reported by ``DomainModel.validate()``.

        Every class that reaches ``ends`` reaches the ends declared on it and
        its ancestors, so the usual case -- no clash -- is settled with one walk
        up from all of them at once (any other end of a new name found there is
        reached by some such class, alongside the new one). Only a clash takes
        the per-class look that names the class.

        Raises:
            ValueError: if this class or one of its specializations would reach
                two distinct association ends with the same name.
        """
        ends = set(ends)
        new_names = {end.name for end in ends}
        reaching = {self} | self.all_specializations()
        declaring = reaching | Class._closure(reaching, Class.parents)
        if len(new_names) == len(ends) and not any(
            end.name in new_names and end not in ends
            for cls in declaring for end in cls.association_ends()
        ):
            return
        for cls in [self, *sorted(reaching - {self}, key=lambda c: c.name)]:
            clashes = sorted(cls._duplicate_end_names(ends) & new_names)
            if clashes:
                raise ValueError(
                    f"The class '{cls.name}' cannot have two association ends with the same name: '{clashes[0]}'"
                )

    def _delete_association(self, association):
        """Association: Remove an association to the set of class associations."""
        self.__associations.discard(association)

    @property
    def generalizations(self) -> set:
        """set[Generalization]: Get the set of generalizations involving the class."""
        return self.__generalizations

    def _add_generalization(self, generalization):
        """Generalization: Add a generalization to the set of class generalizations."""
        self.__generalizations.add(generalization)

    def _delete_generalization(self, generalization):
        """Generalization: Remove a generalization to the set of class generalizations."""
        self.__generalizations.discard(generalization)

    def inherited_attributes(self, *, ancestors=None) -> set[Property]:
        """set[Property]: Get the set of inherited attributes."""
        inherited_attributes = set()
        for parent in self.all_parents() if ancestors is None else ancestors:
            inherited_attributes.update(parent.attributes)
        return inherited_attributes

    def association_ends(self) -> set:
        """set[Property]: Get the set of association ends of the class."""
        ends = set()
        for association in self.__associations:
            aends = association.ends
            ends.update(aends)
            l_aends = list(aends)
            if not(len(l_aends) == 2 and l_aends[0].type == l_aends[1].type):
                for end in aends:
                    if end.type == self:
                        ends.discard(end)
        return ends

    def all_association_ends(self, *, ancestors=None) -> set[Property]:
        """set[Property]: Get the set of direct and indirect association ends of the class."""
        all_ends = self.association_ends()
        for parent in self.all_parents() if ancestors is None else ancestors:
            ends = parent.association_ends()
            all_ends.update(ends)
        return all_ends

    def parents(self) -> set:
        """set[Class]: Get the set of direct parents of the class."""
        parents = set()
        for generalization in self.__generalizations:
            if generalization.general != self:
                parents.add(generalization.general)
        return parents

    def all_parents(self) -> set:
        """set[Class]: Get the set of direct and indirect parents of the class.

        Never contains the class itself, even on an inheritance cycle (which
        ``DomainModel.validate()`` reports). See :meth:`_closure`.
        """
        return Class._closure([self], Class.parents) - {self}

    def specializations(self) -> set:
        """set[Class]: Get the set of direct specializations (children) of the class."""
        specializations = set()
        for generalization in self.__generalizations:
            if generalization.specific != self:
                specializations.add(generalization.specific)
        return specializations

    def all_specializations(self) -> set:
        """set[Class]: Get the set of direct and indirect specializations (children) of the class.

        Never contains the class itself, even on an inheritance cycle. See
        :meth:`_closure`.
        """
        return Class._closure([self], Class.specializations) - {self}

    @staticmethod
    def _closure(classes, step) -> set:
        """set[Class]: Get every class reached from ``classes`` by applying ``step`` one or more times.

        Iterative with a visited set: an inheritance chain deeper than Python's
        recursion limit is walked like any other, a class reached along several
        paths (a diamond, or from several of ``classes``) is expanded once, and
        a cycle terminates. A class of ``classes`` is in the result only if
        ``step`` leads back to it.
        """
        found = set()
        pending = [nxt for cls in classes for nxt in step(cls)]
        while pending:
            cls = pending.pop()
            if cls in found:
                continue
            found.add(cls)
            pending.extend(step(cls))
        return found

    def id_attribute(self) -> Property:
        """Property: Get the id attribute of the class."""
        for attribute in self.attributes:
            if attribute.is_id:
                return attribute
        return None

    def __call__(self, instance_name: str):
        from besser.BUML.metamodel.object.builder import ObjectBuilder
        return ObjectBuilder(self).name(instance_name)

    def __repr__(self):
        return (
            f'Class({self.name}, {self.attributes}, {self.methods}, {self.timestamp}, {self.metadata}, '
            f'is_abstract={self.is_abstract}, is_derived={self.is_derived})'
        )


class Association(NamedElement):
    """Represents an association between classes.

    An Association defines a relationship between classes and is composed of two or more ends,
    each associated with a class. An association must have more than one end.

    Args:
        name (str): The name of the association.
        ends (set[Property]): The set of ends related to the association.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the association (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the association.
        ends (set[Property]): The set of ends related to the association.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the association (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    def __init__(self, name: str, ends: set[Property], timestamp: datetime = None, metadata: Metadata = None,
                is_derived: bool = False, uncertainty: float = 0.0, id: str = None):
        super().__init__(name, timestamp, metadata, is_derived=is_derived, uncertainty=uncertainty, id=id)
        self.__ends: set[Property] = set()
        self.ends: set[Property] = ends

    @property
    def ends(self) -> set[Property]:
        """set[Property]: Get the ends of the association."""
        return self.__ends

    @ends.setter
    def ends(self, ends: set[Property]):
        """
        set[Property]: Set the ends of the association. Two or more ends are required.

        Raises:
            ValueError: if an association has less than two ends.
            TypeError: if any element in ends is not a Property instance.
        """
        ends = _validation.checked_set(ends, Property)
        self._validate_ends(ends)

        # Validate against the graph without the old ends, so replacing a
        # role with another of the same name is legal. Do not publish any
        # proposed end until every participant has accepted the change.
        previous = {end.type for end in self.__ends if self in end.type.associations}
        for participant in previous:
            participant._delete_association(self)
        try:
            for end in ends:
                end.type._validate_unique_end_names(ends=ends - {end})
        except Exception:
            for participant in previous:
                participant._add_association(self)
            raise

        for retired in self.__ends - ends:
            if retired.owner is self:
                retired.owner = None
        self.__ends = ends
        for end in ends:
            end.owner = self
            end.type._add_association(self)

    def _validate_ends(self, ends: set[Property]) -> None:
        """Check the proposed ends before changing any class references."""
        if len(ends) < 2:
            raise ValueError("An association must have more than one end")
        if len({end.name for end in ends}) != len(ends):
            raise ValueError("Association ends must have unique names")

    def __repr__(self):
        return f'Association({self.name}, {self.ends}, {self.timestamp}, {self.metadata}, is_derived={self.is_derived})'

class BinaryAssociation(Association):
    """Represents a binary association between two classes.

    A BinaryAssociation is a specialized form of Association that specifically involves
    two ends, each associated with a class. It enforces constraints on the association,
    such as having exactly two ends. Exactly two ends are required

    Args:
        name (str): The name of the binary association.
        ends (set[Property]): The set of ends related to the binary association.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the binary association (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from Association, represents the name of the binary association.
        ends (set[Property]): Inherited from NamedElement, represents the set of ends related to the binary association.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the binary association (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    def _validate_ends(self, ends: set[Property]) -> None:
        """Apply binary cardinality, composition and navigation rules."""
        if len(ends) != 2:
            raise ValueError("A binary association must have exactly two ends")
        end_a, end_b = ends
        if end_a.is_composite is True and end_b.is_composite is True:
            raise ValueError("The composition attribute cannot be tagged at both ends")
        navigability_errors = self._navigability_errors(ends)
        if navigability_errors:
            raise ValueError(navigability_errors[0])
        super()._validate_ends(ends)

    def _navigability_errors(self, ends: set[Property] = None) -> list[str]:
        """Return the navigability rule violations of a binary association.

        A binary association needs at least one navigable end, and the non-composite (part) end of a
        composition must be navigable. Used by the ``ends`` setter (construction time) and by
        ``DomainModel.validate()`` (to report ends made non-navigable after construction).

        Args:
            ends (set[Property]): The ends to check (defaults to the current ends).

        Returns:
            list[str]: One message per violated rule; empty when the ends are valid.
            The ``ends`` setter raises the first one.
        """
        ends = self.ends if ends is None else ends
        if len(ends) != 2:
            return []
        errors: list[str] = []
        end_a, end_b = sorted(ends, key=lambda e: e.name or "")
        if end_a.is_navigable is False and end_b.is_navigable is False:
            errors.append(ValidationIssue(
                f"Association '{self.name}': at least one end must be navigable, but both "
                f"'{end_a.name}' ({end_a.type.name}) and '{end_b.name}' ({end_b.type.name}) are non-navigable",
                self,
            ))
        for whole, part in ((end_a, end_b), (end_b, end_a)):
            if whole.is_composite is True and part.is_navigable is False:
                errors.append(ValidationIssue(
                    f"Association '{self.name}': the non-composite end '{part.name}' ({part.type.name}) "
                    f"of a composition must be navigable",
                    self,
                ))
        return errors

    def __repr__(self):
        return f'BinaryAssociation({self.name}, {self.ends}, {self.timestamp}, {self.metadata}, is_derived={self.is_derived})'

class AssociationClass(Class):
    # Class that has an association nature
    """An AssociationClass is a class that that has an association nature.
    It inherits from Class and is associated with an underlying Association.

    Args:
        name (str): The name of the association class.
        attributes (set[Property]): The set of attributes associated with the association class.
        association (Association): The underlying association linked to the association class.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the association class (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
        methods (set[Method]): The set of methods of the association class (None as default).
        is_abstract (bool): Indicates whether the association class is abstract (False as default).

    Attributes:
        name (str): Inherited from Class, represents the name of the association class.
        attributes (set[Property]): Inherited from Class, represents the set of attributes associated with the association class.
        association (Association): The underlying association linked to the association class.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the association class (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    def __init__(self, name: str, attributes: set[Property], association: Association, timestamp: datetime = None,
                 metadata: Metadata = None, is_derived: bool = False, uncertainty: float = 0.0, id: str = None,
                 methods: set[Method] = None, is_abstract: bool = False):
        super().__init__(name, attributes, methods, is_abstract, timestamp=timestamp, metadata=metadata,
                         is_derived=is_derived, uncertainty=uncertainty, id=id)
        self.association: Association = association

    @property
    def association(self) -> Association:
        """Association: Get the underlying association of the association class."""
        return self.__association

    @association.setter
    def association(self, association: Association):
        """Association: Set the underlying association of the association class."""
        self.__association = association

    def __repr__(self):
        return f'AssociationClass({self.name}, {self.attributes}, {self.association}, {self.timestamp}, {self.metadata}, is_derived={self.is_derived})'

class Generalization(Element):
    """Represents a generalization relationship between two classes.

    A Generalization is a relationship between two classes, where one class (specific)
    inherits attributes and behaviors from another class (general).

    Args:
        general (Class): The general (parent) class in the generalization relationship.
        specific (Class): The specific (child) class in the generalization relationship.
        timestamp (datetime): Object creation datetime (default is current time).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    Attributes:
        general (Class): The general (parent) class in the generalization relationship.
        specific (Class): The specific (child) class in the generalization relationship.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    def __init__(self, general: Class, specific: Class, timestamp: datetime = None, is_derived: bool = False, uncertainty: float = 0.0,
                 id: str = None):
        super().__init__(timestamp, is_derived, uncertainty, id)
        self._set_endpoints(general, specific)

    @property
    def general(self) -> Class:
        """Class: Get the general (parent) class."""
        return self.__general

    @general.setter
    def general(self, general: Class):
        """Class: Set the general (parent) class."""
        self._set_endpoints(general, self.specific)

    @property
    def specific(self) -> Class:
        """Class: Get the specific (child) class."""
        return self.__specific

    @specific.setter
    def specific(self, specific: Class):
        """
        Class: Set the specific (child) class.

        Raises:
            ValueError: if the general class is equal to the specific class
        """
        self._set_endpoints(self.general, specific)

    def _set_endpoints(self, general: Class, specific: Class) -> None:
        """Check construction and reassignment against the same inheritance rules."""
        _validation.require_instance(general, Class)
        _validation.require_instance(specific, Class)
        if specific == general:
            raise ValueError("A class cannot be a generalization of itself")

        # Neither the old parent nor its inherited roles should participate
        # in validation unless another inheritance path still reaches them.
        previous = ()
        if hasattr(self, "general"):
            previous = tuple(
                cls for cls in (self.general, self.specific) if self in cls.generalizations
            )
        for cls in previous:
            cls._delete_generalization(self)
        try:
            specific._validate_unique_end_names(ends=general.all_association_ends())
        except Exception:
            for cls in previous:
                cls._add_generalization(self)
            raise

        self.__general = general
        self.__specific = specific
        general._add_generalization(self)
        specific._add_generalization(self)

    def __repr__(self):
        return f'Generalization({self.general}, {self.specific}, {self.timestamp}, is_derived={self.is_derived})'

class GeneralizationSet(NamedElement):
    """Represents a set of generalization relationships.

    Args:
        name (str): The name of the generalization set.
        generalizations (set[Generalization]): The set of generalization relationships in the set.
        is_disjoint (bool): Indicates whether the set is disjoint (instances cannot belong to more than one class
            in the set).
        is_complete (bool): Indicates whether the set is complete (every instance of the superclass must belong to
            a subclass).
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the generalization set (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the generalization set.
        generalizations (set[Generalization]): The set of generalization relationships in the set.
        is_disjoint (bool): Indicates whether the set is disjoint (instances cannot belong to more than one class
            in the set).
        is_complete (bool): Indicates whether the set is complete (every instance of the superclass must belong to
            a subclass).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the generalization set (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    def __init__(self, name: str, generalizations: set[Generalization], is_disjoint: bool, is_complete: bool,
                timestamp: datetime = None, metadata: Metadata = None, is_derived: bool = False, uncertainty: float = 0.0):
        super().__init__(name, timestamp, metadata, is_derived=is_derived, uncertainty=uncertainty)
        self.generalizations: set[Generalization] = generalizations
        self.is_disjoint: bool = is_disjoint
        self.is_complete: bool = is_complete

    @property
    def generalizations(self) -> set[Generalization]:
        """set[Generalization]: Get the generalization relationships."""
        return self.__generalizations

    @generalizations.setter
    def generalizations(self, generalizations: set[Generalization]):
        """set[Generalization]: Set the generalization relationships."""
        self.__generalizations = generalizations

    @property
    def is_disjoint(self) -> bool:
        """bool: Get whether the set is disjoint."""
        return self.__is_disjoint

    @is_disjoint.setter
    def is_disjoint(self, is_disjoint: bool):
        """bool: Set whether the set is disjoint."""
        self.__is_disjoint = is_disjoint

    @property
    def is_complete(self) -> bool:
        """bool: Get whether the set is complete."""
        return self.__is_complete

    @is_complete.setter
    def is_complete(self, is_complete: bool):
        """bool: Set whether the set is complete."""
        self.__is_complete = is_complete

    def __repr__(self):
        return (
            f'GeneralizationSet({self.name}, {self.generalizations}, '
            f'is_disjoint={self.is_disjoint}, is_complete={self.is_complete}, {self.timestamp}, {self.metadata},'
            f'is_derived={self.is_derived})'
        )

class Package(NamedElement):
    """A Package is a grouping mechanism that allows organizing and managing a set of NamedElements.

    Args:
        name (str): The name of the package.
        elements (set[NamedElement]): The set of elements contained in the package.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the package (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the package.
        elements (set[NamedElement]): The set of elements contained in the package.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the package (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    def __init__(self, name: str, elements: set[NamedElement], timestamp: datetime = None, metadata: Metadata = None,
                is_derived: bool = False, uncertainty: float = 0.0):
        super().__init__(name, timestamp, metadata, is_derived=is_derived, uncertainty=uncertainty)
        self.elements: set[NamedElement] = elements

    @property
    def elements(self) -> set[NamedElement]:
        """set[NamedElement]: Get the named elements contained in the package."""
        return self.__elements

    @elements.setter
    def elements(self, elements: set[NamedElement]):
        """set[NamedElement]: Set the named elements contained in the package."""
        self.__elements = elements

    def get_classes(self) -> set[Class]:
        """set[Class]: Get all classes within the package."""
        return {element for element in self.elements if isinstance(element, Class)}

    def get_associations(self) -> set[Association]:
        """set[Association]: Get all associations within the package."""
        return {element for element in self.elements if isinstance(element, Association)}

    def get_generalizations(self) -> set[Generalization]:
        """set[Generalization]: Get all generalizations within the package."""
        return {element for element in self.elements if isinstance(element, Generalization)}

    def get_enumerations(self) -> set[Enumeration]:
        """set[Enumeration]: Get all enumerations within the package."""
        return {element for element in self.elements if isinstance(element, Enumeration)}

    def __repr__(self):
        return f'Package({self.name}, {self.elements}), {self.timestamp}, {self.metadata}, is_derived={self.is_derived}'

class Constraint(NamedElement):
    """A Constraint is a statement that restricts or defines conditions on the behavior,
    structure, or other aspects of the modeled system.

    Args:
        name (str): The name of the constraint.
        context (Class): The class to which the constraint is associated.
        expression (str): The expression or condition defined by the constraint.
        language (str): The language in which the constraint expression is written.
        description (str): Optional natural-language explanation shown to end-users when the
            constraint is violated. Intended for non-technical audiences (e.g. graphical
            editor users) who may not understand the raw constraint expression.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the constraint (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the constraint.
        context (Class): The class to which the constraint is associated.
        expression (str): The expression or condition defined by the constraint.
        language (str): The language in which the constraint expression is written.
        description (str): Optional natural-language explanation surfaced on validation failure.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the constraint (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
    """

    def __init__(self, name: str, context: Class, expression: str, language: str,
                 description: str = None, timestamp: datetime = None,
                 metadata: Metadata = None, is_derived: bool = False, uncertainty: float = 0.0):
        super().__init__(name, timestamp, metadata, is_derived=is_derived, uncertainty=uncertainty)
        self.context: Class = context
        self.expression: str = expression
        self.language: str = language
        self.description: str = description

    @property
    def context(self) -> Class:
        """Class: Get the class to which the constraint is associated."""
        return self.__context

    @context.setter
    def context(self, context: Class):
        """Class: Set the class to which the constraint is associated."""
        self.__context = context

    @property
    def expression(self) -> str:
        """str: Get the source text of the constraint expression."""
        return self.__expression

    @expression.setter
    def expression(self, expression: str):
        """str: Set the source text of the constraint expression.

        Raises:
            TypeError: if ``expression`` is not a string. To attach a parsed
                OCL AST, use :class:`OCLConstraint` and its ``ast`` field.
        """
        if not isinstance(expression, str):
            raise TypeError(
                f"Constraint.expression must be a string; got {type(expression).__name__}. "
                f"To attach a parsed OCL AST, use OCLConstraint with its ast field."
            )
        self.__expression = expression

    @property
    def language(self) -> str:
        """str: Get the language in which the constraint expression is written."""
        return self.__language

    @language.setter
    def language(self, language: str):
        """str: Set the language in which the constraint expression is written."""
        self.__language = language

    @property
    def description(self) -> str:
        """str: Get the natural-language explanation shown when the constraint is violated."""
        return self.__description

    @description.setter
    def description(self, description: str):
        """str: Set the natural-language explanation shown when the constraint is violated."""
        if description is not None and not isinstance(description, str):
            raise TypeError("description must be a string or None")
        self.__description = description

    def __repr__(self):
        return (
            f'Constraint({self.name}, {self.context.name}, {self.language}, {self.expression}, '
            f'description={self.description!r}, {self.timestamp}, {self.metadata}, '
            f'is_derived={self.is_derived})'
        )
class Model(NamedElement):
    """A model is the root element. There are different types of models
    that inherit from this class. For example, DomainModel, ObjectModel, or GUIModel.

    Args:
        name (str): The name of the model.
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the model (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
        elements (set[Element]): Set of model Elements in the Model.

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the model.
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the model (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
        elements (set[Element]): Set of model Elements in the Model.
    """
    def __init__(self, name: str, timestamp: datetime = None, metadata: Metadata = None, is_derived: bool = False,
                elements: set[Element] = None, uncertainty: float = 0.0):
        super().__init__(name, timestamp, metadata, is_derived=is_derived, uncertainty=uncertainty)
        self.elements: set[Element] = elements if elements is not None else set()

    @property
    def elements(self) -> set[Element]:
        """set[Element]: Get the set of model elements in the model."""
        return self.__elements

    @elements.setter
    def elements(self, elements: set[Element]):
        """set[Element]: Set the set of model elements in the model."""
        if elements is not None:
            self.__elements = elements
        else:
            self.__elements = set()

class _ValidationHierarchy:
    """Reuse direct parents during one validation, including for classes outside the model.

    Each class stores incoming and outgoing generalizations together. Repeatedly
    scanning a common parent's children for every sibling is quadratic. Cache
    only direct neighbors so deep chains do not retain every transitive closure.
    """

    def __init__(self):
        self._parents = {}

    def parents(self, cls: Class) -> set[Class]:
        if cls not in self._parents:
            self._parents[cls] = cls.parents()
        return self._parents[cls]

    def ancestors(self, cls: Class) -> set[Class]:
        return Class._closure([cls], self.parents) - {cls}


class DomainModel(Model):
    """A domain model comprises a number of types, associations,
    generalizations, packages, constraints, and others.

    Args:
        name (str): The name of the domain model.
        types (set[Type]): The set of types (classes and datatypes) in the domain model (set() as default).
        associations (set[Association]): The set of associations in the domain model (set() as default).
        generalizations (set[Generalization]): The set of generalizations in the domain model (set() as default).
        packages (set[Package]): The set of packages in the domain model (set() as default).
        constraints (set[Constraint]): The set of constraints in the domain model (set() as default).
        timestamp (datetime): Object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the domain model (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
        elements (set[Element]): Set of model Elements in the Model. This property is derived (auto-calculated).

    Attributes:
        name (str): Inherited from NamedElement, represents the name of the domain model.
        types (set[Type]): The set of types (classes and datatypes) in the domain model (set() as default).
        associations (set[Association]): The set of associations in the domain model (set() as default).
        generalizations (set[Generalization]): The set of generalizations in the domain model (set() as default).
        packages (set[Package]): The set of packages in the domain model (set() as default).
        constraints (set[Constraint]): The set of constraints in the domain model (set() as default).
        timestamp (datetime): Inherited from NamedElement; object creation datetime (default is current time).
        metadata (Metadata): Metadata information for the domain model (None as default).
        is_derived (bool): Inherited from NamedElement, indicates whether the element is derived (False as default).
        elements (set[Element]): Set of model Elements in the Model. This property is derived (auto-calculated).
    """

    def __init__(self, name: str, types: set[Type] = None, associations: set[Association] = None,
                generalizations: set[Generalization] = None, packages: set[Package] = None,
                constraints: set[Constraint] = None, timestamp: datetime = None, metadata: Metadata = None,
                is_derived: bool = False, elements: set[Element] = None, uncertainty: float = 0.0):
        super().__init__(name, timestamp, metadata, is_derived=is_derived, elements=elements, uncertainty=uncertainty)
        # A flag to prevent premature `_update_elements` calls during initialization
        self.__initializing = True
        self.types = types
        self.packages = packages
        self.constraints = constraints
        self.associations = associations
        self.generalizations = generalizations
        # initialization is done, we update elements
        self.__initializing = False
        self._update_elements()

    def _update_elements(self) -> None:
        """Recalculates the elements property by combining all relevant sets."""
        if not self.__initializing:
            self.elements = set().union(
                self.types, self.packages, self.constraints, self.associations, self.generalizations
            )

    @property
    def types(self) -> set[Type]:
        """set[Type]: Get the set of types in the domain model."""
        return self.__types

    @types.setter
    def types(self, types: set[Type] | None) -> None:
        """
        set[Type]: Set the set of types in the domain model, including primitive data types.

        Several placeholder types (``PLACEHOLDER_NAME``) may coexist: each hides a different part of the diagram.

        Raises:
            ValueError: if there are two types with the same name.
            TypeError: if any element in types is not a Type instance.
        """
        types = _validation.checked_set(types, Type)
        primitive_names = {primitive.name for primitive in data_types}
        if not any(t.name in primitive_names for t in types):
            types = types | data_types

        _validation.require_unique_names(
            (t.name for t in types if not t.is_placeholder), "The model cannot have types"
        )
        self.__types = types
        self._update_elements()

    def get_type_by_name(self, type_name: str) -> Type | None:
        """Return the matching type, or None if the model has no such type."""
        return next((item for item in self.types if item.name == type_name), None)

    def add_type(self, type_: Type):
        """Type: Add a type (Class or DataType) to the set of types of the model."""
        self.types = self.types | {type_}

    def remove_type(self, type_: Type):
        """Remove a type from the model.

        Args:
            type_ (Type): The type to remove.

        Raises:
            ValueError: if the type is not in the model.
        """
        if type_ not in self.__types:
            raise ValueError(f"Type '{type_.name}' is not in the model")
        self.__types.discard(type_)
        self._update_elements()

    def has_placeholders(self) -> bool:
        """bool: True when the model has a class or an enumeration literal named ``PLACEHOLDER_NAME`` (``"..."``)."""
        return any(cls.is_placeholder for cls in self.get_classes()) or any(
            literal.is_placeholder for enum in self.get_enumerations() for literal in enum.literals)

    def __deepcopy__(self, memo: dict) -> "DomainModel":
        """Copy the model without following its links from class to class.

        The default copy recurses through every association, which overflows the stack at about 100 classes.
        Here the copies of the linked elements exist, empty, before the content of any of them is copied.
        """
        linked = [e for e in (self, *self.get_classes(), *self.associations, *self.generalizations)
                  if id(e) not in memo]
        for element in linked:
            memo[id(element)] = element.__class__.__new__(element.__class__)
        for element in linked:
            memo[id(element)].__dict__.update(_copy.deepcopy(element.__dict__, memo))
        return memo[id(self)]

    def without_placeholders(self, copies: dict = None) -> "DomainModel":
        """The model as validation and generators see it: without the classes and enumeration literals named
        ``PLACEHOLDER_NAME`` (``"..."``), the editor's mark for elements hidden from the diagram.

        The generalizations and associations of a removed class go with it, and so does an association class
        built on such an association. An enumeration keeps its other literals.

        Args:
            copies: The ``memo`` of ``copy.deepcopy``, filled with the original -> copy mapping. Pass the same
                dict to ``copy.deepcopy`` of another model that refers to this model's elements (a GUI model)
                to get it referring to the copies.

        Returns:
            DomainModel: ``self`` when the model has no placeholder; otherwise a pruned deep copy. The model
            itself is never modified.
        """
        if not self.has_placeholders():
            return self
        pruned = _copy.deepcopy(self, copies)
        removed_classes = {cls for cls in pruned.get_classes() if cls.is_placeholder}
        removed_associations = set()
        while True:  # an association class goes with its association, and associations with their ends
            removed_associations |= {a for a in pruned.associations if any(end.type in removed_classes for end in a.ends)}
            removed_associations |= {c.association for c in removed_classes if isinstance(c, AssociationClass)}
            more_classes = {c for c in pruned.get_classes() if isinstance(c, AssociationClass)
                            and c.association in removed_associations} - removed_classes
            if not more_classes:
                break
            removed_classes |= more_classes
        for generalization in [g for g in pruned.generalizations
                               if g.general in removed_classes or g.specific in removed_classes]:
            pruned.remove_generalization(generalization)
        for association in removed_associations:
            pruned.remove_association(association)
        for cls in removed_classes:
            pruned.remove_type(cls)
        for enum in pruned.get_enumerations():
            enum.literals = {literal for literal in enum.literals if not literal.is_placeholder}
        return pruned

    @property
    def associations(self) -> set[Association]:
        """set[Association]: Get the set of associations in the domain model."""
        return self.__associations

    @associations.setter
    def associations(self, associations: set[Association] | None) -> None:
        """
        set[Association]: Set the set of associations in the domain model.

        Raises:
            ValueError: if there are two associations with the same name.
            TypeError: if any element in associations is not an Association instance.
        """
        associations = _validation.checked_set(associations, Association)
        _validation.require_unique_names((item.name for item in associations), "The model cannot have associations")
        # The classes know their associations: tell them which ones left the model and which are in it.
        for association in getattr(self, "_DomainModel__associations", set()) - associations:
            for end in association.ends:
                end.type._delete_association(association)
        for association in associations:
            for end in association.ends:
                end.type._add_association(association)
        self.__associations = associations
        self._update_elements()

    def add_association(self, association: Association):
        """Association: Add an association to the set of associations of the model."""
        self.associations = self.associations | {association}

    def remove_association(self, association: Association):
        """Remove an association from the model and clean up references in involved classes.

        Args:
            association (Association): The association to remove.

        Raises:
            ValueError: if the association is not in the model.
        """
        if association not in self.__associations:
            raise ValueError(f"Association '{association.name}' is not in the model")
        for end in association.ends:
            end.type._delete_association(association)
        self.__associations.discard(association)
        self._update_elements()

    @property
    def generalizations(self) -> set[Generalization]:
        """set[Generalization]: Get the set of generalizations in the domain model."""
        return self.__generalizations

    @generalizations.setter
    def generalizations(self, generalizations: set[Generalization] | None) -> None:
        """
        set[Generalization]: Set the set of generalizations in the domain model.

        Raises:
            TypeError: if any element in generalizations is not a Generalization instance.
        """
        generalizations = _validation.checked_set(generalizations, Generalization)
        for generalization in getattr(self, "_DomainModel__generalizations", set()) - generalizations:
            generalization.general._delete_generalization(generalization)
            generalization.specific._delete_generalization(generalization)
        for generalization in generalizations:
            generalization.general._add_generalization(generalization)
            generalization.specific._add_generalization(generalization)
        self.__generalizations = generalizations
        self._update_elements()

    def add_generalization(self, generalization: Generalization):
        """Generalization: Add a generalization to the set of generalizations of the model."""
        self.generalizations = self.generalizations | {generalization}

    def remove_generalization(self, generalization: Generalization):
        """Remove a generalization from the model and clean up references in involved classes.

        Args:
            generalization (Generalization): The generalization to remove.

        Raises:
            ValueError: if the generalization is not in the model.
        """
        if generalization not in self.__generalizations:
            raise ValueError("Generalization is not in the model")
        generalization.general._delete_generalization(generalization)
        generalization.specific._delete_generalization(generalization)
        self.__generalizations.discard(generalization)
        self._update_elements()

    def get_enumerations(self) -> set[Enumeration]:
        """set[Enumeration]: Get the set of enumerations in the domain model."""
        return {element for element in self.types if isinstance(element, Enumeration)}

    @property
    def packages(self) -> set[Package]:
        """set[Package]: Get the set of packages in the domain model."""
        return self.__packages

    @packages.setter
    def packages(self, packages: set[Package] | None) -> None:
        """
        set[Package]: Set the set of packages in the domain model.

        Raises:
            ValueError: if there are two packages with the same name.
            TypeError: if any element in packages is not a Package instance.
        """
        packages = _validation.checked_set(packages, Package)
        _validation.require_unique_names((item.name for item in packages), "The model cannot have packages")
        self.__packages = packages
        self._update_elements()

    @property
    def constraints(self) -> set[Constraint]:
        """set[Constraint]: Get the set of constraints in the domain model."""
        return self.__constraints

    @constraints.setter
    def constraints(self, constraints: set[Constraint] | None) -> None:
        """
        set[Constraint]: Set the set of constraints in the domain model.

        Raises:
            ValueError: if there are two constraints with the same name.
            TypeError: if any element in constraints is not a Constraint instance.
        """
        constraints = _validation.checked_set(constraints, Constraint)
        if len({c.name for c in constraints}) != len(constraints):
            raise ValueError("The model cannot have two constraints with the same name")
        self.__constraints = constraints
        self._update_elements()

    def add_constraint(self, constraint: Constraint):
        """Constraint: Add a constraint to the set of constraints of the model."""
        self.constraints = self.constraints | {constraint}

    def remove_constraint(self, constraint: Constraint):
        """Remove a constraint from the model.

        Args:
            constraint (Constraint): The constraint to remove.

        Raises:
            ValueError: if the constraint is not in the model.
        """
        if constraint not in self.__constraints:
            raise ValueError(f"Constraint '{constraint.name}' is not in the model")
        self.__constraints.discard(constraint)
        self._update_elements()

    def value_range_constraints(self) -> list[Constraint]:
        """list[Constraint]: The OCL invariants equivalent to the attributes' value ranges.

        One invariant per stored, single-valued attribute with a ``min_value`` or ``max_value``,
        ordered by class and attribute name. They are derived from the attributes and not stored
        in ``constraints``.
        """
        result = []
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                constraint = attr.value_range_constraint()
                if constraint is not None:
                    result.append(constraint)
        return result

    def get_classes(self) -> set[Class]:
        """set[Class]: Get all classes within the domain model."""
        return {element for element in self.types if isinstance(element, Class)}

    def get_class_by_name(self, class_name: str) -> Class:
        """Class: Gets a class by name."""
        return next(
            (element for element in self.types if isinstance(element, Class) and
             element.name == class_name), None
            )

    def classes_sorted_by_inheritance(self) -> list[Class]:
        """list[Class]: Get the list of classes ordered by inheritance (parents first), ties by name.

        Sorted by name, not timestamp: timestamps tie at clock resolution, so
        ties fell back to set order and the result changed between runs.
        """
        classes = sorted(self.get_classes(), key=lambda c: c.name)
        # Set up a dependency graph
        child_map = {cl: set() for cl in classes}
        # Populating the child_map based on generalizations (edges in top-sort graph)
        for cl in classes:
            for generalization in cl.generalizations:
                child_map[generalization.general].add(cl)
        def children(cl):
            return iter(sorted(child_map[cl], key=lambda c: c.name))

        # Reverse post-order of a depth-first walk from each unvisited class.
        # Iterative, with an explicit stack: a hierarchy can be deeper than
        # Python's recursion limit.
        visited = set()
        sorted_list = []
        for cl in classes:
            if cl in visited:
                continue
            visited.add(cl)
            stack = [(cl, children(cl))]
            while stack:
                node, pending = stack[-1]
                for child in pending:
                    if child not in visited:
                        visited.add(child)
                        stack.append((child, children(child)))
                        break
                else:                       # every child of `node` is done
                    stack.pop()
                    sorted_list.append(node)
        sorted_list.reverse()
        return sorted_list

    def validate(self, raise_exception: bool = True) -> dict:
        """
        Validate the domain model according to structural model constraints.

        Args:
            raise_exception (bool): If True, raise ValueError when validation fails.

        Returns:
            dict: Validation result with success flag, errors, and warnings.
        """
        pruned = self.without_placeholders()
        if pruned is not self:  # "..." classes and literals are hidden elements: not validated
            return pruned.validate(raise_exception)

        errors: list[str] = []
        warnings: list[str] = []

        hierarchy = _ValidationHierarchy()
        checks = (
            (self._validate_generalizations, errors),
            (self._validate_associations, errors),
            (self._validate_relationships_outside_the_model, errors),
            (self._validate_multiplicities, errors),
            (self._validate_unique_names, errors),
            (self._validate_constraints, errors),
            (self._validate_circular_inheritance, errors),
            (self._validate_attribute_shadowing, errors, hierarchy),
            (self._validate_member_name_collisions, errors, warnings, hierarchy),
            (self._validate_unique_end_names, errors, hierarchy),
            (self._validate_identifier_names, errors),
            (self._validate_attribute_types, errors),
            (self._validate_enumeration_defaults, errors),
            (self._validate_inherited_attribute_clashes, warnings, hierarchy),
            (self._validate_mandatory_cycles, warnings, hierarchy),
            (self._validate_duplicate_associations, warnings),
            (self._validate_attribute_end_collisions, warnings, hierarchy),
            (self._validate_python_keyword_names, warnings),
            (self._validate_case_only_class_names, warnings),
            (self._validate_case_only_attribute_names, warnings),
            (self._validate_join_table_names, warnings),
            (self._validate_foreign_key_column_clashes, warnings),
            (self._validate_id_attributes, warnings),
            (self._validate_empty_enumerations, warnings),
            (self._validate_class_typed_attributes, warnings),
            (self._validate_multi_valued_attributes, warnings),
            (self._validate_associations_of_many_ends, warnings),
            (self._validate_default_types, warnings),
            (self._validate_range_defaults, warnings),
            (self._validate_length_defaults, warnings),
            (self._validate_decimal_defaults, warnings),
            (self._validate_isolated_classes, warnings),
            (self._validate_abstract_classes_without_concrete_subclass, warnings),
            (self._validate_shared_composite_parts, warnings),
            (self._validate_composite_whole_multiplicity, warnings),
            (self._validate_method_types, warnings),
        )
        for check, *arguments in checks:
            # The elements are in sets: sorted, the findings of a check come in the same order on every run.
            found = len(errors), len(warnings)
            check(*arguments)
            errors[found[0]:] = sorted(errors[found[0]:])
            warnings[found[1]:] = sorted(warnings[found[1]:])

        result = {"success": len(errors) == 0, "errors": errors, "warnings": warnings}
        if errors and raise_exception:
            raise ValueError("\n".join(errors))
        return result

    def _validate_generalizations(self, errors: list[str]):
        """Validate that generalizations reference types in the model."""
        classes = self.get_classes()
        for generalization in self.__generalizations:
            if generalization.general not in classes:
                errors.append(ValidationIssue(
                    f"Generalization references general class '{generalization.general.name}' "
                    f"which is not in the domain model '{self.name}'. Add the class with add_type(), or "
                    f"remove the generalization.",
                    generalization, generalization.specific,
                ))
            if generalization.specific not in classes:
                errors.append(ValidationIssue(
                    f"Generalization references specific class '{generalization.specific.name}' "
                    f"which is not in the domain model '{self.name}'. Add the class with add_type(), or "
                    f"remove the generalization.",
                    generalization, generalization.general,
                ))

    def _validate_associations(self, errors: list[str]):
        """Validate that association ends reference types in the model and that binary associations respect
        the navigability rules (at least one navigable end; the part end of a composition is navigable)."""
        for association in self.__associations:
            for end in association.ends:
                if end.type not in self.__types:
                    errors.append(ValidationIssue(
                        f"Association '{association.name}' has end '{end.name}' "
                        f"referencing type '{end.type.name}' which is not in the domain model '{self.name}'. "
                        f"Add the class with add_type(), or remove the association.",
                        association,
                    ))
            if isinstance(association, BinaryAssociation):
                errors.extend(association._navigability_errors())

    def _validate_multiplicities(self, errors: list[str]):
        """Validate that multiplicities on association ends and attributes are well-formed."""
        features = [(f"Association '{association.name}', end '{end.name}'", end, association)
                    for association in self.__associations for end in association.ends]
        features += [(f"Class '{cls.name}', attribute '{attr.name}'", attr, cls)
                     for cls in self.get_classes() for attr in cls.attributes]
        for label, feature, owner in features:
            mult = feature.multiplicity
            elements = (owner,) if isinstance(owner, Association) else (feature, owner)
            if mult.min < 0:
                errors.append(ValidationIssue(
                    f"{label}: min multiplicity ({mult.min}) cannot be negative.", *elements,
                ))
            if mult.max <= 0:
                errors.append(ValidationIssue(
                    f"{label}: max multiplicity ({mult.max}) must be greater than 0.", *elements,
                ))
            if mult.min > mult.max:
                errors.append(ValidationIssue(
                    f"{label}: min multiplicity ({mult.min}) cannot exceed max ({mult.max}).", *elements,
                ))

    def _validate_unique_names(self, errors: list[str]):
        """Validate the rules on names and identifiers that construction enforces.

        Construction refuses a duplicate, but renaming an element or setting ``is_id`` afterwards does not.
        """
        classes = sorted(self.get_classes(), key=lambda c: c.name)
        enumerations = sorted(self.get_enumerations(), key=lambda e: e.name)
        model = f"Domain model '{self.name}'"
        groups = [
            (model, "type", self.types, ()),
            (model, "association", self.associations, ()),
            (model, "constraint", self.constraints, ()),
            *((f"Class '{cls.name}'", "attribute", cls.attributes, (cls,)) for cls in classes),
            *((f"Class '{cls.name}'", "method", cls.methods, (cls,)) for cls in classes),
            *((f"Enumeration '{enum.name}'", "literal", enum.literals, (enum,)) for enum in enumerations),
        ]
        for scope, kind, elements, owner in groups:
            by_name: dict[str, list[NamedElement]] = {}
            for element in sorted(elements, key=lambda element: str(element.id or "")):  # ids in a stable order
                by_name.setdefault(element.name, []).append(element)
            for name, same in sorted(by_name.items()):
                if len(same) > 1:
                    errors.append(ValidationIssue(
                        f"{scope} has more than one {kind} named '{name}'. Rename all but one.", *same, *owner))
        for cls in classes:
            identifiers = sorted((attr for attr in cls.attributes if attr.is_id), key=lambda a: a.name)
            if len(identifiers) > 1:
                listed = ", ".join(f"'{attr.name}'" for attr in identifiers)
                errors.append(ValidationIssue(
                    f"Class '{cls.name}' has more than one attribute marked as 'id': {listed}. Keep one.",
                    *identifiers, cls,
                ))

    def _mandatory_dependencies(self, hierarchy: _ValidationHierarchy | None = None) -> dict[str, set[str]]:
        """``{class: classes it needs to exist before it can be created}``.

        An end with ``min >= 1`` says every instance of the classes at the
        OTHER ends must be linked to at least one instance of this end's type.
        Those classes, and their subclasses, depend on this one when the link
        is made as they are created (:meth:`_linked_at_creation`).
        """
        needs: dict[str, set[str]] = {}
        link_associations = {
            type_.association.name for type_ in self.types if isinstance(type_, AssociationClass)
        }
        for association in self.__associations:
            ends = list(association.ends)
            if len(ends) < 2:
                continue
            for end in ends:
                if end.multiplicity.min < 1:
                    continue
                for other in ends:
                    if other is end:
                        continue
                    if len(ends) == 2 and not self._linked_at_creation(
                            end, other, association.name in link_associations):
                        continue
                    needs.setdefault(other.type.name, set()).add(end.type.name)
        if needs:
            hierarchy = hierarchy or _ValidationHierarchy()
            own = {name: set(classes) for name, classes in needs.items()}
            for class_ in self.get_classes():
                for parent in hierarchy.ancestors(class_):
                    if parent.name in own:
                        needs.setdefault(class_.name, set()).update(own[parent.name])
        return needs

    @staticmethod
    def _linked_at_creation(end: Property, other: Property, has_association_class: bool) -> bool:
        """Whether the generated APIs create an object at ``other`` with its mandatory link to ``end``.

        One association stores a link once, so a link both ends require is made with one of the two
        objects, and the other exists before it: in a one-to-many, the object on the many side (a line
        names its order, and an order is created without lines); in a one-to-one required on both ends,
        the object of the first class by name, which holds the foreign key
        (``generators/structural_utils.get_foreign_keys``). Both objects of a many-to-many name theirs.
        """
        if end.multiplicity.max > 1:
            return end.is_navigable and (other.multiplicity.max > 1 or has_association_class)
        if has_association_class:
            return False
        if other.multiplicity.max == 1 and other.multiplicity.min > 0 and end.type.name != other.type.name:
            return other.type.name < end.type.name
        return True

    def _validate_mandatory_cycles(self, warnings: list[str], hierarchy: _ValidationHierarchy):
        """Flag a set of classes that cannot all be created with the links they require.

        Example: ``Booking`` requires a ``Guest`` and ``Guest`` requires a
        ``Booking``, through two DIFFERENT associations — so no per-association
        check sees it: one of the first two has to be saved without its link. A
        many-to-many with ``1..*`` on both ends and a self-association with a
        mandatory end are the same defect.

        A WARNING, not an error: such a model is legal UML, so the
        general metamodel validator must not reject it, and the generated
        backend lets one link of the cycle wait
        (``generators/structural_utils.get_deferred_ends``). The Spec-Driven
        Agent promotes this to a blocker.
        """
        needs = self._mandatory_dependencies(hierarchy)
        reported: set[frozenset] = set()
        # Iterative DFS keeping the path, so the message can name the cycle.
        for start in sorted(needs):
            stack: list[tuple[str, list[str]]] = [(start, [start])]
            seen: set[str] = set()
            while stack:
                node, path = stack.pop()
                for nxt in sorted(needs.get(node, ())):
                    if nxt in path:
                        cycle = path[path.index(nxt):]
                        key = frozenset(cycle)
                        if key in reported:
                            continue
                        reported.add(key)
                        warnings.append(ValidationIssue(
                            "Mandatory creation cycle: "
                            + " -> ".join(cycle + [nxt])
                            + ". Each class requires an instance of the next "
                            "before it can be created, so none of them can be "
                            "created first with every link it requires. The generated "
                            "backend and web app save one without a link of the cycle, "
                            "to be added later; other generated code may refuse them. "
                            "To avoid it, relax one of the "
                            "association ends in the cycle to an optional "
                            "multiplicity (0..1 or 0..*).",
                            *(self.get_class_by_name(name) for name in cycle),
                        ))
                    elif nxt not in seen:
                        seen.add(nxt)
                        stack.append((nxt, path + [nxt]))

    def _validate_duplicate_associations(self, warnings: list[str]):
        """Warn when one class pair is connected by more than one association.

        Legal UML — ``homeAddress`` / ``workAddress`` are genuinely different
        relationships — so this is a warning, not an error. More often the
        pair is one concept drawn twice, which produces a redundant foreign key
        plus a ``_1``-suffixed role name (the collision marker) in the
        generated schema.
        """
        by_pair: dict[frozenset, list[Association]] = {}
        for association in self.__associations:
            ends = list(association.ends)
            if len(ends) != 2:
                continue
            pair = frozenset((ends[0].type.name, ends[1].type.name))
            by_pair.setdefault(pair, []).append(association)
        for pair, associations in by_pair.items():
            if len(associations) < 2:
                continue
            associations = sorted(associations, key=lambda a: a.name)
            classes = " and ".join(f"'{n}'" for n in sorted(pair))
            warnings.append(ValidationIssue(
                f"Classes {classes} are connected by {len(associations)} "
                f"associations ({', '.join(a.name for a in associations)}). If these are the "
                "same relationship drawn twice, the generated code will carry "
                "duplicate foreign keys and a suffixed role name for one of "
                "them; keep both only if they are genuinely different roles.",
                *associations,
            ))

    def _code_names(self):
        """Yield ``(label, name, elements)`` for every model name a generator emits as a code identifier,
        ``elements`` being the named element and its owners, most specific first.

        Classes, enumerations and their literals, attributes, methods and their
        parameters, association ends, and the associations stored in a join
        table (the SQLAlchemy generator names a variable after them; any other
        association name only appears inside strings), in a stable order so
        the messages built from it are deterministic.
        """
        for cls in sorted(self.get_classes(), key=lambda e: e.name):
            yield f"Class '{cls.name}'", cls.name, (cls,)
            for attr in sorted(cls.attributes, key=lambda e: e.name):
                yield f"Attribute '{attr.name}' of class '{cls.name}'", attr.name, (attr, cls)
            for method in sorted(cls.methods, key=lambda e: e.name):
                yield f"Method '{method.name}' of class '{cls.name}'", method.name, (method, cls)
                for param in method.parameters:
                    yield (f"Parameter '{param.name}' of method '{cls.name}.{method.name}'", param.name,
                           (method, cls))
        for enum in sorted(self.get_enumerations(), key=lambda e: e.name):
            yield f"Enumeration '{enum.name}'", enum.name, (enum,)
            for literal in sorted(enum.literals, key=lambda e: e.name):
                yield f"Literal '{literal.name}' of enumeration '{enum.name}'", literal.name, (literal, enum)
        join_tables = self._join_table_associations()
        for association in sorted(self.__associations, key=lambda e: e.name):
            if association in join_tables:
                yield f"Many-to-many association '{association.name}'", association.name, (association,)
            for end in sorted(association.ends, key=lambda e: e.name):
                yield (f"Association end '{end.name}' of association '{association.name}'", end.name,
                       (association,))

    def _join_table_associations(self) -> set:
        """The associations the SQLAlchemy generator stores in a join table named after them.

        Binary, many-to-many, and not the association of an association class
        (that class is the join table).
        """
        association_class_links = {
            t.association for t in self.__types if isinstance(t, AssociationClass)
        }
        return {
            association for association in self.__associations
            if len(association.ends) == 2 and association not in association_class_links
            and all(end.multiplicity.max > 1 for end in association.ends)
        }

    def _validate_identifier_names(self, errors: list[str]):
        """Report a name that is not a valid identifier (``2nd_name``, ``price$``).

        The name setter only rejects spaces and hyphens. Every code generator
        writes these names verbatim as class, field or variable names, so the
        generated Python does not parse, and Java and TypeScript do not compile.
        """
        errors.extend(self.invalid_identifier_names())

    def invalid_identifier_names(self) -> list[str]:
        """One message per name a generator emits as code that is not a valid identifier.

        Code generators call this before rendering: the name setter accepts
        quotes, ``;`` and newlines, and a name written verbatim into generated
        Python would otherwise become code. Placeholders (``"..."``) are not emitted, so they are not checked.
        """
        pruned = self.without_placeholders()
        if pruned is not self:
            return pruned.invalid_identifier_names()
        errors = [
            ValidationIssue(
                f"{label} is not a valid identifier: generated code uses the name as written, "
                f"so it will not parse. Use letters, digits and '_' only, not starting with a digit.",
                *elements,
            )
            for label, name, elements in self._code_names()
            if not name.isidentifier()
        ]
        # The model's own name is written inside strings (a database file name, a docstring): it need
        # not be an identifier, but it must not end the string it is in.
        if any(character in (self.name or "") for character in ("\"", "'", "\\", "\r", "\n")):
            errors.append(ValidationIssue(
                f"The model's name {self.name!r} holds a quote, a backslash or a line break: generated "
                f"code writes it inside strings, which it would end. Remove those characters.", self))
        return errors

    def _validate_attribute_types(self, errors: list[str]):
        """Report an attribute typed by a class or enumeration that is not in the model.

        The twin of the association-end check in ``_validate_associations``:
        generated code refers to a type it never defines. ``TypedElement``
        keeps a type name it cannot resolve as a plain string, which is the
        same defect.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                if isinstance(attr.type, PrimitiveDataType) or attr.type in self.__types:
                    continue
                type_name = attr.type.name if isinstance(attr.type, Type) else str(attr.type)
                errors.append(ValidationIssue(
                    f"Attribute '{attr.name}' of class '{cls.name}' has type '{type_name}', "
                    f"which is not in the domain model '{self.name}'. Generated code would refer to a type "
                    f"it never defines. Add '{type_name}' to the model or use a primitive type.",
                    attr, cls,
                ))

    def _validate_enumeration_defaults(self, errors: list[str]):
        """Report an attribute typed by an enumeration whose default is not one of its literals.

        The generators refuse such a default (``InvalidDefaultValueError``). The
        default may be the literal, its name, or its name qualified by the
        enumeration's (``Status.OPEN``), as the generators accept.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                if not isinstance(attr.type, Enumeration) or attr.default_value is None:
                    continue
                default = attr.default_value
                member = str(getattr(default, "name", default)).strip().removeprefix(f"{attr.type.name}.")
                literals = {literal.name for literal in attr.type.literals}
                if literals and member not in literals:  # an empty enumeration has its own warning
                    errors.append(ValidationIssue(
                        f"Attribute '{attr.name}' of class '{cls.name}' has the default '{member}', which is not "
                        f"a literal of its enumeration '{attr.type.name}' ({', '.join(sorted(literals))}). "
                        f"Use one of them, or add the literal.",
                        attr, cls,
                    ))

    def _validate_default_types(self, warnings: list[str]):
        """Warn about a default that is no value of its ``bool``, ``int``, ``float``, ``date``, ``datetime``
        or ``time`` attribute.

        The generators that write a default as a literal of its type refuse a number or a boolean that is
        none (``generators/default_literals.python_default``): the values read as a boolean are the ones
        they accept, and a float that is not finite has no literal either. Text that is no ISO date or
        time is written as it stands.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                check, named = _DEFAULT_CHECKS.get(
                    attr.type.name if isinstance(attr.type, PrimitiveDataType) else None, (None, None))
                default = attr.default_value
                if check is None or default is None or default == "":
                    continue
                values = [default]
                if attr.multiplicity.max > 1:  # several values: a list, or "1, 2" text
                    values = list(default) if isinstance(default, (list, tuple)) else str(default).split(",")
                wrong = [value for value in values if not check(value)]
                if wrong:
                    effect = _DEFAULT_REFUSED if attr.type.name in ("bool", "int", "float") else _DEFAULT_KEPT
                    warnings.append(ValidationIssue(
                        f"Default that is no value of its type: attribute '{attr.name}' of class '{cls.name}' "
                        f"has the default {wrong[0]!r}, which is not {named}. {effect} Set a value of that "
                        f"type, or remove the default.",
                        attr, cls,
                    ))

    def _validate_range_defaults(self, warnings: list[str]):
        """Warn about a numeric default that is outside the attribute's own value range.

        The default may be a number or its text, as the editor's diagram holds it. An attribute
        whose range is not enforced (``value_range_constraint()`` is None) is not checked.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                default = attr.default_value
                if isinstance(default, str):
                    default = _number_from_text(default)
                if isinstance(default, bool) or not isinstance(default, (int, float)) \
                        or attr.value_range_constraint() is None:
                    continue
                inside = (attr.min_value is None or default >= attr.min_value) \
                    and (attr.max_value is None or default <= attr.max_value)
                if not inside:
                    warnings.append(ValidationIssue(
                        f"Attribute '{attr.name}' of class '{cls.name}' has the default {default!r}, which is "
                        f"outside its value range ({_describe_range(attr.min_value, attr.max_value)}).",
                        attr, cls,
                    ))

    def _validate_length_defaults(self, warnings: list[str]):
        """Warn about a str default that is longer than the attribute's ``max_length``."""
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                default = attr.default_value
                if attr.max_length is None or not isinstance(default, str):
                    continue
                if len(default) > attr.max_length:
                    warnings.append(ValidationIssue(
                        f"Attribute '{attr.name}' of class '{cls.name}' has a default of {len(default)} "
                        f"characters, which is longer than its max_length ({attr.max_length}).",
                        attr, cls,
                    ))

    def _validate_decimal_defaults(self, warnings: list[str]):
        """Warn about a float default, min_value or max_value that does not fit the attribute's (precision, scale).

        A value fits when rounded to ``scale`` digits it has at most ``precision - scale`` digits
        before the decimal point. A float default may be a number or its text.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                if attr.precision is None:
                    continue
                checked = (
                    ("a default of", attr.default_value),
                    ("a min_value of", attr.min_value),
                    ("a max_value of", attr.max_value),
                )
                for label, value in checked:
                    if isinstance(value, str):
                        value = _number_from_text(value)
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        continue
                    if isinstance(value, float) and not _math.isfinite(value):
                        continue
                    if not fits_decimal(round(value, attr.scale), attr.precision, attr.scale):
                        warnings.append(ValidationIssue(
                            f"Attribute '{attr.name}' of class '{cls.name}' has {label} "
                            f"{_format_range_bound(value)}, which does not fit its precision and scale "
                            f"({attr.precision}, {attr.scale}).",
                            attr, cls,
                        ))

    def _validate_attribute_end_collisions(self, warnings: list[str], hierarchy: _ValidationHierarchy):
        """Warn about a class reaching an attribute and an association end of the same name.

        Generated code gives both the same member name. The Java generator's
        class does not compile. The SQLAlchemy, Pydantic and FastAPI backend
        generators keep one of the two: the association end, or the attribute
        when the end is not navigable from the class. They do not handle an
        attribute inherited from a parent that does not reach the end. A
        warning, since generation itself succeeds. A name inherited on both
        sides is reported once, on the class that declares one of them.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            own_names = {attr.name for attr in cls.attributes} | {end.name for end in cls.association_ends()}
            if not own_names:
                continue
            ancestors = hierarchy.ancestors(cls)
            attributes = {attr.name: attr for attr in cls.all_attributes(ancestors=ancestors)}
            ends = {end.name: end for end in cls.all_association_ends(ancestors=ancestors)}
            for name in sorted((attributes.keys() & ends.keys()) & own_names):
                if not ends[name].is_navigable:
                    outcome = ("the SQLAlchemy, Pydantic and FastAPI backend generators keep the attribute, "
                               "since the association end is not navigable from this class")
                elif name in {end.name for end in attributes[name].owner.all_association_ends()}:
                    outcome = ("the SQLAlchemy, Pydantic and FastAPI backend generators keep the association "
                               "end and leave the attribute out")
                else:
                    outcome = (f"the attribute comes from a parent class, where it stays, so in the SQLAlchemy "
                               f"model of '{cls.name}' the relationship hides the attribute's column and the "
                               f"generated backend cannot create a '{cls.name}'")
                warnings.append(ValidationIssue(
                    f"Attribute and association end share a name: class '{cls.name}' has an attribute and an "
                    f"association end both named '{name}'. Generated code gives a class one member per name: "
                    f"the Java class does not compile, and {outcome}. Rename one; if the "
                    f"attribute stores the related object, delete it and keep the association.",
                    attributes[name], ends[name].owner, cls,
                ))

    def _validate_python_keyword_names(self, warnings: list[str]):
        """Warn about a name that is a Python keyword (``from``, ``class``, ``None``).

        Legal for the Java or TypeScript generators, so a warning. No Python
        generator can define a class or enumeration of that name. The FastAPI
        backend, SQLAlchemy and Pydantic generators work around any other name
        (``python_names.py``), and the Python class generator around that of an
        attribute or association end. A many-to-many association stops none, nor
        does an end of an association class, ``linked_from`` in Django.
        """
        linked = {cls.association for cls in self.get_classes() if isinstance(cls, AssociationClass)}
        for label, name, elements in self._code_names():
            if keyword.iskeyword(name) and not label.startswith("Many-to-many association") \
                    and elements[0] not in linked:
                suggestion = f"{name}_"
                if isinstance(elements[0], (Class, Enumeration)):
                    generators = "The Python generators (SQLAlchemy, FastAPI backend, Django, Pydantic)"
                elif isinstance(elements[0], (Property, Association)):
                    generators = "The Django generator"
                    suggestion = f"{name}_value"  # Django refuses a field name that ends with an underscore
                else:
                    generators = "The Django and Python class generators"
                warnings.append(ValidationIssue(
                    f"Python keyword name: {label} is the Python keyword '{name}'. {generators} "
                    f"cannot use it: the generated code would not run. Rename it, e.g. '{suggestion}' or a more "
                    f"specific name.",
                    *elements,
                ))

    def _validate_case_only_class_names(self, warnings: list[str]):
        """Warn about classes whose names differ only in case (``Order`` / ``order``).

        The SQLAlchemy and Django generators derive table and model names in
        lower case, so the second class redefines the first table and the
        application does not start.
        """
        groups: dict[str, list[Class]] = {}
        for cls in self.get_classes():
            groups.setdefault(cls.name.lower(), []).append(cls)
        for classes in sorted(groups.values(), key=lambda group: sorted(c.name for c in group)):
            if len({item.name for item in classes}) < 2:
                continue
            classes = sorted(classes, key=lambda c: c.name)
            listed = ", ".join(f"'{c.name}'" for c in classes)
            warnings.append(ValidationIssue(
                f"Class names differ only in case: {listed}. Generated database tables are named in "
                f"lower case, so these classes map to the same table '{classes[0].name.lower()}' and the "
                f"application fails at startup. Give the classes distinct names.",
                *classes,
            ))

    def _validate_case_only_attribute_names(self, warnings: list[str]):
        """Warn about attributes of one class whose names differ only in case (``Name`` / ``name``).

        Each becomes a column of the class's table, and SQLite (the generated
        default) and MySQL compare column names case-insensitively, so the
        table cannot be created.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            groups: dict[str, list[Property]] = {}
            for attr in cls.attributes:
                groups.setdefault(attr.name.lower(), []).append(attr)
            for attrs in sorted(groups.values(), key=lambda group: sorted(a.name for a in group)):
                if len({item.name for item in attrs}) < 2:
                    continue
                attrs = sorted(attrs, key=lambda a: a.name)
                listed = ", ".join(f"'{a.name}'" for a in attrs)
                warnings.append(ValidationIssue(
                    f"Attribute names differ only in case: {listed} in class '{cls.name}'. They become "
                    f"columns of one table, and SQLite and MySQL treat column names case-insensitively, "
                    f"so the table cannot be created. Rename one of them.",
                    *attrs, cls,
                ))

    def _validate_join_table_names(self, warnings: list[str]):
        """Warn when a many-to-many association's join table takes the name of another table.

        The SQLAlchemy generator (and with it the FastAPI backend and web app)
        stores a many-to-many association without an association class in a
        join table named after the association, in lower case, alongside one
        table per class (also lower case). The generator gives the join table
        another name, which the modeler may not expect in the database.
        """
        class_tables: dict[str, list[tuple[str, Class]]] = {}
        for cls in self.get_classes():
            class_tables.setdefault(cls.name.lower(), []).append((f"class '{cls.name}'", cls))
        join_tables: dict[str, list[tuple[str, Association]]] = {}
        for association in self._join_table_associations():
            join_tables.setdefault(association.name.lower(), []).append(
                (f"many-to-many association '{association.name}'", association))
        for table, joins in sorted(join_tables.items()):
            owners = (sorted(class_tables.get(table, []), key=lambda o: o[0])
                      + sorted(joins, key=lambda o: o[0]))
            if len(owners) < 2:
                continue
            warnings.append(ValidationIssue(
                f"Join table name clash: {' and '.join(label for label, _ in owners)} map to the same table "
                f"'{table}' (a many-to-many association gets a join table named after it, in lower case). The "
                f"generated join table is called '{table}_' instead. Rename the association to choose its name.",
                *(element for _, element in reversed(owners)),
            ))

    def _validate_foreign_key_column_clashes(self, warnings: list[str]):
        """Warn about an attribute named like the foreign key generated for an association end.

        A to-one end ``author`` is stored as a foreign-key column ``author_id``
        (SQLAlchemy, FastAPI backend, Django). An attribute with that name is
        the relational key modeled by hand: the FastAPI backend leaves it out, and
        Django reports a field clash (models.E006).
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            attr_names = {attr.name.lower(): attr.name for attr in cls.attributes}
            for end in sorted(cls.association_ends(), key=lambda e: e.name):
                if end.multiplicity.max != 1:
                    continue
                column = f"{end.name}_id"
                if column.lower() not in attr_names:
                    continue
                attr = next(a for a in cls.attributes if a.name == attr_names[column.lower()])
                warnings.append(ValidationIssue(
                    f"Foreign key column clash: attribute '{attr.name}' of class "
                    f"'{cls.name}' has the name of the foreign key generated for association end "
                    f"'{end.name}' ('{column}'). Django defines it twice and fails to load, and the generated "
                    f"backend leaves the attribute out. Delete it; the association already stores the reference.",
                    attr, cls, end.owner,
                ))

    def _validate_id_attributes(self, warnings: list[str]):
        """Warn about an attribute named ``id`` that clashes with the generated primary key.

        A subclass inherits its parent's key as ``id`` (a foreign key to the
        parent table in SQLAlchemy and Django), so its own ``id`` breaks the
        inheritance mapping in both. On a root class, an ``id`` that is not
        marked as the identifier is rejected by Django (models.E004), and the
        SQLAlchemy generator silently makes it the primary key.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                if attr.name.lower() != "id":
                    continue
                if cls.parents():
                    warnings.append(ValidationIssue(
                        f"Subclass declares 'id': class '{cls.name}' defines attribute '{attr.name}', but it "
                        f"inherits its primary key 'id' from its parent class. The generated SQLAlchemy and "
                        f"Django models cannot map the inheritance. Delete the attribute or rename it.",
                        attr, cls,
                    ))
                elif attr.name == "id" and not attr.is_id:
                    warnings.append(ValidationIssue(
                        f"Attribute 'id' is not the identifier: class '{cls.name}' has an attribute 'id' that "
                        f"is not marked as its identifier, while generated models reserve 'id' for the primary "
                        f"key. Django rejects the model, and SQLAlchemy silently turns it into the key. Mark it "
                        f"as the identifier (is_id) or rename it.",
                        attr, cls,
                    ))

    def _validate_empty_enumerations(self, warnings: list[str]):
        """Warn about an enumeration without literals.

        No attribute of that type can hold a value, and the Django generator
        emits an empty ``class Status(TextChoices):`` body, which does not parse,
        even when no attribute uses the enumeration.
        """
        for enum in sorted(self.get_enumerations(), key=lambda e: e.name):
            if not enum.literals:
                warnings.append(ValidationIssue(
                    f"Empty enumeration: '{enum.name}' has no literals, so no attribute of that type can hold "
                    f"a value, and the Django generator emits an empty class body that does "
                    f"not parse. Add its literals, or delete it.",
                    enum,
                ))

    def _validate_class_typed_attributes(self, warnings: list[str]):
        """Warn about an attribute whose type is a class of the model.

        Legal UML, but a relationship drawn as an attribute: the persistence
        generators only map primitive and enumeration types to columns (the
        SQLAlchemy generator and the FastAPI backend refuse to generate), and
        the relationship gets no foreign key or navigation.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                if isinstance(attr.type, Class) and attr.type in self.__types:
                    warnings.append(ValidationIssue(
                        f"Class-typed attribute: attribute '{attr.name}' of class '{cls.name}' has the class "
                        f"'{attr.type.name}' as its type. A database column cannot hold an object, so the "
                        f"SQLAlchemy and FastAPI backend generators stop with an unsupported type. Replace the "
                        f"attribute with an association from '{cls.name}' to '{attr.type.name}'.",
                        attr, cls,
                    ))

    def _validate_multi_valued_attributes(self, warnings: list[str]):
        """Warn about an attribute that holds several values (``tags: str [0..*]``).

        Legal UML, but the Supabase and Flutter generators write a field or column for one value.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for attr in sorted(cls.attributes, key=lambda a: a.name):
                # A class as type has its own warning, with the same advice
                if attr.multiplicity.max > 1 and not isinstance(attr.type, Class):
                    warnings.append(ValidationIssue(
                        f"Multi-valued attribute: attribute '{attr.name}' of class '{cls.name}' holds several "
                        f"values, and the Supabase and Flutter generators store one. For these, replace it "
                        f"with a class for the value and an association from '{cls.name}' to it.",
                        attr, cls,
                    ))

    def _validate_associations_of_many_ends(self, warnings: list[str]):
        """Warn about an association with three or more ends: the generators write those with two."""
        for association in sorted(self.associations, key=lambda a: a.name):
            if len(association.ends) > 2:
                names = ", ".join(f"'{name}'" for name in sorted(end.type.name for end in association.ends))
                warnings.append(ValidationIssue(
                    f"Association with {len(association.ends)} ends: '{association.name}' links {names}, and the "
                    f"generated code leaves it out: generators write associations with two ends. Replace it with a "
                    f"class for the link and an association from it to each of the others.",
                    association,
                ))

    def _validate_isolated_classes(self, warnings: list[str]):
        """Warn about a class with no attributes, methods, associations or generalizations.

        Generation succeeds, but the class becomes a table with only a key
        and a form with no fields: nearly always a class left unfinished.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            if isinstance(cls, AssociationClass) or cls.methods or cls.attributes:
                continue
            if cls.parents() or cls.specializations() or cls.association_ends():
                continue
            warnings.append(ValidationIssue(
                f"Isolated class: '{cls.name}' has no attributes, methods, associations or generalizations, "
                f"so the generated application stores and shows nothing for it. Add its attributes and "
                f"relationships, or delete it.",
                cls,
            ))

    def _validate_abstract_classes_without_concrete_subclass(self, warnings: list[str]):
        """Warn about an abstract class that no concrete class specializes.

        No object of the class can exist, so its attributes and associations
        are unusable, and a mandatory end typed by it can never be satisfied.
        The Spring generator maps an abstract class to no table at all.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            if not cls.is_abstract or any(not sub.is_abstract for sub in cls.all_specializations()):
                continue
            # An end typed by `cls` with min >= 1 makes every object at the other end need one.
            required_by = sorted({
                other.type.name
                for association in cls.associations
                for own in association.ends if own.type is cls and own.multiplicity.min >= 1
                for other in association.ends if other is not own and other.type is not cls
            })
            consequence = (
                f" Objects of {', '.join(repr(n) for n in required_by)} must each be linked to one through a "
                f"mandatory association end, so they cannot be created either."
                if required_by else ""
            )
            warnings.append(ValidationIssue(
                f"Abstract class without concrete subclass: '{cls.name}' is abstract and no concrete class "
                f"specializes it, so no '{cls.name}' object can exist.{consequence} Add a concrete subclass, "
                f"or make '{cls.name}' concrete.",
                cls,
            ))

    def _validate_shared_composite_parts(self, warnings: list[str]):
        """Warn about a class that must belong to two composites at once.

        A part belongs to at most one whole at a time. Two compositions that
        each make the owner mandatory (``1`` at the whole's end) ask every part
        to have two owners, and deleting either whole deletes the part the
        other still requires.
        """
        owners: dict[str, list[tuple[str, Association]]] = {}
        part_classes: dict[str, Type] = {}
        for association in self.__associations:
            ends = list(association.ends)
            if len(ends) != 2:
                continue
            for whole, part in ((ends[0], ends[1]), (ends[1], ends[0])):
                if whole.is_composite and whole.multiplicity.min >= 1:
                    owners.setdefault(part.type.name, []).append(
                        (f"'{whole.type.name}' ({association.name})", association))
                    part_classes[part.type.name] = part.type
        for part, wholes in sorted(owners.items()):
            if len(wholes) < 2:
                continue
            wholes = sorted(wholes, key=lambda w: w[0])
            warnings.append(ValidationIssue(
                f"Part with several mandatory owners: class '{part}' is a mandatory part of "
                f"{' and '.join(label for label, _ in wholes)}, but a part belongs to one whole at a time and "
                f"deleting either whole deletes it. Make all but one of these compositions plain associations, "
                f"or their owner ends optional (0..1).",
                part_classes[part], *(association for _, association in wholes),
            ))

    def _validate_composite_whole_multiplicity(self, warnings: list[str]):
        """Warn about a composition whose whole end allows more than one whole.

        A part belongs to one whole, so the whole's end is 1 or 0..1. With a
        larger upper bound the generated backends cannot delete the parts with
        their whole. Most often the diamond was drawn at the part's end.
        """
        for association in sorted(self.__associations, key=lambda a: a.name):
            ends = list(association.ends)
            if len(ends) != 2:
                continue
            for whole, part in ((ends[0], ends[1]), (ends[1], ends[0])):
                if whole.is_composite and whole.multiplicity.max > 1:
                    warnings.append(ValidationIssue(
                        f"Part with several wholes: in composition '{association.name}', each "
                        f"'{part.type.name}' is a part of many '{whole.type.name}', but a part belongs to one "
                        f"whole, so generated backends do not delete the parts with their whole. If the "
                        f"diamond is at the wrong end, move it to '{part.type.name}'; otherwise set the "
                        f"multiplicity at '{whole.type.name}' to 1 or 0..1.",
                        association,
                    ))

    def _validate_relationships_outside_the_model(self, errors: list[str]):
        """Report a relationship that a class of the model takes part in while the model does not hold it.

        An association or a generalization is on its classes from the moment it is built; the model holds it
        once it is added. Generators that read the relationships of a class and those that read the model's
        then describe different applications. It happens when the relationship is never added, when it is
        removed while an association class is built on it, and when one class is copied into a model.
        """
        classes = sorted(self.get_classes(), key=lambda c: c.name)
        outside: dict[Association, list[Class]] = {}
        for cls in classes:
            for association in cls.associations - self.__associations:
                outside.setdefault(association, []).append(cls)
        for association, linked in outside.items():
            listed = " and ".join(f"'{cls.name}'" for cls in linked)
            errors.append(ValidationIssue(
                f"Association outside the model: association '{association.name}' links {listed} but is not "
                f"in the domain model '{self.name}'. The Python, Java, Pydantic, JSON Schema and REST API "
                f"generators generate it, the RDF and Supabase ones leave it out, and the SQLAlchemy and "
                f"backend generators stop on it. Add it with add_association(), or build the class again without it.",
                association, *linked,
            ))
        seen = set()
        for cls in classes:
            for generalization in cls.generalizations - self.__generalizations:
                if generalization in seen:
                    continue
                seen.add(generalization)
                errors.append(ValidationIssue(
                    f"Generalization outside the model: '{generalization.specific.name}' specializes "
                    f"'{generalization.general.name}' but the generalization is not in the domain model "
                    f"'{self.name}'. The generators write the inheritance, while the Python export, the editor's "
                    f"diagram and the list of generalizations the Spec-Driven Agent reads leave it out. Add it "
                    f"with add_generalization(), and '{generalization.general.name}' with add_type() if the "
                    f"model does not hold it.",
                    generalization, generalization.specific, generalization.general,
                ))
        for cls in classes:
            if isinstance(cls, AssociationClass) and cls.association not in self.__associations:
                errors.append(ValidationIssue(
                    f"Association class without its association: '{cls.name}' is built on association "
                    f"'{cls.association.name}', which is not in the domain model '{self.name}'. The generators "
                    f"do not agree on it: the Python and Java classes keep the link, the Supabase tables "
                    f"leave it out. Add the association back with add_association(), or remove '{cls.name}'.",
                    cls, cls.association,
                ))

    def _validate_method_types(self, warnings: list[str]):
        """Warn about a method whose parameter or result is typed by a class or enumeration outside the model.

        The twin of ``_validate_attribute_types``, a type name that was not resolved (kept as a plain
        string) included. A warning: only the generators that write method signatures (the Python and
        Java classes, the backend) refer to the missing type.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for method in sorted(cls.methods, key=lambda m: m.name):
                typed = [(f"parameter '{parameter.name}'", parameter.type) for parameter in method.parameters]
                typed.append(("result", method.type))
                for what, type_ in typed:
                    if type_ is None or isinstance(type_, PrimitiveDataType) or type_ in self.__types \
                            or getattr(type_, "is_placeholder", False):  # a hidden "..." class is not checked
                        continue
                    type_name = type_.name if isinstance(type_, Type) else str(type_)
                    warnings.append(ValidationIssue(
                        f"Method type outside the model: the {what} of method '{method.name}' of class "
                        f"'{cls.name}' has type '{type_name}', which is not in the domain model '{self.name}'. "
                        f"The generated Python and Java classes refer to a type they never define. Add "
                        f"'{type_name}' to the model or use a primitive type.",
                        method, cls,
                    ))

    def _validate_constraints(self, errors: list[str]):
        """Validate that constraint contexts reference classes in the model.

        Walks both class-level invariants (``self.__constraints``) and every
        class's methods' pre/post lists so a precondition with a stale or
        external context class is flagged the same way an invariant would be.
        """
        classes = self.get_classes()

        def _check(constraint: "Constraint", label: str):
            if constraint.context not in classes:
                errors.append(ValidationIssue(
                    f"{label} '{constraint.name}' references context class "
                    f"'{constraint.context.name}' which is not in the domain "
                    f"model '{self.name}'. Add the class with add_type(), or remove the constraint.",
                    constraint,
                ))

        for constraint in self.__constraints:
            _check(constraint, "Constraint")
        for cls in classes:
            for method in cls.methods:
                for pre in method.pre:
                    _check(pre, f"Precondition on {cls.name}::{method.name}")
                for post in method.post:
                    _check(post, f"Postcondition on {cls.name}::{method.name}")

    def _validate_circular_inheritance(self, errors: list[str]):
        """Detect circular inheritance in the class hierarchy.

        A depth-first walk up the parents of each class not yet visited; a
        parent already on the current path closes a cycle. Iterative, with an
        explicit stack, so a chain deeper than Python's recursion limit is
        checked like any other.
        """
        def has_cycle(start: Class) -> bool:
            visited.add(start)
            on_path = {start}
            stack = [(start, iter(start.parents()))]
            while stack:
                cls, parents = stack[-1]
                for parent in parents:
                    if parent in on_path:
                        return True
                    if parent not in visited:
                        visited.add(parent)
                        on_path.add(parent)
                        stack.append((parent, iter(parent.parents())))
                        break
                else:                       # every parent of `cls` is done
                    stack.pop()
                    on_path.discard(cls)
            return False

        visited = set()
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            if cls not in visited and has_cycle(cls):
                errors.append(ValidationIssue(
                    f"Circular inheritance detected involving class '{cls.name}'. "
                    f"Remove one generalization of the cycle.",
                    cls,
                ))

    def _validate_attribute_shadowing(self, errors: list[str], hierarchy: _ValidationHierarchy):
        """Validate that subclass attributes do not shadow inherited attributes."""
        for cls in self.get_classes():
            if not cls.attributes:
                continue
            inherited_names = {attr.name for attr in cls.inherited_attributes(ancestors=hierarchy.ancestors(cls))}
            for attr in cls.attributes:
                if attr.name in inherited_names:
                    errors.append(ValidationIssue(
                        f"Class '{cls.name}' defines attribute '{attr.name}' "
                        f"which already exists in a parent class. Rename it or remove it from '{cls.name}'.",
                        attr, cls,
                    ))

    def _validate_inherited_attribute_clashes(self, warnings: list[str], hierarchy: _ValidationHierarchy):
        """Warn when the parents of a class bring it two attributes of the same name.

        Reported on the class that joins the parents only. An attribute reached along two paths (a diamond)
        is one attribute. Not an error: Pydantic, JSON Schema and RDF generate correctly from it, and the
        knowledge graph conversion builds it for two restrictions on one data property.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            lineages = [{parent} | hierarchy.ancestors(parent) for parent in hierarchy.parents(cls)]
            if len(lineages) < 2:
                continue
            declared: dict[str, list[Class]] = {}
            for ancestor in set().union(*lineages):
                for attr in ancestor.attributes:
                    declared.setdefault(attr.name, []).append(ancestor)
            for name, owners in sorted(declared.items()):
                if len(owners) > 1 and not any(lineage.issuperset(owners) for lineage in lineages):
                    listed = " and ".join(f"'{owner}'" for owner in sorted(owner.name for owner in owners))
                    warnings.append(ValidationIssue(
                        f"Inherited attributes share a name: class '{cls.name}' inherits more than one attribute "
                        f"named '{name}', from {listed}. The generated Python, Java, SQLAlchemy and Django code "
                        f"does not work with both. If they mean the same, move the attribute to a common parent "
                        f"class; otherwise rename one of them.",
                        cls,
                    ))

    def _validate_member_name_collisions(self, errors: list[str], warnings: list[str],
                                         hierarchy: _ValidationHierarchy):
        """Validate that a method does not share its name with an attribute or association end of the class.

        Generated code reaches both through the same name, so one of them wins
        and the other becomes unreachable: a body reading ``self.check_out -
        self.check_in`` subtracts two methods instead of two dates.

        Inherited members count too. A clash is reported on the class where the
        two meet, not again on its subclasses. An inherited method or an inherited
        association end gives a warning: only the outputs that carry methods lose a member.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            inherited = [{parent} | hierarchy.ancestors(parent) for parent in hierarchy.parents(cls)]
            lineage = sorted({cls}.union(*inherited), key=lambda c: (c is not cls, c.name))
            if not any(owner.methods for owner in lineage):
                continue
            # Inherited ends last: only the first clash of a name is reported, and an error goes first.
            members = [(attr, owner) for owner in lineage for attr in owner.attributes]
            members += [(end, owner) for owner in lineage for end in owner.association_ends()]
            features: dict[str, list[tuple[Property, Class]]] = {}
            for feature, owner in members:
                features.setdefault(feature.name, []).append((feature, owner))
            reported = set()
            for method_class in lineage:
                for method in sorted(method_class.methods, key=lambda m: m.name):
                    name = method.name
                    for feature, feature_class in features.get(name, ()):
                        if name in reported or any({method_class, feature_class} <= line for line in inherited):
                            continue
                        reported.add(name)
                        if method_class is cls:
                            clash = f"defines method '{name}' with the name of one of its attributes or association ends"
                            if feature_class is cls or feature in feature_class.attributes:
                                errors.append(ValidationIssue(
                                    f"Class '{cls.name}' {clash}. A generated object can only carry one of them "
                                    f"under that name. Rename one of them.",
                                    method, cls,
                                ))
                                continue
                        elif feature_class is cls:
                            clash = (f"has an attribute or association end '{name}' with the name of a method "
                                     f"it inherits from '{method_class.name}'")
                        else:
                            clash = (f"inherits a method '{name}' from '{method_class.name}' and an attribute or "
                                     f"association end of that name from '{feature_class.name}'")
                        warnings.append(ValidationIssue(
                            f"Inherited member name clash: class '{cls.name}' {clash}. Objects of the generated "
                            f"Python, SQLAlchemy, Django and backend classes can only carry one of them under that "
                            f"name. Rename one of them.",
                            method if method_class is cls else feature, cls,
                        ))

    def _validate_unique_end_names(self, errors: list[str], hierarchy: _ValidationHierarchy):
        """Validate that no class reaches two association ends with the same name.

        Construction checks this, but renaming an end (or a class, which
        propagates to role names) afterwards does not.
        """
        for cls in sorted(self.get_classes(), key=lambda c: c.name):
            for name in sorted(cls._duplicate_end_names(ancestors=hierarchy.ancestors(cls))):
                errors.append(ValidationIssue(
                    f"Class '{cls.name}' has more than one association end named '{name}'. Rename all but one.",
                    cls,
                ))

    def __repr__(self):
        return (
            f'DomainModel({self.name}, {self.types}, {self.associations}, {self.generalizations}, '
            f'{self.packages}, {self.constraints}, {self.timestamp}, {self.metadata},'
            f'is_derived={self.is_derived})'
        )
