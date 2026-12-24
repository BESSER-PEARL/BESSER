import re
from enum import Enum
from besser.BUML.metamodel.structural import Class, Property, Constraint
from besser.BUML.metamodel.structural.structural import Element

# A DataBinding endpoint: a backend path ("/stats/exports?year=2025", not "//host/...")
# or an absolute http(s) URL with a host. Whitespace, control characters and invisible
# format characters are refused, so the value goes into a URL as is. The host is a
# lookahead, not its own quantifier: two adjacent runs over the same characters made
# a rejected value cost quadratic time.
_ENDPOINT_RE = re.compile(
    r"^(/(?!/)|https?://(?=[^/?#]))"
    r"[^\s\x00-\x1f\x7f\u200b-\u200f\u2028-\u202e\u2060-\u2064\ufeff]*$",
    re.IGNORECASE,
)


def is_valid_endpoint(endpoint: str) -> bool:
    """Whether ``endpoint`` is a value ``DataBinding.endpoint`` accepts (not blank)."""
    return isinstance(endpoint, str) and bool(_ENDPOINT_RE.match(endpoint.strip()))


# The periods DataBinding.group_by puts dates together by.
DATE_PERIODS = ("day", "week", "month", "year")


class DataAggregation(Enum):
    """Aggregation types for dashboard metrics and chart data."""
    SUM = "sum"
    AVG = "average"
    COUNT = "count"
    MIN = "minimum"
    MAX = "maximum"
    MEDIAN = "median"
    FIRST = "first"
    LAST = "last"

    @classmethod
    def parse(cls, value: "DataAggregation | str | None") -> "DataAggregation | None":
        """The aggregation named by ``value`` (a member, its name or value, or
        ``avg``/``mean``/``min``/``max``), or ``None`` if it names none."""
        if value is None or isinstance(value, cls):
            return value
        key = str(value).strip().lower()
        aliases = {"avg": cls.AVG, "mean": cls.AVG, "min": cls.MIN, "max": cls.MAX}
        if key in aliases:
            return aliases[key]
        return next((m for m in cls if key in (m.value, m.name.lower())), None)


class DataBinding(Element):
    """
    DataBinding references a domain concept (Class) to bind data to a GUI element.

    Args:
        name (str, optional): Name of the data binding.
        domain_concept (Class): The domain concept to bind data from.
        visualization_attrs (Property, optional): The attribute of the GUI element to bind data to. Defaults to None.
        label_field (Property, optional): The field in the domain concept to use as a label. Defaults to None.
        data_field (Property, optional): The specific field in the domain concept to bind data from. Defaults to None.
        data_filter (Constraint, optional): Filter constraint for the data. Defaults to None.
        label_field_path (str, optional): Dot notation path for nested label field (e.g., "measure.name"). Defaults to None.
        data_field_path (str, optional): Dot notation path for nested data field (e.g., "measure.value"). Defaults to None.
        filter_expression (str, optional): Raw filter expression string. Defaults to None.
        aggregation (DataAggregation | str, optional): How the bound records are
            reduced to one value per label: a metric card's value, or a chart's
            value per ``label_field`` group. Defaults to None (no aggregation).
        endpoint (str, optional): Where a chart or metric card reads its records
            from instead of the domain concept's CRUD list (``/<class>/``): a path
            on the generated backend (``/stats/exports?year=2025``) or an absolute
            ``http(s)://`` URL. The response must be a JSON array of row objects,
            or an object holding one under ``data``, ``results``, ``items``,
            ``records`` or ``list``; each row carries ``label_field`` and
            ``data_field``. Defaults to None (the CRUD list).
        context_end (Property, optional): Association end leading from the page's
            ``Screen.record_class`` to the domain concept, or to the other record of
            the links when that is an association class: only the records related
            to the open record are shown. Defaults to None (all records).
        group_by (str, optional): Puts the dates of ``label_field`` together per
            ``"day"``, ``"week"``, ``"month"`` or ``"year"``. Defaults to None: each date
            stands for itself, but counted records are put together per day.

    Attributes:
        name (str): Name of the data binding.
        domain_concept (Class): The domain concept to bind data from.
        visualization_attrs (Property): The attribute of the GUI element to bind data to.
        label_field (Property): The field in the domain concept to use as a label.
        data_field (Property): The specific field in the domain concept to bind data from.
        data_filter (Constraint): Filter constraint for the data.
        label_field_path (str): Dot notation path for nested label field.
        data_field_path (str): Dot notation path for nested data field.
        filter_expression (str): Raw filter expression string.
        aggregation (DataAggregation | None): How the bound records are aggregated.
        endpoint (str | None): Where the records are read from, if not the CRUD list.
        context_end (Property | None): Association end from the page's record class to the domain concept.
        group_by (str | None): The period the dates of the label field are put together by.
    """
    def __init__(self, domain_concept: Class, name: str = None, visualization_attrs: set[Property] = None,
                 label_field: Property = None, data_field: Property = None,
                 data_filter: Constraint = None, label_field_path: str = None, data_field_path: str = None,
                 filter_expression: str = None, aggregation: DataAggregation = None, endpoint: str | None = None,
                 context_end: Property | None = None, group_by: str | None = None):
        super().__init__()
        self.name = name or f"{domain_concept.name if domain_concept else 'Unknown'}DataBinding"
        self.domain_concept = domain_concept
        self.visualization_attrs = visualization_attrs if visualization_attrs is not None else set()
        self.label_field = label_field
        self.data_field = data_field
        self.data_filter = data_filter
        self.label_field_path = label_field_path  # For nested fields like "measure.name"
        self.data_field_path = data_field_path    # For nested fields like "measure.value"
        self.filter_expression = filter_expression  # Raw filter string from UI
        self.aggregation = aggregation
        self.endpoint = endpoint
        self.context_end = context_end
        self.group_by = group_by

    @property
    def name(self) -> str:
        """str: Get the name."""
        return self._name

    @name.setter
    def name(self, name: str):
        """str: Set the name."""
        self._name = name

    @property
    def domain_concept(self) -> Class:
        """Class: Get the domain concept."""
        return self._domain_concept

    @domain_concept.setter
    def domain_concept(self, domain_concept: Class):
        """Class: Set the domain concept."""
        if not isinstance(domain_concept, Class):
            raise TypeError("domain_concept must be an instance of Class")
        self._domain_concept = domain_concept

    @property
    def visualization_attrs(self) -> set[Property]:
        """Property: Get the visualization attributes."""
        return self._visualization_attrs

    @visualization_attrs.setter
    def visualization_attrs(self, visualization_attrs: set[Property]):
        """Property: Set the visualization attributes."""
        if visualization_attrs is not None and not isinstance(visualization_attrs, set):
            raise TypeError("visualization_attrs must be a set of Property or None")
        self._visualization_attrs = visualization_attrs

    @property
    def label_field(self) -> Property:
        """Property: Get the label field."""
        return self._label_field

    @label_field.setter
    def label_field(self, label_field: Property):
        """Property: Set the label field."""
        if label_field is not None and not isinstance(label_field, Property):
            raise TypeError("label_field must be an instance of Property or None")
        self._label_field = label_field

    @property
    def data_field(self) -> Property:
        """Property: Get the data field."""
        return self._data_field

    @data_field.setter
    def data_field(self, data_field: Property):
        """Property: Set the data field."""
        if data_field is not None and not isinstance(data_field, Property):
            raise TypeError("data_field must be an instance of Property or None")
        self._data_field = data_field

    @property
    def data_filter(self) -> Constraint:
        """Constraint: Get the data filter constraint."""
        return self._data_filter

    @data_filter.setter
    def data_filter(self, data_filter: Constraint):
        """Constraint: Set the data filter constraint."""
        if data_filter is not None and not isinstance(data_filter, Constraint):
            raise TypeError("data_filter must be an instance of Constraint or None")
        self._data_filter = data_filter

    @property
    def aggregation(self) -> DataAggregation | None:
        """DataAggregation | None: How the bound records are aggregated."""
        return self._aggregation

    @aggregation.setter
    def aggregation(self, aggregation: DataAggregation | str | None) -> None:
        """Set the aggregation from a DataAggregation or its name (e.g. "avg")."""
        parsed = DataAggregation.parse(aggregation)
        if aggregation is not None and parsed is None:
            raise ValueError(f"Unknown aggregation: {aggregation!r}")
        self._aggregation = parsed

    @property
    def endpoint(self) -> str | None:
        """str | None: Where the records are read from, if not the CRUD list."""
        return self._endpoint

    @endpoint.setter
    def endpoint(self, endpoint: str | None) -> None:
        """Set the endpoint: a path starting with ``/`` or an ``http(s)://`` URL.

        An empty or blank string means no endpoint (the CRUD list).
        """
        if endpoint is not None and not isinstance(endpoint, str):
            raise TypeError("endpoint must be a string or None")
        endpoint = endpoint.strip() if endpoint else None
        if endpoint and not _ENDPOINT_RE.match(endpoint):
            raise ValueError(
                f"Invalid endpoint {endpoint!r}: expected a path starting with '/' "
                "(e.g. '/stats/exports?year=2025') or an absolute http(s):// URL with a host, "
                "without spaces or control characters"
            )
        self._endpoint = endpoint or None

    @property
    def context_end(self) -> Property | None:
        """Property | None: Association end from the page's record class to the domain concept."""
        return self._context_end

    @context_end.setter
    def context_end(self, context_end: Property | None) -> None:
        """Set the association end that limits the records to those of the open record."""
        if context_end is not None and not isinstance(context_end, Property):
            raise TypeError("context_end must be an instance of Property or None")
        self._context_end = context_end

    @property
    def group_by(self) -> str | None:
        """str | None: The period the dates of the label field are put together by."""
        return self._group_by

    @group_by.setter
    def group_by(self, group_by: str | None) -> None:
        """Set the period: one of ``DATE_PERIODS``, or None."""
        if group_by is not None and group_by not in DATE_PERIODS:
            raise ValueError(f"group_by must be one of {', '.join(DATE_PERIODS)} or None; got {group_by!r}")
        self._group_by = group_by

    def __str__(self):
        return (
            f"DataBinding(domain_concept={self.domain_concept}, visualization_attrs={self.visualization_attrs},"
            f"label_field={self.label_field}, data_field={self.data_field}, data_filter={self.data_filter}, "
            f"aggregation={self.aggregation}, endpoint={self.endpoint})"
        )
