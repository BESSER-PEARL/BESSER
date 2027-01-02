"""
Chart component parsers for GUI diagrams.
"""

import logging
import json
import math
import re

logger = logging.getLogger(__name__)
from typing import Dict, Any, List, Optional
from besser.BUML.metamodel.gui import (
    Alignment, BarChart, DataBinding, LineChart,
    PieChart, RadarChart, RadialBarChart, Table,
    Color, Position, Size, Styling, MetricCard
)
from besser.BUML.metamodel.gui.dashboard import (
    DEFAULT_AGENT_TITLE, LOGIN_PROVIDERS, AgentComponent, COLUMN_FORMATS, Column, FieldColumn, LookupColumn,
    ExpressionColumn, LoginComponent, Map, MapLayer, MapLayerType,
)
from besser.BUML.metamodel.gui.dashboard import Series
from besser.BUML.metamodel.gui.binding import DATE_PERIODS, DataAggregation, is_valid_endpoint
from besser.BUML.metamodel.gui.graphical_ui import SORT_DIRECTIONS
from besser.BUML.metamodel.structural import Class, Property
from besser.generators.structural_utils import display_attribute
from besser.utilities import sort_by_timestamp
from .constants import FORMER_CHART_COLORS
from .styling import ensure_styling_parts
from .utils import (
    clean_attribute_name, css_class_names, find_attribute, get_element_by_id, html_attributes, parse_bool,
    parse_choice, record_ends, sanitize_name,
)


def _chosen_color(attrs: Dict[str, Any], key: str) -> Optional[str]:
    """The colour of a chart or series that somebody chose: a former default counts only with ``color-chosen``."""
    color = attrs.get(key)
    if not isinstance(color, str) or not color.strip():
        return None
    return color if color not in FORMER_CHART_COLORS or parse_bool(attrs.get('color-chosen'), False) else None


def _parse_aggregation(*sources: Dict[str, Any]):
    """The ``aggregation`` (sum, avg, count, min, max, ...) of the first source
    that names a known one, e.g. a series and then its chart."""
    for source in sources:
        if isinstance(source, dict):
            parsed = DataAggregation.parse(source.get('aggregation') or source.get('data-aggregation'))
            if parsed is not None:
                return parsed
    return None


def _float_attr(attrs: Dict[str, Any], key: str, default: float) -> float:
    """The number setting ``key`` of a component, which the editor stores as text.

    A cleared field is ``''`` and means the default; so does a text that is no finite number,
    with a warning naming the component.
    """
    value = attrs.get(key)
    if value is None or not str(value).strip():
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if math.isfinite(number):
        return number
    owner = attrs.get('chart-title') or attrs.get('metric-title') or attrs.get('map-title') or attrs.get('id')
    logger.warning("Setting %s of the component %r is not a number (%r); using %s", key, owner, value, default)
    return default


def _int_attr(attrs: Dict[str, Any], key: str, default: int) -> int:
    """``_float_attr`` for a setting that holds a whole number; ``1.5`` is rounded."""
    return round(_float_attr(attrs, key, default))


def _parse_endpoint(attrs: Dict[str, Any], owner: str = "component") -> Optional[str]:
    """The ``data-endpoint`` a series, chart or metric card reads its records from, if any.

    A path typed without its leading ``/`` (``stats/exports``) gets one, as the
    generated app's charts would add it. A value ``DataBinding.endpoint`` would
    refuse (a space, a control character) is dropped with a warning naming
    ``owner``, so one bad field does not fail the whole GUI import.
    """
    value = attrs.get('data-endpoint') if isinstance(attrs, dict) else None
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    if not value.startswith('/') and not re.match(r'^https?://', value, re.IGNORECASE):
        value = '/' + value
    if not is_valid_endpoint(value):
        logger.warning("Ignoring the invalid data endpoint %r of %s: expected a path starting with '/' "
                       "or an http(s):// URL, without spaces", value, owner)
        return None
    return value


def _series_styling(s_attrs: Dict[str, Any], color_role: Optional[str]) -> Optional[Styling]:
    """A series' styling: its ``color`` (as ``primary_color``, ``background_color``
    and the chart's own ``color_role``, e.g. ``line_color``) and its palette, else its CSS ``styling``."""
    series_color = _chosen_color(s_attrs, 'color')
    roles = {}
    if series_color:
        roles = {'primary_color': series_color, 'background_color': series_color}
        if color_role:
            roles[color_role] = series_color
    palette = _series_palette(s_attrs)
    if palette:
        roles['color_palette'] = ','.join(palette)
    if roles:
        return Styling(color=Color(**roles))
    if 'styling' in s_attrs:
        from .styling import styling_from_css
        return styling_from_css(s_attrs['styling'])
    return None


def _series_palette(s_attrs: Dict[str, Any]) -> List[str]:
    """The colours of the labels of a pie or radial chart. The editor used to keep the chosen palette
    only in its sample rows (``data[].color`` or ``fill``)."""
    palette = s_attrs.get('palette')
    if not isinstance(palette, list):
        rows = s_attrs.get('data')
        rows = [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
        palette = [row.get('color') or row.get('fill') for row in rows]
        if all(color in FORMER_CHART_COLORS for color in palette):
            return []
    colors = [color for color in palette if isinstance(color, str) and re.fullmatch(r'#[0-9a-fA-F]{3,8}', color)]
    return colors if len(colors) == len(palette) else []


def _parse_series(view_comp: Dict[str, Any], attrs: Dict[str, Any], class_model, domain_model,
                  color_role: Optional[str] = None, field_aliases: Optional[Dict[str, str]] = None) -> List[Series]:
    """The chart's ``series`` attribute (a JSON list) as ``Series`` objects.

    ``field_aliases`` maps a binding key to the series key a chart type uses for it
    (radial bar charts name their fields ``features`` / ``values``).
    """
    series_json = attrs.get('series') or view_comp.get('series')
    if isinstance(series_json, str):
        try:
            series_json = json.loads(series_json)
        except ValueError:
            logger.warning("Could not parse the series JSON of chart %r", attrs.get('chart-title'))
            series_json = []
    if not isinstance(series_json, list):
        return []
    series_objs = []
    for s in series_json:
        s_attrs = s if isinstance(s, dict) else {}
        s_raw_name = str(s_attrs.get('name') or '').strip() or 'Series'
        s_name = s_raw_name.replace(' ', '_')
        binding_attrs = s_attrs
        if field_aliases:
            binding_attrs = {**s_attrs, **{key: s_attrs.get(alias) or s_attrs.get(key)
                                           for key, alias in field_aliases.items()}}
        data_binding = _build_data_binding(binding_attrs, class_model, domain_model, attrs,
                                           owner=f"series {s_raw_name!r}")
        series_objs.append(Series(name=s_name, label=s_raw_name, data_binding=data_binding,
                                  styling=_series_styling(s_attrs, color_role)))
    return series_objs


def _apply_chart_level_binding(chart, attrs: Dict[str, Any], class_model, domain_model) -> None:
    """Rebuild a chart's own ``data_binding`` (as opposed to its series' bindings).

    ``buml_to_json`` writes a chart-level binding as ``data-source`` / ``label-field`` /
    ``data-field`` attributes; without this the binding was dropped on re-import
    whenever the chart had no series.
    """
    if chart.data_binding is not None or not attrs.get('data-source'):
        return
    data_binding = _build_data_binding(attrs, class_model, domain_model,
                                       owner=f"chart {attrs.get('chart-title')!r}")
    if data_binding is not None:
        chart.data_binding = data_binding


def _build_data_binding(binding_attrs: Dict[str, Any], class_model, domain_model,
                        *aggregation_fallbacks: Dict[str, Any], owner: str = "component",
                        reads_endpoint: bool = True) -> Optional[DataBinding]:
    """Build the ``DataBinding`` described by a series' (or a chart's own) attributes.

    Returns ``None`` when the data source does not resolve to a domain class. The
    aggregation falls back to ``aggregation_fallbacks`` (the chart's attributes for
    a series) when ``binding_attrs`` has none; the endpoint (``data-endpoint``) is
    the binding's own only. A component that does not read from an endpoint
    (``reads_endpoint=False``, e.g. a table, whose rows are also edited through
    the CRUD routes) gets none, with a warning when one was set.
    """
    endpoint = _parse_endpoint(binding_attrs, owner)
    if endpoint and not reads_endpoint:
        logger.warning("Ignoring the data endpoint %r of %s: only charts and metric cards read from one",
                       endpoint, owner)
        endpoint = None
    domain_class, label_field, data_field, label_field_path, data_field_path = _parse_chart_data_binding(
        binding_attrs, class_model, domain_model)
    if not domain_class:
        return None
    raw_filter = binding_attrs.get('filter')
    data_filter = raw_filter.strip() if isinstance(raw_filter, str) and raw_filter.strip() else None
    return DataBinding(
        domain_concept=domain_class,
        label_field=label_field,
        data_field=data_field,
        label_field_path=label_field_path,
        data_field_path=data_field_path,
        filter_expression=data_filter,
        aggregation=_parse_aggregation(binding_attrs, *aggregation_fallbacks),
        endpoint=endpoint,
        group_by=parse_choice(binding_attrs, 'group-by', DATE_PERIODS, '') or None,
    )


def _find_end(reference: str, domain_class: Class, class_model) -> Optional[Property]:
    """The association end of a class that a reference names: by its role or, for an end without
    one, by the class it leads to (its name or id). None when several lead there."""
    ends = domain_class.all_association_ends()
    named = next((end for end in ends if end.name == reference), None)
    if named is not None:
        return named
    element = get_element_by_id(class_model, reference)
    class_name = (element or {}).get('name') or reference
    matches = [end for end in ends if end.type.name == class_name]
    if len(matches) > 1:
        logger.warning("%s reaches %s through several associations: name the end to choose one",
                       domain_class.name, class_name)
    return matches[0] if len(matches) == 1 else None


def _resolve_field(reference: Any, domain_class: Optional[Class], class_model,
                   relation_as_label: bool = True) -> tuple[Optional[Property], Optional[str]]:
    """What the field of a chart or metric card names, as ``(attribute, None)`` or ``(None, path)``.

    An attribute (its id or name, inherited ones included) or one of a related record:
    ``<role>.<attribute>``. A relation alone stands for the attribute that labels its records;
    where a value is needed (``relation_as_label=False``) it stands for nothing.
    """
    if not isinstance(reference, str) or not reference or domain_class is None:
        return None, None
    attribute = find_attribute(domain_class, class_model, reference)
    if attribute is not None:
        return attribute, None
    role, _, field = reference.partition('.')
    end = _find_end(role, domain_class, class_model)
    if end is not None:
        if not field and not relation_as_label:
            return None, None
        related = (find_attribute(end.type, class_model, field) if field
                   else display_attribute(sort_by_timestamp(end.type.all_attributes())))
        if related is not None:
            return None, f"{end.name}.{related.name}"
    element = get_element_by_id(class_model, field or reference)
    name = clean_attribute_name(element['name']) if element and element.get('name') else field
    return None, f"{role}.{name}" if field else name or None


def _parse_chart_data_binding(attrs: Dict[str, Any], class_model, domain_model) -> tuple:
    """
    Parse common chart data binding attributes.

    Supports both simple UUIDs (e.g., "abc123") and dot notation for related class attributes
    (e.g., "measure.xyz789" where "measure" is the relationship role and "xyz789" is the attribute UUID).

    Returns:
        Tuple of (domain_class, label_field, data_field, label_field_path, data_field_path)
        - label_field/data_field: Property objects for direct attributes, None for nested
        - label_field_path/data_field_path: String paths like "measure.value" for nested, None for direct
    """
    # Resolve data source
    data_source_el = get_element_by_id(class_model, attrs.get('data-source'))
    data_source_name = data_source_el.get('name') if data_source_el else None
    if not data_source_name and isinstance(attrs.get('data-source'), str):
        # Exported B-UML models (buml_to_json) name the class instead of its element id.
        data_source_name = attrs.get('data-source')
    domain_class = domain_model.get_class_by_name(data_source_name) if (data_source_name and domain_model) else None

    label_field, label_field_path = _resolve_field(attrs.get('label-field'), domain_class, class_model)
    data_field, data_field_path = _resolve_field(attrs.get('data-field'), domain_class, class_model,
                                                 relation_as_label=False)
    # The path a B-UML export stored counts until another field is picked.
    if not attrs.get('label-field'):
        label_field_path = attrs.get('label-field-path') or None
    if not attrs.get('data-field'):
        data_field_path = attrs.get('data-field-path') or None

    return domain_class, label_field, data_field, label_field_path, data_field_path


def _attach_chart_metadata(chart, component: Dict[str, Any]) -> None:
    """Helper to attach GrapesJS metadata to chart component for code generation fidelity."""
    if not chart:
        return

    attributes = component.get("attributes", {})
    if isinstance(attributes, dict):
        chart.component_id = attributes.get("id") or component.get("id")
    else:
        chart.component_id = component.get("id")

    chart.component_type = component.get("type")
    chart.tag_name = component.get("tagName")
    chart.css_classes = css_class_names(component)
    chart.custom_attributes = html_attributes(attributes)


def _title_without_text(raw_title: Any, name: str) -> str:
    """An emptied title is no title; without the setting the element is called by its name."""
    return '' if raw_title is not None else name.replace('_', ' ').title()


def parse_line_chart(view_comp: Dict[str, Any], class_model, domain_model) -> LineChart:
    """
    Parses a line chart component, resolving data binding from class_model and domain_model.

    Args:
        view_comp: Component dict from GrapesJS
        class_model: Class model for object resolution
        domain_model: Domain metamodel for object resolution

    Returns:
        LineChart instance
    """
    attrs = view_comp.get('attributes', {})

    raw_title = attrs.get('chart-title')
    title_value = raw_title.strip() if isinstance(raw_title, str) else None
    name_seed = raw_title if isinstance(raw_title, str) else 'LineChart'
    chart_title = sanitize_name(name_seed) if name_seed else sanitize_name('LineChart')
    if not chart_title:
        chart_title = 'LineChart'
    if not title_value:
        title_value = _title_without_text(raw_title, chart_title)

    primary_color = _chosen_color(attrs, 'chart-color')

    series_objs = _parse_series(view_comp, attrs, class_model, domain_model, color_role='line_color')

    line_chart = LineChart(
        name=chart_title,
        series=series_objs,
        line_width=_int_attr(attrs, 'line-width', 2),
        show_grid=parse_bool(attrs.get('show-grid'), True),
        show_legend=parse_bool(attrs.get('show-legend'), True),
        show_tooltip=parse_bool(attrs.get('show-tooltip'), True),
        curve_type=attrs.get('curve-type', 'monotone'),
        animate=parse_bool(attrs.get('animate'), True),
        legend_position=attrs.get('legend-position', 'top'),
        grid_color=attrs.get('grid-color', '#e0e0e0'),
        dot_size=_int_attr(attrs, 'dot-size', 5),
        title=title_value,
        primary_color=primary_color
    )
    _apply_chart_level_binding(line_chart, attrs, class_model, domain_model)
    _attach_chart_metadata(line_chart, view_comp)
    return line_chart


def parse_bar_chart(view_comp: Dict[str, Any], class_model, domain_model) -> BarChart:
    """
    Parses a bar chart component, resolving data binding from class_model and domain_model.

    Args:
        view_comp: Component dict from GrapesJS
        class_model: Class model for object resolution
        domain_model: Domain metamodel for object resolution

    Returns:
        BarChart instance
    """
    attrs = view_comp.get('attributes', {})

    raw_title = attrs.get('chart-title')
    title_value = raw_title.strip() if isinstance(raw_title, str) else None
    name_seed = raw_title if isinstance(raw_title, str) else 'BarChart'
    chart_title = sanitize_name(name_seed) if name_seed else sanitize_name('BarChart')
    if not chart_title:
        chart_title = 'BarChart'
    if not title_value:
        title_value = _title_without_text(raw_title, chart_title)

    primary_color = _chosen_color(attrs, 'chart-color')

    series_objs = _parse_series(view_comp, attrs, class_model, domain_model, color_role='bar_color')

    bar_chart = BarChart(
        name=chart_title,
        series=series_objs,
        bar_width=_int_attr(attrs, 'bar-width', 30),
        orientation=attrs.get('orientation', 'vertical'),
        show_grid=parse_bool(attrs.get('show-grid'), True),
        show_legend=parse_bool(attrs.get('show-legend'), True),
        show_tooltip=parse_bool(attrs.get('show-tooltip'), True),
        stacked=parse_bool(attrs.get('stacked'), False),
        animate=parse_bool(attrs.get('animate'), True),
        legend_position=attrs.get('legend-position', 'top'),
        grid_color=attrs.get('grid-color', '#e0e0e0'),
        bar_gap=_int_attr(attrs, 'bar-gap', 4),
        title=title_value,
        primary_color=primary_color
    )
    _apply_chart_level_binding(bar_chart, attrs, class_model, domain_model)
    _attach_chart_metadata(bar_chart, view_comp)
    return bar_chart


def parse_pie_chart(view_comp: Dict[str, Any], class_model, domain_model) -> PieChart:
    """
    Parses a pie chart component, resolving data binding from class_model and domain_model.

    Args:
        view_comp: Component dict from GrapesJS
        class_model: Class model for object resolution
        domain_model: Domain metamodel for object resolution

    Returns:
        PieChart instance
    """
    attrs = view_comp.get('attributes', {})

    raw_title = attrs.get('chart-title')
    title_value = raw_title.strip() if isinstance(raw_title, str) else None
    name_seed = raw_title if isinstance(raw_title, str) else 'PieChart'
    chart_title = sanitize_name(name_seed) if name_seed else sanitize_name('PieChart')
    if not chart_title:
        chart_title = 'PieChart'
    if not title_value:
        title_value = _title_without_text(raw_title, chart_title)

    primary_color = _chosen_color(attrs, 'chart-color')

    series_objs = _parse_series(view_comp, attrs, class_model, domain_model)

    show_legend = parse_bool(attrs.get('show-legend'), True)
    show_labels = parse_bool(attrs.get('show-labels'), True)

    legend_pos_map = {
        'top': Alignment.TOP,
        'right': Alignment.RIGHT,
        'bottom': Alignment.BOTTOM,
        'left': Alignment.LEFT
    }
    label_pos_map = {
        'inside': Alignment.INSIDE,
        'outside': Alignment.OUTSIDE
    }

    legend_position_str = attrs.get('legend-position', 'left')
    label_position_str = attrs.get('label-position', 'inside')

    legend_position = legend_pos_map.get(legend_position_str, Alignment.LEFT)
    label_position = label_pos_map.get(label_position_str, Alignment.INSIDE)

    pie_chart = PieChart(
        name=chart_title,
        series=series_objs,
        show_legend=show_legend,
        legend_position=legend_position,
        show_labels=show_labels,
        label_position=label_position,
        padding_angle=_int_attr(attrs, 'padding-angle', 0),
        inner_radius=_int_attr(attrs, 'inner-radius', 0),
        outer_radius=_int_attr(attrs, 'outer-radius', 80),
        start_angle=_int_attr(attrs, 'start-angle', 0),
        end_angle=_int_attr(attrs, 'end-angle', 360),
        title=title_value,
        primary_color=primary_color
    )
    _apply_chart_level_binding(pie_chart, attrs, class_model, domain_model)
    _attach_chart_metadata(pie_chart, view_comp)
    return pie_chart


def parse_radar_chart(view_comp: Dict[str, Any], class_model, domain_model) -> RadarChart:
    """
    Parses a radar chart component, resolving data binding from class_model and domain_model.

    Args:
        view_comp: Component dict from GrapesJS
        class_model: Class model for object resolution
        domain_model: Domain metamodel for object resolution

    Returns:
        RadarChart instance
    """
    attrs = view_comp.get('attributes', {})

    raw_title = attrs.get('chart-title')
    title_value = raw_title.strip() if isinstance(raw_title, str) else None
    name_seed = raw_title if isinstance(raw_title, str) else 'RadarChart'
    chart_title = sanitize_name(name_seed) if name_seed else sanitize_name('RadarChart')
    if not chart_title:
        chart_title = 'RadarChart'
    if not title_value:
        title_value = _title_without_text(raw_title, chart_title)

    primary_color = _chosen_color(attrs, 'chart-color')

    series_objs = _parse_series(view_comp, attrs, class_model, domain_model, color_role='line_color')

    radar_chart = RadarChart(
        name=chart_title,
        series=series_objs,
        show_grid=parse_bool(attrs.get('show-grid'), True),
        show_tooltip=parse_bool(attrs.get('show-tooltip'), True),
        show_radius_axis=parse_bool(attrs.get('show-radius-axis'), True),
        show_legend=parse_bool(attrs.get('show-legend'), True),
        legend_position=attrs.get('legend-position', 'top'),
        dot_size=_int_attr(attrs, 'dot-size', 3),
        grid_type=attrs.get('grid-type', 'polygon'),
        stroke_width=_int_attr(attrs, 'stroke-width', 2),
        title=title_value,
        primary_color=primary_color
    )
    _apply_chart_level_binding(radar_chart, attrs, class_model, domain_model)
    _attach_chart_metadata(radar_chart, view_comp)
    return radar_chart


def parse_radial_bar_chart(view_comp: Dict[str, Any], class_model, domain_model) -> RadialBarChart:
    """
    Parses a radial bar chart component, mapping features/values to label/data fields.

    Args:
        view_comp: Component dict from GrapesJS
        class_model: Class model for object resolution
        domain_model: Domain metamodel for object resolution

    Returns:
        RadialBarChart instance
    """
    attrs = view_comp.get('attributes', {})

    raw_title = attrs.get('chart-title')
    title_value = raw_title.strip() if isinstance(raw_title, str) else None
    name_seed = raw_title if isinstance(raw_title, str) else 'RadialBarChart'
    chart_title = sanitize_name(name_seed) if name_seed else sanitize_name('RadialBarChart')
    if not chart_title:
        chart_title = 'RadialBarChart'
    if not title_value:
        title_value = _title_without_text(raw_title, chart_title)

    primary_color = _chosen_color(attrs, 'chart-color')

    # Radial bar series name their fields ``features`` / ``values``.
    series_objs = _parse_series(view_comp, attrs, class_model, domain_model, color_role='bar_color',
                                field_aliases={'label-field': 'features', 'data-field': 'values'})

    radial_bar_chart = RadialBarChart(
        name=chart_title,
        series=series_objs,
        start_angle=_int_attr(attrs, 'start-angle', 0),
        end_angle=_int_attr(attrs, 'end-angle', 360),
        inner_radius=_int_attr(attrs, 'inner-radius', 30),
        outer_radius=_int_attr(attrs, 'outer-radius', 80),
        show_legend=parse_bool(attrs.get('show-legend'), True),
        legend_position=attrs.get('legend-position', 'top'),
        show_tooltip=parse_bool(attrs.get('show-tooltip'), True),
        title=title_value,
        primary_color=primary_color
    )
    _apply_chart_level_binding(radial_bar_chart, attrs, class_model, domain_model)
    _attach_chart_metadata(radial_bar_chart, view_comp)
    return radial_bar_chart


def _parse_table_columns(columns_json, domain_class, class_model, owner: str = "table") -> List[Column]:
    """
    Parse the columns data from table traits into Column objects.
    Handles both array (new format) and JSON string (legacy format).

    Args:
        columns_json: Array or JSON string containing column definitions
        domain_class: Domain class for resolving field references
        class_model: Class model for object resolution
        owner: What a warning calls the table

    Returns:
        List of Column objects (FieldColumn, LookupColumn, or ExpressionColumn)
    """
    if not columns_json:
        return []

    # Handle both array (new format) and string (legacy format)
    if isinstance(columns_json, list):
        columns_data = columns_json
    elif isinstance(columns_json, str):
        try:
            columns_data = json.loads(columns_json)
        except (json.JSONDecodeError, TypeError):
            return []
    else:
        return []

    if not isinstance(columns_data, list):
        return []

    columns_list = []

    for col_data in columns_data:
        if not isinstance(col_data, dict):
            continue

        column_type = str(col_data.get('columnType') or 'field').lower()
        label = col_data.get('label', '')
        value_format = parse_choice(col_data, 'format', COLUMN_FORMATS, 'auto')

        if column_type == 'field':
            # Parse FieldColumn
            # Remove leading '+ ' if present
            field_name = str(col_data.get('field') or '').lstrip('+ ').strip()

            field_attr = find_attribute(domain_class, class_model, col_data.get('fieldId'), field_name)
            if field_attr:
                columns_list.append(FieldColumn(label=label, field=field_attr, format=value_format))
            else:
                _warn_left_out(label or field_name, owner, domain_class, f"no attribute {field_name!r}")

        elif column_type == 'lookup':
            # Parse LookupColumn
            # GrapesJS stores the relationship path in 'field' for lookup columns
            lookup_path = col_data.get('path') or col_data.get('field') or col_data.get('lookupEntity')
            lookup_field_name = col_data.get('lookupField', '')

            column = None
            if domain_class and lookup_path:
                # Find the relationship end (path) - including inherited associations
                ends = record_ends(domain_class)
                path_end = next((end for end in ends if end.name == lookup_path), None)
                if path_end is None:
                    # For an end without a role the editor writes the target class
                    # name in 'field'; lookupEntity (the target class id) picks the end.
                    entity = col_data.get('lookupEntity')
                    target = get_element_by_id(class_model, entity)
                    target_name = target.get('name') if target else (entity or lookup_path)
                    matches = sorted(
                        (end for end in ends if getattr(end.type, 'name', None) == target_name),
                        key=lambda end: end.name,
                    )
                    # Of several, the end the column's label names ("Origin", "Destination airport")
                    named = [end for end in matches if _names_end(label, end.name)]
                    if len(named) == 1:
                        matches = named
                    if matches:
                        path_end = matches[0]
                    if len(matches) > 1:
                        logger.warning(
                            "Lookup column %r names the class %s, which %s reaches through %d associations: "
                            "using %r. Name the association end in the column's label or 'path' to choose another.",
                            label or lookup_path, target_name, domain_class.name, len(matches), path_end.name,
                        )

                if path_end and path_end.type:
                    target_class = path_end.type
                    lookup_field_attr = find_attribute(
                        target_class, class_model, col_data.get('lookupFieldId'), lookup_field_name)

                    # If no lookup field specified, the attribute that labels a record
                    if not lookup_field_attr:
                        lookup_field_attr = display_attribute(sort_by_timestamp(target_class.all_attributes()))

                    if lookup_field_attr:
                        column = LookupColumn(
                            label=label,
                            path=path_end,
                            field=lookup_field_attr,
                            format=value_format,
                        )
                        columns_list.append(column)
            if column is None:
                _warn_left_out(label or lookup_path, owner, domain_class, f"no association to {lookup_path!r}")

        elif column_type == 'expression':
            # Parse ExpressionColumn
            expression = str(col_data.get('expression') or '')
            if not expression:
                _warn_left_out(label, owner, domain_class, "it has no formula")
            else:
                attributes = {attr.name for attr in domain_class.all_attributes()} if domain_class else set()
                unknown = sorted(set(re.findall(r"[^\W\d]\w*", expression)) - attributes)
                if unknown:
                    logger.warning("The formula of the column %r uses %s, which %s does not have: the column stays "
                                   "empty.", label, ", ".join(map(repr, unknown)), getattr(domain_class, "name", None))
                column = ExpressionColumn(label=label, expression=expression, format=value_format)
                columns_list.append(column)

        else:
            _warn_left_out(label or column_type, owner, domain_class, f"no kind of column is called {column_type!r}")

    return columns_list


def _warn_left_out(label: str, owner: str, domain_class, reason: str) -> None:
    """Log a column of the table ``owner`` that names nothing; a table without a class is reported itself."""
    if domain_class is not None:
        logger.warning("The column %r of %s is left out: %s (class %s)", label, owner, reason, domain_class.name)


def _names_end(label: str, end_name: str) -> bool:
    """Whether a column label names an association end: the end's name is the
    label or one of its words, case and separators aside."""
    words = re.findall(r"[a-z0-9]+", (label or "").lower())
    end_key = re.sub(r"[^a-z0-9]", "", end_name.lower())
    return bool(end_key) and (end_key == "".join(words) or end_key in words)


def parse_sort(attrs: Dict[str, Any], domain_class, class_model) -> Dict[str, Any]:
    """The ``sort_field`` and ``sort_direction`` of a component listing the records of ``domain_class``."""
    return {
        "sort_field": find_attribute(domain_class, class_model, attrs.get('sort-field')),
        "sort_direction": parse_choice(attrs, 'sort-direction', SORT_DIRECTIONS, 'asc'),
    }


def parse_table(view_comp: Dict[str, Any], class_model, domain_model) -> Table:
    """
    Parses a table component, resolving data binding, columns, and presentation options.
    """
    attrs = view_comp.get('attributes') or {}

    owner = f"table {attrs.get('chart-title') or attrs.get('id')!r}"
    data_binding = _build_data_binding(attrs, class_model, domain_model, owner=owner, reads_endpoint=False)
    domain_class = data_binding.domain_concept if data_binding else None

    raw_title = attrs.get('chart-title')
    title_value = raw_title.strip() if isinstance(raw_title, str) else None
    name_seed = raw_title if isinstance(raw_title, str) else 'Table'
    chart_title = sanitize_name(name_seed) if name_seed else sanitize_name('Table')
    if not chart_title:
        chart_title = 'Table'
    if not title_value:
        title_value = _title_without_text(raw_title, chart_title)

    primary_color = attrs.get('chart-color')
    if not isinstance(primary_color, str) or not primary_color.strip():
        primary_color = None

    def _bool_attr(key: str, default: bool) -> bool:
        return parse_bool(attrs.get(key), default)

    # Parse columns from the JSON trait
    columns_json = attrs.get('columns', '')
    columns_list = _parse_table_columns(columns_json, domain_class, class_model, owner)

    table = Table(
        name=chart_title,
        show_header=_bool_attr('show-header', True),
        striped_rows=_bool_attr('striped-rows', False),
        show_pagination=_bool_attr('show-pagination', True),
        rows_per_page=_int_attr(attrs, 'rows-per-page', 5),
        title=title_value,
        primary_color=primary_color,
        columns=columns_list,
        action_buttons=_bool_attr('action-buttons', False),
        searchable=_bool_attr('searchable', True),
        **parse_sort(attrs, domain_class, class_model),
    )

    table.data_binding = data_binding
    _attach_chart_metadata(table, view_comp)
    return table

def apply_chart_colors(element, attributes: Dict[str, Any]) -> None:
    """
    Apply chart-specific color styling based on chart type.

    Args:
        element: Chart ViewComponent instance
        attributes: Component attributes dict
    """

    color_value = None
    if isinstance(attributes, dict):
        color_value = attributes.get("chart-color") or attributes.get("color")
        if not isinstance(element, Table):
            color_value = _chosen_color(attributes, "chart-color") or _chosen_color(attributes, "color")
    if not color_value:
        return

    element.styling = ensure_styling_parts(
        element.styling or Styling(size=Size(), position=Position(), color=Color())
    )

    if isinstance(element, LineChart):
        element.styling.color.line_color = color_value
    elif isinstance(element, BarChart):
        element.styling.color.bar_color = color_value
    elif isinstance(element, PieChart):
        element.styling.color.color_palette = color_value
    elif isinstance(element, RadarChart):
        element.styling.color.line_color = color_value
    elif isinstance(element, RadialBarChart):
        element.styling.color.bar_color = color_value
    elif isinstance(element, Table):
        element.styling.color.primary_color = color_value


def parse_metric_card(view_comp: Dict[str, Any], class_model, domain_model) -> MetricCard:
    """
    Parse a metric card component from JSON to BUML MetricCard.

    Args:
        view_comp: Component dictionary from GrapesJS JSON
        class_model: Class diagram model
        domain_model: Domain model containing classes

    Returns:
        MetricCard instance with data binding
    """
    attrs = view_comp.get("attributes", {})

    # Parse basic metric card properties
    metric_title = attrs.get('metric-title', 'Metric Title')
    format_value = attrs.get('format', 'number')
    value_color = attrs.get('value-color', '#2c3e50')
    value_size = _int_attr(attrs, 'value-size', 32)
    show_trend = parse_bool(attrs.get('show-trend'), True)
    positive_color = attrs.get('positive-color', '#27ae60')
    negative_color = attrs.get('negative-color', '#e74c3c')

    data_binding = _build_data_binding(attrs, class_model, domain_model, owner=f"metric card {metric_title!r}")
    if data_binding is not None:
        data_binding.name = sanitize_name(f"{metric_title}_binding")

    # Create metric card
    metric_card = MetricCard(
        name=sanitize_name(metric_title) or "MetricCard",
        metric_title=metric_title,
        format=format_value,
        value_color=value_color,
        value_size=value_size,
        show_trend=show_trend,
        positive_color=positive_color,
        negative_color=negative_color,
        title=None,
        primary_color=value_color
    )

    metric_card.data_binding = data_binding
    _attach_chart_metadata(metric_card, view_comp)

    return metric_card


def _parse_map_layer(layer_entry: Dict[str, Any], class_model, domain_model) -> MapLayer:
    """Parse a single layer dict (from the editor's layer-manager trait) into a MapLayer.

    Args:
        layer_entry: Dict with keys ``name``, ``type``, ``dataSource``,
            ``latitudeField``, ``longitudeField``, ``labelField``,
            ``weightField``, ``geojsonField``, ``valueField``.
        class_model: Class diagram model for element-by-ID lookups.
        domain_model: Domain model containing structural classes.

    Returns:
        :class:`~besser.BUML.metamodel.gui.dashboard.MapLayer` instance.
    """
    layer_name = sanitize_name(layer_entry.get("name", "layer")) or "layer"

    # --- layer type ---
    _type_map = {t.value: t for t in MapLayerType}
    raw_type = layer_entry.get("type", "")
    layer_type = _type_map.get(raw_type)  # None → auto-detect via effective_layer_type()

    # --- resolve domain class from dataSource (UUID from editor, or name from BUML→JSON) ---
    data_source_el = get_element_by_id(class_model, layer_entry.get("dataSource", ""))
    if data_source_el:
        data_source_name = data_source_el.get("name")
    else:
        # Fallback: value may already be a class name (written by _apply_map_attributes)
        data_source_name = layer_entry.get("dataSource") or None
    domain_class = domain_model.get_class_by_name(data_source_name) if data_source_name else None

    data_binding = None
    if domain_class:
        binding_name = sanitize_name(f"{layer_name}_binding")
        data_binding = DataBinding(name=binding_name, domain_concept=domain_class)

    def _layer_field(key: str):
        return find_attribute(domain_class, class_model, layer_entry.get(key))

    return MapLayer(
        name=layer_name,
        label=layer_entry["name"] if layer_entry.get("name", layer_name) not in ("", None, layer_name) else None,
        layer_type=layer_type,
        latitude_field=_layer_field("latitudeField"),
        longitude_field=_layer_field("longitudeField"),
        label_field=_layer_field("labelField"),
        weight_field=_layer_field("weightField"),
        geojson_field=_layer_field("geojsonField"),
        value_field=_layer_field("valueField"),
        data_binding=data_binding,
    )


def parse_map(view_comp: Dict[str, Any], class_model, domain_model) -> Map:
    """Parse a map component from GrapesJS JSON into a BUML Map instance.

    Reads static positioning attributes (``map-title``, ``map-latitude``,
    ``map-longitude``, ``map-zoom``) from the component's ``attributes`` dict.
    Parses the ``map-layers`` JSON string (emitted by the editor's layer-manager
    trait) into a list of :class:`~besser.BUML.metamodel.gui.dashboard.MapLayer`
    objects — one per element in the array. Each layer resolves its own domain
    class, :class:`~besser.BUML.metamodel.gui.binding.DataBinding`, and field
    :class:`~besser.BUML.metamodel.structural.Property` references.

    Args:
        view_comp: Component dictionary from GrapesJS JSON.
        class_model: Class diagram model for element-by-ID lookups.
        domain_model: Domain model containing structural classes.

    Returns:
        :class:`~besser.BUML.metamodel.gui.dashboard.Map` instance.
    """
    attrs = view_comp.get("attributes", {})

    # --- static map properties ---
    title = attrs.get("map-title", "Location Map")
    center_latitude = _float_attr(attrs, "map-latitude", 0.0)
    center_longitude = _float_attr(attrs, "map-longitude", 0.0)
    zoom = _int_attr(attrs, "map-zoom", 10)
    fit_to_data = attrs.get("fit-to-data")

    # --- layers (emitted as a JSON string by the layer-manager trait) ---
    layers: List[MapLayer] = []
    raw_layers = attrs.get("map-layers")
    if raw_layers:
        try:
            layer_entries = json.loads(raw_layers) if isinstance(raw_layers, str) else raw_layers
            if isinstance(layer_entries, list):
                for entry in layer_entries:
                    if not isinstance(entry, dict):
                        continue
                    layers.append(_parse_map_layer(entry, class_model, domain_model))
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Could not parse map-layers JSON: %s", exc)

    # --- build the Map ---
    map_name = sanitize_name(title) or "Map"
    map_component = Map(
        name=map_name,
        title=title,
        center_latitude=center_latitude,
        center_longitude=center_longitude,
        zoom=zoom,
        fit_to_data=None if fit_to_data in (None, "") else parse_bool(fit_to_data, True),
        layers=layers,
    )

    _attach_chart_metadata(map_component, view_comp)
    return map_component


def parse_agent_component(view_comp: Dict[str, Any], class_model, domain_model) -> AgentComponent:
    """
    Parse an agent component from JSON to BUML AgentComponent.

    Args:
        view_comp: Component dictionary from GrapesJS JSON
        class_model: Class diagram model (not used for agent, but kept for consistency)
        domain_model: Domain model (not used for agent, but kept for consistency)

    Returns:
        AgentComponent instance
    """
    attrs = view_comp.get("attributes", {})

    # Parse agent component properties
    agent_name = attrs.get('agent-name', '')
    agent_title = attrs.get('agent-title', DEFAULT_AGENT_TITLE)


    # Create agent component
    agent_component = AgentComponent(
        name=sanitize_name(agent_title or 'AgentComponent'),
        agent_name=agent_name,
        agent_title=agent_title,
        description=f"Agent component for {agent_name or 'agent'}",
    )

    _attach_chart_metadata(agent_component, view_comp)

    return agent_component


def parse_login_component(view_comp: Dict[str, Any]) -> LoginComponent:
    """Parse a ``login`` component: ``data-providers`` (a comma list, or a JSON one), ``data-password`` and
    ``data-title``."""
    attrs = view_comp.get("attributes", {})
    # A JSON list, also as a text, is a comma list between brackets and quotes
    named = [name.strip(" []\"'").lower() for name in str(attrs.get("data-providers") or "").split(",")]
    named = [name for name in named if name]
    unknown = [name for name in named if name not in LOGIN_PROVIDERS]
    if unknown:
        logger.warning("The login component offers no sign-in with %s: only %s can be chosen.",
                       ", ".join(unknown), " and ".join(LOGIN_PROVIDERS))
    login = LoginComponent(
        name="Login",
        providers=[name for name in named if name in LOGIN_PROVIDERS],
        password=parse_bool(attrs.get("data-password"), True),
        title=attrs.get("data-title"),
    )
    _attach_chart_metadata(login, view_comp)
    return login
