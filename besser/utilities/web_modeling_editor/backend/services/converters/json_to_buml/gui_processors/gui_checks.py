"""Warnings about components that do nothing in the app, because a setting is empty or names something that is gone."""

import logging
from typing import Iterable, Optional

from besser.BUML.metamodel.gui import (
    AgentComponent, Button, ButtonActionType, Chart, DataList, Map, MapLayerType, MetricCard, RecordCollection, Screen, ViewComponent, ViewContainer,
)

logger = logging.getLogger(__name__)

_LATITUDE_NAMES = {"latitude", "lat"}
_LONGITUDE_NAMES = {"longitude", "lng", "lon"}


def warn_unconnected_components(screens: Iterable[Screen]) -> None:
    """Log what each component of the screens lacks to show or do something."""
    for screen in screens:
        _check(screen, screen.view_elements)


def _check(screen: Screen, elements: Iterable[ViewComponent]) -> None:
    for element in elements:
        problem = _problem(element)
        if problem:
            name = getattr(element, "title", None) or getattr(element, "metric_title", None) \
                or getattr(element, "label", None) or element.name
            logger.warning("Page %r: %s %r %s", screen.description or screen.name, type(element).__name__, name, problem)
        if isinstance(element, ViewContainer):
            _check(screen, element.view_elements)


def _problem(element: ViewComponent) -> Optional[str]:
    no_records = "shows no records: it is not connected to a class of the class diagram"
    if isinstance(element, Chart):
        bindings = [element.data_binding, *(series.data_binding for series in element.series or [])]
        return None if any(bindings) else no_records
    if isinstance(element, DataList):
        return None if element.list_sources or element.data_binding else no_records
    if isinstance(element, (MetricCard, RecordCollection)):
        return None if element.data_binding else no_records
    if isinstance(element, Map):
        layers = [layer.name for layer in element.layers or [] if not _has_position(layer)]
        return f"has layers without a position field: {', '.join(layers)}" if layers else None
    if isinstance(element, AgentComponent):
        return None if element.agent_name else "has no agent"
    if isinstance(element, Button) and element.actionType == ButtonActionType.RunMethod and element.method_btn is None:
        return "runs no method: none is chosen, or it was deleted from the class diagram"
    return None


def _has_position(layer) -> bool:
    binding = layer.data_binding
    if binding is None or binding.domain_concept is None:
        return False
    names = {attribute.name.lower() for attribute in binding.domain_concept.all_attributes()}
    if layer.effective_layer_type() in (MapLayerType.geojson, MapLayerType.choropleth):
        return layer.geojson_field is not None or "geometry" in names
    return bool((layer.latitude_field or names & _LATITUDE_NAMES) and (layer.longitude_field or names & _LONGITUDE_NAMES))
