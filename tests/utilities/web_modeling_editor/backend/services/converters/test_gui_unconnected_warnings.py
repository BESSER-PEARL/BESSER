"""The warnings for components of a page that are not connected to anything: the user sees only these."""

import logging

from besser.BUML.metamodel.gui import (
    Button, ButtonActionType, ButtonType, DataBinding, Screen, ViewContainer,
)
from besser.BUML.metamodel.gui.dashboard import BarChart, Map, MapLayer, MetricCard, Series
from besser.BUML.metamodel.structural import Class, FloatType, Property
from besser.utilities.web_modeling_editor.backend.services.converters.json_to_buml.gui_processors.gui_checks import (
    warn_unconnected_components,
)


def _warnings(caplog, *elements):
    screen = Screen(name="Shop", description="Shop", x_dpi="x", y_dpi="y", screen_size="Small",
                    view_elements=set(elements))
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        warn_unconnected_components([screen])
    return sorted(record.getMessage() for record in caplog.records)


def _binding(*attributes):
    store = Class(name="Store", attributes={Property(name=name, type=FloatType) for name in attributes})
    return DataBinding(name="stores", domain_concept=store)


def test_a_component_without_records_is_reported_also_inside_a_container(caplog):
    card = MetricCard(name="total", metric_title="Total")
    box = ViewContainer(name="box", description="", view_elements={card})

    assert _warnings(caplog, box) == [
        "Page 'Shop': MetricCard 'Total' shows no records: it is not connected to a class of the class diagram"]


def test_a_chart_whose_series_have_the_records_is_not_reported(caplog):
    series = Series(name="sales", label="Sales", data_binding=_binding("price"), styling=None)

    assert _warnings(caplog, BarChart(name="bars", title="Sales", series=[series])) == []
    assert len(_warnings(caplog, BarChart(name="empty", title="Empty"))) == 1


def test_a_button_that_runs_a_method_needs_one(caplog):
    button = Button(name="run", description="", label="Restock", buttonType=ButtonType.FloatingActionButton,
                    actionType=ButtonActionType.RunMethod)

    assert _warnings(caplog, button) == [
        "Page 'Shop': Button 'Restock' runs no method: none is chosen, or it was deleted from the class diagram"]


def test_a_map_layer_needs_a_latitude_and_a_longitude(caplog):
    def layer(name, *attributes):
        return MapLayer(name=name, data_binding=_binding(*attributes))

    found = _warnings(caplog, Map(name="map", title="Stores", layers=[
        layer("both", "lat", "lng"), layer("north", "latitude"), layer("east", "longitude")]))

    assert found == ["Page 'Shop': Map 'Stores' has layers without a position field: north, east"]
