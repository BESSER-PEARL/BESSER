import pytest

from besser.BUML.metamodel.structural import *
from besser.BUML.metamodel.gui import *
from besser.BUML.metamodel.gui.dashboard import Map, MapLayer, MapLayerType, WorldMap, LocationMap


def test_named_element():
    named_element: NamedElement = NamedElement(name="element1")
    assert named_element.name == "element1"

# Test: Do not have two modules with the same name in an application.
def test_unique_module_names():
    module1: Module = Module(name="module1", screens=[])
    module2: Module = Module(name="module2", screens=[])
    my_app: GUIModel = GUIModel(name="application1", package="", versionCode="", versionName="",
                                description="", screenCompatibility=False, modules=[module1, module2])
    with pytest.raises(ValueError) as excinfo:
        # Try to create a module with the same name as module1
        module_duplicate: Module = Module(name="module1", screens=[])
        my_app.modules = {module1, module2, module_duplicate}
    assert "An app cannot have two modules with the same name" in str(excinfo.value)

# Test: Do not have two screens with the same name in an application.
def test_unique_screen_names():
    screen1: Screen = Screen(name="screen1", description="", x_dpi="", y_dpi="",
                             screen_size="Small", view_elements={})
    screen2: Screen = Screen(name="screen2", description="", x_dpi="", y_dpi="",
                             screen_size="Small", view_elements={})
    module1: Module = Module(name="module1", screens={screen1, screen2})
    my_app: GUIModel = GUIModel(name="application1", package="", versionCode="",
                                versionName="", description="", screenCompatibility=False,
                                modules={module1})
    with pytest.raises(ValueError) as excinfo:
        # Try to create a screen with the same name as screen1
        screen_duplicate: Screen = Screen(name="screen1", description="", x_dpi="", y_dpi="",
                                          screen_size="Small", view_elements={})
        module1.screens = {screen1, screen2, screen_duplicate}
    assert "A module cannot have two screens with the same name" in str(excinfo.value)

# Test: Do not have two items with the same name in a list.
def test_unique_item_names():
    item1: DataSourceElement = DataSourceElement(name="item1", dataSourceClass="", fields={})
    item2: DataSourceElement = DataSourceElement(name="item2", dataSourceClass="", fields={})
    list1: DataList = DataList(name="list1", description="", list_sources={item1, item2})
    with pytest.raises(ValueError) as excinfo:
        # Try to create a item with the same name as item1
        item_duplicate: DataSourceElement = DataSourceElement(name="item1", dataSourceClass="", fields={})
        list1.list_sources={item1, item2, item_duplicate}
    assert "A list cannot have two items with the same name" in str(excinfo.value)

def test_a_screen_refuses_two_elements_of_one_name():
    buttons = {Button(name="save", description="", label=label, buttonType=ButtonType.FloatingActionButton,
                      actionType=ButtonActionType.Add) for label in ("Save", "Keep")}
    with pytest.raises(ValueError, match="A screen cannot have two elements with the same name"):
        Screen(name="screen1", description="", x_dpi="", y_dpi="", screen_size="Small", view_elements=buttons)


def _button(target_url):
    return Button(name="help", description="", label="Help", buttonType=ButtonType.FloatingActionButton,
                  actionType=ButtonActionType.Navigate, target_url=target_url)


@pytest.mark.parametrize("address", ["https://example.org", "HTTP://example.org", "mailto:ann@example.org"])
def test_a_button_opens_a_web_or_a_mail_address(address):
    assert _button(address).target_url == address


@pytest.mark.parametrize("address", ["javascript:alert(1)", "data:text/html,x", "tel:123", "example.org", "/help"])
def test_a_button_refuses_any_other_address(address):
    with pytest.raises(ValueError, match="A button opens an https:, http: or mailto: address"):
        _button(address)


# ---------------------------------------------------------------------------
# Map component metamodel tests
# ---------------------------------------------------------------------------

def test_map_basic_construction():
    """Map can be constructed with center/zoom; layers defaults to empty list."""
    m = Map(name="StoreMap", title="Store Locations", center_latitude=48.8566,
            center_longitude=2.3522, zoom=13)
    assert m.name == "StoreMap"
    assert m.title == "Store Locations"
    assert m.center_latitude == 48.8566
    assert m.center_longitude == 2.3522
    assert m.zoom == 13
    assert m.layers == []  # new API: Map holds a list of MapLayer objects


def test_map_with_data_binding_and_geo_fields():
    """Map accepts a list of MapLayer objects with DataBinding + Property field refs."""
    lat_prop = Property(name="latitude", type=FloatType)
    lng_prop = Property(name="longitude", type=FloatType)
    label_prop = Property(name="store_name", type=StringType)
    location_class = Class(name="Location", attributes={lat_prop, lng_prop, label_prop})

    binding = DataBinding(name="location_binding", domain_concept=location_class)
    layer = MapLayer(
        name="stores",
        layer_type=MapLayerType.points,
        data_binding=binding,
        latitude_field=lat_prop,
        longitude_field=lng_prop,
        label_field=label_prop,
    )
    m = Map(name="LocationMap", center_latitude=0.0, center_longitude=0.0,
            zoom=5, layers=[layer])
    assert len(m.layers) == 1
    lyr = m.layers[0]
    assert lyr.latitude_field is lat_prop
    assert lyr.longitude_field is lng_prop
    assert lyr.label_field is label_prop
    assert lyr.data_binding is binding
    assert lyr.data_binding.domain_concept is location_class


def test_map_geo_field_type_validation():
    """MapLayer field setters raise TypeError for non-Property values."""
    layer = MapLayer(name="TestLayer")
    with pytest.raises(TypeError):
        layer.latitude_field = "not_a_property"


def test_map_geo_longitude_type_validation():
    """MapLayer.longitude_field setter raises TypeError for non-Property values."""
    layer = MapLayer(name="TestLayer")
    with pytest.raises(TypeError):
        layer.longitude_field = 42


def test_map_geo_label_field_type_validation():
    """MapLayer.label_field setter raises TypeError for non-Property values."""
    layer = MapLayer(name="TestLayer")
    with pytest.raises(TypeError):
        layer.label_field = object()


def test_world_map_inherits_map():
    """WorldMap is a Map subclass and forwards kwargs."""
    wm = WorldMap(name="World")
    assert isinstance(wm, Map)
    assert wm.name == "World"


def test_location_map_inherits_map():
    """LocationMap is a Map subclass and forwards kwargs."""
    lm = LocationMap(name="CityMap", center_latitude=51.5, center_longitude=-0.1, zoom=11)
    assert isinstance(lm, Map)
    assert lm.zoom == 11


def test_a_metric_card_given_only_a_title_shows_it():
    """Before: it showed "Metric Title"."""
    from besser.BUML.metamodel.gui.dashboard import MetricCard

    assert MetricCard("total", title="Total value").metric_title == "Total value"
    assert MetricCard("total", metric_title="Value", title="Box").metric_title == "Value"
    assert MetricCard("total", metric_title="", title="Box").metric_title == ""  # no title shown
    assert MetricCard("total").metric_title == "Metric Title"
