"""The two-layer map of the map and GUI metamodel pages: store markers over coloured cantons."""

from besser.BUML.metamodel.structural import (
    Class, Property, DomainModel, FloatType, StringType,
)
from besser.BUML.metamodel.gui import GUIModel, Module, Screen, DataBinding
from besser.BUML.metamodel.gui.dashboard import Map, MapLayer, MapLayerType

# ── Domain model ────────────────────────────────────────────────────────────

# Table 1: Store locations — point markers
lat       = Property(name="latitude",   type=FloatType)
lng       = Property(name="longitude",  type=FloatType)
store_name = Property(name="name",      type=StringType)
store = Class(name="Store", attributes={lat, lng, store_name})

# Table 2: Canton polygons — choropleth
geometry   = Property(name="geometry",   type=StringType)  # GeoJSON string
population = Property(name="population", type=FloatType)
canton_name = Property(name="name",      type=StringType)
canton = Class(name="Canton", attributes={geometry, population, canton_name})

domain = DomainModel(name="LuxembourgMap", types={store, canton})

# ── Layers ───────────────────────────────────────────────────────────────────

store_layer = MapLayer(
    name="stores",
    layer_type=MapLayerType.points,
    data_binding=DataBinding(name="store_binding", domain_concept=store),
    latitude_field=lat,
    longitude_field=lng,
    label_field=store_name,
)

canton_layer = MapLayer(
    name="cantons",
    layer_type=MapLayerType.choropleth,
    data_binding=DataBinding(name="canton_binding", domain_concept=canton),
    geojson_field=geometry,
    value_field=population,
    label_field=canton_name,
)

# ── Map component ────────────────────────────────────────────────────────────

lux_map = Map(
    name="LuxMap",
    title="Luxembourg — Stores & Cantons",
    center_latitude=49.8153,
    center_longitude=6.1296,
    zoom=9,
    layers=[store_layer, canton_layer],
)

# ── GUI model ────────────────────────────────────────────────────────────────

screen = Screen(name="MapScreen", description="", view_elements={lux_map},
                is_main_page=True)
module = Module(name="AppModule", screens={screen})
gui = GUIModel(name="LuxApp", package="com.example.lux",
               versionCode="1", versionName="1.0", modules={module}, description="")
