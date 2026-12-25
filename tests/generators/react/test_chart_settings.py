"""What reaches a generated chart, metric card or map from the editor, and back again."""
import ast
import json
import os
import re

import pytest

from besser.BUML.metamodel.gui import GUIModel
from besser.BUML.metamodel.gui.binding import DataBinding
from besser.BUML.metamodel.gui.dashboard import Map
from besser.BUML.metamodel.project import Project
from besser.BUML.metamodel.structural import Class, Metadata
from besser.utilities.buml_code_builder.project_builder import project_to_code
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram, process_gui_diagram
from besser.utilities.web_modeling_editor.backend.services.converters.buml_to_json.project_converter import project_to_json

CLASSES = {
    "Place": [("latitude", "float"), ("longitude", "float"), ("opened", "date")],
    "Shop": [("name", "str"), ("staff", "int")],
    "Order": [("reference", "str"), ("placed_at", "datetime"), ("total", "float")],
    "Customer": [("full_name", "str"), ("birth_date", "date")],
    "Address": [("street", "str")],
}
ASSOCIATIONS = [
    ("buys", ("Order", "orders", "0..*"), ("Customer", "customer", "1")),
    ("bills", ("Order", "billed", "0..*"), ("Address", "billing", "1")),
    ("ships", ("Order", "shipped", "0..*"), ("Address", "shipping", "1")),
    ("sells", ("Order", "sales", "0..*"), ("Shop", None, "1")),
]


def chart(kind="bar-chart", *series, **attributes):
    series = [{"name": f"Series {index + 1}", "color": "#111111", "data-source": "cls-Order", **one}
              for index, one in enumerate(series)]
    return {"type": kind, "attributes": {"id": "chart", "chart-title": "Orders", "series": json.dumps(series), **attributes}}


@pytest.fixture
def app(build_app):
    """Build an app from class diagram JSON in which Shop inherits from Place."""
    def build(*components):
        built = build_app(CLASSES, {"Home": list(components)}, ASSOCIATIONS)
        built.class_json["edges"].append(
            {"id": "gen", "type": "ClassInheritance", "source": "cls-Shop", "target": "cls-Place", "data": {"points": []}})
        domain = process_class_diagram({"title": "Domain", "model": built.class_json})
        from besser.generators.react import ReactGenerator
        built.gui_model = process_gui_diagram(built.gui_json, built.class_json, domain)
        built.domain = domain
        ReactGenerator(model=domain, gui_model=built.gui_model, output_dir=os.path.dirname(built.src)).generate()
        return built
    return build


def prop(app, name, tag="ChartBlock"):
    """A JSON property of the first ``tag`` of the page."""
    page = app.page("Home")
    page = page[page.index(f"<{tag}"):]
    start = page.index(f"{name}={{") + len(name) + 2
    return json.JSONDecoder().raw_decode(page[start:].lstrip())[0]


def exported(app, tmp_path):
    """The components of the page after a trip through Python code."""
    path = os.path.join(str(tmp_path), "project.py")
    project_to_code(Project(name="p", models=[app.domain, app.gui_model], metadata=Metadata(description="d")), path)
    with open(path, encoding="utf-8") as handle:
        code = handle.read()
    ast.parse(code)
    project = project_to_json(code)["diagrams"]
    entry = project["GUINoCodeDiagram"]
    gui = (entry[0] if isinstance(entry, list) else entry)["model"]
    entry = project["ClassDiagram"]
    classes = (entry[0] if isinstance(entry, list) else entry)["model"]
    again = process_gui_diagram(gui, classes, process_class_diagram({"title": "Domain", "model": classes}))
    return gui["pages"][0]["frames"][0]["component"]["components"], again


def only_element(gui_model: GUIModel):
    (module,) = gui_model.modules
    (screen,) = module.screens
    (element,) = screen.view_elements
    return element


@pytest.mark.parametrize("label, path, kind", [
    ("attr-Order-placed_at", "placed_at", "datetime"),
    ("customer.attr-Customer-birth_date", "customer.birth_date", "date"),
    ("customer.birth_date", "customer.birth_date", "date"),
    # An end without a role is called like its class.
    ("Shop.attr-Shop-name", "shop.name", "str"),
    # A relation alone shows what a table shows of it. It was the name of the class, which no record has.
    ("cls-Customer", "customer.full_name", "str"),
    ("customer", "customer.full_name", "str"),
])
def test_a_label_field_leads_to_a_value(app, label, path, kind):
    (series,) = prop(app(chart("bar-chart", {"label-field": label})), "series")
    assert (series["labelField"], series["labelType"]) == (path, kind)


def test_a_relation_that_could_be_several_is_not_guessed(app, caplog):
    (series,) = prop(app(chart("bar-chart", {"label-field": "cls-Address"})), "series")
    assert series.get("labelField") in (None, "Address")
    assert "reaches Address through several associations" in caplog.text


def test_a_relation_as_value_counts_the_records(app):
    built = app({"type": "metric-card", "attributes": {"id": "m", "data-source": "cls-Order", "data-field": "cls-Customer"}})
    assert "data_field" not in prop(built, "dataBinding", "MetricCardBlock")


def test_series_with_the_same_name_keep_their_own_values(app):
    same = {"name": "Series 1"}
    series = prop(app(chart("bar-chart", same, same, {"name": "name"})), "series")
    assert [one["name"] for one in series] == ["Series_1", "Series_1_2", "name_2"]
    assert [one["label"] for one in series] == ["Series 1", "Series 1", "name"]


def test_the_chosen_palette_reaches_the_app(app, tmp_path):
    old = {"data": [{"name": "A", "value": 1, "color": "#aa0000"}, {"name": "B", "value": 2, "color": "#00bb00"}]}
    built = app(chart("pie-chart", {**old, "color": "#aa0000"}))
    assert prop(built, "series")[0]["palette"] == ["#aa0000", "#00bb00"]
    (component,), _ = exported(built, tmp_path)
    (series,) = json.loads(component["attributes"]["series"])
    assert series["palette"] == ["#aa0000", "#00bb00"]

    chosen = app(chart("pie-chart", {**old, "palette": ["#123456", "#abcdef"]}))
    assert prop(chosen, "series")[0]["palette"] == ["#123456", "#abcdef"]
    assert "palette" not in prop(app(chart("pie-chart", {})), "series")[0]


def test_the_period_dates_are_grouped_by_survives_a_trip_through_python(app, tmp_path):
    built = app(chart("line-chart", {"label-field": "attr-Order-placed_at", "group-by": "month"}))
    assert prop(built, "series")[0]["groupBy"] == "month"
    (component,), again = exported(built, tmp_path)
    assert json.loads(component["attributes"]["series"])[0]["group-by"] == "month"
    assert only_element(again).series[0].data_binding.group_by == "month"

    without = app(chart("line-chart", {"label-field": "attr-Order-placed_at"}))
    (component,), _ = exported(without, tmp_path)
    assert "group-by" not in json.loads(component["attributes"]["series"])[0]


def test_an_unknown_period_is_refused_in_python_and_ignored_in_the_editor(app):
    with pytest.raises(ValueError, match="group_by must be one of day, week, month, year"):
        DataBinding(domain_concept=Class(name="A"), group_by="century")
    assert "groupBy" not in prop(app(chart("bar-chart", {"group-by": "century"})), "series")[0]


def test_a_period_is_left_out_for_a_label_that_is_no_date(app, caplog):
    built = app(chart("line-chart", {"label-field": "attr-Order-reference", "group-by": "month"},
                      {"label-field": "customer.birth_date", "group-by": "year"}))

    assert [one.get("groupBy") for one in prop(built, "series")] == [None, "year"]
    assert "reference is no date" in caplog.text


def map_component(**attributes):
    layers = [{"name": "Shops", "type": "points", "dataSource": "cls-Shop", "latitudeField": "attr-Place-latitude",
               "longitudeField": "attr-Place-longitude", "labelField": "attr-Shop-name"}]
    return {"type": "map", "attributes": {"id": "map", "map-title": "Shops", "map-latitude": "49.6116",
                                          "map-longitude": "6.1319", "map-zoom": "12",
                                          "map-layers": json.dumps(layers), **attributes}}


def test_a_map_layer_uses_inherited_attributes(app, tmp_path):
    built = app(map_component())
    (layer,) = prop(built, "layers", "MapBlock")
    assert (layer["latitudeField"], layer["longitudeField"]) == ("latitude", "longitude")
    (component,), again = exported(built, tmp_path)
    assert json.loads(component["attributes"]["map-layers"])[0]["latitudeField"] == "latitude"
    assert only_element(again).layers[0].latitude_field.name == "latitude"


def test_a_map_opens_on_its_data_unless_a_view_was_chosen(app, tmp_path):
    def fits(**attributes):
        return prop(app(map_component(**attributes)), "mapConfig", "MapBlock")["fitToData"]

    assert fits() is True
    assert fits(**{"map-zoom": "5"}) is False
    assert fits(**{"map-zoom": "5", "fit-to-data": True}) is True
    assert fits(**{"fit-to-data": False}) is False
    assert Map("m").effective_fit_to_data() and not Map("m", zoom=3).effective_fit_to_data()

    (component,), again = exported(app(map_component(**{"fit-to-data": False})), tmp_path)
    assert component["attributes"]["fit-to-data"] is False
    assert only_element(again).fit_to_data is False
    (component,), again = exported(app(map_component()), tmp_path)
    assert "fit-to-data" not in component["attributes"] and only_element(again).fit_to_data is None


def test_amounts_are_in_the_currency_of_the_app(app, run_ts):
    """A metric card wrote "$13" for an average of 12.75 euros."""
    built = app({"type": "metric-card", "attributes": {"id": "m", "data-source": "cls-Order", "format": "currency"}})
    built.gui_model.currency = "EUR"
    from besser.generators.react import ReactGenerator
    ReactGenerator(model=built.domain, gui_model=built.gui_model, output_dir=os.path.dirname(built.src)).generate()
    card = built.file("components", "charts", "MetricCardComponent.tsx")
    assert 'export const APP_CURRENCY = "EUR";' in built.file("components", "runtime", "currency.ts")
    source = 'const APP_CURRENCY = "EUR";\n' + card[card.index("const formatValue"):
                                                 card.index("export const MetricCardComponent")].replace("undefined", '"en"')
    values = [[12.75, "currency"], [13, "currency"], [13.755, "number"], [1200, "number"], [90, "time"]]
    assert run_ts(f"{source}\nconst values: any[] = {json.dumps(values)};\n"
                  "console.log(JSON.stringify(values.map(([value, format]) => formatValue(value, format))));") == [
        "€12.75", "€13.00", "13.76", "1,200", "1h 30m"]


def test_a_pie_and_a_radial_chart_draw_what_chart_rows_returns(app):
    """A pie read "value", which its rows never had, and drew nothing; a radial chart put its labels on the
    value axis, so its bars had no length, in a container of no height."""
    built = app(chart("pie-chart", {"label-field": "attr-Order-reference"}))
    pie = built.file("components", "charts", "PieChartComponent.tsx")
    radial = built.file("components", "charts", "RadialBarChartComponent.tsx")
    assert "const dataKey = series[0].name;" in pie and "dataKey={dataKey}" in pie and 'nameKey="name"' in pie
    assert "console.log" not in pie
    assert 'PolarAngleAxis({ type: "number"' in radial and "height={HEIGHT}" in radial


def test_charts_and_cards_take_the_colours_of_the_theme(app):
    """On a dark theme the cards stayed white and a chart's legend, axes and tooltip could not be read."""
    card = {"type": "metric-card", "attributes": {"id": "card", "data-source": "cls-Order", "value-color": "#2c3e50"}}
    built = app(chart(), card)
    # The colours every chart and card had before are the ones nobody chose.
    assert "gridColor" not in prop(built, "chart")
    assert "valueColor" not in prop(built, "metric", "MetricCardBlock")
    for name in ("Bar", "Line", "Pie", "Radar", "RadialBar"):
        source = built.file("components", "charts", f"{name}ChartComponent.tsx")
        assert "#374151" not in source and "<Tooltip />" not in source, name
    colours = built.file("components", "charts", "chartTheme.ts")
    for role in ("text", "muted", "border", "surface"):
        assert f"var(--ds-{role}, var(--bsr-{role}, #" in colours
    card_source = built.file("components", "charts", "MetricCardComponent.tsx")
    assert 'background: "var(--ds-surface, var(--bsr-surface, white))"' in card_source
    assert '"var(--ds-text, var(--bsr-text, #2c3e50))"' in card_source


def test_a_chosen_colour_is_stronger_than_the_theme(app):
    card = {"type": "metric-card", "attributes": {"id": "card", "data-source": "cls-Order", "value-color": "#aa0000"}}
    built = app(chart(**{"grid-color": "#00aa00"}), card)
    assert prop(built, "chart")["gridColor"] == "#00aa00"
    assert prop(built, "metric", "MetricCardBlock")["valueColor"] == "#aa0000"


def test_a_line_joins_the_known_averages_over_empty_periods(app):
    """A period without records has no average, which cut the line into loose dots."""
    assert "connectNulls" in app(chart("line-chart")).file("components", "charts", "LineChartComponent.tsx")


def test_the_legend_of_a_map_stays_readable_on_a_dark_page(app):
    source = app(map_component()).file("components", "runtime", "MapBlock.tsx")
    assert '"background:var(--bsr-surface,white);color:var(--bsr-text,#333);' in source  # it would inherit the light text of the theme


def test_a_chart_without_data_takes_only_the_room_of_its_message(app):
    """It kept the 400 px of a drawing below one line of text; the height of the design stays for the others."""
    block = app(chart("bar-chart", {})).file("components", "runtime", "ChartBlock.tsx")

    (style,) = re.findall(r"style=\{\{\n(.*?)\}\}", block, re.S)
    assert style.index('minHeight: "400px"') < style.index("...styles") < style.index(
        '...(!bound.length && { height: "auto", minHeight: 0 })')


def test_the_value_axis_of_a_chart_of_whole_numbers_has_no_half_steps(app, run_ts, ts_modules):
    """A chart of 2 bikes showed 0, 0.5, 1, 1.5 and 2 bikes."""
    built = app(*(chart(kind, {"aggregation": "count"}, id=kind) for kind in ("bar-chart", "line-chart", "radar-chart")))
    rows = [{"name": "City 1.5", "count": 2, "price": 10}, {"name": "Cargo", "count": 1, "price": 12.5}, {"name": "New"}]
    assert run_ts(ts_modules(built, "components/charts/chartTheme.ts")
                  + f"\nconst rows = {json.dumps(rows)};\nconsole.log(JSON.stringify("
                  '[["count"], ["price"], ["count", "price"]].map((names) => hasFractions(rows, names))));') == [False, True, True]

    for kind, axes in (("Bar", 2), ("Line", 1), ("Radar", 1)):  # lying bars have their values on the other axis
        source = built.file("components", "charts", f"{kind}ChartComponent.tsx")
        values = [axis for axis in re.findall(r"<(?:X|Y|PolarRadius)Axis [^\n]*/>", source) if "compactNumber" in axis]
        assert len(values) == axes and all("allowDecimals={decimals}" in axis for axis in values), kind


def test_a_page_without_a_chart_does_not_load_the_chart_library(build_app):
    """It is half of the app's code, and every page loaded it."""
    app = build_app(CLASSES, {"Dashboard": []})
    folder = os.path.join(app.src, "components")
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            with open(path, encoding="utf-8") as handle:
                source = handle.read()
            charts = re.findall(r'^import .*from "(?:\.\./|\./)?(?:charts/)?(\w+ChartComponent)"', source, re.M)
            assert not charts, path
            if '"recharts"' in source:
                assert name.endswith("ChartComponent.tsx"), path
    block = app.file("components", "runtime", "ChartBlock.tsx")
    assert len(re.findall(r'onDemand\(\(\) => import\("\.\./charts/(\w+)"\)\.then\(\(file\) => file\.\1\)\)', block)) == 5
    assert "<Suspense fallback={messageInPlace(LOADING_TEXT)}>" in block
