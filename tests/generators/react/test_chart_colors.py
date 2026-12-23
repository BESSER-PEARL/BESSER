"""The colours, legend and series names of the generated charts.

A pie of ten genres repeated its palette of three, every chart kept the blue, green or purple the editor stored
on it whatever the theme, and a chart of one series had a legend that said "Series 1".
"""
import json
import os

import pytest

from besser.generators.react.serialization import _NEW_SERIES_COLORS
from tests.generators.react.test_chart_settings import app, chart, exported, prop  # noqa: F401 (app is a fixture)

COLORS = ("components/charts/chartColors.ts",)
DATA = tuple(f"components/runtime/{name}.ts" for name in ("aggregate", "humanize", "chartData"))
THEMES = [("#2563eb", "#ffffff"), ("#1f6b47", "#ffffff"), ("#7c3aed", "#ffffff"), ("#a8432a", "#fffdfa"), ("#7cb0ff", "#1a2333")]


def test_the_cases_the_editor_has_too(build_app, run_ts, ts_modules):
    """The canvas (gui/__tests__/chart_color_cases.json) gives a chart the same colours as the app."""
    with open(os.path.join(os.path.dirname(__file__), "chart_color_cases.json"), encoding="utf-8") as handle:
        cases = json.load(handle)
    source = ts_modules(build_app({"Order": [("reference", "str")]}, {"Home": []}), *COLORS)
    drawn = run_ts(f"{source}\nconst cases: any[] = {json.dumps(cases)};\n"
                   "console.log(JSON.stringify(cases.map((one) => chartColors(one.count, one.chosen, one.theme))));")
    assert drawn == [case["colors"] for case in cases]


def test_the_entries_of_a_legend_can_be_told_apart(build_app, run_ts, ts_modules):
    """``difference`` is 1 where all people tell two colours apart easily, 0.5 is still another colour."""
    source = ts_modules(build_app({"Order": [("reference", "str")]}, {"Home": []}), *COLORS)
    worst = run_ts(f"""{source}
const worst = (colors: string[]) => Math.min(...colors.flatMap((one, i) => colors.slice(0, i).map((other) => difference(one, other))));
const around = (colors: string[]) => Math.min(...colors.map((one, i) => difference(one, colors[(i + 1) % colors.length])));
const themes = {json.dumps(THEMES)}.map(([primary, surface]) => ({{ primary, surface }}));
console.log(JSON.stringify(themes.flatMap((theme) => [[], ["#006400", "#f59e0b", "#1e3a5f"]].map((chosen) => [
  worst(chartColors(5, chosen, theme)), worst(chartColors(10, chosen, theme)), around(chartColors(10, chosen, theme)),
  worst(chartColors(24, [], theme)),
]))));""")
    for five, ten, neighbours, many in worst:
        assert five >= 1 and ten >= 0.6 and neighbours >= 0.8 and many > 0.1


@pytest.mark.parametrize("kind", ["bar-chart", "line-chart", "pie-chart", "radar-chart", "radial-bar-chart"])
def test_a_colour_nobody_chose_is_left_to_the_theme(app, kind):  # noqa: F811
    for color in _NEW_SERIES_COLORS:
        built = app(chart(kind, {"color": color}))
        assert "color" not in prop(built, "series")[0], color
        assert "color={" not in built.page("Home") and 'color="' not in built.page("Home"), color
    assert prop(app(chart(kind, {"color": "#aa0055"})), "series")[0]["color"] == "#aa0055"


def test_only_a_chosen_palette_is_kept_and_not_repeated(app):  # noqa: F811
    first = [{"name": name, "value": 1, "color": color} for name, color in
             zip("ABCDE", ["#00C49F", "#0088FE", "#FFBB28", "#FF8042", "#A569BD"])]
    assert "palette" not in prop(app(chart("pie-chart", {"color": "#00C49F", "data": first})), "series")[0]
    built = app(chart("pie-chart", {"palette": ["#006400", "#f59e0b", "#1e3a5f"]}))
    assert prop(built, "series")[0]["palette"] == ["#006400", "#f59e0b", "#1e3a5f"]
    for name in ("Pie", "RadialBar"):
        assert "% colors.length" not in built.file("components", "charts", f"{name}ChartComponent.tsx")


def test_a_palette_without_a_colour_survives_a_trip_through_python(app, tmp_path):  # noqa: F811
    palette = ["#006400", "#f59e0b", "#1e3a5f"]
    built = app(chart("pie-chart", {"palette": palette, "color": None}))
    assert prop(built, "series")[0]["palette"] == palette
    (component,), _ = exported(built, tmp_path)
    (series,) = json.loads(component["attributes"]["series"])
    assert series["palette"] == palette and series.get("color") is None


def test_one_series_without_a_name_is_called_after_its_numbers(app, run_ts, ts_modules):  # noqa: F811
    built = app(chart())
    source = ts_modules(built, *DATA)
    series = [{"name": "Series_1", "label": "Series 1"}, {"name": "Series_2", "label": "Series 2", "dataField": "customer.birth_year"},
              {"name": "Orders", "label": "Orders"}, {"name": "Series_A", "label": "Series A"}]
    assert run_ts(f"{source}\nconst series: any[] = {json.dumps(series)};\n"
                  "console.log(JSON.stringify(series.map((one) => (isUnnamed(one) ? contentName(one) : null))));") == [
        "Number of records", "Birth year", None, None]
    block = built.file("components", "runtime", "ChartBlock.tsx")
    assert "bound.length === 1 && isUnnamed(bound[0])" in block and "showLegend: false" in block


def test_a_long_amount_stays_on_one_line(app):  # noqa: F811
    """"$1,880.00" was broken before its cents in the narrow card of a phone."""
    card = app({"type": "metric-card", "attributes": {"id": "m", "data-source": "cls-Order"}}).file(
        "components", "charts", "MetricCardComponent.tsx")
    assert "cqi)" in card and 'whiteSpace: "nowrap"' in card and "break-word" not in card
