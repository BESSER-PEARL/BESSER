"""A chart, map or metric card whose title is emptied has none in the app; one never titled goes by its name."""
import pytest

CLASSES = {"Order": [("reference", "str"), ("total", "float")]}
CHARTS = ["bar-chart", "line-chart", "pie-chart", "radar-chart", "radial-bar-chart"]


@pytest.mark.parametrize("kind, key, block, made_up", [
    *((kind, "chart-title", "ChartBlock", kind.replace("-", "").title()) for kind in CHARTS),
    ("map", "map-title", "MapBlock", "Location Map"), ("metric-card", "metric-title", "MetricCardBlock", "Metric Title"),
])
def test_an_emptied_title_is_no_title(build_app, jsx, kind, key, block, made_up):
    def shown(**title):
        app = build_app(CLASSES, {"Home": [{"type": kind, "attributes": {"id": "x", "data-source": "cls-Order", **title}}]})
        return jsx(app.page("Home"), block)

    assert "itle" not in shown(**{key: ""})
    assert "Orders" in shown(**{key: "Orders"})
    assert made_up in shown()


def test_the_card_makes_up_no_title(build_app):
    card = {"type": "metric-card", "attributes": {"id": "x", "metric-title": "", "data-source": "cls-Order"}}
    component = build_app(CLASSES, {"Home": [card]}).file("components", "charts", "MetricCardComponent.tsx")
    assert "Metric Title" not in component and "{metricTitle && (" in component
