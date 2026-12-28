"""A key figure and a chart on a record page are about the records of the open record: the total of this
order's lines, the lines of this order per product. Both showed all records, whatever their settings said."""
import json

from besser.generators.react import ReactGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import process_class_diagram

CLASSES = {"Order": [("number", "str")], "Line": [("product", "str"), ("amount", "float")]}
LINES = [("lines", ("Order", "order", "1"), ("Line", "lines", "0..*"))]


def _component(component_type, component_id, **attributes):
    return {"type": component_type,
            "attributes": {"id": component_id, **{key.replace("_", "-"): value for key, value in attributes.items()}}}


def _series(**keys):
    return json.dumps([{"name": "Amount", "data-source": "cls-Line", "label-field": "product",
                        "data-field": "amount", **keys}])


def _order_page(build_app, **chart_settings):
    return build_app(CLASSES, {
        "Orders": [_component("metric-card", "all", data_source="cls-Line", data_field="amount", aggregation="sum"),
                   _component("bar-chart", "all-chart", series=_series())],
        "Order": {"record_class": "cls-Order", "components": [
            _component("metric-card", "total", data_source="cls-Line", data_field="amount", aggregation="sum",
                       context_end="lines"),
            _component("bar-chart", "per-product", series=_series(), context_end="lines", **chart_settings),
        ]},
    }, LINES)


def _nodes(app):
    domain = process_class_diagram({"title": "Domain", "model": app.class_json})
    context = ReactGenerator(model=domain, gui_model=app.gui_model)._build_generation_context()
    return {node["id"]: node for page in json.loads(context["components_json"])["pages"] for node in page["components"]}


def test_the_figure_and_the_series_of_a_record_page_know_the_open_record(build_app):
    nodes = _nodes(_order_page(build_app))
    related = {"list": "/order/{order_id}/lines/", "end": "order", "key": "id"}

    assert nodes["total"]["data_binding"]["context"] == related
    (series,) = nodes["per-product"]["series"]
    assert (series["context"], series["rowKeyFields"]) == (related, ["id"])


def test_a_figure_and_a_chart_about_all_records_get_nothing_new(build_app):
    nodes = _nodes(_order_page(build_app))

    assert "context" not in nodes["all"]["data_binding"]
    assert not {"context", "rowKeyFields"} & set(nodes["all-chart"]["series"][0])


def test_only_the_records_of_the_open_record_are_loaded(build_app, run_ts, ts_modules):
    """The rows a key figure adds up: those the route of the open order lists, then the card's own condition."""
    source = ts_modules(_order_page(build_app), "components/runtime/bindingData.ts",
                        "components/runtime/useRecords.ts", "components/runtime/loadRows.ts")
    rows = [{"id": 1, "amount": 5, "order_id": 7}, {"id": 2, "amount": 20, "order_id": 7},
            {"id": 3, "amount": 100, "order_id": 8}]
    context = {"list": "/order/{order_id}/lines/", "end": "order", "key": "id"}
    answers = run_ts(
        'const API_BASE_URL = ""; const apiUrl = (path: string) => path; const asked: string[] = [];\n'
        "const currentDataVersion = () => 0;\n"
        f"const ROWS: any[] = {json.dumps(rows)};\n"
        "const apiRequest = async <T,>(_method: string, path: string): Promise<T> => {\n"
        "  asked.push(path);\n"
        '  const order = /^\\/order\\/(\\d+)\\/lines\\/$/.exec(path);\n'
        "  return (order ? ROWS.filter((row) => String(row.order_id) === order[1]) : ROWS) as T;\n"
        "};\n"
        f"{source}\n"
        f"const request = {{ endpoint: '/line/', context: {json.dumps(context)}, keyFields: ['id'] }};\n"
        "const ids = async (extra: object) => (await loadRows({ ...request, ...extra })).map((row: any) => row.id);\n"
        "(async () => console.log(JSON.stringify({\n"
        "  open: await ids({ recordKey: '7' }), filtered: await ids({ recordKey: '7', filter: 'amount > 10' }),\n"
        "  other: await ids({ recordKey: '8' }), unknown: await ids({}),\n"
        "  all: (await loadRows({ endpoint: '/line/' })).map((row: any) => row.id), asked,\n"
        "})))();\n")

    assert answers["open"] == [1, 2]
    assert answers["filtered"] == [2]
    assert answers["other"] == [3]
    # Until the page knows its record there is nothing to count: not every record
    assert answers["unknown"] == []
    assert answers["all"] == [1, 2, 3]
    assert "/order/7/lines/" in answers["asked"]


def test_the_blocks_wait_for_the_open_record(build_app):
    """Both blocks read the key of the open record and load again once it is known."""
    app = _order_page(build_app)

    for block in ("MetricCardBlock.tsx", "ChartBlock.tsx"):
        source = app.file("components", "runtime", block)
        assert "useOpenRecordKey(context?.key)" in source and "recordKey," in source, block


def test_the_blocks_show_nothing_on_the_page_of_a_record_that_does_not_exist(build_app):
    """As the tables of the page: the page says once that there is no such record, not each of its parts
    that it could not load."""
    app = _order_page(build_app)

    assert 'status === "missing" || status === "several"' in app.file("components", "runtime", "useRecords.ts")
    for block in ("MetricCardBlock.tsx", "ChartBlock.tsx"):
        source = app.file("components", "runtime", block)
        assert "const gone = useRecordGone(context);" in source and "if (gone) return null;" in source, block


def test_the_figure_of_the_last_record_does_not_stay_on_the_page_of_the_next(build_app):
    """A link from one record to another keeps the blocks: the figure and the chart of the last record stayed
    while the next one loaded, and beside "Could not load" when that failed."""
    app = _order_page(build_app)

    card = app.file("components", "runtime", "MetricCardBlock.tsx")
    assert "useEffect(() => {\n    setValue(null);\n    setFailed(false);\n  }, [recordKey]);" in card
    chart = app.file("components", "runtime", "ChartBlock.tsx")
    assert "useEffect(() => {\n    setRecords({});\n    setFailed(false);\n  }, [recordKey]);" in chart
    # Cleared before the records of the next one are asked for
    for source, load in ((card, "loadRows({"), (chart, "Promise.all(bound.map")):
        assert source.index("}, [recordKey]);") < source.index(load)
