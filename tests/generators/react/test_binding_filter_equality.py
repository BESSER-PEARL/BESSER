"""A bound component's filter compares strings as strings.

`Date.parse` accepts many ordinary strings (a name such as "Phase 1" parses to a
date), so a filter `name == 'Phase 1'` also matched a record named "Step 1".
Only ISO 8601 dates and date-times, which the backend emits, are compared as dates.
"""
import json
import re

CLASSES = {"Task": [("name", "str"), ("due", "date")]}
PAGES = {"Tasks": [
    {"type": "metric-card", "attributes": {"data-source": "cls-Task", "aggregation": "count"}},
]}


def test_filters_compare_dates_only_for_iso_strings(build_app):
    source = build_app(CLASSES, PAGES).file("components", "runtime", "bindingData.ts")

    assert "const ISO_DATE_PATTERN = " in source
    # No comparison parses an arbitrary string as a date.
    assert source.count("Date.parse(") == 1


def test_a_name_is_not_read_as_a_date(build_app, run_ts, ts_modules):
    source = ts_modules(build_app(CLASSES, PAGES), "components/runtime/bindingData.ts")
    assert run_ts(
        f'const API_BASE_URL = ""; const apiUrl = (path: string, query?: any) => path;\n{source}\n'
        'const rows = [{ name: "Phase 1" }, { name: "Step 1" }];\n'
        "console.log(JSON.stringify(applyFilter(rows, parseFilterExpression(\"name == 'Phase 1'\"))));\n"
    ) == [{"name": "Phase 1"}]


SHOP = {"Task": [("title", "str"), ("hours", "int"), ("urgent", "bool"), ("due", "date"), ("password", "str")],
        "Slot": [("day", "date")]}


def _card(cls, condition):
    return {"type": "metric-card", "attributes": {
        "id": condition, "data-source": f"cls-{cls}", "aggregation": "count", "filter": condition}}


def test_a_filter_goes_to_the_search_route_only_where_that_takes_it(build_app, run_ts, ts_modules):
    """A chart or number said "Could not load data" for a class without a search route (Slot has only a date) and for a
    value that is none of the attribute ("open" for the literal OPEN)."""
    app = build_app(SHOP, {"Home": [
        _card("Task", "hours == 3"), _card("Slot", "day == '2026-01-05'"),
        {"type": "bar-chart", "attributes": {"id": "chart", "series": [
            {"name": "S", "data-source": "cls-Task", "label-field": "title", "filter": "hours == 3"}]}}]})
    page = app.page("Home")
    fields = {"title": "str", "hours": "int", "urgent": "bool"}
    found = {key: [json.JSONDecoder().raw_decode(page[at.end():])[0] for at in re.finditer(f'"{key}": ', page)]
             for key in ("search_fields", "searchFields")}
    assert found == {"search_fields": [fields], "searchFields": [fields]}

    source = ts_modules(app, "components/runtime/bindingData.ts", "components/runtime/loadRows.ts")
    source = "const currentDataVersion = () => 0;\n" + source
    filters = {
        "title == 'Ship'": '/task/search/{"title":"Ship"}', "title == 12": '/task/search/{"title":"12"}',
        "hours == 3": '/task/search/{"hours":"3"}', "hours == 'three'": "/task/{}", "hours == 3.5": "/task/{}",
        "hours == 99999999999999999999": "/task/{}",
        "urgent == true": '/task/search/{"urgent":"true"}', "urgent == 'maybe'": "/task/{}",
        "due == '2026-01-05'": "/task/{}", "state == 'open'": "/task/{}", "hours == 3 and state == 'open'": "/task/{}",
        "hours > 3": "/task/{}",
    }
    assert run_ts(
        'const API_BASE_URL = ""; const apiUrl = (path: string, query?: any) => path;\n'
        "const sent: string[] = [];\n"
        "const apiRequest = async <R>(method: string, path: string, { query }: { query?: any } = {}): Promise<R> => {\n"
        '  sent.push(path + JSON.stringify(query ?? {}));\n  return [{ state: "OPEN" }, { state: "DONE" }] as any;\n};\n'
        + source + f"\nconst filters = {json.dumps(list(filters))}; const searchFields = {json.dumps(fields)};\n" + """
for (const filter of filters) await loadRows({ endpoint: "/task/", filter, searchFields });
const rows = await loadRows({ endpoint: "/task/", filter: "state == 'open'", searchFields });
await loadRows({ endpoint: "/slot/", filter: "day == '2026-01-05'" });
console.log(JSON.stringify([rows, sent]));
""", name="snippet.mts") == [[{"state": "OPEN"}], [*filters.values(), "/task/{}", "/slot/{}"]]
