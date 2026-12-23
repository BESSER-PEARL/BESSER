"""A bound component's filter compares strings as strings.

`Date.parse` accepts many ordinary strings (a name such as "Phase 1" parses to a
date), so a filter `name == 'Phase 1'` also matched a record named "Step 1".
Only ISO 8601 dates and date-times, which the backend emits, are compared as dates.
"""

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
