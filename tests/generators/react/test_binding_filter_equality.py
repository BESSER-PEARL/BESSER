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


def test_a_filter_the_search_route_refuses_is_applied_to_all_records(build_app, run_ts, ts_modules):
    """A chart or number said "Could not load data" for a class without a search route (only dates and enumerations)
    and for a value written unlike the model ("open" for OPEN)."""
    source = ts_modules(build_app(CLASSES, PAGES), "components/runtime/bindingData.ts", "components/runtime/loadRows.ts")
    assert run_ts(
        'const API_BASE_URL = ""; const apiUrl = (path: string, query?: any) => path;\n'
        "class ApiError extends Error { status: number; constructor(status: number) { super(); this.status = status; } }\n"
        "let refusal = 0; let sent: string[] = [];\n"
        "const apiRequest = async <R>(method: string, path: string, { query }: { query?: any } = {}): Promise<R> => {\n"
        "  sent.push(path + JSON.stringify(query ?? {}));\n"
        '  if (refusal && path.endsWith("/search/")) throw new ApiError(refusal);\n'
        '  return [{ state: "OPEN" }, { state: "DONE" }] as any;\n'
        "};\n" + source + """
const results: any[] = [];
for (refusal of [0, 404, 422, 500]) {
  sent = [];
  const rows = await loadRows({ endpoint: "/task/", filter: "state == 'open'" }).catch((error) => error.status);
  results.push([rows, sent]);
}
console.log(JSON.stringify(results));
""", name="snippet.mts") == [
        [[{"state": "OPEN"}], ['/task/search/{"state":"open"}']],
        [[{"state": "OPEN"}], ['/task/search/{"state":"open"}', "/task/{}"]],
        [[{"state": "OPEN"}], ['/task/search/{"state":"open"}', "/task/{}"]],
        [500, ['/task/search/{"state":"open"}']],
    ]
