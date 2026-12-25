"""A table opens with the first records of a long list and loads the others when something needs them.

It loaded every record, with all that is related to it, to show the first five: 50,000 customers were read, sent and
kept for one page of them. And a reload that failed took the table away with the form that was open in it.
"""
import json
import re

import pytest

CLASSES = {"Task": [("title", "str")]}
RECORDS = 1500


def _table(**attributes):
    return {"type": "table", "attributes": {"id": "tasks", "data-source": "cls-Task", **attributes}}


# The hooks and the API that useRecords.ts imports: `render()` runs the hook until nothing changes any more
_HOST = """
let counts = true, down = false;
const requests: string[] = [];
const all = Array.from({ length: RECORDS }, (_, index) => ({ id: index + 1 }));
const apiRequest = async <T>(_method: string, path: string, { query = {} as any } = {}): Promise<T> => {
  requests.push(path + (query.limit ? `?${query.limit}` : ""));
  if (down) throw new Error("no answer");
  if (path.endsWith("/count/")) {
    if (!counts) throw new Error("404");
    return { count: all.length } as T;
  }
  return all.slice(0, query.limit ?? all.length) as T;
};
const extractRows = (data: any) => data;
const useParams = () => ({});
const useRecord = (): any => ({ status: "none", record: null });
let version = 0;
const useDataVersion = () => version;
type OpenRecord = any; type KeptValue = any; const keptPayload: any = null;
const cells: any[] = []; let cell = 0; let changed = false;
const useState = <T>(start: T): [T, (next: any) => void] => {
  const at = cell++;
  if (!(at in cells)) cells[at] = start;
  return [cells[at], (next) => { cells[at] = typeof next === "function" ? next(cells[at]) : next; changed = true; }];
};
let effects: (() => void)[] = [];
const useEffect = (run: () => any, deps: any[]) => {
  const at = cell++;
  const before = cells[at];
  if (before && deps.every((dep, index) => Object.is(dep, before.deps[index]))) return;
  effects.push(() => { before?.stop?.(); cells[at] = { deps, stop: run() }; });
};
console.error = () => {};
const render = async (inParts = true) => {
  let result: any;
  do {
    changed = false; cell = 0; effects = [];
    result = useRecords({ endpoint: "/task/" }, false, inParts);
    effects.forEach((run) => run());
    await new Promise((done) => setTimeout(done, 5));
  } while (changed);
  return result;
};
const seen = (result: any) => [result.rows?.length ?? null, result.part?.total ?? null, result.failed];
"""


@pytest.fixture
def records(build_app, run_ts, ts_modules):
    source = ts_modules(build_app(CLASSES, {"Tasks": [_table()]}), "components/runtime/useRecords.ts")

    def run(script, count=RECORDS):
        return run_ts(_HOST.replace("RECORDS", str(count)) + source.replace("export ", "") + script)

    return run


def test_a_long_list_loads_its_first_records_then_more_then_all(records):
    steps, requests = records("""
(async () => {
  const first = await render(); first.part.more();
  const second = await render(); second.part.more();
  const third = await render();
  console.log(JSON.stringify([[first, second, third].map(seen), requests]));
})();""")
    assert steps == [[200, RECORDS, False], [1000, RECORDS, False], [RECORDS, None, False]]
    assert requests == ["/task/?200", "/task/count/", "/task/?1000", "/task/count/", "/task/"]


def test_what_needs_every_record_loads_them_at_once(records):
    assert records("""
(async () => {
  (await render()).part.all();
  console.log(JSON.stringify([seen(await render()), requests.length]));
})();""") == [[RECORDS, None, False], 3]


@pytest.mark.parametrize("count", [0, 30, 200])
def test_a_short_list_is_complete_at_once(records, count):
    assert records("(async () => console.log(JSON.stringify(seen(await render()))))();", count) == [count, None, False]


def test_a_backend_that_does_not_count_sends_the_whole_list(records):
    assert records("""counts = false;
(async () => console.log(JSON.stringify(seen(await render()))))();""") == [RECORDS, None, False]


def test_a_reload_that_fails_keeps_the_records(records):
    loaded, failed, back = records("""
(async () => {
  const loaded = seen(await render());
  down = true; version = 1;
  const failed = await render();
  down = false; failed.retry();
  console.log(JSON.stringify([loaded, seen(failed), seen(await render())]));
})();""")
    assert loaded == back == [200, RECORDS, False]
    assert failed == [200, RECORDS, True]


def test_the_table_stays_with_its_form_when_a_reload_fails(build_app):
    block = build_app(CLASSES, {"Tasks": [_table()]}).file("components", "runtime", "TableBlock.tsx")
    assert "  if (!rows) {" in block
    assert block.index("{failed && <DataMessage text={FAILED_TEXT} onRetry={retry} />}") < block.index("<TableComponent\n")


@pytest.mark.parametrize("binding, options, in_parts", [
    ({}, {}, True),
    ({"filter": "title=a"}, {}, False),
    ({"filter_expression": "title=a"}, {}, False),
    ({"context": {"end": "project"}}, {}, False),
    ({"endpoint": "/reports/late/"}, {}, False),
    ({}, {"sortField": "title"}, False),
    ({}, {"initialFilters": {"title": "a"}}, False),
    ({}, {"showPagination": False}, False),
])
def test_only_a_plain_list_starts_with_a_part(build_app, run_ts, binding, options, in_parts):
    """A filter, a relation or a start order has to see every record."""
    block = build_app(CLASSES, {"Tasks": [_table()]}).file("components", "runtime", "TableBlock.tsx")
    condition = re.search(r"  const inParts = .*?;\n", block, re.DOTALL).group(0)
    binding = {"entity": "Task", "endpoint": "/task/", **binding}
    assert run_ts(f"const dataBinding: any = {json.dumps(binding)}; const options: any = {json.dumps(options)};\n"
                  f"const entity = dataBinding.entity;\n{condition}console.log(JSON.stringify(inParts));") is in_parts


@pytest.mark.parametrize("state, asks", [
    ("", None),
    ("searchText = 'a';", "all"),
    ("chosenOrder = { key: 'title' };", "all"),
    ("columnFilters = { title: 'a' };", "all"),
    ("columnFilters = { title: '' };", None),
    ("csvAsked = true;", "all"),
    ("saved = { loaded: true, rowKey: '1400' };", "all"),
    ("saved = { loaded: true, rowKey: '7' };", None),
    ("currentPage = 19;", None),
    ("currentPage = 20;", "more"),
    ("currentPage = 20; part = undefined;", None),
])
def test_the_table_asks_for_the_records_it_needs(build_app, run_ts, state, asks):
    table = build_app(CLASSES, {"Tasks": [_table()]}).file("components", "table", "TableComponent.tsx")
    begin = table.index("  const needsAll = ")
    decision = table[begin:table.index("\n  }, [needsAll", begin)]
    assert run_ts("""
let searchText = "", chosenOrder: any = null, columnFilters: any = {}, csvAsked = false, saved: any = null, currentPage = 1;
let asked: string | null = null;
let part: any = { total: 1500, more: () => { asked = "more"; }, all: () => { asked = "all"; } };
const pageSize = 10, totalPages = 150, rowIdentity = ["id"];
const normalizedRows = Array.from({ length: 200 }, (_, index) => ({ id: index + 1 }));
const getRowKey = (row: any, _keys: any) => String(row.id);
const useEffect = (run: () => void) => run();
""" + state + "\n" + decision + "\n});\nconsole.log(JSON.stringify(asked));") == asks


def test_a_record_page_loads_only_the_records_it_shows(build_app, run_ts):
    """The page of one customer loaded all customers, and all orders to show the five of this one."""
    app = build_app(CLASSES, {"Tasks": [_table()]})
    source = app.file("components", "runtime", "useRecords.ts")
    parts = [source[source.index(start):source.index("\n};\n", source.index(start)) + 4].replace("export ", "")
             for start in ("export const contextPath = ", "const MOST_IDS = ", "const loadRecords = ")]
    script = """
type RecordContext = any;
const extractRows = (data: any) => data;
const requests: any[] = [];
let related = 2;
const row = (id: number) => ({ id, project_id: id < 3 ? 7 : 8 });
const apiRequest = async <T>(_method: string, path: string, { query = {} as any } = {}): Promise<T> => {
  requests.push([path, query.ids ?? null]);
  if (path !== "/task/") return Array.from({ length: related }, (_, index) => row(index + 1)) as T;
  return [1, 2, 3, 4].map(row).filter(({ id }) => !old && query.ids ? query.ids.includes(id) : true) as T;
};
let old = false;
""" + "\n".join(parts) + """
const load = async (context: any, keyFields = ["id"]) => {
  requests.length = 0;
  const rows = await loadRecords("/task/", true, context, "7", keyFields);
  return [rows.map(({ id }: any) => id), [...requests]];
};
const listed = { list: "/project/{project_id}/tasks/", end: "project" };
const found = [await load(listed)];
old = true; found.push(await load(listed)); // a backend that does not know `ids`
old = false; related = 0; found.push(await load(listed));
found.push(await load({ end: "project" }));
related = 101; const many = await load(listed); found.push([many[0], many[1][1]]);
console.log(JSON.stringify(found));"""
    route = "/project/7/tasks/"
    assert run_ts(script, name="load.mts") == [
        [[1, 2], [[route, None], ["/task/", [1, 2]]]],
        [[1, 2], [[route, None], ["/task/", [1, 2]]]],
        [[], [[route, None]]],
        [[1, 2], [["/task/", None]]],
        [[1, 2, 3, 4], ["/task/", None]],
    ]
    provider = app.file("components", "runtime", "recordContext.tsx")
    assert "ids: keys.length === 1 ? keys : undefined" in provider


def test_a_repeated_parameter_is_sent_once_per_value(build_app, run_ts):
    client = build_app(CLASSES, {"Tasks": [_table()]}).file("api", "generated", "client.ts")
    begin = client.index("export const apiUrl = ")
    function = client[begin:client.index("\n};\n", begin) + 4].replace("export ", "")
    assert run_ts('const API_BASE_URL = "";\n' + function + """
console.log(JSON.stringify([apiUrl("/a/", { detailed: true, ids: ["A&1", 2] }), apiUrl("/a/", { ids: undefined, limit: 5 })]));""") == [
        "/a/?detailed=true&ids=A%261&ids=2", "/a/?limit=5"]


def test_the_cards_and_charts_of_a_page_load_the_records_of_a_class_once(build_app, run_ts, ts_modules):
    """A page with four cards about orders loaded all orders four times, also for the card that counts them."""
    app = build_app(CLASSES, {"Tasks": [_table()]})
    source = ts_modules(app, "components/runtime/bindingData.ts", "components/runtime/loadRows.ts")
    once, after_a_write, count, unknown, asked = run_ts("""
const API_BASE_URL = ""; const apiUrl = (path: string) => path;
let version = 0; const currentDataVersion = () => version;
const sent: string[] = [];
const apiRequest = async <T>(_method: string, path: string, _options: any = {}): Promise<T> => {
  sent.push(path);
  if (path === "/old/count/") throw new Error("404");
  return (path.endsWith("/count/") ? { count: 50000 } : [{ id: 1 }]) as T;
};
""" + source + """
const both = await Promise.all([loadRows({ endpoint: "/task/", fields: ["title"] }), loadRows({ endpoint: "/task/", fields: ["title"] })]);
const once = [both.map((rows) => rows.length), [...sent]];
sent.length = 0;
const before = loadRows({ endpoint: "/task/", fields: ["title"] }); version = 1; const after = loadRows({ endpoint: "/task/", fields: ["title"] });
await Promise.all([before, after]);
const writes = [...sent];
const number = async (endpoint: string) => (await loadRows({ endpoint, fields: [undefined] })).length;
console.log(JSON.stringify([once, writes, await number("/task/"), await number("/old/"), sent.slice(2)]));""", name="once.mts")
    assert once == [[1, 1], ["/task/"]]
    # What was asked before a write is not the answer after it
    assert after_a_write == ["/task/", "/task/"]
    # The backend counts; one that does not sends the records
    assert (count, unknown) == (50000, 1)
    assert asked == ["/task/count/", "/old/count/", "/old/"]
    assert "fields: [dataBinding?.data_field]," in app.file("components", "runtime", "MetricCardBlock.tsx")


def test_choices_that_fail_to_load_say_so(build_app):
    """A form said "There is no customer to choose yet" when the server did not answer."""
    select = build_app(CLASSES, {"Tasks": [_table()]}).file("components", "runtime", "LookupSelect.tsx")
    assert "if (current) setFailed(true);" in select and "setOptions([])" not in select
    assert "emptyText={failed ? undefined :" in select and select.count("{message}") == 2
    assert "onRetry={() => setAttempt((last) => last + 1)}" in select


def test_every_way_out_of_the_dialog_asks_before_it_drops_what_was_typed(build_app):
    table = build_app(CLASSES, {"Tasks": [_table()]}).file("components", "table", "TableComponent.tsx")
    cancel = table[:table.index(">Cancel</button>")].rsplit("<button", 1)[1]
    assert "onClick={closeAfterAsking}" in cancel
    assert "console.log" not in table
