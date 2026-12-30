"""The generated frontend reaches the backend through one typed client.

``src/api/generated/types.ts`` and ``client.ts`` are rendered from the backend's own route list
(``besser/generators/backend/api_contract.py``): the client unwraps the backend's response
wrappers, and the types state the keys a body writes and a record reads, so ``tsc`` rejects a
call that guesses a shape.
"""
import json
import pathlib
import re
import shutil
import subprocess

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen
from besser.BUML.metamodel.structural import (
    BinaryAssociation, BooleanType, Class, DateType, DomainModel, Enumeration, EnumerationLiteral, Method,
    MethodImplementationType, Multiplicity, Parameter, Property, StringType,
)
from besser.generators.backend.api_contract import build_api_contract
from besser.generators.react import ReactGenerator
from besser.generators.web_app import WebAppGenerator
from besser.utilities.web_modeling_editor.backend.services.converters import (
    process_class_diagram,
    process_gui_diagram,
)
from tests.generators.backend.generated_app import booted

TESTS = pathlib.Path(__file__).parents[2]
LIBRARY_CLASS = TESTS / "generators" / "fixtures" / "library_template_class_diagram.json"
LIBRARY_GUI = TESTS / "utilities" / "web_modeling_editor" / "backend" / "fixtures" / "library_template_gui_diagram.json"


def _task_model():
    """Project 1 - * Task * - * Tag; Task.status is an enumeration, Task.close(reason) a method."""
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="OPEN"), EnumerationLiteral(name="DONE")})
    project = Class(name="Project", attributes={Property(name="name", type=StringType)})
    task = Class(name="Task", attributes={
        Property(name="title", type=StringType), Property(name="status", type=status),
        Property(name="urgent", type=BooleanType, is_optional=True)})
    task.methods = {Method(name="close", parameters={Parameter(name="reason", type=StringType)})}
    tag = Class(name="Tag", attributes={Property(name="label", type=StringType)})
    associations = {
        BinaryAssociation(name="project_tasks", ends={
            Property(name="project", type=project, multiplicity=Multiplicity(1, 1)),
            Property(name="tasks", type=task, multiplicity=Multiplicity(0, "*"))}),
        BinaryAssociation(name="task_tags", ends={
            Property(name="tasks", type=task, multiplicity=Multiplicity(0, "*")),
            Property(name="tags", type=tag, multiplicity=Multiplicity(0, "*"))}),
    }
    return DomainModel(name="Tasks", types={status, project, task, tag}, associations=associations)


def _generate(tmp_path, model):
    screen = Screen(name="Home", description="", view_elements=set(), is_main_page=True)
    gui = GUIModel(name="GUI", package="app", versionCode="1", versionName="1.0", description="",
                   modules={Module(name="Main", screens={screen})})
    ReactGenerator(model=model, gui_model=gui, output_dir=str(tmp_path)).generate()
    return tmp_path / "src"


def _read(path):
    return pathlib.Path(path).read_text(encoding="utf-8")


def test_the_client_has_one_function_per_route(tmp_path):
    model = _task_model()
    client = _read(_generate(tmp_path, model) / "api" / "generated" / "client.ts")
    for route in build_api_contract(model)["routes"]:
        literal = re.sub(r"\{(\w+)\}", lambda m: "${apiSegment(" + m.group(1) + ")}", route["path"])
        assert f'"{route["path"]}"' in client or f"`{literal}`" in client, route
    # The wrappers stay inside the client.
    assert "(await apiRequest<{ task: T.Task }>(\"GET\", `/task/${apiSegment(task_id)}/`)).task" in client
    assert "(await apiRequest<{ tags: T.Tag[] }>(\"GET\", `/task/${apiSegment(task_id)}/tags/`)).tags" in client
    assert "{ body: { params: args } }" in client


def test_the_library_template_gets_a_client_and_a_contract(tmp_path):
    class_json = json.loads(LIBRARY_CLASS.read_text(encoding="utf-8"))
    domain = process_class_diagram(class_json)
    gui = process_gui_diagram(json.loads(LIBRARY_GUI.read_text(encoding="utf-8"))["model"], class_json["model"], domain)
    WebAppGenerator(domain, gui, output_dir=str(tmp_path)).generate()

    contract = json.loads(_read(tmp_path / "backend" / "api_contract.json"))
    assert contract == build_api_contract(domain)
    assert "`POST /book/`" in _read(tmp_path / "backend" / "API.md")
    generated = tmp_path / "frontend" / "src" / "api" / "generated"
    assert "export interface BookCreate {" in _read(generated / "types.ts")
    assert "export const bookApi = {" in _read(generated / "client.ts")


def test_the_client_alone_is_the_one_the_whole_frontend_ships(tmp_path):
    """A frontend without a GUI model gets the same client files, byte for byte."""
    model = _task_model()
    generated = _generate(tmp_path / "full", model) / "api" / "generated"

    written = ReactGenerator(model, None, output_dir=str(tmp_path / "alone")).generate_api_client()

    assert written == ["src/api/generated/types.ts", "src/api/generated/client.ts"]
    alone = tmp_path / "alone" / "src" / "api" / "generated"
    assert sorted(p.name for p in alone.iterdir()) == ["client.ts", "types.ts"]
    for name in ("client.ts", "types.ts"):
        assert (alone / name).read_bytes() == (generated / name).read_bytes()


def test_the_base_url_is_defined_once(tmp_path):
    class_json = json.loads(LIBRARY_CLASS.read_text(encoding="utf-8"))
    domain = process_class_diagram(class_json)
    gui = process_gui_diagram(json.loads(LIBRARY_GUI.read_text(encoding="utf-8"))["model"], class_json["model"], domain)
    WebAppGenerator(domain, gui, output_dir=str(tmp_path)).generate()

    definitions = {}
    for path in (tmp_path / "frontend" / "src").rglob("*.ts*"):
        count = sum(1 for line in _read(path).splitlines()
                    if re.search(r"import\.meta\.env\.VITE_API_URL|[\"'`]http://localhost:8000", line))
        if count:
            definitions[path.relative_to(tmp_path / "frontend" / "src").as_posix()] = count
    assert definitions == {"api/generated/client.ts": 1}


def _tsc():
    tsc = shutil.which("tsc")
    if not tsc or not shutil.which("node"):
        pytest.skip("needs Node.js and the TypeScript compiler (tsc) on PATH")
    # The compiler options below are TypeScript 4.9/5's: TypeScript 6 and later refuse files on the command
    # line next to a tsconfig.json, and TypeScript 7 removed ``--moduleResolution node``.
    version = subprocess.run([tsc, "--version"], capture_output=True, text=True).stdout
    match = re.search(r"(\d+)\.\d+", version)
    if match and int(match.group(1)) >= 6:
        pytest.skip(f"needs TypeScript 4.9 or 5 (found: {version.strip()})")
    return tsc


# What the generated app gets from vite/client and the axios package, neither installed here:
# ImportMeta.env and the two axios members client.ts uses, with axios's own signatures.
AMBIENT = """
interface ImportMeta { readonly env: Record<string, string | undefined> }
declare module "axios" {
  interface AxiosResponse<R> { data: R; status: number }
  interface AxiosError { response?: AxiosResponse<unknown> }
  const axios: {
    request<R>(config: { method?: string; url?: string; data?: unknown }): Promise<AxiosResponse<R>>;
    isAxiosError(payload: unknown): payload is AxiosError;
  };
  export default axios;
}
"""


@pytest.fixture
def typecheck(tmp_path):
    """Type-check a snippet against the client generated for a model; returns tsc's (exit code, output)."""
    tsc = _tsc()

    def check(code, model=None, name="app"):
        generated = _generate(tmp_path / name, model or _task_model()) / "api" / "generated"
        (generated / "ambient.d.ts").write_text(AMBIENT, encoding="utf-8")
        (generated / "snippet.ts").write_text(code, encoding="utf-8")
        result = subprocess.run(
            [tsc, "--noEmit", "--strict", "--target", "es2017", "--lib", "dom,esnext", "--module", "esnext",
             "--moduleResolution", "node", "--isolatedModules", "ambient.d.ts", "types.ts", "client.ts", "snippet.ts"],
            cwd=str(generated), capture_output=True, text=True,
        )
        return result.returncode, result.stdout + result.stderr

    return check


CORRECT = """import { taskApi, projectApi } from "./client";
export async function demo(): Promise<string> {
  const project = await projectApi.create({ name: "Launch" });
  const task = await taskApi.create({ title: "Write", status: "OPEN", project: project.id, tags: [] });
  const tags = await taskApi.relations.tags.list(task.id);
  const outcome = await taskApi.methods.close(task.id, { reason: "done" });
  return `${task.project_id} ${tags.length} ${outcome.result}`;
}
"""


def test_the_documented_calls_type_check(typecheck):
    code, output = typecheck(CORRECT)
    assert code == 0, output


# The codes tsc reports: TypeScript 5's first, then TypeScript 4.9's (the generated app's) where it differs.
@pytest.mark.parametrize("snippet, errors", [
    # A relation reader returns the related records, not the route's {task_id, tags_count, tags} wrapper.
    ("export const f = async () => (await taskApi.relations.tags.list(1)).tags_count;", ("TS2339",)),
    # Created with the key a record is READ under, instead of the end name the body WRITES.
    ('export const f = () => taskApi.create({ title: "x", status: "OPEN", project_id: 1 });', ("TS2561", "TS2345")),
    # GET by id returns the record, not {"task": ...}.
    ("export const f = async () => (await taskApi.get(1)).task.title;", ("TS2339",)),
    # An enumeration takes its literals only.
    ('export const f = () => taskApi.create({ title: "x", status: "CLOSED", project: 1 });', ("TS2322",)),
    # A method takes its arguments flat; the client adds the {"params": ...} wrapper.
    ('export const f = () => taskApi.methods.close(1, { params: { reason: "x" } });', ("TS2353", "TS2345")),
], ids=["relation-wrapper", "read-key-in-body", "get-wrapper", "enum-literal", "method-params-wrapper"])
def test_a_guessed_shape_fails_to_type_check(typecheck, snippet, errors):
    code, output = typecheck('import { taskApi } from "./client";\n' + snippet)
    assert code != 0 and any(error in output for error in errors), output


def _member_model():
    status = Enumeration(name="Status", literals={EnumerationLiteral(name="ACTIVE"), EnumerationLiteral(name="LEFT")})
    member = Class(name="Member", attributes={
        Property(name="name", type=StringType), Property(name="status", type=status),
        Property(name="since", type=DateType), Property(name="from", type=DateType),
        Property(name="limit", type=StringType), Property(name="detailed", type=BooleanType)})
    return DomainModel(name="Club", types={status, member})


def test_a_page_takes_the_filters_and_the_order_of_the_contract(typecheck):
    code, output = typecheck("""import { memberApi } from "./client";
import type { MemberPageQuery } from "./types";
export async function demo(): Promise<number> {
  const query: MemberPageQuery = { limit: 25, status: "LEFT", sort: "-since", since_from: "2026-01-01" };
  const pages = [await memberApi.page(), await memberApi.page({ skip: 1, limit: 2 }), await memberApi.page(query)];
  return pages.reduce((sum, page) => sum + page.total + page.data[0].name.length, 0);
}
""", model=_member_model())
    assert code == 0, output


@pytest.mark.parametrize("query", ['{ status: "GONE" }', '{ nosuch: "x" }', "{ detailed: true }"])
def test_a_page_query_the_contract_does_not_have_fails_to_type_check(typecheck, query):
    code, output = typecheck(f'import {{ memberApi }} from "./client";\nexport const f = () => memberApi.page({query});',
                             model=_member_model())
    assert code != 0 and "snippet.ts" in output, output


def _colliding_model():
    """Classes named like the client's fixed exports and like another class's derived types."""
    def plain(name):
        return Class(name=name, attributes={Property(name="label", type=StringType)})
    classes = {name: plain(name) for name in (
        "System", "ApiPage", "ApiMethodResult", "ApiError", "Task", "TaskCreate", "TaskDetailed", "TaskSearch",
        "TaskPageQuery")}
    owns = BinaryAssociation(name="task_items", ends={
        Property(name="task", type=classes["Task"], multiplicity=Multiplicity(0, 1)),
        Property(name="items", type=classes["ApiPage"], multiplicity=Multiplicity(0, "*"))})
    return DomainModel(name="Names", types=set(classes.values()), associations={owns})


def test_a_class_cannot_collide_with_a_name_the_client_fixes(typecheck):
    code, output = typecheck("""import { apiSystem, systemApi, apiPageApi, taskApi, taskCreateApi, ApiPage } from "./client";
import type { TaskCreate, TaskCreate2, TaskDetailed2 } from "./types";
export async function demo(): Promise<string> {
  const health = await apiSystem.health();
  const systems = await systemApi.list();
  const page: ApiPage<unknown> = await apiPageApi.page();
  const created = await taskApi.create({ label: "a" } as TaskCreate2);
  const record: TaskCreate = await taskCreateApi.get(1);
  const detailed: TaskDetailed2[] = await taskApi.listDetailed();
  return `${health.status} ${systems.length} ${page.total} ${created.id} ${record.label} ${detailed.length}`;
}
""", model=_colliding_model())
    assert code == 0, output


def _key_model(key):
    record = Class("Slot", attributes={Property("key", key, is_id=True), Property("label", StringType)})
    return DomainModel(name="Keys", types={record} | ({key} if isinstance(key, Enumeration) else set()))


COLOR_KEY = Enumeration("Color", {EnumerationLiteral("RED"), EnumerationLiteral("BLUE")})


def test_an_enumeration_key_is_imported_from_the_types(tmp_path):
    """The key was typed ``number`` as the backend took any key it did not know for an ``int``."""
    client = _read(_generate(tmp_path, _key_model(COLOR_KEY)) / "api" / "generated" / "client.ts")
    assert "(slot_id: T.Color)" in client
    assert "ids: T.Color[]" in client


@pytest.mark.parametrize("key, value", [(COLOR_KEY, '"RED"'), (BooleanType, "true"), (DateType, '"2026-01-01"')])
def test_a_key_of_any_type_type_checks(typecheck, key, value):
    code, output = typecheck("""import { slotApi } from "./client";
export async function demo(): Promise<string> {
  const slot = await slotApi.get(%s);
  await slotApi.bulkDelete([slot.key]);
  return slot.label;
}
""" % value, model=_key_model(key))
    assert code == 0, output


def test_derived_type_names_never_merge_with_a_class(tmp_path):
    types = _read(_generate(tmp_path, _colliding_model()) / "api" / "generated" / "types.ts")
    for name in ("TaskCreate", "TaskDetailed", "TaskSearch", "TaskPageQuery", "ApiPage"):
        assert types.count(f"export interface {name} ") == 1, name
    assert "export interface TaskCreate2 {" in types


def test_a_bal_body_that_does_not_parse_does_not_stop_the_frontend(tmp_path, caplog):
    counter = Class(name="Counter", attributes={Property(name="n", type=StringType)})
    counter.methods = {Method(name="inc", code="this is not ( valid BAL",
                              implementation_type=MethodImplementationType.BAL)}
    client = _read(_generate(tmp_path, DomainModel(name="B", types={counter})) / "api" / "generated" / "client.ts")
    # Routed like every BAL method that parses: per instance.
    assert "`/counter/${apiSegment(counter_id)}/methods/inc/`" in client
    assert any("does not parse" in record.message for record in caplog.records)


def _runnable(source):
    """A generated module as Node.js runs it: env read from globalThis, relative imports with .ts."""
    source = source.replace("import.meta.env.VITE_API_URL", "(globalThis as any).VITE_API_URL")
    return re.sub(r'(from "\.{1,2}/[^"]+)"', r'\1.ts"', source)




# The axios default instance as the generated app uses it: `defaults.headers.common`, request
# interceptors, then the adapter; a non-2xx answer rejects with an error carrying `response`.
# `next` sets what the backend answers; `sent` records each request with the headers it carried.
AXIOS_STUB = """
export const sent = [];
export let next = { status: 200, data: [] };
export const answer = (response) => { next = response; };
const interceptors = [];
const axios = {
  defaults: { headers: { common: {} } },
  interceptors: { request: { use: (fn) => interceptors.push(fn) } },
  isAxiosError: (value) => Boolean(value && value.isAxiosError),
  async request(config) {
    let merged = { ...config, headers: { ...axios.defaults.headers.common, ...(config.headers || {}) } };
    for (const fn of interceptors) merged = await fn(merged);
    sent.push({ method: merged.method, url: merged.url, headers: merged.headers, data: merged.data ?? null });
    const response = { status: next.status, data: next.data };
    if (next.status >= 200 && next.status < 300) return response;
    throw Object.assign(new Error(`Request failed with status code ${next.status}`), { isAxiosError: true, response });
  },
};
export default axios;
"""


def _install_axios_stub(folder):
    axios = folder / "node_modules" / "axios"
    axios.mkdir(parents=True)
    (axios / "package.json").write_text('{"name": "axios", "type": "module", "main": "index.js"}', encoding="utf-8")
    (axios / "index.js").write_text(AXIOS_STUB, encoding="utf-8")


def test_a_page_sends_every_parameter_but_detailed(tmp_path, run_ts):
    """page() sent ``skip`` and ``limit`` only, so a filtered page answered every record. With ``detailed`` an item is
    not the record its type says."""
    client = _read(_generate(tmp_path / "app", _member_model()) / "api" / "generated" / "client.ts")
    (tmp_path / "client.ts").write_text(_runnable(client), encoding="utf-8")
    _install_axios_stub(tmp_path)
    sent = run_ts("""
const { memberApi } = await import("./client.ts");
const { sent } = await import("axios");
await memberApi.page();
await memberApi.page({ skip: 1, limit: 2 });
await memberApi.page({ limit: 25, status: "LEFT", sort: "-since,name", since_from: "2026-01-01", from: "2026-01-02",
                       name: "a b", detailed: true } as any);
console.log(JSON.stringify(sent.map((r: any) => r.url.split("/member/paginated/")[1])));
""", name="run.mts")
    assert sent[:2] == ["", "?skip=1&limit=2"]
    assert sorted(sent[2][1:].split("&")) == ["from=2026-01-02", "limit=25", "name=a%20b", "since_from=2026-01-01",
                                              "sort=-since%2Cname", "status=LEFT"]


@pytest.fixture
def client_harness(build_app, tmp_path):
    """The generated client.ts and bindingData.ts, runnable by Node.js against the axios stub,
    for an app with a Book and a class named like the `/api` base path; plus errorText.ts. Returns the ``run_ts`` path prefix."""
    app = build_app({"Book": [("title", "str")], "Api": [("label", "str")]}, {"Home": []})
    harness = tmp_path / "h"
    (harness / "api").mkdir(parents=True)
    (harness / "api" / "client.ts").write_text(_runnable(app.file("api", "generated", "client.ts")), encoding="utf-8")
    (harness / "bindingData.ts").write_text(
        _runnable(app.file("components", "runtime", "bindingData.ts")).replace("../../api/generated/client",
                                                                             "./api/client"),
        encoding="utf-8")
    for module in ("humanize", "errorText"):
        (harness / f"{module}.ts").write_text(
            _runnable(app.file("components", "runtime", f"{module}.ts")), encoding="utf-8")
    _install_axios_stub(tmp_path)
    return app


def test_every_block_joins_a_relative_base_url_once(client_harness, run_ts):
    """Behind a same-origin proxy (VITE_API_URL=/api) each request goes to /api/<route>, not
    /api/api/; a route or endpoint that itself starts with /api keeps the prefix."""
    sent = run_ts("""
(globalThis as any).VITE_API_URL = "/api";
const { apiRequest, apiApi } = await import("./h/api/client.ts");
const { buildFilteredRequest } = await import("./h/bindingData.ts");
const { sent } = await import("axios");
const filter = { serverCompatible: true, queryParams: { title: "x" }, conditions: [], hasNestedFields: false } as any;
const chart = buildFilteredRequest("/book/", { detailed: true });
await apiRequest("GET", chart.path, { query: chart.query });
const searched = buildFilteredRequest("/book/", { filter, preferSearch: true });
await apiRequest("GET", searched.path, { query: searched.query });
const custom = buildFilteredRequest("/stats/revenue", { custom: true, filter });
await apiRequest("GET", custom.path, { query: custom.query });
await apiRequest("GET", "/book/");
await apiRequest("POST", "/book/", { body: { title: "x" } });
await apiApi.list();
const stats = buildFilteredRequest("/api/stats", { custom: true });
await apiRequest("GET", stats.path, { query: stats.query });
console.log(JSON.stringify(sent.map((r: any) => `${r.method} ${r.url}`)));
""", name="run.mts")
    assert sent == ["GET /api/book/?detailed=true", "GET /api/book/search/?title=x", "GET /api/stats/revenue",
                    "GET /api/book/", "POST /api/book/", "GET /api/api/", "GET /api/api/stats"]


def test_every_block_hands_the_client_a_path(build_app):
    app = build_app({"Book": [("title", "str")]}, {"Home": []})
    runtime = pathlib.Path(app.src) / "components" / "runtime"
    for block in sorted(runtime.glob("*.ts*")):
        for call in re.findall(r"apiRequest(?:<[^>]*>)?\(([^)]*)", block.read_text(encoding="utf-8")):
            assert "backendUrl" not in call and "buildFilteredUrl" not in call, (block.name, call)


def test_axios_defaults_and_interceptors_reach_every_client_request(client_harness, run_ts):
    """The app's axios setup (a default header, an Authorization interceptor) applies to the blocks'
    requests and to the typed functions alike."""
    sent = run_ts("""
const axios = (await import("axios")).default;
const { sent } = await import("axios");
axios.defaults.headers.common["X-Tenant"] = "acme";
axios.interceptors.request.use((config: any) => ({ ...config, headers: { ...config.headers, Authorization: "Bearer t" } }));
const { apiRequest, bookApi } = await import("./h/api/client.ts");
await apiRequest("GET", "/book/");
await apiRequest("POST", "/book/", { body: { title: "x" } });
await bookApi.list();
console.log(JSON.stringify(sent.map((r: any) => [r.method, r.headers.Authorization, r.headers["X-Tenant"], r.data])));
""", name="run.mts")
    assert sent == [["GET", "Bearer t", "acme", None], ["POST", "Bearer t", "acme", {"title": "x"}],
                    ["GET", "Bearer t", "acme", None]]


def test_failures_become_one_api_error_with_a_sentence_for_the_user(client_harness, run_ts):
    """Each error body the backend sends becomes an ApiError; the app shows a sentence for each."""
    shown = run_ts("""
const { answer } = await import("axios");
const { apiRequest, ApiError } = await import("./h/api/client.ts");
const { errorText } = await import("./h/errorText.ts");
const failures: Record<string, any> = {
  invalid: { status: 422, data: { detail: [{ loc: ["body", "title"], msg: "Field required", type: "missing" }] } },
  missing: { status: 404, data: { error: "Book not found", message: "Book not found", detail: "Book not found" } },
  crashed: { status: 500, data: "Internal Server Error" },
  named: { status: 422, data: { detail: [{ loc: ["body"], type: "value_error",
    msg: "Value error, Constraint 'endAfterStart' violated: self.endsAt > self.startsAt" }] } },
  described: { status: 422, data: { detail: [{ loc: ["body"], type: "value_error",
    msg: "Value error, The end must be after the start." }] } },
  committed: { status: 422, data: { detail: "Room 1 breaks the rule no_overlap: context Room inv no_overlap: self.x" } },
  explained: { status: 422, data: { detail: "Room 1 breaks the rule no_overlap: Two bookings overlap" } },
};
const out: Record<string, any> = {};
for (const [name, response] of Object.entries(failures)) {
  answer(response);
  try {
    await apiRequest("POST", "/book/", { body: {} });
  } catch (err: any) {
    out[name] = [err instanceof ApiError, err.status, err.message, err.fields, errorText(err)];
  }
}
out.network = errorText(new TypeError("Failed to fetch"));
console.log(JSON.stringify(out));
""", name="run.mts")
    assert shown == {
        "invalid": [True, 422, "title: Field required", {"title": "Field required"}, "Title: please fill this in."],
        "missing": [True, 404, "Book not found", {}, "This book does not exist any more."],
        "crashed": [True, 500, "Internal Server Error", {},
                    "Something went wrong on the server. Please try again in a moment."],
        "named": [True, 422, "This is not allowed: end after start", {"body": "This is not allowed: end after start"},
                  'This is not allowed: "End after start".'],
        "described": [True, 422, "The end must be after the start.", {"body": "The end must be after the start."},
                      "The end must be after the start."],
        "committed": [True, 422, "This is not allowed: no overlap", {}, 'This is not allowed: "No overlap".'],
        "explained": [True, 422, "Two bookings overlap", {}, "Two bookings overlap."],
        "network": "The server cannot be reached. Check your connection and try again.",
    }


def test_the_update_comments_say_what_put_changes(tmp_path):
    """The 2026-12-09 night review: types.ts and client.ts said "PUT replaces every field", while PUT keeps a
    to-many relation it is not sent and never changes a password field."""
    account = Class(name="Account", attributes={
        Property(name="email", type=StringType), Property(name="passwordHash", type=StringType)})
    note = Class(name="Note", attributes={Property(name="text", type=StringType)})
    owns = BinaryAssociation(name="owns", ends={
        Property(name="owner", type=account, multiplicity=Multiplicity(1, 1)),
        Property(name="notes", type=note, multiplicity=Multiplicity(0, "*"))})
    model = DomainModel(name="Notes", types={account, note}, associations={owns})
    ReactGenerator(model, None, output_dir=str(tmp_path)).generate_api_client()
    types = (tmp_path / "src" / "api" / "generated" / "types.ts").read_text(encoding="utf-8")
    client = (tmp_path / "src" / "api" / "generated" / "client.ts").read_text(encoding="utf-8")

    assert "replaces every field" not in types + client
    assert ("/** The body that creates or updates Account. PUT replaces every attribute and each to-one relation "
            "whose\n    key the record holds, and keeps any other relation it leaves out; it never changes "
            "`passwordHash`, whatever is sent. */") in types
    assert ("/** The body that creates or updates Note. PUT replaces every attribute and each to-one relation whose\n"
            "    key the record holds, and keeps any other relation it leaves out. */") in types
    assert ("/** PUT /account/{account_id}/: replaces every attribute and each to-one relation whose key the record "
            "holds,\n      keeps any other relation left out,\n      never changes `passwordHash`. */") in client
    assert ("/** PUT /note/{note_id}/: replaces every attribute and each to-one relation whose key the record holds,\n"
            "      keeps any other relation left out. */") in client


@pytest.mark.parametrize("uniform_responses", [False, True])
def test_a_record_just_created_has_its_id_whatever_the_api_answers(tmp_path, run_ts, uniform_responses):
    """With ``uniform_responses`` the API answers ``{"book": ...}``: the client returned that as the Book, without an id."""
    model = DomainModel(name="Shop", types={Class(name="Book", attributes={Property(name="title", type=StringType)})})
    screen = Screen(name="Home", description="", view_elements=set(), is_main_page=True)
    gui = GUIModel(name="GUI", package="app", versionCode="1", versionName="1.0", description="",
                   modules={Module(name="Main", screens={screen})})
    WebAppGenerator(model, gui, output_dir=str(tmp_path / "app"), uniform_responses=uniform_responses, tests=True).generate()
    with booted(tmp_path / "app" / "backend") as (client, _samples):
        answers = [client.post("/book/", json={"title": "Dune"}).json(), client.put("/book/1/", json={"title": "Emma"}).json()]
    assert ("book" in answers[0]) == uniform_responses

    generated = tmp_path / "app" / "frontend" / "src" / "api" / "generated"
    (tmp_path / "client.ts").write_text(_runnable(_read(generated / "client.ts")), encoding="utf-8")
    _install_axios_stub(tmp_path)
    records = run_ts(f"""
const {{ bookApi }} = await import("./client.ts");
const {{ answer }} = await import("axios");
const [created, updated] = {json.dumps(answers)};
answer({{ status: 200, data: created }});
const one = await bookApi.create({{ title: "Dune" }} as any);
answer({{ status: 200, data: updated }});
console.log(JSON.stringify([one, await bookApi.update(1, {{ title: "Emma" }} as any)]));
""", name="run.mts")
    assert records == [{"id": 1, "title": "Dune"}, {"id": 1, "title": "Emma"}]

    line = next(line for line in _read(tmp_path / "app" / "backend" / "API.md").splitlines() if "POST /book/`" in line)
    assert ('{"book": Book}' in line) == uniform_responses, line
