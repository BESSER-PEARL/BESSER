"""The app says that its API does not answer, and loads its data once it does, without a page reload.

With the API not running every table said "Error loading data", a metric card showed 0 and a form "Network error", and
only a reload of the page got the data once the API was back.
"""
import re

import pytest

CLASSES = {"Customer": [("name", "str")]}
PAGES = {"Customers": [
    {"type": "table", "attributes": {"id": "customers", "data-source": "cls-Customer", "action-buttons": "true"}},
]}

BROWSER = """
const API_BASE_URL = "http://localhost:8000", apiUrl = (path: string) => API_BASE_URL + path;
let reloads = 0; const notifyDataChanged = () => { reloads += 1; };
const useSyncExternalStore = (_: any, now: any) => now();
let refused: any; const axios = {
  isAxiosError: (error: any) => Boolean(error.config), isCancel: (error: any) => error.code === "ERR_CANCELED",
  getUri: (config: any) => (config.baseURL ?? "") + config.url,
  interceptors: { response: { use: (_: any, onError: any) => { refused = onError; } } },
};
let up = false; const asked: string[] = [];
globalThis.fetch = (async (url: string) => { asked.push(url); if (!up) throw new TypeError("refused"); return {}; }) as any;
let waiting: any; globalThis.setTimeout = ((run: any) => { waiting = run; return 1; }) as any;
globalThis.clearTimeout = (() => { waiting = undefined; }) as any;
const fail = async (error: any) => { let same = false; await refused(error).catch((thrown: any) => { same = thrown === error; }); await settled(); return same; };
const settled = async () => { for (let i = 0; i < 10; i += 1) await Promise.resolve(); };
"""


@pytest.fixture
def app(build_app):
    return build_app(CLASSES, PAGES)


@pytest.fixture
def status(app, run_ts, ts_modules):
    def run(script):
        source = ts_modules(app, "components/runtime/apiStatus.ts")
        return run_ts(f"{BROWSER}\n{source}\n{script}\nconsole.log(JSON.stringify(log));\n", name="snippet.mts")
    return run


def test_a_silent_api_is_asked_again_and_everything_loads_when_it_answers(status):
    log = status("""
const log: any[] = [];
const state = () => [useApiSilent(), asked.length, reloads, waiting !== undefined];
const request = { config: { url: "http://localhost:8000/customer/" } };
log.push(await fail(request), state());        // the request fails, and so does the health route
await fail(request); log.push(state());        // another block of the page
waiting(); await settled(); log.push(state()); // asked again by itself
up = true; log.push(await askApi(), state());  // the button, or the next time by itself
await askApi(); log.push(state());             // no second reload
log.push(Array.from(new Set(asked)));
""")

    assert log == [
        True, [True, 1, 0, True],
        [True, 2, 0, True],
        [True, 3, 0, True],
        True, [False, 4, 1, False],
        [False, 5, 1, False],
        ["http://localhost:8000/health"],
    ]


def test_only_a_request_the_api_left_without_an_answer_counts(status):
    """A browser reports some errors of a running API, too, as no answer at all: the notice would be wrong there."""
    log = status("""
const log: any[] = [];
const url = "http://localhost:8000/customer/";
await fail({ config: { url }, response: { status: 500 } });
await fail({ config: { url: "https://tiles.example/1.png" } });
await fail({ config: { url }, code: "ERR_CANCELED" });
await fail(new Error("a fault of the page"));
log.push(asked.length);
up = true; await fail({ config: { url: "/customer/", baseURL: "http://localhost:8000" } });
log.push(asked.length, useApiSilent(), await unansweredSave(new TypeError("Failed to fetch")));
up = false; log.push(await unansweredSave({ status: 0 }), useApiSilent());
log.push((await unansweredSave({ status: 422 })) ?? null, (await unansweredSave({ response: { status: 409 } })) ?? null, asked.length);
""")

    assert log == [
        0, 1, False,
        "This could not be saved. Please try again; if it fails again, the log of the app's API may say why.",
        "The app's API does not answer. What you entered stays here: save again once it does.", True,
        None, None, 3,  # the API answered: errorText.ts says what
    ]


def test_the_notice_is_above_every_page(app, contrast):
    index = app.file("index.tsx")
    assert index.index("<ApiNotice />") < index.index("<App />")
    notice = app.file("components", "runtime", "ApiNotice.tsx")
    assert "if (!silent) return null;" in notice and 'role="alert"' in notice and '"Try again"' in notice
    assert "var(--bsr-danger-surface, #fee2e2)" in notice and "var(--bsr-danger, #991b1b)" in notice
    assert contrast("#991b1b", "#fee2e2") >= 4.5


def test_what_could_not_be_loaded_is_loaded_when_the_api_is_back(app):
    # A list loads again with every change of the data version, whether or not it could be loaded before
    records = app.file("components", "runtime", "useRecords.ts")
    assert "}, [source, waiting, dataVersion, attempt]);" in records and "if (failed" not in records
    assert "onRetry={failed ? retry : undefined}" in app.file("components", "runtime", "TableBlock.tsx")
    table = re.sub(r"\s+", " ", app.file("components", "table", "TableComponent.tsx"))
    assert "if (showModal && Object.values(lookupOptions).includes(null)) loadLookupOptions();" in table


def test_rows_that_load_while_a_form_is_open_do_not_empty_it(app):
    """Without columns of its own a table derives them from its rows, so every reload changes them."""
    table = app.file("components", "table", "TableComponent.tsx")
    reset = table[table.index("  useLayoutEffect(() => {\n    if (showModal) {"):]
    assert re.search(r"\n  \}, \[([^\]]*)\]\);", reset).group(1) == "showModal, modalMode, editRowData"


def test_a_save_without_an_answer_says_what_is_the_matter(app):
    table = app.file("components", "table", "TableComponent.tsx")
    assert table.count("setValidationError((await unansweredSave(err)) ?? errorText(err, formLabels));") == 2
    assert "text: (await unansweredSave(err)) ?? errorText(err, labels)" in app.file("components", "runtime", "FormBlock.tsx")
    assert "Network error" not in table
