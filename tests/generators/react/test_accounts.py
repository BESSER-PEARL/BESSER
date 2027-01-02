"""With ``accounts`` on, people sign in before they see the app (``src/accounts``); off, the app is the one it was."""
import filecmp
import json
import os
import re
import subprocess
from urllib.parse import quote

import pytest

from besser.generators.react import ReactGenerator
from tests.generators.react.test_api_client import _tsc

READABLE = 4.5  # WCAG AA for text
CLASSES = {"Customer": [("name", "str")]}
PAGES = {"Customers": [
    {"type": "table", "attributes": {"id": "customers", "data-source": "cls-Customer", "action-buttons": "true"}},
]}
FILES = ["AccountBar.tsx", "AccountDialogs.tsx", "AccountForm.tsx", "AccountGate.tsx", "InvitationScreen.tsx",
         "accounts.css", "accountsApi.ts", "links.ts", "session.ts"]

# The parts of a browser and of axios that session.ts uses. `send` is one request of the app: the header it left with,
# and the answer, whose status `answers` gives.
BROWSER = """
const heard: Record<string, any> = {};
(globalThis as any).window = {
  location: { href: "http://localhost:3000/customers" },
  addEventListener: (name: string, listener: any) => { heard[name] = listener; },
  localStorage: {
    getItem: (key: string) => kept[key] ?? null,
    setItem: (key: string, value: string) => { kept[key] = value; },
    removeItem: (key: string) => { delete kept[key]; },
  },
};
let onRequest: any, onRefused: any;
const axios = {
  isAxiosError: (error: any) => Boolean(error.config),
  getUri: (config: any) => (config.baseURL ?? "") + config.url,
  interceptors: {
    request: { use: (handler: any) => { onRequest = handler; } },
    response: { use: (_: any, handler: any) => { onRefused = handler; } },
  },
};
const leave = (url: string, headers: Record<string, string> = {}) =>
  onRequest({ url, headers: new Map(Object.entries(headers)) });
const answer = async (config: any, status: number) => {
  const error = { config, response: { status } };
  return onRefused(error).then(() => "answered", (thrown: any) => thrown === error);
};
const header = (url: string, headers?: Record<string, string>) => leave(url, headers).headers.get("Authorization") ?? null;
const log: any[] = [];
"""
KEPT = {"besser.session": json.dumps({"token": "t1", "expires_at": "2026-12-26T00:00:00Z"})}


@pytest.fixture
def generate(build_app, tmp_path):
    """The generated ``src`` of one app, with the options given."""
    app = build_app(CLASSES, PAGES)

    def run(name, **options):
        folder = tmp_path / name
        ReactGenerator(model=app.domain, gui_model=app.gui_model, output_dir=str(folder), **options).generate()
        return folder
    return run


@pytest.fixture
def session(generate, run_ts):
    """Runs a script with the generated session.ts, started with what the browser ``kept``, and returns its ``log``."""
    source = (generate("on", accounts=True) / "src" / "accounts" / "session.ts").read_text(encoding="utf-8")
    source = re.sub(r"^import\b[^;]*;$", "", source, flags=re.M).replace("AxiosRequestConfig", "any")

    def run(script, kept=KEPT, api="http://localhost:8000"):
        given = f"const API_BASE_URL = {json.dumps(api)}, kept: Record<string, string> = {json.dumps(kept)};"
        return run_ts(f"{given}\n{BROWSER}\n{source}\n{script}\nconsole.log(JSON.stringify(log));\n", name="session.mts")
    return run


def _tree(folder):
    return sorted(os.path.relpath(os.path.join(root, name), folder) for root, _, names in os.walk(folder) for name in names)


def test_without_accounts_the_app_is_the_one_it_was(generate):
    default, off, on = generate("default"), generate("off", accounts=False), generate("on", accounts=True)

    names = _tree(default)
    assert _tree(off) == names
    assert filecmp.cmpfiles(default, off, names, shallow=False) == (names, [], [])
    assert not (off / "src" / "accounts").exists()
    for name in ("index.tsx", "../README.md"):
        assert "account" not in (off / "src" / name).read_text(encoding="utf-8").lower()

    # What the option adds, and all it changes
    added = [os.path.join("src", "accounts", name) for name in FILES]
    assert sorted(set(_tree(on)) - set(names)) == added
    assert set(filecmp.cmpfiles(off, on, names, shallow=False)[1]) == {
        "README.md", *(os.path.join("src", name) for name in (
            "index.tsx", "index.css", os.path.join("components", "runtime", "errorText.ts")))}


def test_the_app_is_behind_the_gate(generate):
    index = (generate("on", accounts=True) / "src" / "index.tsx").read_text(encoding="utf-8")
    assert "import { AccountGate } from './accounts/AccountGate';" in index
    router = index[index.index("<BrowserRouter"):index.index("</BrowserRouter>")]
    assert re.search(r"<AccountGate>\s*<App />\s*</AccountGate>", router)


@pytest.mark.parametrize("link, setup, invitation", [
    ("#setup=" + quote("grüne Äpfel & 100 % 'neu'?#=+/!", safe=""), "grüne Äpfel & 100 % 'neu'?#=+/!", None),
    ("#setup=ABCD-2345", "ABCD-2345", None),
    ("#setup=100%25%", "100%25%", None),  # written by hand, not encoded: as it is
    ("#invite=a-B_9", "", "a-B_9"),
    ("#setup=", "", None),
    ("#chapter", "", None)])
def test_a_link_carries_any_code_and_does_not_keep_it_in_the_address(generate, run_ts, link, setup, invitation):
    """Before: a code with a space or punctuation was not filled in, and stayed in the address bar."""
    source = (generate("on", accounts=True) / "src" / "accounts" / "links.ts").read_text(encoding="utf-8")
    browser = f"""
const replaced: string[] = [];
(globalThis as any).window = {{
  location: {{ hash: {json.dumps(link)}, pathname: "/app/", search: "?a=1" }},
  history: {{ replaceState: (_: any, __: string, url: string) => {{ replaced.push(url); }} }},
  addEventListener: () => {{}},
}};
"""
    told = run_ts(f"{browser}\n{source}\nconsole.log(JSON.stringify([setupCode, getInvitation(), replaced]));\n", name="links.mts")
    assert told == [setup, invitation, [] if link == "#chapter" else ["/app/?a=1"]]


def test_only_requests_to_the_api_carry_the_token(session):
    log = session("""
for (const url of ["http://localhost:8000/customer/", "http://localhost:8000", "http://localhost:8000?a=1",
  "http://localhost:8001/customer/", "http://localhost:8000.example.com/", "http://localhost:8000@example.com/",
  "http://localhost:8765/chat", "https://localhost:8000/", "https://example.com/?u=http://localhost:8000/", "/logo.png"]) {
  log.push(header(url));
}
log.push(header("http://localhost:8000/customer/", { Authorization: "Basic own" }));
endSession(); log.push(header("http://localhost:8000/customer/"));
""")
    assert log == ["Bearer t1"] * 3 + [None] * 7 + ["Basic own", None]


def test_an_api_below_a_path_shares_its_host_with_others(session):
    log = session("""
for (const path of ["/api/customer/", "/apis/", "/api/../agent/", "/agent/"]) log.push(header("https://example.com" + path));
for (const path of ["/auth/password", "/customer/"]) {
  await answer(leave("https://example.com/api" + path), 401); log.push(getToken());
}
""", api="https://example.com/api")
    assert log == ["Bearer t1", None, None, None, "t1", None]


def test_the_answer_that_a_token_is_not_valid_ends_the_session(session):
    log = session("""
let told = 0; subscribe(() => { told += 1; });
const url = "http://localhost:8000/customer/";
log.push(await answer(leave(url), 403), await answer(leave("http://localhost:8765/chat"), 401), getToken(), told);
log.push(await answer(leave(url), 401), getToken(), wasRefused(), kept, told);
""")
    # The request still fails for whoever sent it
    assert log == [True, True, "t1", 0, True, None, True, {"besser.session": '{"refused":true}'}, 1]


def test_every_tab_and_the_next_visit_know_that_the_session_ended_by_itself(session):
    log = session("""
heard.storage({ key: "besser.session", ...(kept["besser.session"] = '{"refused":true}', {}) }); log.push(getToken(), wasRefused());
endSession(); log.push(wasRefused(), kept);
""")
    assert log == [None, True, False, {}]
    assert session("log.push(getToken(), wasRefused());", kept={"besser.session": '{"refused":true}'}) == [None, True]


def test_only_an_app_that_was_shown_stays_behind_the_sign_in(generate, run_ts):
    """A session that had ended before the app was opened leads to the sign-in, not to a page that loads for ever."""
    gate = (generate("on", accounts=True) / "src" / "accounts" / "AccountGate.tsx").read_text(encoding="utf-8")
    hook = re.search(r"^const useShownTo = .*?^};$", gate, flags=re.M | re.S)[0]
    told = run_ts(f"""
let refused = false;
const wasRefused = () => refused, last: any = {{ current: undefined }}, useRef = <T,>(_: T) => last;
type Account = string;
{hook}
const log: any[] = [];
const see = (token: string | null, invitation: string | null = null) => log.push(useShownTo(token, invitation).ended);
see("old"); refused = true; see(null);           // the API refuses the session this window was opened with
last.current = "ada"; see("new"); see(null);     // the session ends while the app is on the screen
see(null, "link"); see(null);                    // somebody else opens an invitation there
last.current = "ada"; refused = false; see(null); // ada signs out
console.log(JSON.stringify(log));
""", name="gate.mts")
    assert told == [False, False, False, True, False, False, False]


def test_a_wrong_password_does_not_end_the_session(session):
    log = session("""
for (const path of ["/auth/password", "/auth/sign-in"]) {
  log.push(await answer(leave("http://localhost:8000" + path), 401), getToken());
}
await answer(leave("http://localhost:8000/auth/account"), 401); log.push(getToken());
""")
    assert log == [True, "t1", True, "t1", None]


def test_a_late_answer_to_an_earlier_session_does_not_end_the_new_one(session):
    log = session("""
const late = leave("http://localhost:8000/customer/");
setSession("t2", "2026-12-27T00:00:00Z");
await answer(late, 401);
log.push(getToken(), JSON.parse(kept["besser.session"]));
""")
    assert log == ["t2", {"token": "t2", "expires_at": "2026-12-27T00:00:00Z"}]


def test_a_session_ends_in_every_tab(session):
    log = session("""
let told = 0; subscribe(() => { told += 1; });
heard.storage({ key: "another" }); log.push(getToken(), told);
delete kept["besser.session"]; heard.storage({ key: "besser.session" }); log.push(getToken(), wasRefused(), told);
""")
    assert log == ["t1", 0, None, False, 1]


def test_without_storage_a_session_lasts_as_long_as_the_page(session):
    """A page in a sandboxed frame may not use localStorage: reading it throws."""
    log = session("""
Object.defineProperty(window, "localStorage", { get: () => { throw new Error("not allowed"); } });
console.warn = () => undefined;
setSession("t2", ""); log.push(getToken()); endSession(); log.push(getToken());
""", kept={"besser.session": "not JSON"})
    assert log == ["t2", None]


def _mix(one, other, percent):
    """``percent`` of the colour ``one`` laid over ``other``."""
    parts = [(int(one[i:i + 2], 16) * percent + int(other[i:i + 2], 16) * (100 - percent)) / 100 for i in (1, 3, 5)]
    return "#" + "".join(f"{round(part):02x}" for part in parts)


def test_the_screens_are_readable_in_the_light_and_in_the_dark(generate, contrast):
    src = generate("on", accounts=True) / "src"
    css = (src / "accounts" / "accounts.css").read_text(encoding="utf-8")
    index = (src / "index.css").read_text(encoding="utf-8")
    light = {}
    for role, colour in re.findall(r"var\(--bsr-([\w-]+), (#\w{6})\)", css):
        assert light.setdefault(role, colour) == colour, role  # one colour per role
    dark = {role: re.search(rf"--bsr-{role}: (#\w{{6}});", index).group(1) for role in light}

    for colours in (light, dark):
        for text, background in [("text", "surface"), ("text", "page"), ("muted", "surface"), ("danger", "danger-surface")]:
            assert contrast(colours[text], colours[background]) >= READABLE, (text, background, colours)
        # What is pointed at is tinted with its own text colour
        assert contrast(colours["text"], _mix(colours["text"], colours["surface"], 10)) >= READABLE
    assert set(re.findall(r"background: color-mix\(in srgb, currentColor (\d+)%, transparent\)", css)) == {"10"}
    # surfaces.ts leaves what a runtime component colours itself alone
    for name in ("AccountGate.tsx", "AccountBar.tsx", "AccountDialogs.tsx"):
        assert 'className="bsr-runtime accounts-' in (src / "accounts" / name).read_text(encoding="utf-8")


def test_the_bar_and_the_accounts_fit_on_a_phone(generate, lay_out):
    src = generate("on", accounts=True) / "src"
    css = (src / "index.css").read_text(encoding="utf-8") + (src / "accounts" / "accounts.css").read_text(encoding="utf-8")
    name = "a.very.long.user.name." * 11
    sizes, wide = lay_out(css, f"""<div class="bsr-runtime accounts-bar">
<button class="accounts-name"><span>{name}</span></button>
<div class="accounts-menu"><button>Sign out</button></div></div>
<div class="bsr-runtime accounts-dialog"><ul class="accounts-list"><li><span class="accounts-who">{name}</span>
<select class="bsr-control"><option>Administrator</option></select>
<button class="accounts-button">New password</button><button class="accounts-button">Remove</button></li></ul></div>
<main class="bsr-runtime accounts-screen"><div class="accounts-card"><form><input class="bsr-control">
<button class="bsr-submit">Sign in</button></form></div></main>""", """(() => {
const targets = [...document.querySelectorAll("button, input, select")].map((e) => {
  const { width, height, right } = e.getBoundingClientRect(); return [width, height, right]; });
return [targets, document.documentElement.scrollWidth]; })()""")

    assert len(sizes) == 7
    assert all(width >= 44 and height >= 44 and right <= 390 for width, height, right in sizes), sizes
    assert wide <= 390


def test_what_a_password_manager_and_a_screen_reader_need(generate):
    folder = generate("on", accounts=True) / "src" / "accounts"
    source = {name: (folder / name).read_text(encoding="utf-8") for name in FILES}

    form = source["AccountForm.tsx"]
    assert "htmlFor={id}" in form and "id={id}" in form and 'role="alert"' in form
    assert 'autoComplete="username"' in form and 'autoComplete="new-password"' in form
    assert 'autoComplete="current-password"' in source["AccountGate.tsx"]
    assert 'role="dialog"' in source["AccountDialogs.tsx"] and 'aria-modal="true"' in source["AccountDialogs.tsx"]
    assert 'aria-haspopup="menu"' in source["AccountBar.tsx"] and "aria-expanded={open}" in source["AccountBar.tsx"]


# What the app gets from vite/client and axios, neither installed here: the members client.ts and session.ts use.
AMBIENT = """
interface ImportMeta { readonly env: Record<string, string | undefined> }
declare module "axios" {
  export interface AxiosRequestConfig { url?: string; method?: string; data?: unknown; headers?: unknown }
  interface Sent extends Omit<AxiosRequestConfig, "headers"> {
    headers: { has(name: string): boolean; get(name: string): unknown; set(name: string, value: string): unknown };
  }
  interface AxiosError { config?: Sent; response?: { data: unknown; status: number } }
  const axios: {
    request<R>(config: AxiosRequestConfig): Promise<{ data: R; status: number }>;
    getUri(config?: AxiosRequestConfig): string;
    isAxiosError(payload: unknown): payload is AxiosError;
    interceptors: {
      request: { use(onFulfilled: (config: Sent) => Sent): number };
      response: { use(onFulfilled: undefined, onRejected: (error: any) => any): number };
    };
  };
  export default axios;
}
"""


def test_the_account_calls_type_check_against_the_generated_client(generate):
    tsc = _tsc()
    src = generate("on", accounts=True) / "src"
    (src / "ambient.d.ts").write_text(AMBIENT, encoding="utf-8")
    result = subprocess.run(
        [tsc, "--noEmit", "--strict", "--target", "es2017", "--lib", "dom,esnext", "--module", "esnext",
         "--moduleResolution", "node", "--isolatedModules", "ambient.d.ts", "accounts/accountsApi.ts"],
        cwd=str(src), capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
