"""A login component on a page (``src/accounts/SignInPanel.tsx``): signed out, a person sees that page and no other."""
import json
import re
import subprocess

import pytest

from besser.BUML.metamodel.gui.dashboard import LoginComponent
from besser.generators.react import ReactGenerator
from tests.generators.react.test_accounts import CLASSES, FILES, PAGES
from tests.generators.react.test_api_client import _tsc

BOTH = "google,microsoft"


def login(providers=BOTH, **attributes):
    return {"type": "login", "attributes": {"id": "login", "data-providers": providers, **attributes}}


@pytest.fixture
def generate(build_app, tmp_path):
    """The generated ``src`` of an app with these pages, with accounts unless said otherwise."""
    def run(pages, accounts=True, **options):
        app = build_app(CLASSES, pages)
        folder = tmp_path / "app"
        ReactGenerator(app.domain, app.gui_model, output_dir=str(folder), accounts=accounts, **options).generate()
        return folder / "src"
    return run


def _constants(src):
    gate = (src / "accounts" / "AccountGate.tsx").read_text(encoding="utf-8")
    return {name: json.loads(value) for name, value in re.findall(r"^(?:export )?const ([A-Z_]+)\b[^=]* = (.*);$", gate, re.M)}


def test_the_page_shows_what_the_component_says(generate):
    src = generate({**PAGES, "Welcome": [login()]})
    page = (src / "pages" / "Welcome.tsx").read_text(encoding="utf-8")
    assert 'import { SignInPanel } from "../accounts/SignInPanel";' in page
    assert '<SignInPanel id="login" title="Sign in" providers={["google", "microsoft"]} />' in page
    assert _constants(src) == {"LOGIN_PAGES": ["/welcome"], "START_PAGE": "/customers",
                               "NEXT_PAGE": {"path": "/customers", "name": "Customers"}}
    assert sorted(path.name for path in (src / "accounts").iterdir()) == sorted(
        [*FILES, "SignInPanel.tsx", "providers.ts", "signIn.css"])


@pytest.mark.parametrize("component, shown", [
    (login("", **{"data-title": "Members"}), '<SignInPanel id="login" title="Members" />'),
    (login("google", **{"data-title": "", "data-password": "false"}),
     '<SignInPanel id="login" providers={["google"]} password={false} />'),
])
def test_the_settings_of_the_component(generate, component, shown):
    src = generate({**PAGES, "Welcome": [{"tagName": "div", "components": [component]}]})
    assert shown in (src / "pages" / "Welcome.tsx").read_text(encoding="utf-8")


def test_a_start_page_to_sign_in_on_is_the_first_and_leads_on(generate):
    src = generate({"Home": {"components": [login()], "id": "home"}, "About": [login("")], **PAGES})
    assert _constants(src) == {"LOGIN_PAGES": ["/home", "/about"], "START_PAGE": "/home",
                               "NEXT_PAGE": {"path": "/customers", "name": "Customers"}}
    src = generate({"Home": [login()]})
    assert _constants(src)["NEXT_PAGE"] is None


def test_a_page_called_as_the_panel_gets_another_name(generate):
    src = generate({"Sign in panel": [login()]})
    assert "const SignInPanelPage: React.FC" in (src / "pages" / "SignInPanelPage.tsx").read_text(encoding="utf-8")


def test_only_on_the_page_of_a_record_the_app_keeps_its_own_screen(generate, caplog):
    record = {"id": "page-customer", "record_class": "cls-Customer", "route_path": "/customer", "components": [login()]}
    src = generate({**PAGES, "Customer": record})
    if "RecordProvider" not in (src / "App.tsx").read_text(encoding="utf-8"):
        pytest.fail("the page is not one of a record")
    gate = (src / "accounts" / "AccountGate.tsx").read_text(encoding="utf-8")
    assert "LOGIN_PAGES" not in gate and ": <SignedOut />;" in gate
    assert "only on the page of one record" in caplog.text


def test_pages_generated_alone_say_that_nobody_can_sign_in(generate, caplog):
    src = generate({**PAGES, "Welcome": [login()]}, accounts=False)
    page = (src / "pages" / "Welcome.tsx").read_text(encoding="utf-8")
    assert ('<p id="login">Nobody can sign in here: this app was generated without its backend. Generate the full web app '
            'instead.</p>') in page
    assert not (src / "accounts").exists() and "AccountGate" not in (src / "index.tsx").read_text(encoding="utf-8")
    assert "needs the backend with accounts" in caplog.text


def test_without_the_component_no_file_knows_of_providers(generate):
    src = generate(PAGES)
    assert sorted(path.name for path in (src / "accounts").iterdir()) == sorted(FILES)
    for name in FILES:
        text = (src / "accounts" / name).read_text(encoding="utf-8")
        assert "rovider" not in text and "LOGIN_PAGES" not in text and "{%" not in text and "[[" not in text, name


def test_the_metamodel_and_the_page_have_the_same_providers(generate):
    src = generate({"Home": [login()]})
    panel = (src / "accounts" / "SignInPanel.tsx").read_text(encoding="utf-8")
    marks = panel[panel.index("const MARKS"):panel.index("const FirstAccount")]
    assert re.findall(r"^  (\w+): \(", marks, re.M) == LoginComponent("x", ["google", "microsoft"]).providers


# ── the half of the sign-in that the page does (providers.ts) ───────────────
PAGE = """
const log: any[] = [], sent: any[] = [];
const useSyncExternalStore = (_: any, read: any) => read();
const errorText = (err: any) => "error " + err.status;
let answers: any = () => ({ access_token: "t1", expires_at: "later" });
const apiRequest = async (...asked: any[]): Promise<any> => { sent.push(asked); return answers(); };
const setSession = (...session: any[]) => log.push(session);
(globalThis as any).window = {
  btoa, crypto: globalThis.crypto,
  location: { hash: HASH, pathname: "/", search: "", assign: (url: string) => log.push(url) },
  history: { replaceState: (_: any, __: any, url: string) => log.push("at " + url) },
  sessionStorage: {
    getItem: (key: string) => kept[key] ?? null,
    setItem: (key: string, value: string) => { kept[key] = value; },
    removeItem: (key: string) => { delete kept[key]; },
  },
};
"""
KEPT = {"besser.sign-in": json.dumps({"secret": "s1", "address": "/customers?page=2"})}


@pytest.fixture
def returned(generate, run_ts):
    """Runs ``script`` in a page opened with this hash, and returns what it logged."""
    source = (generate({"Home": [login()]}) / "accounts" / "providers.ts").read_text(encoding="utf-8")
    source = re.sub(r"^import\b[^;]*;$", "", source, flags=re.M)

    def run(hash_="", kept=KEPT, script="", before=""):
        given = f"const HASH = {json.dumps(hash_)}, kept: Record<string, string> = {json.dumps(kept)};"
        return run_ts(f"{given}\n{PAGE}\n{before}\n{source}\n{script}\nawait new Promise((done) => setTimeout(done, 20));\n"
                      "console.log(JSON.stringify([log, sent, useReturn(), kept]));\n", name="providers.mts")
    return run


def test_back_from_the_provider_the_code_leaves_the_address_and_opens_the_session(returned):
    log, sent, state, kept = returned("#sign-in=c1")
    assert log == ["at /customers?page=2", ["t1", "later"]]
    assert sent == [["POST", "/auth/exchange", {"body": {"code": "c1", "verifier": "s1"}}]]
    assert state == {"busy": False, "problem": ""} and kept == {}


def test_a_code_this_window_did_not_ask_for_opens_nothing(returned):
    log, sent, state, _ = returned("#sign-in=c1", kept={})
    assert (log, sent) == (["at /"], []) and "began in another window" in state["problem"]


def test_a_code_the_api_refuses_is_told(returned):
    log, _, state, _ = returned("#sign-in=c1", before="answers = () => { throw { status: 400 }; };")
    assert log == ["at /customers?page=2"] and state == {"busy": False, "problem": "error 400"}


@pytest.mark.parametrize("reason, said", [("not_invited", "Ask its administrator"), ("cancelled", "You stopped"),
                                          ("failed", "did not work"), ("constructor", "did not work")])
def test_a_reason_is_told_in_words(returned, reason, said):
    log, sent, state, kept = returned(f"#sign-in-problem={reason}")
    assert log == ["at /customers?page=2"] and sent == [] and kept == {}
    assert said in state["problem"], state


def test_an_ordinary_address_is_left_alone(returned):
    assert returned("#sign-in-here") == [[], [], {"busy": False, "problem": ""}, KEPT]


def test_leaving_for_the_provider_keeps_the_secret_here(returned):
    script = 'await signInWith({ id: "google", label: "Google", start: "http://api/start" }, "/customers");'
    (address,), _, _, kept = returned(kept={}, script=script)
    kept = json.loads(kept["besser.sign-in"])
    import base64
    import hashlib
    challenge = base64.urlsafe_b64encode(hashlib.sha256(kept["secret"].encode()).digest()).rstrip(b"=").decode()
    assert address == f"http://api/start?challenge={challenge}" and kept["address"] == "/customers"
    assert len(kept["secret"]) == 43

    log, _, state, _ = returned(kept={}, script=script, before="(window as any).crypto = {};")
    assert log == [] and "https" in state["problem"]


def test_every_reason_of_the_backend_has_words(generate):
    import besser.generators.backend as backend
    from pathlib import Path

    template = (Path(backend.__file__).parent / "templates" / "sign_in_providers.py.j2").read_text(encoding="utf-8")
    reasons = set(re.findall(r'_Refused\(\s*"(\w+)"', template)) | set(re.findall(r'"(\w+)" if refused|else "(\w+)"\)\n', template)[0])
    providers = (generate({"Home": [login()]}) / "accounts" / "providers.ts").read_text(encoding="utf-8")
    told = set(re.findall(r'^  \["(\w+)", [`"]', providers, re.M))
    assert reasons - {""} - told <= {"failed"}, "failed has the words for whatever is not named"


# ── how it looks ────────────────────────────────────────────────────────────
def test_the_panel_has_the_colours_the_screens_are_checked_with(generate):
    accounts = generate({"Home": [login()]}) / "accounts"
    colours = [set(re.findall(r"var\(--bsr-([\w-]+), (#\w{6})\)", (accounts / name).read_text(encoding="utf-8")))
               for name in ("signIn.css", "accounts.css")]
    assert colours[0] and colours[0] <= colours[1]


def test_the_panel_fits_on_a_phone(generate, lay_out):
    src = generate({"Home": [login()]})
    css = "".join((src / name).read_text(encoding="utf-8") for name in ("index.css", "accounts/accounts.css", "accounts/signIn.css"))
    sizes, wide, panel = lay_out(css, """<style>body { margin: 0 }</style><section class="bsr-runtime accounts-panel"><h2>Sign in</h2>
<div class="accounts-providers"><button class="accounts-button">Continue with Microsoft</button><p class="accounts-or">or</p>
<button class="accounts-other">Sign in with a user name</button></div>
<form><input class="bsr-control"><button class="bsr-submit">Sign in</button></form><a class="bsr-submit" href="#">Go to Customers</a>
</section>""", """[[...document.querySelectorAll("button, input, a")].map((e) => {
  const { width, height, right } = e.getBoundingClientRect(); return [width, height, right]; }),
  document.documentElement.scrollWidth, document.querySelector("section").getBoundingClientRect().left]""")
    assert len(sizes) == 5 and all(width >= 44 and height >= 44 and right <= 382 for width, height, right in sizes), sizes
    assert wide <= 390 and panel == 8


@pytest.mark.parametrize("providers", ["", BOTH])
def test_the_calls_type_check(generate, providers):
    from tests.generators.react.test_accounts import AMBIENT

    tsc = _tsc()
    src = generate({"Home": [login(providers)]})
    (src / "ambient.d.ts").write_text(AMBIENT, encoding="utf-8")
    result = subprocess.run(
        [tsc, "--noEmit", "--strict", "--target", "es2017", "--lib", "dom,esnext", "--module", "esnext",
         "--moduleResolution", "node", "--isolatedModules", "ambient.d.ts", "accounts/accountsApi.ts"],
        cwd=str(src), capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
