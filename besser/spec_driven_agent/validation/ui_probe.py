"""Phase 3: open every screen of a built frontend in a headless browser.

The other checks build the frontend and drive the backend over HTTP, but none
renders a page: a bundle that builds and then dies on mount, a screen whose
data call answers 500, or a list that never shows the records the API holds
passes all of them. After the build has passed, this check creates records
through the app's own API (the create probe of ``constructibility.py``, on a
scratch SQLite database), boots the backend on that database, serves the build
output under its base path the way the delivered app's server does
(``scaffold_repair.delivered_api_routes``: the paths it forwards to the backend,
index.html for any other path the build does not hold) and opens each screen in
a fresh tab of a headless Chromium (``ui_probe_driver.mjs``, the DevTools
protocol over Node's own WebSocket). Then, in a browser context of its own, it
fills in and submits the create forms of those screens (``ui_probe_forms.mjs``).

In an app with BESSER's accounts it does so signed in, as the account the create
probe made, after one look at the first screen signed out. When it cannot sign in,
a ``not checked:`` warning says that it saw only the page to sign in on.

Screens are the router's paths read from the source (nested routes resolved),
``/`` first, plus same-origin links found on the opened pages that match a
declared route, up to :data:`MAX_SCREENS`. Paths with parameters are opened only
when a page links to them.

Every finding is a ``screen warning:`` naming the route and, when the router
names it, the page's source file: an uncaught exception, a page that shows
nothing, React Router's error page, a 4xx or 5xx, a console error, and a
created record the API lists whose text no opened screen's page text or form
fields contain. One starting ``not checked:`` says what the check could not look
at. A screen that throws
and shows nothing, for a reason of the app's own (not a backend or a script the
check could not reach), is also returned as a blocker candidate for the trace.

A create form whose save is refused for a reason the check's own values cannot be,
and a page that shows a record it just saved only once it is loaded again, are
warnings too. A refusal in doubt (a duplicate, a rule, a login, a picker the check
does not use) is a ``not checked:`` note.

Two findings block. ``screen api route:``, when none of the screens' data
requests reached the backend because the delivered server answered them with
index.html, or because they asked an address that is no public one for the
backend's own routes: that is the driver's own observation, not an inference: no
screen of the app gets data. ``screen crash:``, when every screen the check
opened, and it opened all it meant to, is a blocker candidate: the app shows a
blank page wherever it is opened (campaign 2026-12-09: an ``AuthProvider`` never
mounted, a ``<BrowserRouter>`` inside another). One failing screen among working
ones stays a warning.

Optional by construction: with no browser, no Node.js or no sandbox the result
is one ``screens: not run (...)`` note.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from typing import NamedTuple
from urllib.parse import urlsplit

from besser.spec_driven_agent.repair.scaffold_repair import delivered_api_routes
from besser.spec_driven_agent.settings import AgentSettings
from besser.spec_driven_agent.validation.acceptance import _blank_literals
from besser.spec_driven_agent.validation.frontend_forms import _DYNAMIC, _attr, _jsx_tags, _path_text
from besser.spec_driven_agent.validation.frontend_resolution import _read, _walk
from besser.spec_driven_agent.validation.sign_in import has_accounts

logger = logging.getLogger(__name__)

WARNING_PREFIX = "screen warning:"
# No data request of the opened screens reached the backend: the delivered server answered them with
# index.html, or they asked a private address for its routes (a blocker).
API_ROUTE_PREFIX = "screen api route:"
# Every opened screen threw and showed nothing (a blocker).
CRASH_PREFIX = "screen crash:"
NOT_RUN_PREFIX = "screens: not run"
# Opens a warning that says what the check could not look at, not what the app does.
COVERAGE = "not checked:"
# Opens a warning about controls a phone's user does not see.
OFF_PHONE = "these controls are outside the screen of a phone"
# The trace key of screens that threw and showed nothing (see the module docstring).
BLOCKER_CANDIDATES = "screen_blocker_candidates"

MAX_SCREENS = 25
SCREEN_SECONDS = 15
TOTAL_SECONDS = 150
# Of those, the most the create forms get once the screens were opened, all frontends together.
FORMS_SECONDS = 60
# The least one frontend gets while that lasts: ui_probe_forms.mjs starts no form with under 12 seconds left.
_FORMS_MIN_SECONDS = 15
_BACKEND_BOOT_SECONDS = 30
# Beyond the driver's own deadline: its watchdog prints the report and exits first.
_PROCESS_SLACK_SECONDS = 15
_MIN_SECONDS = 20

_DRIVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui_probe_driver.mjs")
_MARKER = "BESSER_SCREEN_REPORT:"
_BUILD_OUTPUT_DIRS = ("dist", "build", "out")
_SOURCE_EXT = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
_RESOLVE_EXT = (".tsx", ".ts", ".jsx", ".js")
_BACKEND_SKIP = ("node_modules", "__pycache__", ".besser_snapshot", "dist", "build", "data", ".besser_*", "*.db")
_DEFAULT_BACKEND_PORT = 8000
_MAX_BACKEND_PORTS = 4

# Chromium-family browsers, by the names their packages install.
_BROWSER_NAMES = ("chromium-headless-shell", "chromium", "chromium-browser", "google-chrome",
                  "google-chrome-stable", "microsoft-edge", "msedge", "chrome")
_WINDOWS_BROWSERS = (r"Google\Chrome\Application\chrome.exe", r"Microsoft\Edge\Application\msedge.exe",
                     r"Chromium\Application\chrome.exe")

_HASH_ROUTER = re.compile(r"\b(?:HashRouter|createHashRouter)\b")
_OBJECT_ROUTER = re.compile(r"\b(?:createBrowserRouter|createHashRouter|createMemoryRouter|useRoutes)\b")
_OBJECT_PATH = re.compile(r"""\bpath\s*:\s*(['"`])([^'"`]*)\1""")
_OBJECT_ELEMENT = re.compile(r"""\belement\s*:\s*(<[^,}]*)|\bComponent\s*:\s*([A-Z][\w$]*)""")
_ROUTE_TOKEN = re.compile(r"<Route\b|</Route\s*>")
_LITERAL = re.compile(r"""\s*(['"`])([^'"`]*)\1\s*""")
_BASENAME = re.compile(r"""\bbasename\s*[=:]\s*\{?\s*(['"`])(/[^'"`]*)\1""")
_COMPONENT = re.compile(r"<\s*([A-Z][\w$]*)")
_IDENTIFIER = re.compile(r"\s*([A-Z][\w$]*)\s*$")
_LOCAL_ORIGIN = re.compile(r"https?://(?:(?:[\w-]+\.)*localhost|127\.0\.0\.1)(?::(\d{2,5}))?(?![\w.])")
# The same port on the host the page was opened on, as the generated client names it:
# `http://${location.hostname||"localhost"}:8000`, or the parts joined with "+".
_PAGE_HOST_ORIGIN = re.compile(
    r"(?:https?:|\bprotocol(?:\}|\s*\+\s*[\"']))//(?:\$\{|[\"']\s*\+)[^`;\n]{0,120}?\bhostname\b"
    r"[^`;\n]{0,40}?[\"'}]:(\d{2,5})(?!\d)")
_DATA_REQUESTS = ("Fetch", "XHR", "EventSource")
_ASSET_REF = re.compile(r"""(?:src|href)\s*=\s*["'](/[^"'?#]+)""")
_BUILD_ENV_FILES = (".env", ".env.local", ".env.production", ".env.production.local")  # read by ``vite build``
# A backend failing because the sandbox has no network: Python's and the HTTP clients' wording.
_NETWORK_ERROR = re.compile(
    r"Name or service not known|Temporary failure in name resolution|getaddrinfo failed|nodename nor servname"
    r"|Network is unreachable|No route to host|ConnectError|ConnectTimeout|NewConnectionError"
    r"|Failed to establish a new connection|URLError|ConnectionRefusedError|gaierror", re.I)
# The create probe's own text samples (``constructibility._sample``): distinctive, so a screen
# showing one shows that record.
_SAMPLE_TEXT = re.compile(r"^(?:p\d+-|probe-\d+-)")
# Its links and phone numbers carry its number too, but a screen may show only a link's label, or group the digits.
_SAMPLE_LINK = re.compile(r"^(?:https://example\.com/probe/\d+|\+1\d{10})$")

# Boots the generated FastAPI app as the runbook's ``.besser_probe.py up`` does.
_SERVE = (
    "import os, sys\n"
    "sys.path.insert(0, os.getcwd())\n"
    "import main_api\n"
    "app = getattr(main_api, 'app', None)\n"
    "if app is None:\n"
    "    app = next((v for v in vars(main_api).values()\n"
    "                if hasattr(v, 'openapi') and hasattr(v, 'routes')), None)\n"
    "if app is None:\n"
    "    raise SystemExit('main_api defines no FastAPI app')\n"
    "import uvicorn\n"
    "uvicorn.run(app, host='127.0.0.1', port=int(sys.argv[1]), log_level='warning')\n"
)


def not_run(reason: str) -> str:
    """The single note of a screen check that did not run: an unknown, never a blocker."""
    return f"{NOT_RUN_PREFIX} ({reason})"


def find_browser() -> str | None:
    """A Chromium-family browser on this machine, or ``None``. Never downloads one."""
    for name in _BROWSER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    if os.name == "nt":
        for base in filter(None, (os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"),
                                  os.environ.get("LOCALAPPDATA"))):
            for rel in _WINDOWS_BROWSERS:
                path = os.path.join(base, rel)
                if os.path.isfile(path):
                    return path
    return None


# ------------------------------------------------------------------ routes


class _Routes(NamedTuple):
    visit: list[str]                  # literal paths, opened in this order
    declared: list[tuple[str, str]]   # (regex source, page file or "") for every declared path
    hash: bool
    basename: str | None              # the router's literal basename, if it declares one
    computed: bool                    # some route's path is computed, so ``declared`` is incomplete


def _route_pattern(path: str) -> str:
    """A router path as an anchored regex; ``:param`` and computed parts match one segment."""
    parts = []
    for segment in (path.rstrip("/") or "/").split("/")[1:]:
        if segment == "*":
            parts.append("(?:/.*)?")
        elif segment.startswith(":") and segment.endswith("?"):
            parts.append("(?:/[^/]+)?")
        elif segment.startswith(":") or _DYNAMIC in segment:
            parts.append("/[^/]+")
        else:
            parts.append("/" + re.escape(segment))
    return "^" + "".join(parts) + "/?$"


def _route_path(expr: str | None, parent: str) -> str | None:
    """A route's full path: a relative literal is joined to its parent route's path."""
    if not expr:
        return None
    literal = _LITERAL.fullmatch(expr)
    if literal and not literal.group(2).startswith("/"):
        expr = "'" + (parent.rstrip("/") + "/" + literal.group(2)) + "'"
    return _path_text(expr)


def _resolve_import(spec: str, importer: str, project: str) -> str | None:
    if spec.startswith("@/"):
        base = os.path.join(project, "src", spec[2:])
    elif spec.startswith("."):
        base = os.path.join(os.path.dirname(importer), spec)
    else:
        return None
    base = os.path.normpath(base)
    for candidate in (base, *(base + ext for ext in _RESOLVE_EXT),
                      *(os.path.join(base, "index" + ext) for ext in _RESOLVE_EXT)):
        if os.path.isfile(candidate):
            return candidate
    return None


def _component_file(name: str, text: str, importer: str, project: str) -> str:
    """The file defining component ``name`` as seen from ``importer``; ``importer`` itself when local."""
    quoted = r"""(['"])([^'"]+)\1"""
    for pattern in (rf"\bimport\s+{name}\b[^;'\"]*?\bfrom\s*{quoted}",
                    rf"\bimport\s*(?:[\w$]+\s*,\s*)?\{{[^}}]*\b{name}\b[^}}]*\}}\s*from\s*{quoted}",
                    rf"\b{name}\s*=\s*(?:React\.)?lazy\(\s*(?:async\s*)?\(\s*\)\s*=>\s*import\(\s*{quoted}"):
        found = re.search(pattern, text)
        if found:
            return _resolve_import(found.group(2), importer, project) or ""
    if re.search(rf"\b(?:function|class|const|let|var)\s+{name}\b", text):
        return importer
    return ""


def _element_file(expr: str | None, text: str, importer: str, project: str) -> str:
    """The page an ``element``/``component`` expression renders: its last component, the innermost."""
    if not expr:
        return ""
    names = _COMPONENT.findall(expr) or _IDENTIFIER.findall(expr)
    return _component_file(names[-1], text, importer, project) if names else ""


def _jsx_routes(text: str, full: str, project: str, add) -> bool:
    """``<Route>`` elements, a nested element's relative path joined to its ancestors'.

    True when a route's path is computed (``path={entity.path}``).
    """
    tags = {start: attrs for start, attrs, _ in _jsx_tags(text, "Route")}
    stack: list[str] = []
    computed = False
    for token in _ROUTE_TOKEN.finditer(text):
        if token.group().startswith("</"):
            if stack:
                stack.pop()
            continue
        attrs = tags.get(token.start(), "")
        parent = stack[-1] if stack else ""
        expr = _attr(attrs, "path")
        path = _route_path(expr, parent)
        computed = computed or (expr is not None and path is None)
        element = _element_file(_attr(attrs, "element") or _attr(attrs, "component"), text, full, project)
        if path:
            add(path, element)
        elif re.search(r"(?<![\w-])index(?![\w-])", attrs):
            add(parent or "/", element)  # an index route renders its parent's path
        if not attrs.rstrip().endswith("/"):
            stack.append(path or parent)
    return computed


def _object_routes(text: str, full: str, project: str, add) -> None:
    """Route objects (``createBrowserRouter``), a child's relative path joined to its parents'."""
    matches = list(_OBJECT_PATH.finditer(text))
    if not matches:
        return
    blanked = _blank_literals(text)
    starts = {match.start(): match for match in matches}
    enclosing: dict[int, tuple[int, ...]] = {}
    stack: list[int] = []
    for index, char in enumerate(blanked):
        if index in starts:
            enclosing[index] = tuple(stack)
        if char == "{":
            stack.append(index)
        elif char == "}" and stack:
            stack.pop()
    owner = {braces[-1]: start for start, braces in enclosing.items() if braces}
    full_path: dict[int, str] = {}
    for start in sorted(enclosing):
        match = starts[start]
        ancestors = [owner[brace] for brace in enclosing[start][:-1] if brace in owner and owner[brace] in full_path]
        parent = full_path[ancestors[-1]] if ancestors else ""
        path = _route_path(match.group(0).split(":", 1)[1], parent)
        if not path:
            continue
        full_path[start] = path
        element = _OBJECT_ELEMENT.search(text, match.end(), match.end() + 300)
        add(path, _element_file((element.group(1) or element.group(2)) if element else None, text, full, project))


def discover_routes(project: str) -> _Routes:
    """The screens a frontend's router declares, read from its source."""
    declared: dict[str, tuple[str, str]] = {}
    hash_router = False
    basename = None
    computed = False

    def add(path: str, file: str) -> None:
        if path in ("*", "/*") or not path.startswith("/"):
            return  # a catch-all is the not-found page
        rel = os.path.relpath(file, project).replace("\\", "/") if file else ""
        if path not in declared or (rel and not declared[path][1]):
            declared[path] = (_route_pattern(path), rel)

    for folder, files in _walk(project):
        for name in sorted(files):
            full = os.path.join(folder, name)
            if name == "ui_components.json":
                try:
                    pages = json.loads(_read(full)).get("pages") or []
                except (ValueError, AttributeError):
                    pages = []
                for page in pages if isinstance(pages, list) else []:
                    if isinstance(page, dict) and isinstance(page.get("route_path"), str):
                        add(page["route_path"], "")
                continue
            if not name.endswith(_SOURCE_EXT):
                continue
            text = _read(full)
            if "Route" not in text and "path" not in text:
                continue
            hash_router = hash_router or bool(_HASH_ROUTER.search(text))
            found = _BASENAME.search(text)
            basename = basename or (found.group(2).rstrip("/") if found else None)
            computed = _jsx_routes(text, full, project, add) or computed
            if _OBJECT_ROUTER.search(text):
                _object_routes(text, full, project, add)
    visit = ["/"] + sorted(path for path in declared
                           if path != "/" and _DYNAMIC not in path and ":" not in path and "*" not in path)
    return _Routes(visit, list(declared.values()), hash_router, basename, computed)


# ------------------------------------------------------------------ the build


def _build_output(project: str) -> str | None:
    """The build's output folder: the newest of dist/build/out holding an index.html."""
    found = [(os.path.getmtime(os.path.join(project, name, "index.html")), os.path.join(project, name))
             for name in _BUILD_OUTPUT_DIRS if os.path.isfile(os.path.join(project, name, "index.html"))]
    return max(found)[1] if found else None


def _build_base(site: str) -> str:
    """The base path the build serves its files under (``vite build --base /app/``): ``/`` or ``/app/``.

    Read from the absolute asset URLs in its index.html: the prefix whose rest is a built file.
    """
    counts: Counter = Counter()
    for ref in _ASSET_REF.findall(_read(os.path.join(site, "index.html"))):
        parts = ref.split("/")
        for index in range(1, len(parts)):
            if os.path.isfile(os.path.join(site, *parts[index:])):
                counts["/".join(parts[:index]) + "/"] += 1
                break
    return counts.most_common(1)[0][0] if counts else "/"


def _bundle_backend_ports(site: str) -> list[int]:
    """The local ports the built bundle names, most named first; ``[8000]`` when it names none.

    A build-time API address and the code's fallback (``VITE_API_URL || "http://localhost:8000"``, or
    port 8000 of the page's host) both stay in the bundle, so the backend answers on each of them.
    """
    counts: Counter = Counter()
    for folder, _, files in os.walk(site):
        for name in files:
            path = os.path.join(folder, name)
            if name.endswith((".js", ".mjs", ".html")) and os.path.getsize(path) < 10_000_000:
                text = _read(path)
                counts.update(int(port) for origin in (_LOCAL_ORIGIN, _PAGE_HOST_ORIGIN)
                              for port in origin.findall(text) if port)
    ports = [port for port, _ in counts.most_common() if 0 < port < 65536]
    return ports[:_MAX_BACKEND_PORTS] or [_DEFAULT_BACKEND_PORT]


# --------------------------------------------------------------- the data pass


def _payload_texts(attempt: dict) -> tuple[set[str], set[str]]:
    """The create probe's own samples in the payload of a create, lower-cased: all of them, and those a
    screen for the record should show (a text the API requires)."""
    payload = attempt.get("payload")
    texts, expected = set(), set()
    for field, value in payload.items() if isinstance(payload, dict) else ():
        if not isinstance(value, str) or len(value) < 6:
            continue
        if _SAMPLE_TEXT.match(value) and field not in (attempt.get("optional") or ()):
            expected.add(value.lower())
        elif _SAMPLE_TEXT.match(value) or _SAMPLE_LINK.match(value):
            texts.add(value.lower())
    return texts | expected, expected


def _seed(backend: str, database: str, output_dir: str, domain_model, timeout: float,
          env: dict | None = None) -> tuple[dict, dict]:
    """Create records through the app's API with the create probe, into ``database``. ``env`` gets
    the placeholders the app needed to start.

    ``({entity: {"path": create path, "texts": [...], "expected": [...]}}, {entity: why not checked})``;
    see ``_payload_texts``.
    """
    from besser.spec_driven_agent.execution.process import _safe_subprocess_env
    from besser.spec_driven_agent.validation.constructibility import _model_actions, _run_probe, abstract_entities
    from besser.spec_driven_agent.validation.invariant_rules import valid_values

    env = _safe_subprocess_env() if env is None else env
    report = _run_probe(backend, dict(env), _model_actions(domain_model),
                        abstract_entities(domain_model), workspace=output_dir, database=database,
                        timeout=timeout, values=valid_values(domain_model), screen_data=True)
    env.update(report.get("placeholder_environment") or {})
    if report.get("boot") != "ok":
        return {}, {"*": f"the create probe could not run the app ({_first_line(report.get('error') or report.get('boot'))})"}
    created, skipped = {}, {}
    for entity, entry in sorted((report.get("entities") or {}).items()):
        attempts = [a for a in entry.get("attempts") or [] if a.get("outcome") == "created"]
        found = [_payload_texts(attempt) for attempt in attempts]
        texts, expected = sorted({t for all_, _ in found for t in all_}), sorted({t for _, own in found for t in own})
        if not attempts:
            skipped[entity] = _refusal(entry)
        elif "{" in str(entry.get("path")):
            skipped[entity] = "its list route needs a parent record"
        elif not texts:
            skipped[entity] = "it has no text field to look for"
        else:
            created[entity] = {"path": entry["path"], "texts": texts, "expected": expected}
    return created, skipped


def _refusal(entry: dict) -> str:
    """Why the create probe has no record of an entity: its guessed sample, not the app, is in question."""
    needs = sorted({str(pair[1]) for pair in entry.get("unresolved") or [] if len(pair) > 1})
    if needs:
        return f"the check could not first create the {' and '.join(needs)} it needs"
    status = next((a.get("status") for a in reversed(entry.get("attempts") or []) if a.get("status")), None)
    return "the check's sample was refused" + (f" ({status})" if status else "")


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _route_serves(route: str, path: str) -> bool:
    from besser.spec_driven_agent.planning.mutation_inventory import route_serves

    return route_serves(route, path)


def _data_findings(label: str, created: dict, skipped: dict, listed: dict, screens: list[dict]) -> list[str]:
    """Records the API lists whose text no opened screen's page text or form fields contain."""
    issues, unchecked = [], dict(skipped)
    for entity, record in sorted(created.items()):
        path = record["path"]
        state = listed.get(entity) or {}
        if not state.get("listed"):
            unchecked[entity] = (f"GET {path} answered {state['status']}" if state.get("status") not in (None, 200)
                                 else f"GET {path} does not return it")
            continue
        if any(set(record["texts"]) & set(screen.get("found") or []) for screen in screens):
            continue
        if not record["expected"]:
            unchecked[entity] = "its only text is optional or a link, and no opened screen shows it"
            continue
        loading = [screen["route"] for screen in screens
                   if any(call.get("method") == "GET" and _route_serves(path, call.get("path", ""))
                          for call in screen.get("calls") or [])]
        where = (f"screens that load GET {path}: {_listed(loading, 5)}" if loading
                 else f"no opened screen loads GET {path}")
        issues.append(f"{WARNING_PREFIX} {label} created {_article(entity)} {entity} through the API (POST {path}) "
                      f"and the API lists it, but its text ({_listed(record['expected'], 2)}) was not found in the "
                      f"page text or form fields of any of the {len(screens)} opened screen(s); {where}")
    if unchecked:
        issues.append(f"{WARNING_PREFIX} {label} {COVERAGE} records on the screens: "
                      + "; ".join(f"{entity} ({why})" if entity != "*" else why
                                  for entity, why in sorted(unchecked.items())))
    return issues


# ------------------------------------------------------------------ findings


def _delivery_findings(label: str, delivered, screens: list[dict]) -> list[str]:
    """The blocker when no data request of any screen reached the backend through the delivered
    server, and the ``server.proxy`` entries that server cannot forward."""
    issues = []
    fallbacks = [f"{call.get('method')} {call.get('path')}" for screen in screens for call in screen.get("fallbacks") or []]
    if fallbacks and not any(screen.get("routed") for screen in screens):
        fix = ("List the paths the app calls in server.proxy of the Vite config (plain path keys such as '/order', "
               "or '/api' with a rewrite that removes it; BESSER writes nginx.conf from them)" if delivered.besser
               else f"Make {delivered.source} forward them to the backend")
        issues.append(
            f"{API_ROUTE_PREFIX} {label} no data request of the {len(screens)} opened screen(s) reached the backend: "
            f"{_listed(fallbacks, 5)} got the web app's index.html, because {delivered.source} forwards none of these "
            f"paths to the backend, so once deployed no screen gets data. {fix}, or read the API address from "
            "import.meta.env.VITE_API_URL.")
    dev_proxied = [f"{call.get('method')} {call.get('path')}"
                   for screen in screens for call in screen.get("dev_proxied") or []]
    if dev_proxied and not delivered.known:
        issues.append(f"{WARNING_PREFIX} {label} {COVERAGE} whether the deployed app's server forwards the API paths "
                      f"its screens call on its own address ({_listed(dev_proxied, 5)}) to the backend: "
                      f"{delivered.why or 'nothing in the output says how the build is served'}, so the check sent "
                      "them to the backend as `npm run dev` does")
    if delivered.skipped:
        issues.append(f"{WARNING_PREFIX} {label} the delivered server cannot forward these server.proxy entries of "
                      f"the Vite config to the backend: {_listed(delivered.skipped, 5)}")
    return issues


def _address_findings(label: str, project: str, port: int, routes: list[str], screens: list[dict]) -> list[str]:
    """The blocker when no data request of any screen reached the backend and they asked a private address
    for its ``routes`` ("GET /order/") instead, unless the build's .env files give the app that address."""
    if any(screen.get("routed") or screen.get("fallbacks") for screen in screens):
        return []
    called: dict[str, list[tuple[str, str]]] = {}
    for request in (request for screen in screens for request in screen.get("requests") or []):
        if request.get("type") in _DATA_REQUESTS and "error" in request and _is_private(request.get("url")):
            url = urlsplit(request["url"])
            called.setdefault(f"{url.scheme}://{url.netloc}", []).append((request.get("method"), url.path))
    declared = [route.partition(" ") for route in routes]
    configured = "\n".join(_read(os.path.join(project, name)) for name in _BUILD_ENV_FILES)
    return [
        f"{API_ROUTE_PREFIX} {label} no data request of the {len(screens)} opened screen(s) reached the backend: they "
        f"asked {address} for {_listed([' '.join(call) for call in calls], 5)}, routes of the app's own backend. That "
        f"address exists only on some networks, so in any other browser no screen gets data. Make every request use "
        f"import.meta.env.VITE_API_URL || `http://${{window.location.hostname}}:{port}` (the host the page was opened "
        "on: on a phone, localhost is the phone) unless the user has set another address in the app. "
        f"If the request asks for {address} by default, keep it, but as VITE_API_URL of the build (.env.production), "
        "not in the code."
        for address, calls in called.items()
        if address not in configured and all(
            any(method == verb and _route_serves(route, path) for verb, _, route in declared) for method, path in calls)]


def _shown_url(url: str) -> str:
    """A request URL without the check's own origin: ``/books/?page=1``."""
    return re.sub(r"^https?://[^/]+", "", url or "") or "/"


def _first_line(text) -> str:
    return (str(text or "").strip().splitlines() or [""])[0][:200]


def _host(url: str) -> str:
    try:
        return urlsplit(url or "").hostname or ""
    except ValueError:
        return ""


def _is_local(url: str) -> bool:
    host = _host(url)
    return host in ("localhost", "127.0.0.1") or host.endswith(".localhost")


def _is_private(url: str) -> bool:
    """Whether no public service can be at ``url``: a private or reserved address, or a name outside
    the public DNS. The app's own machine is none."""
    host = _host(url)
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return bool(host) and not _is_local(url) and ("." not in host or host.endswith((".local", ".internal")))
    return not (address.is_global or address.is_loopback or address.is_unspecified)


def _listed(items: list[str], limit: int = 3) -> str:
    items = list(dict.fromkeys(items))
    return ", ".join(items[:limit]) + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def _screen_findings(screen: dict, sample_records: bool, server: str = "") -> tuple[list[str], list[str], str]:
    """One opened screen's warning parts, the parts that say what was not checked, and why it is a
    blocker candidate ("" when not). ``sample_records``: the check created records before opening it;
    ``server``: what serves the delivered build."""
    # The browser asks for /favicon.ico on its own; the app never requested it. An image at a sample text is no
    # broken one: the check wrote that text into the record's image field.
    requests = [r for r in screen.get("requests") or [] if not _shown_url(r.get("url")).startswith("/favicon.ico")
                and not (r.get("type") == "Image" and _SAMPLE_TEXT.match(str(r.get("url")).rsplit("/", 1)[-1]))]
    exceptions = screen.get("exceptions") or []
    parts, coverage = [], []
    seconds = round((screen.get("ms") or 0) / 1000, 1)
    backend_down = any(r.get("own") and r.get("unreachable") for r in requests)
    script_missing = any(r.get("type") == "Script" and "status" not in r and not _is_local(r.get("url", ""))
                         for r in requests)
    cause = (" (the app's backend was not reachable)" if backend_down
             else " (an external script could not load without a network)" if script_missing else "")
    shown = screen.get("rendered") is not False
    thrown = [e for e in exceptions if not e.get("promise")]
    candidate = ""
    if thrown:
        first = _first_line(thrown[0].get("text")) + (f" (+{len(thrown) - 1} more)" if len(thrown) > 1 else "")
        if shown:
            parts.append(f"an uncaught {first} was thrown while the page loaded; the page still rendered")
        else:
            parts.append(f"an uncaught {first} was thrown and the page showed nothing{cause}")
            candidate = "" if cause else first
    elif not shown:
        data = "the check's sample records" if sample_records else "an empty database"
        user = "the administrator signed in" if screen.get("signed_in") else "no signed-in user"
        parts.append(f"the page showed nothing with {user} and {data} "
                     f"(no text and no control after {seconds}s){cause}" if screen.get("idle")
                     else f"nothing shown yet after {seconds}s with requests still pending")
    elif not screen.get("idle") and not screen.get("error"):
        # A request still open, or a fetch loop that never stops (the count tells which).
        parts.append(f"the page did not settle within {seconds}s ({screen.get('request_count', 0)} requests)")
    if screen.get("error_page") is not None:
        parts.append("the page shows React Router's error page"
                     + (f": {_first_line(screen['error_page'])}" if screen["error_page"] else ""))
    sandbox_network = bool(_NETWORK_ERROR.search(screen.get("backend_log") or ""))
    server_errors = [f"{r.get('method')} {_shown_url(r.get('url'))} answered {r['status']}"
                     for r in requests if isinstance(r.get("status"), int) and r["status"] >= 500
                     and r.get("own") and not r.get("unreachable")]
    if server_errors and sandbox_network:
        coverage.append(f"{_listed(server_errors)} in the sandbox (no network there; the backend log shows a "
                        "connection error)")
    elif server_errors:
        parts.append(f"{_listed(server_errors)} from the app's backend")
    refused = [f"{r.get('method')} {_shown_url(r.get('url'))} answered {r['status']}"
               for r in requests if isinstance(r.get("status"), int) and 400 <= r["status"] < 500]
    if refused:
        parts.append(_listed(refused))
    others = [f"{r.get('method')} {_shown_url(r.get('url'))} answered {r['status']}"
              for r in requests if isinstance(r.get("status"), int) and r["status"] >= 500 and not r.get("own")]
    if others:
        parts.append(_listed(others))
    unreachable = [f"{r.get('method')} {_shown_url(r.get('url'))}" for r in requests
                   if r.get("own") and r.get("unreachable")]
    if unreachable:
        # The check's own backend did not answer: says nothing about the screen.
        coverage.append(f"the backend was not reachable for {_listed(unreachable)}")
    unanswered = [f"{r.get('method')} {r.get('url')}" for r in requests
                  if "error" in r and _is_local(r.get("url", "")) and not r.get("own")]
    if unanswered:
        parts.append(f"nothing answered {_listed(unanswered)}")
    rejections = [e for e in exceptions if e.get("promise")]
    if rejections:
        parts.append(f"unhandled promise rejection: {_first_line(rejections[0].get('text'))}"
                     + (f" (+{len(rejections) - 1} more)" if len(rejections) > 1 else ""))
    fallbacks = [f"{call.get('method')} {call.get('path')}" for call in screen.get("fallbacks") or []]
    if fallbacks:
        parts.append(f"{_listed(fallbacks)} got the web app's index.html, not the API: {server or 'the delivered server'} "
                     "forwards no route there to the backend")
    console = screen.get("console_errors") or []
    if console:
        parts.append(f"{len(console)} console error(s), first: {_first_line(console[0])}")
    if screen.get("error"):
        coverage.append(f"the check could not finish this screen: {_first_line(screen['error'])}")
    if screen.get("phone_unanswered"):
        coverage.append("the page did not answer after its window became as narrow as a phone's (a script that hangs or "
                        "opens a dialog on resize), so its controls were not looked at there")
    return parts, coverage, candidate


def _form_findings(label: str, routes: _Routes, rel: str, forms: list[dict]) -> list[str]:
    """Create forms the backend refused, and pages that do not show the record they saved."""
    issues, told = [], set()
    for form in forms:
        route, path = form["route"], form["path"]
        file = _matching_file(route, routes, rel)
        key = (file or route, path, form.get("form_id"))
        if key in told:  # one page serving two routes ("/x" and "/x/new")
            continue
        where = f"{label} route {route}" + (f" ({file})" if file else "")
        if form["status"] >= 400:
            fields = _listed([f"'{name}'" for name in form["missing"]], 5)
            told.add(key)
            issues.append(
                f"{WARNING_PREFIX} {where}: the create form may be unable to save: with the fields the check could fill "
                f"in, POST {path} answered {form['status']}"
                + (f" because the request has no {fields}, which the backend requires. If the page has no way to "
                   "enter it, add one" if fields else ""))
        elif form.get("shown_after_reload"):
            told.add(key)
            issues.append(
                f"{WARNING_PREFIX} {where}: the create form saved a record (POST {path} answered {form['status']}) but "
                "the page did not show it until it was loaded again; load the list again after a save")
    return issues


def _phone_findings(label: str, routes: _Routes, rel: str, screens: list[dict]) -> list[str]:
    """The controls that lie outside a phone's window, in one finding: a menu every page has is one defect."""
    pages: dict[str, list[str]] = {}
    for screen in screens:
        for control in (screen.get("phone") or {}).get("controls") or []:
            pages.setdefault(control, []).append(screen.get("route") or "/")
    groups: dict[tuple, list[str]] = {}
    for control, where in pages.items():
        groups.setdefault(tuple(where), []).append(f"'{control}'")
    if not groups:
        return []
    opened = sum(1 for screen in screens if screen.get("phone"))

    def named(where: tuple) -> str:
        if len(where) == opened > 1:
            return f"every page ({opened})"
        shown = [f"{route} ({file})" if (file := _matching_file(route, routes, rel)) else route for route in where]
        return _listed(shown)

    parts = [f"{_listed(controls, 6)} on {named(where)}"
             for where, controls in sorted(groups.items(), key=lambda group: -len(group[0]))]
    wider = max((screen.get("phone") or {}).get("wider") or 0 for screen in screens)
    return [f"{WARNING_PREFIX} {label} {OFF_PHONE} (390 px wide"
            + (f"; the pages are up to {wider} px wider" if wider else "") + "): "
            + "; ".join(parts[:4]) + (f"; and {len(parts) - 4} more groups" if len(parts) > 4 else "")
            + ". Let rows of links, buttons and fields wrap, and put a wide table in a box of its own that scrolls "
              "sideways (overflow-x: auto)"]


def _matching_file(route: str, routes: _Routes, rel: str) -> str:
    """The workspace-relative page file serving ``route`` ("" if unknown)."""
    for pattern, page in routes.declared:
        if page and re.match(pattern, route):
            return page if rel == "." else f"{rel}/{page}"
    return ""


# ------------------------------------------------------------------ running it


def _remove(folder: str) -> None:
    """Delete the scratch folder; on Windows a closing browser can hold its profile for a moment."""
    for _ in range(20):
        shutil.rmtree(folder, ignore_errors=True)
        if not os.path.exists(folder):
            return
        time.sleep(0.25)
    logger.warning("Screen check: could not remove %s", folder)


def _last_report(stdout: str) -> dict | None:
    for line in reversed((stdout or "").splitlines()):
        if line.startswith(_MARKER):
            try:
                return json.loads(line[len(_MARKER):])
            except ValueError:
                continue
    return None


def _run_driver(config: dict, *, workspace: str, work: str, env: dict, timeout: float) -> dict:
    """Run the Node driver in the run sandbox; its report, or ``{"not_run": reason}``. Never raises.

    The driver prints its report after every screen, so a run stopped midway keeps
    the screens already opened (``stopped`` says why).
    """
    from besser.spec_driven_agent.execution.process import timeout_cause
    from besser.spec_driven_agent.execution.sandbox import SandboxUnavailable, run_confined

    node = shutil.which("node")
    if not node:
        return {"not_run": "Node.js is not available"}
    config_path = os.path.join(work, "config.json")
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle)
    try:
        result = run_confined([node, _DRIVER, config_path], workspace=workspace, writable=[work],
                              cwd=work, env=env, timeout=timeout)
    except SandboxUnavailable as exc:
        return {"not_run": str(exc)}
    except subprocess.TimeoutExpired as exc:  # also the run's own stop (a subclass)
        why = timeout_cause(exc, f"timed out after {int(timeout)}s")
        partial = _last_report(exc.output if isinstance(exc.output, str) else "")
        return {**partial, "stopped": why} if partial and partial.get("screens") else {"not_run": why}
    except OSError as exc:
        return {"not_run": f"could not be launched: {exc}"}
    report = _last_report(result.stdout)
    if report is not None:
        return report
    tail = [line for line in (result.stderr or "").splitlines() if line.strip()]
    return {"not_run": (tail[-1] if tail else "no report")[:300]}


def _probe_project(output_dir: str, rel: str, browser: str, backend: str | None, domain_model,
                   deadline: float, forms_seconds: float = FORMS_SECONDS) -> dict:
    from besser.spec_driven_agent.execution.process import _safe_subprocess_env
    from besser.spec_driven_agent.validation.app_environment import set_databases
    from besser.spec_driven_agent.validation.constructibility import (
        _PROBE_PASSWORD, _PROBE_USERNAME, _SETUP_CODE,
    )
    from besser.utilities.workspace_fs import copytree_plain

    project = os.path.join(output_dir, rel)
    label = f"[{rel}]"
    result = {"issues": [], "screens": [], "candidates": [], "forms": [], "forms_seconds": 0.0}
    site = _build_output(project)
    if site is None:
        if os.path.isdir(os.path.join(project, ".next")):
            result["issues"].append(not_run(
                f"{label} Next.js server build .next/ requires a Node runtime; "
                "static index.html probe not applicable"
            ))
        else:
            result["issues"].append(not_run(f"{label} the build wrote no index.html to serve"))
        return result
    routes = discover_routes(project)
    ports = _bundle_backend_ports(site)
    base = _build_base(site)
    work = tempfile.mkdtemp(prefix="besser_screens_")
    created, skipped = {}, {}
    try:
        copytree_plain(site, os.path.join(work, "site"))
        env = _safe_subprocess_env()
        backend_config = None
        if backend:
            app_dir = os.path.join(work, "app")
            copytree_plain(backend, app_dir, _BACKEND_SKIP)
            database = os.path.join(work, "screens.db")
            created, skipped = _seed(backend, database, output_dir, domain_model,
                                     max(5.0, (deadline - time.monotonic()) / 2), env)
            set_databases(env, "sqlite:///" + database.replace("\\", "/"))
            env["SETUP_CODE"] = _SETUP_CODE
            backend_config = {"argv": [sys.executable, "-u", "-c", _SERVE, str(ports[0])], "cwd": app_dir,
                              "env": {}, "port": ports[0], "ready_path": "/openapi.json",
                              "boot_ms": _BACKEND_BOOT_SECONDS * 1000,
                              "seed": [{"entity": entity, "path": record["path"], "texts": record["texts"]}
                                       for entity, record in created.items()],
                              "sign_in": ({"username": _PROBE_USERNAME, "password": _PROBE_PASSWORD, "setup_code": _SETUP_CODE}
                                          if has_accounts(backend) else None)}
        os.makedirs(os.path.join(work, "profile"))
        delivered = delivered_api_routes(output_dir, project)
        timeout = deadline - time.monotonic()
        total_ms = int(max(timeout - _PROCESS_SLACK_SECONDS, 5) * 1000)
        config = {
            "site": os.path.join(work, "site"), "base": base,
            "prefix": routes.basename if routes.basename is not None else base.rstrip("/"),
            "browser": browser, "profile": os.path.join(work, "profile"),
            # The run sandbox leaves Chromium no namespace of its own to sandbox renderers in.
            "browser_args": ["--no-sandbox"] if sys.platform.startswith("linux") else [],
            "backend": backend_config, "own_ports": ports, "routes": routes.visit, "hash": routes.hash,
            "serving": {"known": delivered.known, "locations": delivered.locations},
            # Links are followed only to declared routes, unless some route is computed.
            "route_patterns": [] if routes.computed else [pattern for pattern, _ in routes.declared],
            "markers": sorted({text for record in created.values() for text in record["texts"]}),
            "max_screens": MAX_SCREENS, "screen_ms": SCREEN_SECONDS * 1000, "forms_ms": int(forms_seconds * 1000),
            # The driver's time ends at a time of day set here, at its launch, not ``total_ms`` after
            # its process starts: on a loaded server that start has come 13 to 63 s late, and the driver
            # was then stopped from outside before it could report. ``total_ms`` is the most it takes.
            "total_ms": total_ms, "deadline_at_ms": int(time.time() * 1000) + total_ms,
        }
        report = _run_driver(config, workspace=output_dir, work=work, env=env, timeout=timeout)
    except OSError as exc:
        report = {"not_run": f"could not prepare the check: {exc}"}
    finally:
        _remove(work)
    issues = result["issues"]
    if "not_run" in report:
        issues.append(not_run(f"{label} {report['not_run']}"))
        return result
    backend_state = report.get("backend") or {}
    if backend_state.get("status") == "port_in_use":
        issues.append(not_run(f"{label} port {backend_state.get('port')} the build calls is in use"))
        return result
    screens = report.get("screens") or []
    if report.get("error") and not screens:
        issues.append(not_run(f"{label} {report['error']}"))
        return result
    if report.get("timed_out") and not screens:  # no screen opened is not a check, whoever stopped it
        issues.append(not_run(f"{label} the time limit stopped the check before it opened a screen"))
        return result
    if backend and backend_state.get("status") != "up":
        issues.append(f"{WARNING_PREFIX} {label} {COVERAGE} the backend did not start for the screen check "
                      f"({backend_state.get('status')}): {_first_line(backend_state.get('log'))}")
    if backend_state.get("signed_in") is False:
        issues.append(f"{WARNING_PREFIX} {label} {COVERAGE} the screens behind the sign-in: the check could not sign in "
                      "to the app, so it saw only the page to sign in on")
    for screen in screens:
        route = screen.get("route") or "/"
        file = _matching_file(route, routes, rel)
        where = f"{label} route {route}" + (f" ({file})" if file else "") + (
            " signed out" if screen.get("signed_out") else "")
        parts, coverage, candidate = _screen_findings(screen, bool(created), delivered.source)
        if parts:
            issues.append(f"{WARNING_PREFIX} {where}: " + "; ".join(parts))
        if coverage:
            issues.append(f"{WARNING_PREFIX} {where}: {COVERAGE} " + "; ".join(coverage))
        if candidate:
            result["candidates"].append({"project": rel, "route": route, "file": file, "exception": candidate})
        result["screens"].append({"project": rel, "route": route, "file": file,
                                  "rendered": screen.get("rendered") is True,
                                  "seconds": round((screen.get("ms") or 0) / 1000, 1)})
    issues.extend(_phone_findings(label, routes, rel, screens))
    issues.extend(_form_findings(label, routes, rel, report.get("forms") or []))
    result["forms"] = report.get("forms") or []
    result["forms_seconds"] = (report.get("forms_ms") or 0) / 1000
    if report.get("forms_cut") == "screens":
        issues.append(f"{WARNING_PREFIX} {label} {COVERAGE} some screens for create forms (the time for the forms ran out)")
    elif report.get("forms_cut"):
        issues.append(f"{WARNING_PREFIX} {label} {COVERAGE} some create forms (their time ran out, the page never went "
                      "quiet, a label was unclear, a button was disabled or not one the check presses, a field could "
                      "not be filled in, no save reached the app's backend, the refusal can come from the values the "
                      "check used, or the page can show the record later)")
    left = report.get("unvisited") or []
    stop = report.get("stopped") or ("the time limit" if report.get("timed_out") else report.get("error"))
    if screens and not (left or stop) and len(result["candidates"]) == len(screens):
        crashed = result["candidates"]
        pages = [candidate["file"] for candidate in crashed if candidate["file"]]
        issues.append(
            f"{CRASH_PREFIX} {label} every one of the {len(screens)} opened screen(s) threw an uncaught error while "
            f"loading and showed nothing, so the app is a blank page wherever it is opened: "
            f"{crashed[0]['exception']} on {_listed([candidate['route'] for candidate in crashed], 5)}"
            + (f" ({_listed(pages, 5)})" if pages else "")
            + ". An error every screen throws usually comes from what wraps them all: the entry file, the router, "
              "or a context provider a page reads")
    issues.extend(_delivery_findings(label, delivered, screens))
    if backend_state.get("status") == "up" and not (left or stop):
        issues.extend(_address_findings(label, project, ports[0], backend_state.get("routes") or [], screens))
    if backend and screens:
        issues.extend(_data_findings(label, created, skipped, backend_state.get("seeded") or {}, screens))
    if stop:
        issues.append(f"{WARNING_PREFIX} {label} {COVERAGE} {_first_line(stop)} stopped the check after {len(screens)} "
                      "screen(s)" + (f"; not opened: {_listed(left, 5)}" if left else ""))
    return result


def collect_screen_report(output_dir: str, projects: list[str], *, timeout: float = TOTAL_SECONDS,
                          domain_model=None) -> dict:
    """Open the screens of each built frontend in ``projects`` (workspace-relative folders).

    One deadline, ``min(timeout, TOTAL_SECONDS)``, covers every project.
    ``{"issues": [...], "screens": [...], "candidates": [...], "forms": [...],
    "seconds": float}``. Never raises.
    """
    started = time.monotonic()
    deadline = started + min(timeout, TOTAL_SECONDS)
    report = {"issues": [], "screens": [], "candidates": [], "forms": []}
    if not AgentSettings().llm_screen_check:
        report["issues"].append(not_run("turned off on this server"))
    elif not (browser := find_browser()):
        report["issues"].append(not_run("no browser available"))
    else:
        from besser.spec_driven_agent.validation.constructibility import _fastapi_backends

        backends = _fastapi_backends(output_dir)
        forms_left = FORMS_SECONDS
        for index, rel in enumerate(projects):
            if deadline - time.monotonic() < _MIN_SECONDS:
                report["issues"].append(not_run(f"[{rel}] no time left in the run"))
                continue
            forms_seconds = min(forms_left, max(forms_left / (len(projects) - index), _FORMS_MIN_SECONDS))
            try:
                found = _probe_project(output_dir, rel, browser, backends[0] if backends else None,
                                       domain_model, deadline, forms_seconds)
            except Exception as exc:  # a crash of this check must not stop Phase 3
                logger.warning("Screen check crashed on %s", rel, exc_info=True)
                found = {"issues": [not_run(f"[{rel}] it crashed: {type(exc).__name__}")], "screens": [],
                         "candidates": [], "forms": []}
            forms_left = max(0, forms_left - found.get("forms_seconds", 0))
            for key in report:
                report[key].extend(found[key])
    report["seconds"] = round(time.monotonic() - started, 1)
    logger.info("Screen check: %d screen(s) opened and %d create form(s) submitted in %.1fs, %d blocker candidate(s)",
                len(report["screens"]), len(report["forms"]), report["seconds"], len(report["candidates"]))
    return report
