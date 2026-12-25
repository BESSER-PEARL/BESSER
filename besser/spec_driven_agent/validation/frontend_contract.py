"""Static correctness checks over the LLM-authored frontend.

Two defect classes, both blocker-worthy because they leave the UI visibly
broken whatever the request was: a router with no home route (the app opens
blank) and a submit handler that does nothing (the form is dead). Plus a
method button wired to another entity's table, which sends the wrong id.

Both checks read only ``output_dir`` and depend on ``frontend_bindings``.
"""

from __future__ import annotations

import bisect
import os
import re as _re

from pygments.lexers import JsxLexer, TsxLexer, TypeScriptLexer
from pygments.token import Comment, String

from besser.spec_driven_agent.validation.frontend_bindings import literal_component_props
from besser.spec_driven_agent.validation.frontend_forms import _attr, _jsx_tags
from besser.spec_driven_agent.validation.frontend_source import match_bracket
from besser.spec_driven_agent.validation.python_source import walk_app_tree


def _method_button_source_issues(output_dir: str) -> list[str]:
    """A method button whose id comes from a table of another entity.

    E.g. a Bill page's ``registerPayment`` button copied into Booking.tsx and
    rebound to the Booking table posts
    ``/bill/<booking id>/methods/registerPayment/``. The generated
    ``TableBlock`` names its entity in ``dataBinding``, so the mismatch is a
    one-file check; a button whose table is not on the page is left alone.
    """
    issues: list[str] = []
    for root, files in walk_app_tree(output_dir):
        for fname in files:
            if not fname.endswith((".tsx", ".jsx")):
                continue
            fpath = os.path.join(root, fname)
            rel = os.path.relpath(fpath, output_dir).replace("\\", "/")
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except OSError:
                continue
            tables: dict[str, str] = {}
            buttons: list[tuple[int, dict]] = []
            for start, component, props in literal_component_props(content):
                if component == "TableBlock":
                    binding = props.get("dataBinding")
                    entity = binding.get("entity") if isinstance(binding, dict) else None
                    tid = props.get("id")
                    if isinstance(tid, str) and isinstance(entity, str):
                        tables[tid] = entity
                else:
                    buttons.append((start, props))
            for start, props in buttons:
                endpoint = props.get("endpoint")
                source = props.get("instanceSourceTableId")
                if not isinstance(endpoint, str) or not isinstance(source, str):
                    continue
                route_entity = endpoint.strip("/").split("/")[0].lower()
                table_entity = tables.get(source)
                if not route_entity or table_entity is None or table_entity.lower() == route_entity:
                    continue
                label = props.get("label") or endpoint
                line_no = content.count("\n", 0, start) + 1
                issues.append(
                    f"frontend contract: {rel} line {line_no}: method button "
                    f"'{label}' posts to "
                    f"/{route_entity}/ but takes its id from table "
                    f"'{source}', which lists {table_entity} rows - the "
                    f"request would carry a {table_entity} id where a "
                    f"{route_entity} id is required. Bind it to a {route_entity} "
                    f"table (or move it to the {route_entity} page)."
                )
    return issues


_DATA_ROUTER = _re.compile(r"\b(?:create(?:Browser|Hash|Memory)Router|useRoutes)\s*\(")
# JSX in .js files is the norm for generated React apps; the plain JS lexer
# reads an apostrophe in JSX text as the start of a string.
_LEXERS = {".js": JsxLexer, ".jsx": JsxLexer, ".ts": TypeScriptLexer, ".tsx": TsxLexer}


def _non_code_spans(rel: str, text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of every comment and string or template literal in ``text``."""
    spans: list[tuple[int, int]] = []
    offset = 0
    lexer = _LEXERS.get(os.path.splitext(rel)[1].lower(), JsxLexer)(stripnl=False, ensurenl=False)
    for token, value in lexer.get_tokens(text):
        if token in Comment or token in String:
            spans.append((offset, offset + len(value)))
        offset += len(value)
    # The lexer rewrites \r and a BOM; offsets that no longer line up mask nothing.
    return spans if offset == len(text) else []


def _in_code(spans: list[tuple[int, int]], offset: int) -> bool:
    index = bisect.bisect_right(spans, (offset, float("inf"))) - 1
    return index < 0 or not spans[index][0] <= offset < spans[index][1]


class _CodeFiles:
    """The frontend files, with each file's comments and literals lexed on first use."""

    def __init__(self, files: list[tuple[str, str]]):
        self.files = files
        self._spans: dict[str, list[tuple[int, int]]] = {}

    def in_code(self, rel: str, text: str, offset: int) -> bool:
        if rel not in self._spans:
            self._spans[rel] = _non_code_spans(rel, text)
        return _in_code(self._spans[rel], offset)

    def search(self, pattern: str, flags: int = 0) -> bool:
        """Whether ``pattern`` matches, starting in code, in any file."""
        return any(self.in_code(rel, text, match.start())
                   for rel, text in self.files for match in _re.finditer(pattern, text, flags))


def _route_may_serve_home(code: _CodeFiles) -> bool:
    """A route that is an index route, serves "/", or has a computed path.

    A computed path (``path={ROUTES.HOME}``, ``path: ROUTES.HOME``) may be
    "/", so the check cannot decide and stays silent.
    """
    for rel, text in code.files:
        for start, attrs, top in _jsx_tags(text, "Route"):
            if not code.in_code(rel, text, start):
                continue
            if _re.search(r"(?:^|\s)index\b", top):  # anywhere among the attributes
                return True
            expr = _attr(attrs, "path")
            if expr is None:
                continue  # layout route
            literal = _re.fullmatch(r"\s*(['\"`])(.*)\1\s*", expr, _re.S)
            if literal is None or "${" in literal.group(2) or literal.group(2) == "/":
                return True
    return code.search(_DATA_ROUTER.pattern) and code.search(r"\bpath\s*:\s*[A-Za-z_$`]")


# Platform objects whose create*/update* methods make no request.
_NOT_AN_API = r"(?:document|window|globalThis|Object|Reflect|URL|React|ReactDOM|crypto|navigator)"
_HTTP_WRITE_CALL = _re.compile(
    r"""method\s*:\s*['"](?:post|put|patch)['"]"""  # fetch(url, { method: 'POST' })
    r"""|\.(?:post|put|patch)\s*\("""                # axios.post(...), client.put(...)
    rf"""|\b(?!{_NOT_AN_API}\.)\w+\.(?:create|update)\w*\s*\(""",  # api.createBook(...)
    _re.IGNORECASE)
_ONCLICK_HANDLER = _re.compile(
    r"onClick\s*=\s*\{\s*(?:(\w+)\s*\}|(?:async\s*)?\(\s*\w*\s*\)\s*=>\s*(?:await\s+)?(\w+)\s*\()")


# Source that runs outside the browser. A server in JavaScript is told by a framework's route file, or by code that
# starts it (``serve`` as a function of its own, not a method), exports a write handler or registers one.
_SERVER_LANGUAGES = (".py", ".java", ".kt", ".go", ".rb", ".php", ".cs", ".rs", ".ex", ".scala")
_SERVER_ROUTE_FILE = _re.compile(r"(?:^|/)(?:pages/api/.+|app/(?:.+/)?route)\.[jt]sx?$")
_SERVER_CODE = _re.compile(
    r"\.listen\("
    r"|(?:(?<![.\w])(?<!function )|\b(?:Deno|Bun)\.)serve\s*\("
    r"|\bexport\s+(?:async\s+)?function\s+(?:POST|PUT|PATCH)\b"
    r"|\bexport\s+const\s+(?:POST|PUT|PATCH)\b[^=\n]*=\s*[^\s'\"`]"
    r"|\.(?:post|put|patch)\(\s*(['\"`])[^'\"`]*\1\s*,\s*(?:async\b|function\b|\([^()]*\)\s*=>)")


def _saved_by_a_button(content: str, onsubmit_at: int) -> bool:
    """The ``<form>`` whose onSubmit is at ``onsubmit_at`` holds a button whose
    onClick handler, defined in this file, makes an HTTP write call."""
    end = content.find("</form>", onsubmit_at)
    form = content[onsubmit_at:len(content) if end < 0 else end]
    for match in _ONCLICK_HANDLER.finditer(form):
        name = match.group(1) or match.group(2)
        definition = _re.search(
            rf"(?:\b(?:const|let|var)\s+{name}\s*=\s*(?:async\s*)?(?:\([^)]*\)|\w+)\s*=>\s*"
            rf"|\bfunction\s+{name}\s*\([^)]*\)\s*)\{{", content)
        if not definition:
            continue
        close = match_bracket(content, definition.end() - 1)
        if close is not None and _HTTP_WRITE_CALL.search(content, definition.end(), close):
            return True
    return False


def _has_form_action_binding(code: _CodeFiles) -> bool:
    """Whether any JSX ``<form>`` or ``<Form>`` binds an expression ``action={...}`` in code."""
    for rel, text in code.files:
        for tag in ("form", "Form"):
            for start, attrs, _ in _jsx_tags(text, tag):
                if not code.in_code(rel, text, start):
                    continue
                expr = _attr(attrs, "action")
                if expr is None:
                    continue
                # Plain string literals (action="/submit" or action={"/submit"}) are plain HTML actions.
                if _re.fullmatch(r"\s*(['\"`]).*\1\s*", expr, _re.S):
                    continue
                stripped = expr.strip()
                if not stripped or _re.fullmatch(r"(?:async\s*)?\(?\s*\w*\s*\)?\s*=>\s*\{\s*\}", stripped):
                    continue
                return True
    return False


_USE_SERVER_DIRECTIVE = _re.compile(
    r"""(?:^|[;{])[^\S\n]*(['"])use server\1\s*(?:;|$)""",
    _re.MULTILINE,
)


def _has_use_server_directive(rel: str, text: str) -> bool:
    """Whether ``text`` has a statement-level ``'use server'`` directive in code."""
    if not _USE_SERVER_DIRECTIVE.search(text):
        return False
    lexer = _LEXERS.get(os.path.splitext(rel)[1].lower(), JsxLexer)(stripnl=False, ensurenl=False)
    pieces: list[str] = []
    for token, value in lexer.get_tokens(text):
        is_non_directive_string = (
            token in String
            and token not in String.Interpol
            and value not in ("'use server'", '"use server"')
        )
        if token in Comment or is_non_directive_string:
            pieces.append(" " + "\n" * value.count("\n"))
        else:
            pieces.append(value)
    return bool(_USE_SERVER_DIRECTIVE.search("".join(pieces)))


def collect_frontend_contract_issues(output_dir: str) -> list[str]:
    """High-precision correctness checks on the (LLM-authored) frontend.

    Only two defect classes are reported, both BLOCKER-worthy because
    they leave the UI visibly broken regardless of scope:

      1. Blank-on-load: a React Router config with no home ("/") route.
      2. Dead form: a <form> whose onSubmit is a no-op (and no button in
         it saves through its onClick handler), or a UI with forms but no
         HTTP write calls at all -- it cannot save. An app without a
         server whose handlers do something keeps its data in the browser.

    Deliberately conservative: named submit handlers and single-page
    (router-less) apps are NOT flagged, to avoid false blockers that
    would trigger needless auto-fix turns or mark good runs incomplete.
    Scope choices (delete button, nav bar, styling) stay guidance in the
    Phase-2 prompt, never enforced here.
    """
    issues: list[str] = []
    frontend_files: list[tuple[str, str]] = []  # (rel, content)
    has_server = False

    for root, files in walk_app_tree(output_dir):
        for fname in files:
            if not fname.endswith((".js", ".jsx", ".ts", ".tsx")):
                has_server |= fname.endswith(_SERVER_LANGUAGES)
                continue
            fpath = os.path.join(root, fname)
            rel = os.path.relpath(fpath, output_dir).replace("\\", "/")
            try:
                if os.path.getsize(fpath) > 1_000_000:
                    continue
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except Exception:
                continue
            has_server |= bool(_SERVER_ROUTE_FILE.search(rel) or _SERVER_CODE.search(content))
            low = content.lower()
            # Treat a file as frontend if it lives in a frontend/src tree
            # (where generated apps put components AND the react-less
            # services/api.js layer) or it clearly contains React/JSX.
            # This keeps the HTTP-write scan from missing api.js while
            # still ignoring stray backend/config JS.
            rel_low = rel.lower()
            is_frontend = (
                "frontend/" in rel_low
                or rel_low.startswith("src/")
                or "/src/" in rel_low
                or "react" in low
                or "<" in content
                or _has_use_server_directive(rel, content)
            )
            if not is_frontend:
                continue
            frontend_files.append((rel, content))

    if not frontend_files:
        return issues

    blob = "\n".join(c for _, c in frontend_files)

    # ---- Check 1: blank-on-load (router present, but no home route) ----
    # Route signals count only in code: a snippet in a string or comment routes nothing.
    code = _CodeFiles(frontend_files)
    uses_router = bool(
        code.search(r"<Route\b")
        or "react-router" in blob.lower()
        or code.search(r"createbrowserrouter", _re.IGNORECASE)
    )
    if uses_router:
        has_home = bool(
            code.search(r"""path\s*[=:]\s*['"]/['"]""")  # path="/" or path: "/"
            or code.search(r"<Route\s+index\b")          # <Route index .../>
            or code.search(r"\bindex\s*:\s*true\b")       # data-router index: true
            or code.search(r"<Navigate\b")                # redirect to a default
            or _route_may_serve_home(code)
        )
        if not has_home:
            route_file = next(
                (rel for rel, c in frontend_files
                 if _re.search(r"<Route\b", c) or "createbrowserrouter" in c.lower()),
                frontend_files[0][0],
            )
            issues.append(
                f"frontend contract: {route_file} defines routes but no home "
                f'route for "/", so the app renders blank on first load. Add a '
                f'route for path "/" (a home/index page or a <Navigate to="..."/> '
                f"redirect to the primary list page)."
            )

    # ---- Check 2a: no-op / preventDefault-only onSubmit handlers ----
    noop_onsubmit = _re.compile(
        r"onSubmit\s*=\s*\{\s*(?:async\s*)?"
        r"\(?\s*\w*\s*\)?\s*=>\s*"
        r"\{\s*(?:[\w.]*\.preventDefault\(\)\s*;?\s*)?\}"  # {} or { e.preventDefault(); }
        r"\s*\}"
    )
    onsubmit_prevent_only = _re.compile(
        r"onSubmit\s*=\s*\{\s*\(?\s*\w+\s*\)?\s*=>\s*[\w.]*\.preventDefault\(\)\s*\}"
    )
    has_working_handler = False
    for rel, content in frontend_files:
        dead = [m for pattern in (noop_onsubmit, onsubmit_prevent_only)
                for m in pattern.finditer(content)]
        has_working_handler |= len(_re.findall(r"\bonSubmit\s*=\s*\{", content)) > len(dead)
        if any(not _saved_by_a_button(content, m.start()) for m in dead):
            issues.append(
                f"frontend contract: {rel} has a form whose onSubmit does "
                f"nothing (an empty or preventDefault-only handler), so the form "
                f"cannot save. Wire onSubmit to call the backend (POST to create, "
                f"PUT to update) and refresh the list on success."
            )

    # ---- Check 2b: forms exist but the frontend never writes to the API ----
    has_form = bool(
        _re.search(r"<form\b", blob, _re.IGNORECASE) or "onsubmit" in blob.lower()
    )
    has_http_write = bool(
        _re.search(r"\bfetch\s*\(", blob)
        or "axios" in blob.lower()
        or _re.search(r"\.(post|put|patch)\s*\(", blob)
        or _re.search(r"""method\s*:\s*['"](post|put|patch)['"]""", blob, _re.IGNORECASE)
        or "xmlhttprequest" in blob.lower()
        or _re.search(r"\bmutation\b|\buseMutation\b", blob)  # GraphQL: its client sends the POST
    )
    has_server_action = bool(
        _has_form_action_binding(code)
        or any(_has_use_server_directive(rel, c) for rel, c in frontend_files)
        or code.search(r"\b(?:useActionState|useFormState)\s*\(")
    )
    # An app without a server (a calculator, notes kept in the browser, a hosted database) has nothing to
    # call: there a form is dead only when no handler does anything.
    saves_in_the_browser = has_working_handler and not has_server
    if has_form and not has_http_write and not has_server_action and not saves_in_the_browser:
        issues.append(
            "frontend contract: the frontend renders forms but makes no HTTP "
            "write calls (no fetch/axios POST/PUT anywhere), so nothing can be "
            "saved to the backend. Add API calls that POST/PUT form data to the "
            "REST endpoints and reload the affected list on success."
        )

    return issues
