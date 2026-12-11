"""A delivered Vite frontend that calls a fixed local backend address is a blocker.

Once the app is deployed (its Docker image, a test link, Render) a page that calls
``http://localhost:8000`` calls the visitor's own machine and shows no data. The
screen check cannot see it: it starts the backend on the ports the bundle names.
Run 8n7j23palr8n delivered such a frontend and its test link showed no data, so a
literal the deterministic rewrite (``scaffold_repair``) cannot convert must reach
the fix loop. Everything it converts, or that already reads ``VITE_API_URL``, is fine.
"""

import json

import pytest

from besser.spec_driven_agent.repair.scaffold_repair import ensure_frontend_scaffold
from besser.spec_driven_agent.validation.api_address import API_ADDRESS_PREFIX, collect_api_address_issues
from besser.spec_driven_agent.validation.issues import _classify_issue

_PACKAGE_JSON = {"dependencies": {"react": "^18.3.1"}, "devDependencies": {"vite": "^5.4.8"}}
# What makes import.meta.env typecheck in a Vite TypeScript project.
_VITE_ENV = {"src/vite-env.d.ts": '/// <reference types="vite/client" />\n'}


def _frontend(root, files: dict, package_json=None):
    frontend = root / "frontend"
    frontend.mkdir()
    (frontend / "package.json").write_text(json.dumps(package_json or _PACKAGE_JSON), encoding="utf-8")
    for rel, text in files.items():
        path = frontend / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return str(root)


@pytest.mark.parametrize("source", [
    "export const one = (id) => fetch(`http://localhost:8000/order/${id}/`);\n",
    'export const list = () => fetch("http://127.0.0.1:8000/hotels/").then((r) => r.json());\n',
    'const urls = { hotels: "http://localhost:8000/hotels" };\n',
], ids=["template-interpolation", "fetch-literal", "object-value"])
def test_a_local_address_the_rewrite_cannot_convert_is_a_blocker(tmp_path, source):
    issues = collect_api_address_issues(_frontend(tmp_path, {"src/api.ts": source}))

    assert len(issues) == 1, issues
    assert issues[0].startswith(f"{API_ADDRESS_PREFIX} frontend/src/api.ts:1 ")
    assert "VITE_API_URL" in issues[0]
    assert _classify_issue(issues[0]).severity == "blocker"


@pytest.mark.parametrize("files", [
    # Shapes the rewrite converts: the sweep and packaging repair them for free.
    {"src/api.ts": 'export const API_BASE: string = "http://localhost:8000";\n', **_VITE_ENV},
    {"src/api.js": "const BASE_URL = 'http://127.0.0.1:8000/api';\n"},
    {"src/api.js": "export const api = axios.create({ baseURL: 'http://localhost:8000' });\n"},
    # Code that already reads VITE_API_URL keeps the address only as its fallback.
    {"src/client.ts": 'export const API_BASE_URL: string = String(import.meta.env.VITE_API_URL || '
                      '"http://localhost:8000").replace(/\\/+$/, "");\n'},
    {"src/api.ts": "const API =\n  import.meta.env.VITE_API_URL ??\n  'http://localhost:8000';\n"},
    {"src/api.ts": "const API = import.meta.env.VITE_API_URL\n  ? import.meta.env.VITE_API_URL\n"
                   "  : 'http://localhost:8000';\n"},
    # A fallback a statement away from the read of the variable.
    {"src/api.ts": "const env = import.meta.env.VITE_API_URL;\n"
                   "export const API_BASE = env ?? 'http://localhost:8000/api';\n"},
    {"src/api.ts": "const env = import.meta.env.VITE_API_URL;\n"
                   "export function apiBase() {\n  if (env) return env;\n  return 'http://localhost:8000';\n}\n"},
    # Not a call to the backend: the dev server's proxy, a comment, a test, prose, a link.
    {"vite.config.ts": "export default { server: { proxy: { '/api': 'http://localhost:8000' } } };\n"},
    {"src/api.ts": "// the API runs on http://localhost:8000\n/* 'http://localhost:8000' */\nexport {};\n"},
    {"src/api.test.ts": "expect(url).toBe('http://localhost:8000/hotels');\n"},
    {"src/Help.tsx": 'export const Help = () => <p>{"Start the API on http://localhost:8000 first."}</p>;\n'},
    {"src/Footer.tsx": 'export const Footer = () => <a href="http://localhost:8000/docs">API docs</a>;\n'},
], ids=["ts-annotation", "path-suffix", "axios", "generator-client", "multi-line-nullish", "ternary",
        "variable-fallback", "function-fallback", "vite-proxy", "comments", "test-file", "prose", "docs-link"])
def test_no_finding_for_what_the_rewrite_converts_or_what_is_not_an_api_call(tmp_path, files):
    assert collect_api_address_issues(_frontend(tmp_path, files)) == []


def test_a_repaired_frontend_has_no_finding(tmp_path):
    root = _frontend(tmp_path, {"src/api.ts": 'export const API_BASE: string = "http://localhost:8000";\n',
                                **_VITE_ENV})
    ensure_frontend_scaffold(root)
    assert collect_api_address_issues(root) == []


@pytest.mark.parametrize("files", [
    # Without Vite's types, tsc rejects import.meta.env: the rewrite leaves the file alone.
    {"src/api.ts": 'export const API_BASE: string = "http://localhost:8000";\n'},
    # ``as const`` is allowed only on a literal.
    {"src/api.ts": 'export const API_BASE = "http://localhost:8000" as const;\n', **_VITE_ENV},
], ids=["no-vite-types", "as-const"])
def test_a_typescript_base_the_rewrite_must_leave_is_reported_and_left(tmp_path, files):
    root = _frontend(tmp_path, files)
    ensure_frontend_scaffold(root)

    assert (tmp_path / "frontend" / "src" / "api.ts").read_text(encoding="utf-8") == files["src/api.ts"]
    issues = collect_api_address_issues(root)
    assert len(issues) == 1 and issues[0].startswith(f"{API_ADDRESS_PREFIX} frontend/src/api.ts:1 ")
    assert 'reference types="vite/client"' in issues[0]


def test_a_frontend_that_is_not_vite_is_not_checked(tmp_path):
    # Next.js and the like have their own way to pass the address.
    root = _frontend(tmp_path, {"src/api.ts": 'fetch("http://localhost:8000/hotels");\n'},
                     package_json={"dependencies": {"next": "^14", "react": "^18"}})
    assert collect_api_address_issues(root) == []


def test_the_finding_names_each_file_once_with_its_first_lines(tmp_path):
    source = "".join(f'export const get{i} = () => fetch("http://localhost:8000/r{i}");\n' for i in range(5))
    issues = collect_api_address_issues(_frontend(tmp_path, {"src/api.ts": source, "src/b.ts": source}))
    assert [issue.split(" ")[2] for issue in issues] == ["frontend/src/api.ts:1", "frontend/src/b.ts:1"]
    assert "lines 1, 2, 3 and 2 more" in issues[0]
