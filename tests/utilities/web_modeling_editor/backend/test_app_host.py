"""Test links: a project's web app deployed to the app host, with no account and no stored state.

``FakeAppHost`` answers as the app host's deploy service does, through
``httpx.MockTransport``; the real web-app generator runs on a small project, and
a Spec-Driven Agent run is a workspace written in a temp directory and registered
as the worker registers one.
"""

import asyncio
import io
import json
import os
import shutil
import tarfile
import time
import zipfile

import httpx
import pytest
from pydantic import SecretStr

from besser.utilities.web_modeling_editor.backend.services.deployment import app_host, render_blueprint
from besser.utilities.web_modeling_editor.backend.services.exceptions import ValidationError
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartRunEntry,
    create_run_workspace,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import CLASS_DIAGRAM_MODEL

TOKEN = "app-host-token-for-tests"
APPS = "/besser_api/app-host/apps"


class FakeAppHost:
    """The app host's deploy service, keeping what it was sent."""

    def __init__(self):
        self.uploads = {}  # name -> archive bytes
        self.requests = []
        self.status = {}  # name -> GET answer
        self.reply = {}  # (method, name) -> status code to answer with instead

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error": "missing or wrong token"})
        name = request.url.path.rsplit("/", 1)[-1]
        if (request.method, name) in self.reply:
            return httpx.Response(self.reply[request.method, name], json={"error": "refused"})
        if request.method == "PUT":
            self.uploads[name] = request.content
            return httpx.Response(202, json={"slug": name, "status": "deploying",
                                             "url": f"https://{name}.apps.example.org"})
        if request.method == "GET":
            found = self.status.get(name)
            return httpx.Response(200, json=found) if found else httpx.Response(404, json={"error": "no such app"})
        return httpx.Response(204)


@pytest.fixture
def fake(route_settings, monkeypatch):
    route_settings.app_host_url = "https://deploy-api.example.org"
    route_settings.app_host_token = SecretStr(TOKEN)
    host = FakeAppHost()
    monkeypatch.setattr(app_host, "_http_transport", httpx.MockTransport(host.handle))
    return host


def _project(gui_components=(), agent_diagrams=()):
    page = {"pages": [{"id": "home", "name": "Home", "frames": [{"component": {
        "type": "wrapper", "components": list(gui_components)}}]}]}
    diagrams = {
        "ClassDiagram": [{"id": "cd1", "title": "Library", "model": CLASS_DIAGRAM_MODEL}],
        "GUINoCodeDiagram": [{"id": "gui1", "title": "GUI", "model": page}],
    }
    if agent_diagrams:
        diagrams["AgentDiagram"] = list(agent_diagrams)
    return {"id": "p1", "type": "BesserProject", "name": "Library", "createdAt": "2026-11-13T00:00:00Z",
            "diagrams": diagrams, "settings": {"generator": "django"}}


def _members(archive: bytes) -> list:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        return tar.getnames()


def _deploy(client, **headers):
    return client.post(APPS, json=_project(), headers=headers)


def _key_header(key):
    return {"X-App-Key": key}


def test_a_first_deploy_names_the_app_and_uploads_backend_and_frontend_only(client, fake):
    response = _deploy(client)

    assert response.status_code == 200, response.text
    body = response.json()
    name = body["name"]
    assert len(name) == app_host.APP_NAME_LENGTH and name.isalnum() and name == name.lower()
    assert body == {"name": name, "key": body["key"], "url": f"https://{name}.apps.example.org",
                    "status": "deploying", "lifetime_hours": 168, "warnings": []}
    assert len(body["key"]) == 64
    put = fake.requests[-1]
    assert (put.method, put.url.path, put.url.params["lifetime_hours"]) == ("PUT", f"/apps/{name}", "168")
    members = _members(fake.uploads[name])
    assert {m.split("/", 1)[0] for m in members} == {"backend", "frontend"}
    assert "backend/main_api.py" in members and "frontend/package.json" in members
    assert not any("node_modules" in m.split("/") for m in members)
    with tarfile.open(fileobj=io.BytesIO(fake.uploads[name]), mode="r:gz") as tar:
        assert b"FastAPI" in tar.extractfile("backend/main_api.py").read()


def test_output_without_one_backend_and_frontend_at_its_root_is_refused():
    # What the generator writes for a project with several personalized versions.
    generated = io.BytesIO()
    with zipfile.ZipFile(generated, "w") as output:
        output.writestr("version_a/backend/main_api.py", "")
        output.writestr("version_a/frontend/package.json", "{}")

    with pytest.raises(ValidationError, match="several personalized versions"):
        app_host.web_app_archive(generated)


def test_a_redeploy_with_the_key_reuses_the_name(client, fake):
    first = _deploy(client).json()

    again = client.put(f"{APPS}/{first['name']}", json=_project(), headers=_key_header(first["key"]))

    assert again.status_code == 200, again.text
    assert (again.json()["name"], again.json()["key"]) == (first["name"], first["key"])
    assert [r.url.path for r in fake.requests] == [f"/apps/{first['name']}"] * 2


@pytest.mark.parametrize("call", [
    lambda c, name, h: c.put(f"{APPS}/{name}", json=_project(), headers=h),
    lambda c, name, h: c.get(f"{APPS}/{name}", headers=h),
    lambda c, name, h: c.delete(f"{APPS}/{name}", headers=h),
], ids=["redeploy", "status", "remove"])
@pytest.mark.parametrize("headers", [{}, {"X-App-Key": "0" * 64}], ids=["missing", "wrong"])
def test_a_missing_or_wrong_key_is_refused(client, fake, call, headers):
    first = _deploy(client).json()
    sent = len(fake.requests)

    response = call(client, first["name"], headers)

    assert response.status_code == 403
    assert len(fake.requests) == sent


def test_a_key_does_not_open_another_app(client, fake):
    first, second = _deploy(client).json(), _deploy(client).json()

    assert client.get(f"{APPS}/{second['name']}", headers=_key_header(first["key"])).status_code == 403


@pytest.mark.parametrize("answer, expected", [
    ({"slug": "x", "status": "deploying"}, {"status": "deploying", "url": None, "expires": None,
                                            "deployed_at": None, "error": None}),
    ({"slug": "x", "status": "ready", "url": "https://x.apps.example.org", "expires": 1800000000,
      "deployed_at": 1799000000}, {"status": "ready", "url": "https://x.apps.example.org",
                                   "expires": 1800000000, "deployed_at": 1799000000, "error": None}),
    ({"slug": "x", "status": "failed", "error": "npm run build failed"},
     {"status": "failed", "url": None, "expires": None, "deployed_at": None, "error": "npm run build failed"}),
    (None, {"status": "not_found", "url": None, "expires": None, "deployed_at": None, "error": None}),
], ids=["deploying", "ready", "failed", "not-found"])
def test_status_passes_the_app_hosts_answer_on(client, fake, answer, expected):
    first = _deploy(client).json()
    if answer:
        fake.status[first["name"]] = answer

    response = client.get(f"{APPS}/{first['name']}", headers=_key_header(first["key"]))

    assert response.status_code == 200, response.text
    assert response.json() == {"name": first["name"], **expected}


def test_remove_passes_through(client, fake):
    first = _deploy(client).json()

    response = client.delete(f"{APPS}/{first['name']}", headers=_key_header(first["key"]))

    assert response.status_code == 204
    assert (fake.requests[-1].method, fake.requests[-1].url.path) == ("DELETE", f"/apps/{first['name']}")


@pytest.mark.parametrize("status, expected", [(404, 404), (409, 409), (500, 502)])
def test_remove_maps_the_app_hosts_refusals(client, fake, status, expected):
    first = _deploy(client).json()
    fake.reply["DELETE", first["name"]] = status

    response = client.delete(f"{APPS}/{first['name']}", headers=_key_header(first["key"]))

    assert response.status_code == expected
    assert "refused" not in response.json()["detail"]


@pytest.mark.parametrize("missing", ["app_host_url", "app_host_token"])
def test_without_url_or_token_test_links_are_off(client, fake, route_settings, missing):
    setattr(route_settings, missing, SecretStr("") if missing == "app_host_token" else "")

    assert client.get("/besser_api/github/app/capabilities").json()["app_host"] is False
    responses = [_deploy(client), client.put(f"{APPS}/abcdefabcdef", json=_project()),
                 client.get(f"{APPS}/abcdefabcdef"), client.delete(f"{APPS}/abcdefabcdef")]
    assert [r.status_code for r in responses] == [503] * 4
    assert responses[0].json()["detail"] == "Test links are not configured on this server."
    assert fake.requests == []


def test_capabilities_say_test_links_are_on_when_configured(client, fake):
    assert client.get("/besser_api/github/app/capabilities").json()["app_host"] is True


def test_a_web_app_with_an_agent_is_deployed_without_it_and_warns(client, fake):
    agent_diagram = {"id": "ag1", "title": "Helper", "model": {
        "version": "4.0.0",
        "type": "AgentDiagram",
        "nodes": [
            {"id": "init-node", "type": "StateInitialNode", "position": {"x": 0, "y": 0},
             "width": 40, "height": 40, "data": {"name": ""}},
            {"id": "state-1", "type": "AgentState", "position": {"x": 100, "y": 0}, "width": 160, "height": 80,
             "data": {"name": "Greet", "bodies": [], "fallbackBodies": []}},
        ],
        "edges": [{"id": "trans-init", "type": "AgentStateTransitionInit", "source": "init-node",
                   "target": "state-1", "data": {"points": []}}],
    }}
    chat = {"type": "agent-component", "attributes": {"agent-name": "Helper", "agent-title": "Helper"}}

    response = client.post(APPS, json=_project([chat], [agent_diagram]))

    # Test apps have no outbound network, so the agent could not reach its LLM provider:
    # the app goes online without it, and the user is told so.
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["warnings"]) == 1 and "online without its agent" in body["warnings"][0]
    members = _members(fake.uploads[body["name"]])
    assert {m.split("/", 1)[0] for m in members} == {"backend", "frontend"}
    assert "frontend/src/components/AgentComponent.tsx" in members


def test_deploys_are_limited_per_address(client, fake):
    deployed = [_deploy(client) for _ in range(app_host.APP_HOST_DEPLOYS_PER_HOUR)]
    assert [r.status_code for r in deployed] == [200] * app_host.APP_HOST_DEPLOYS_PER_HOUR
    first = deployed[0].json()

    assert _deploy(client).status_code == 429
    redeploy = client.put(f"{APPS}/{first['name']}", json=_project(), headers=_key_header(first["key"]))
    assert redeploy.status_code == 429
    assert len(fake.uploads) == app_host.APP_HOST_DEPLOYS_PER_HOUR
    # Status and remove are not limited.
    assert client.get(f"{APPS}/{first['name']}", headers=_key_header(first["key"])).status_code == 200
    assert client.delete(f"{APPS}/{first['name']}", headers=_key_header(first["key"])).status_code == 204


@pytest.mark.parametrize("status, expected", [(409, 409), (413, 413), (503, 503), (401, 502), (400, 502)])
def test_a_refused_upload_is_reported_without_the_app_hosts_text(client, fake, monkeypatch, status, expected):
    monkeypatch.setattr(app_host, "new_app_name", lambda: "fixedname123")
    fake.reply["PUT", "fixedname123"] = status

    response = _deploy(client)

    assert response.status_code == expected
    assert "refused" not in response.json()["detail"]


@pytest.mark.parametrize("error, expected", [(httpx.ConnectError, 502), (httpx.ReadTimeout, 504)])
def test_an_unreachable_app_host_is_reported(client, fake, monkeypatch, error, expected):
    def fail(request):
        raise error("down", request=request)
    monkeypatch.setattr(app_host, "_http_transport", httpx.MockTransport(fail))

    assert _deploy(client).status_code == expected


def test_the_token_and_key_never_reach_a_response_or_the_log(client, fake, caplog):
    caplog.set_level("DEBUG")
    first = _deploy(client).json()
    fake.reply["GET", first["name"]] = 500
    texts = [
        client.get(f"{APPS}/{first['name']}", headers=_key_header(first["key"])).text,
        client.get(f"{APPS}/{first['name']}").text,
        client.get("/besser_api/github/app/capabilities").text,
        json.dumps(first),
    ]

    assert not any(TOKEN in text for text in texts)
    assert TOKEN not in caplog.text and first["key"] not in caplog.text
    # The upload itself carried the token, as the app host requires.
    assert fake.requests[0].headers["Authorization"] == f"Bearer {TOKEN}"


# ---------------------------------------------------------------------
# The app a Spec-Driven Agent run wrote
# ---------------------------------------------------------------------

RUN_ID = "a" * 32
SECRET = "sk-ant-REALSECRET0123456789abcdefghij"
MAIN_API = "from fastapi import FastAPI\n\napp = FastAPI()\n"


def _write(root, path, content=""):
    target = os.path.join(root, *path.split("/"))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as fh:
        fh.write(content)


def _agent_app(root, prefix="", main_api=MAIN_API, frontend=True):
    """A finished run's workspace as the agent leaves it, with what must not be uploaded."""
    _write(root, f"{prefix}backend/main_api.py", main_api)
    _write(root, f"{prefix}backend/requirements.txt", "fastapi\nsqlalchemy\n")
    _write(root, f"{prefix}backend/.env", f"OPENAI_API_KEY={SECRET}\n")
    _write(root, f"{prefix}backend/app.db", "sqlite")
    _write(root, f"{prefix}backend/__pycache__/main_api.cpython-312.pyc", "")
    if frontend:
        _write(root, f"{prefix}frontend/package.json", '{"name": "library"}')
        _write(root, f"{prefix}frontend/vite.config.ts", "export default defineConfig({})\n")
        _write(root, f"{prefix}frontend/src/api.ts", "export const API = import.meta.env.VITE_API_URL;\n")
        _write(root, f"{prefix}frontend/node_modules/react/index.js", "module.exports = {};\n")
        _write(root, f"{prefix}frontend/dist/index.html", "<html></html>")
    _write(root, "README.md", "# Library\n")
    _write(root, ".besser_recipe.json", "{}")
    _write(root, ".besser_trace.jsonl", "")
    _write(root, "besser_smart_library.zip", "PK")


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    """A run workspace in the shared run root, registered as the run ``RUN_ID``."""
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", str(tmp_path / "runs"))
    path = create_run_workspace(RUN_ID)
    yield path
    shutil.rmtree(path, ignore_errors=True)


def _register(run_dir):
    asyncio.run(current_runtime().registry.put(RUN_ID, SmartRunEntry(
        file_path=os.path.join(run_dir, "besser_smart_library.zip"), file_name="besser_smart_library.zip",
        is_zip=True, temp_dir=run_dir, created_at=time.time(),
    )))


def _files(archive: bytes) -> dict:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def _from_run(client, run_id=RUN_ID):
    return client.post(f"{APPS}/from-run/{run_id}")


@pytest.mark.parametrize("prefix", ["", "web_app/"], ids=["root", "web_app"])
def test_a_runs_app_is_uploaded_as_backend_and_frontend(client, fake, route_settings, run_dir, prefix):
    _agent_app(run_dir, prefix)
    _register(run_dir)

    response = _from_run(client)

    assert response.status_code == 200, response.text
    body = response.json()
    name = body["name"]
    assert body == {"name": name, "key": app_host.app_key(name, route_settings),
                    "url": f"https://{name}.apps.example.org", "status": "deploying", "lifetime_hours": 168,
                    "warnings": []}
    put = fake.requests[-1]
    assert (put.method, put.url.path, put.headers["Content-Type"]) == ("PUT", f"/apps/{name}", "application/gzip")
    files = _files(fake.uploads[name])
    assert {path.split("/", 1)[0] for path in files} == {"backend", "frontend"}
    assert sorted(files) == ["backend/main_api.py", "backend/requirements.txt",
                             "frontend/package.json", "frontend/src/api.ts", "frontend/vite.config.ts"]
    assert files["backend/main_api.py"] == MAIN_API.encode()
    assert files["frontend/package.json"] == b'{"name": "library"}'
    # The run's workspace is left as it was.
    assert os.path.isfile(os.path.join(run_dir, f"{prefix}backend/.env"))


def test_a_populated_env_and_a_key_with_a_known_provider_prefix_in_code_are_not_uploaded(client, fake, run_dir):
    # The redaction finds a key in code by its provider's prefix (here ``sk-ant-``).
    _agent_app(run_dir, main_api=MAIN_API + f'OPENAI_KEY = "{SECRET}"\n')
    _register(run_dir)

    name = _from_run(client).json()["name"]

    files = _files(fake.uploads[name])
    assert "backend/.env" not in files
    assert b"OPENAI_KEY = " in files["backend/main_api.py"]
    assert all(SECRET.encode() not in content for content in files.values())


@pytest.mark.parametrize("build, reason", [
    (lambda r: _agent_app(r, frontend=False), "has no frontend"),
    # An agents folder inside the backend may be code the backend imports: it is not left out.
    (lambda r: (_agent_app(r), _write(r, "backend/agents/helper.py")), "includes agents"),
    (lambda r: _agent_app(r, main_api="from fastapi import FastAPI\napi = FastAPI()\n"),
     "names its FastAPI app 'api'"),
    (lambda r: (_agent_app(r), _agent_app(r, prefix="old/")), "more than one backend"),
    (lambda r: _write(r, "README.md"), "no FastAPI backend"),
    (lambda r: _write(r, "django/manage.py"), "this run holds a Django app"),
    # The app host publishes only build/ or dist/ (host/build/build.sh in its repository).
    (lambda r: (_agent_app(r), _write(r, "frontend/vite.config.ts",
                                      'export default defineConfig({build: {outDir: "../backend/static"}})\n')),
     "frontend/vite.config sets a custom outDir"),
    (lambda r: (_agent_app(r), os.remove(os.path.join(r, "backend", "requirements.txt"))),
     "has no requirements.txt beside it"),
    (lambda r: (_agent_app(r), _write(r, "admin/package.json", "{}"), _write(r, "admin/vite.config.ts")),
     "more than one frontend"),
    (lambda r: _agent_app(r, main_api="print('no app here')\n"), "does not create a FastAPI app"),
], ids=["no-frontend", "agents-in-backend", "instance-not-app", "two-backends", "no-backend", "django", "custom-outdir",
        "no-requirements", "two-frontends", "no-fastapi-app"])
def test_a_run_the_app_host_cannot_run_is_refused_with_the_reason(client, fake, run_dir, build, reason):
    build(run_dir)
    _register(run_dir)

    response = _from_run(client)

    assert response.status_code == 400
    assert reason in response.json()["detail"]
    assert "Render" not in response.json()["detail"] and "Go live" not in response.json()["detail"]
    assert fake.requests == []


@pytest.mark.parametrize("prefix", ["", "web_app/"], ids=["root", "web_app"])
def test_a_runs_app_with_an_agent_is_deployed_without_it_and_warns(client, fake, run_dir, prefix):
    # Where the web-app generator puts agents: beside backend/ and frontend/.
    _agent_app(run_dir, prefix)
    _write(run_dir, f"{prefix}agents/helper/helper.py", "print('agent')\n")
    _register(run_dir)

    response = _from_run(client)

    assert response.status_code == 200, response.text
    warnings = response.json()["warnings"]
    assert len(warnings) == 1 and "online without its agent" in warnings[0]
    files = _files(fake.uploads[response.json()["name"]])
    assert not any("agents" in path.split("/") for path in files)
    assert "backend/main_api.py" in files and "frontend/package.json" in files
    # Only the upload leaves the agent out: the run's workspace is left as it was.
    assert os.path.isfile(os.path.join(run_dir, f"{prefix}agents/helper/helper.py"))


def test_go_live_keeps_its_own_wording_for_the_same_refusal(tmp_path):
    _agent_app(str(tmp_path))
    _write(str(tmp_path), "agents/helper/helper.py")

    with pytest.raises(render_blueprint.LayoutRefused, match="cannot go live") as refused:
        render_blueprint.detect_layout(str(tmp_path))
    assert refused.value.reason == "agents"


@pytest.mark.parametrize("gone", ["unknown", "expired", "removed"])
def test_a_run_whose_files_are_gone_says_so(client, fake, run_dir, route_settings, gone):
    _agent_app(run_dir)
    if gone == "expired":
        # Written by the worker longer ago than the download TTL: the registry removes its workspace.
        _register(run_dir)
        asyncio.run(current_runtime().registry.pop(RUN_ID))
        manifest = os.path.join(run_dir + ".download", "manifest.json")
        with open(manifest, encoding="utf-8") as fh:
            data = json.load(fh)
        with open(manifest, "w", encoding="utf-8") as fh:
            json.dump({**data, "createdAt": time.time() - route_settings.llm_download_ttl_seconds - 60}, fh)
    elif gone == "removed":
        _register(run_dir)
        shutil.rmtree(run_dir)

    first = _from_run(client)
    key = app_host.app_key("abcdefabcdef", route_settings)
    again = client.put(f"{APPS}/abcdefabcdef/from-run/{RUN_ID}", headers=_key_header(key))

    assert [first.status_code, again.status_code] == [404, 404]
    assert first.json()["detail"] == again.json()["detail"]
    assert "no longer on the server" in first.json()["detail"]
    assert "Run the Spec-Driven Agent again" in first.json()["detail"]
    assert fake.requests == []


def test_a_malformed_run_id_is_refused_before_any_lookup(client, fake):
    assert client.post(f"{APPS}/from-run/not-a-run").status_code == 422


def test_a_run_redeploy_with_the_key_reuses_the_name(client, fake, run_dir):
    _agent_app(run_dir)
    _register(run_dir)
    first = _deploy(client).json()  # the project's generated web app

    again = client.put(f"{APPS}/{first['name']}/from-run/{RUN_ID}", headers=_key_header(first["key"]))

    assert again.status_code == 200, again.text
    assert (again.json()["name"], again.json()["key"]) == (first["name"], first["key"])
    assert [r.url.path for r in fake.requests] == [f"/apps/{first['name']}"] * 2
    assert _files(fake.uploads[first["name"]])["backend/main_api.py"] == MAIN_API.encode()


@pytest.mark.parametrize("headers", [{}, {"X-App-Key": "0" * 64}], ids=["missing", "wrong"])
def test_a_run_redeploy_with_a_missing_or_wrong_key_is_refused(client, fake, run_dir, headers):
    _agent_app(run_dir)
    _register(run_dir)
    first = _from_run(client).json()

    response = client.put(f"{APPS}/{first['name']}/from-run/{RUN_ID}", headers=headers)

    assert response.status_code == 403
    assert len(fake.requests) == 1


def test_run_deploys_share_the_deploy_limit(client, fake, run_dir):
    _agent_app(run_dir)
    _register(run_dir)
    for _ in range(app_host.APP_HOST_DEPLOYS_PER_HOUR - 1):
        assert _deploy(client).status_code == 200
    first = _from_run(client).json()

    assert _from_run(client).status_code == 429
    assert client.put(f"{APPS}/{first['name']}/from-run/{RUN_ID}",
                      headers=_key_header(first["key"])).status_code == 429
    assert len(fake.requests) == app_host.APP_HOST_DEPLOYS_PER_HOUR


@pytest.mark.parametrize("missing", ["app_host_url", "app_host_token"])
def test_without_url_or_token_run_deploys_are_off(client, fake, route_settings, run_dir, missing):
    _agent_app(run_dir)
    _register(run_dir)
    setattr(route_settings, missing, SecretStr("") if missing == "app_host_token" else "")

    responses = [_from_run(client), client.put(f"{APPS}/abcdefabcdef/from-run/{RUN_ID}")]

    assert [r.status_code for r in responses] == [503, 503]
    assert responses[0].json()["detail"] == "Test links are not configured on this server."
    assert fake.requests == []


def test_the_key_is_the_hmac_of_the_name_under_the_token(fake, route_settings):
    import hashlib
    import hmac

    expected = hmac.new(TOKEN.encode(), b"abcdef123456", hashlib.sha256).hexdigest()
    assert app_host.app_key("abcdef123456", route_settings) == expected
    route_settings.app_host_token = SecretStr("rotated")
    assert not app_host.key_matches("abcdef123456", expected, route_settings)


# ---------------------------------------------------------------------
# What the app host accepts of a run's app
# ---------------------------------------------------------------------

MIB = 1024 * 1024


@pytest.mark.parametrize("limit, value, build, reason", [
    ("APP_HOST_MAX_UNPACKED_BYTES", MIB, lambda r: _write(r, "backend/static/video.bin", "x" * (MIB + 1)),
     "more than 1 MB"),
    ("APP_HOST_MAX_FILES", 20, lambda r: [_write(r, f"backend/data/{i}.json", "{}") for i in range(20)],
     "more than 20 files and folders"),
], ids=["size", "files"])
def test_a_run_larger_than_the_app_host_accepts_is_refused_before_it_is_copied(
        client, fake, run_dir, monkeypatch, limit, value, build, reason):
    monkeypatch.setattr(app_host, limit, value)
    copies = []
    monkeypatch.setattr(app_host, "copytree_plain", lambda *args, **kwargs: copies.append(args))
    _agent_app(run_dir)
    build(run_dir)
    _register(run_dir)

    response = _from_run(client)

    assert response.status_code == 400
    assert "too large for a test link" in response.json()["detail"]
    assert reason in response.json()["detail"]
    assert copies == [] and fake.requests == []


def test_dependencies_and_build_output_do_not_count_toward_the_app_hosts_limits(client, fake, run_dir, monkeypatch):
    monkeypatch.setattr(app_host, "APP_HOST_MAX_UNPACKED_BYTES", MIB)
    monkeypatch.setattr(app_host, "APP_HOST_MAX_FILES", 20)
    _agent_app(run_dir)
    _write(run_dir, "frontend/node_modules/big/index.js", "x" * (2 * MIB))
    for i in range(30):
        _write(run_dir, f"frontend/dist/assets/{i}.js")
    _register(run_dir)

    assert _from_run(client).status_code == 200


def test_an_archive_larger_than_the_app_host_accepts_is_not_uploaded(client, fake, run_dir, monkeypatch):
    _agent_app(run_dir)
    _register(run_dir)
    monkeypatch.setattr(app_host, "new_app_name", lambda: "fixedname123")
    fake.reply["PUT", "fixedname123"] = 413
    refused_by_the_host = _from_run(client)
    sent = len(fake.requests)
    monkeypatch.setattr(app_host, "APP_HOST_MAX_UPLOAD_BYTES", 100)

    refused_here = _from_run(client)

    assert len(fake.requests) == sent
    assert refused_here.status_code == refused_by_the_host.status_code == 413
    assert refused_here.json()["detail"] == refused_by_the_host.json()["detail"]
    assert "at most 20 MB" in refused_here.json()["detail"]


def _root_app(root, page):
    """A run whose backend is the run's root folder, with the frontend inside it."""
    _write(root, "main_api.py", MAIN_API)
    _write(root, "requirements.txt", "fastapi\n")
    _write(root, "buml/domain_model.py", "")
    _write(root, ".agent-trace/run.json", "{}")
    _write(root, "frontend/package.json", '{"name": "library"}')
    _write(root, "frontend/vite.config.ts", "export default defineConfig({})\n")
    _write(root, "frontend/src/api.ts", "export const API = import.meta.env.VITE_API_URL;\n")
    _write(root, "frontend/src/App.tsx", page)


def test_a_backend_at_the_runs_root_is_uploaded_without_the_frontend_and_the_agent_trace(client, fake, run_dir):
    _root_app(run_dir, "export const title = 'Library';\n")
    _register(run_dir)
    first = _from_run(client).json()
    before = _files(fake.uploads[first["name"]])
    # Only a page changes: the app host keeps the data when backend/ is unchanged.
    _write(run_dir, "frontend/src/App.tsx", "export const title = 'Our library';\n")

    again = client.put(f"{APPS}/{first['name']}/from-run/{RUN_ID}", headers=_key_header(first["key"]))

    assert again.status_code == 200, again.text
    after = _files(fake.uploads[first["name"]])
    assert "backend/main_api.py" in before and "frontend/src/App.tsx" in before
    assert not [path for path in before if path.startswith("backend/frontend/") or ".agent-trace" in path]
    backend = {path: content for path, content in before.items() if path.startswith("backend/")}
    assert backend == {path: content for path, content in after.items() if path.startswith("backend/")}
    assert after["frontend/src/App.tsx"] != before["frontend/src/App.tsx"]


# The test link builds the frontend with VITE_API_URL=/api, its proxy strips /api and passes
# the rest to the backend (besser-app-host: host/build/build.sh, host/apphost). A page that
# calls http://localhost:8000 calls the visitor's own computer: test link 8n7j23palr8n's bundle
# held ``const rS="http://localhost:8000"`` and showed no data. The upload's copy is converted.
@pytest.mark.parametrize("source, expected, address", [
    ('export const API = "http://localhost:8000";\n',
     'export const API = (import.meta.env.VITE_API_URL || "http://localhost:8000");\n', "http://localhost:8000"),
    ("export const API_BASE: string = 'http://127.0.0.1:8000/api';\n",
     "export const API_BASE: string = (import.meta.env.VITE_API_URL ? import.meta.env.VITE_API_URL + '/api' "
     ": 'http://127.0.0.1:8000/api');\n", "http://127.0.0.1:8000/api"),
], ids=["origin", "path-suffix"])
def test_a_frontend_that_calls_localhost_is_uploaded_reading_the_test_links_backend(
        client, fake, run_dir, source, expected, address):
    _agent_app(run_dir)
    _write(run_dir, "frontend/src/api.ts", source)
    _write(run_dir, "frontend/src/vite-env.d.ts", '/// <reference types="vite/client" />\n')
    _register(run_dir)

    first = _from_run(client)
    again = client.put(f"{APPS}/{first.json()['name']}/from-run/{RUN_ID}", headers=_key_header(first.json()["key"]))

    assert [first.status_code, again.status_code] == [200, 200]
    assert first.json()["warnings"] == again.json()["warnings"] == [
        f"The app's pages called {address}; on the test link they use the app's own backend instead."]
    assert _files(fake.uploads[first.json()["name"]])["frontend/src/api.ts"] == expected.encode()
    # Only the upload: the run's files are left as the agent wrote them.
    with open(os.path.join(run_dir, "frontend", "src", "api.ts"), encoding="utf-8", newline="") as fh:
        assert fh.read() == source


def test_a_frontend_that_never_reads_the_api_address_and_cannot_be_converted_keeps_the_warning(
        client, fake, run_dir):
    _agent_app(run_dir)
    source = "export const one = (id: string) => fetch(`http://localhost:8000/hotel/${id}`);\n"
    _write(run_dir, "frontend/src/api.ts", source)
    _register(run_dir)

    response = _from_run(client)

    assert response.status_code == 200
    warnings = response.json()["warnings"]
    assert len(warnings) == 1
    assert "may not reach its backend on the test link" in warnings[0] and "VITE_API_URL" in warnings[0]
    assert "once live" not in warnings[0]
    assert _files(fake.uploads[response.json()["name"]])["frontend/src/api.ts"] == source.encode()


def test_a_typescript_frontend_without_vite_types_is_left_as_written_with_the_warning(client, fake, run_dir):
    # tsc rejects import.meta.env without Vite's types: converting would stop the frontend building.
    _agent_app(run_dir)
    source = 'export const API_BASE: string = "http://localhost:8000";\n'
    _write(run_dir, "frontend/src/api.ts", source)
    _register(run_dir)

    response = _from_run(client)

    warnings = response.json()["warnings"]
    assert len(warnings) == 1 and "may not reach its backend on the test link" in warnings[0]
    assert _files(fake.uploads[response.json()["name"]])["frontend/src/api.ts"] == source.encode()


def test_a_call_left_on_localhost_beside_a_converted_base_is_still_reported(client, fake, run_dir):
    _agent_app(run_dir)
    _write(run_dir, "frontend/src/api.ts", 'export const API = "http://localhost:8000";\n'
                                           "export const docs = () => fetch(`http://localhost:8000/x/${1}`);\n")
    _write(run_dir, "frontend/src/vite-env.d.ts", '/// <reference types="vite/client" />\n')
    _register(run_dir)

    assert _from_run(client).json()["warnings"] == [
        "The app's pages called http://localhost:8000; on the test link they use the app's own backend instead.",
        "Some of the app's pages call http://localhost:8000 directly, so they may not reach its backend on the "
        "test link. Ask the agent to read the API address from VITE_API_URL.",
    ]


@pytest.mark.parametrize("error", ["not-found", "copy-error"])
def test_a_run_removed_while_it_is_copied_says_its_files_are_gone(client, fake, run_dir, monkeypatch, error):
    from besser.utilities.web_modeling_editor.backend.routers.app_host_router import RUN_FILES_GONE

    real_copy = app_host.copytree_plain

    def removed_by_the_cleanup(src, dst, *args, **kwargs):
        shutil.rmtree(src)
        if error == "copy-error":  # what copytree raises when files vanish while it copies them
            raise shutil.Error([(src, dst, "[Errno 2] No such file or directory")])
        real_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(app_host, "copytree_plain", removed_by_the_cleanup)
    _agent_app(run_dir)
    _register(run_dir)

    response = _from_run(client)

    assert response.status_code == 404
    assert response.json()["detail"] == RUN_FILES_GONE
    assert fake.requests == []


# ---------------------------------------------------------------------------
# The deploy limit: one budget per client address, spent only by a deploy that is sent
# ---------------------------------------------------------------------------

def _from_run_as(address, application=None, headers=None):
    """``POST /apps/from-run`` from the client ``address``; ``application`` defaults to the backend app."""
    from besser.utilities.web_modeling_editor.backend.backend import app

    async def send():
        transport = httpx.ASGITransport(app=application or app, client=(address, 50000))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            return await http.post(f"{APPS}/from-run/{RUN_ID}", headers=headers or {})
    return asyncio.run(send()).status_code


def _served_app(monkeypatch):
    """The backend as ``backend.run()`` serves it: uvicorn's app, proxy-header handling included."""
    import uvicorn
    from besser.utilities.web_modeling_editor.backend import backend

    served = {}
    monkeypatch.setattr(uvicorn, "run", lambda application, **options: served.update(
        config=uvicorn.Config(application, **options)))
    backend.run()
    served["config"].load()
    return served["config"].loaded_app


def test_each_client_address_has_its_own_deploy_limit(fake, run_dir):
    _agent_app(run_dir)
    _register(run_dir)
    limit = app_host.APP_HOST_DEPLOYS_PER_HOUR

    assert [_from_run_as("198.51.100.1") for _ in range(limit + 1)] == [200] * limit + [429]
    assert _from_run_as("198.51.100.2") == 200


def test_a_refused_deploy_does_not_use_up_the_limit(client, fake, run_dir, monkeypatch):
    _agent_app(run_dir)
    _register(run_dir)
    limit = app_host.APP_HOST_DEPLOYS_PER_HOUR
    files, upload = app_host.APP_HOST_MAX_FILES, app_host.APP_HOST_MAX_UPLOAD_BYTES
    monkeypatch.setattr(app_host, "APP_HOST_MAX_FILES", 3)
    assert [_from_run(client).status_code for _ in range(limit)] == [400] * limit  # too many files
    monkeypatch.setattr(app_host, "APP_HOST_MAX_FILES", files)
    monkeypatch.setattr(app_host, "APP_HOST_MAX_UPLOAD_BYTES", 10)
    assert [_from_run(client).status_code for _ in range(limit)] == [413] * limit  # archive too large
    monkeypatch.setattr(app_host, "APP_HOST_MAX_UPLOAD_BYTES", upload)
    assert client.put(f"{APPS}/abcdefabcdef/from-run/{RUN_ID}").status_code == 403
    assert fake.requests == []

    assert [_from_run(client).status_code for _ in range(limit + 1)] == [200] * limit + [429]


def test_a_client_over_the_limit_is_refused_before_its_app_is_packed(client, fake, run_dir, monkeypatch):
    _agent_app(run_dir)
    _register(run_dir)
    for _ in range(app_host.APP_HOST_DEPLOYS_PER_HOUR):
        assert _from_run(client).status_code == 200
    packed = []
    monkeypatch.setattr(app_host, "run_archive", lambda path: packed.append(path))

    assert _from_run(client).status_code == 429
    assert packed == []


def test_behind_a_trusted_proxy_the_forwarded_client_is_limited(fake, run_dir, monkeypatch):
    """With the proxy in ``FORWARDED_ALLOW_IPS``, each client it forwards has its own budget; a
    forwarded-for entry the client wrote itself (left of the proxy's) does not choose the budget."""
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "10.0.0.5")
    served = _served_app(monkeypatch)
    _agent_app(run_dir)
    _register(run_dir)
    limit = app_host.APP_HOST_DEPLOYS_PER_HOUR

    one = [_from_run_as("10.0.0.5", served, {"X-Forwarded-For": f"192.0.2.{i}, 203.0.113.1"}) for i in range(limit)]
    assert one == [200] * limit
    assert _from_run_as("10.0.0.5", served, {"X-Forwarded-For": "192.0.2.99, 203.0.113.1"}) == 429
    assert _from_run_as("10.0.0.5", served, {"X-Forwarded-For": "203.0.113.2"}) == 200


def test_a_forwarded_for_header_from_an_untrusted_source_is_ignored(fake, run_dir, monkeypatch):
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "10.0.0.5")
    served = _served_app(monkeypatch)
    _agent_app(run_dir)
    _register(run_dir)
    limit = app_host.APP_HOST_DEPLOYS_PER_HOUR

    spoofed = [_from_run_as("198.51.100.7", served, {"X-Forwarded-For": f"192.0.2.{i}"}) for i in range(limit + 1)]
    assert spoofed == [200] * limit + [429]
    # Without the setting no proxy is trusted: every client behind it shares the proxy's budget.
    monkeypatch.delenv("FORWARDED_ALLOW_IPS")
    shared = _served_app(monkeypatch)
    behind = [_from_run_as("10.0.0.6", shared, {"X-Forwarded-For": f"203.0.113.{i}"}) for i in range(limit + 1)]
    assert behind == [200] * limit + [429]
