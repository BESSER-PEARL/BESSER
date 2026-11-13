"""Test links: a project's web app deployed to the app host, with no account and no stored state.

``FakeAppHost`` answers as the app host's deploy service does, through
``httpx.MockTransport``; the real web-app generator runs on a small project.
"""

import io
import json
import tarfile
import zipfile

import httpx
import pytest
from pydantic import SecretStr

from besser.utilities.web_modeling_editor.backend.services.deployment import app_host
from besser.utilities.web_modeling_editor.backend.services.exceptions import ValidationError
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
                    "status": "deploying", "lifetime_hours": 168}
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


def test_a_web_app_with_an_agent_is_refused(client, fake):
    agent_diagram = {"id": "ag1", "title": "Helper", "model": {
        "type": "AgentDiagram",
        "elements": {
            "init-node": {"id": "init-node", "type": "StateInitialNode", "name": ""},
            "state-1": {"id": "state-1", "type": "AgentState", "name": "Greet", "bodies": [], "fallbackBodies": []},
        },
        "relationships": {"trans-init": {"type": "AgentStateTransitionInit", "name": "",
                                         "source": {"element": "init-node"}, "target": {"element": "state-1"}}},
    }}
    chat = {"type": "agent-component", "attributes": {"agent-name": "Helper", "agent-title": "Helper"}}

    response = client.post(APPS, json=_project([chat], [agent_diagram]))

    assert response.status_code == 400
    assert "agents" in response.json()["detail"]
    assert fake.requests == []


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


def test_the_key_is_the_hmac_of_the_name_under_the_token(fake, route_settings):
    import hashlib
    import hmac

    expected = hmac.new(TOKEN.encode(), b"abcdef123456", hashlib.sha256).hexdigest()
    assert app_host.app_key("abcdef123456", route_settings) == expected
    route_settings.app_host_token = SecretStr("rotated")
    assert not app_host.key_matches("abcdef123456", expected, route_settings)
