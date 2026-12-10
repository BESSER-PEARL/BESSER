"""GitHub sign-in: the session id stays out of URLs, and logout ends the session and revokes the token."""

import base64
import json
import logging

import httpx
from pydantic import SecretStr
from fastapi.testclient import TestClient

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import github_oauth
from besser.utilities.web_modeling_editor.backend.services.deployment.session_store import SessionStore


def test_logout_with_the_editors_json_body_ends_the_session_and_revokes_the_token(monkeypatch, tmp_path,
                                                                                  route_settings):
    """The editor posts ``{"session_id": ...}``; the endpoint read a query parameter and answered 422."""
    store = SessionStore(store_path=str(tmp_path / "tokens.enc"), ttl=600)
    store.set("sess-1", {"access_token": "gho_user_token", "username": "octocat"})
    monkeypatch.setattr(app.state.github_sessions, "user_tokens", store)
    route_settings.github_client_id = "client-id"
    route_settings.github_client_secret = SecretStr("client-secret")

    revoked = []

    def github(request: httpx.Request) -> httpx.Response:
        revoked.append((request.method, request.url.path, request.headers["authorization"],
                        json.loads(request.read())))
        return httpx.Response(204)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(github_oauth.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(github)))

    response = TestClient(app).post("/besser_api/github/auth/logout", json={"session_id": "sess-1"})

    assert response.status_code == 200
    assert store.get("sess-1") is None
    basic = "Basic " + base64.b64encode(b"client-id:client-secret").decode()
    assert revoked == [("DELETE", "/applications/client-id/token", basic, {"access_token": "gho_user_token"})]


def _store(monkeypatch, tmp_path):
    store = SessionStore(store_path=str(tmp_path / "tokens.enc"), ttl=600)
    store.set("sess-1", {"access_token": "gho_user_token", "username": "octocat"})
    monkeypatch.setattr(app.state.github_sessions, "user_tokens", store)
    return store


def _deprecations(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "deprecated session_id" in r.getMessage()]


def test_the_session_status_reads_the_session_from_a_header(monkeypatch, tmp_path, caplog):
    """``?session_id=`` put the session, which unlocks the user's GitHub token, in proxy and server logs."""
    _store(monkeypatch, tmp_path)
    client = TestClient(app)

    with caplog.at_level(logging.WARNING, logger=github_oauth.logger.name):
        r = client.get("/besser_api/github/auth/status", headers={"X-GitHub-Session": "sess-1"})

    assert r.json()["username"] == "octocat"
    assert _deprecations(caplog) == []


def test_the_session_status_ignores_a_session_sent_as_a_query_parameter(monkeypatch, tmp_path):
    """``?session_id=`` was served for one release after the move to the header; it is gone, so a valid
    session in the URL (and so in proxy and access logs) is treated as no session at all."""
    _store(monkeypatch, tmp_path)

    r = TestClient(app).get("/besser_api/github/auth/status?session_id=sess-1")

    assert r.json() == {"success": False, "authenticated": None, "session_id": None, "user": None,
                        "avatar": None, "username": None, "error": "Session not found or expired"}


def test_the_star_endpoints_read_the_session_from_the_header_only(monkeypatch, tmp_path):
    _store(monkeypatch, tmp_path)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(github_oauth.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(lambda r: httpx.Response(204))))
    client = TestClient(app)

    assert client.get("/besser_api/github/star/status", headers={"X-GitHub-Session": "sess-1"}).json() == {"starred": True}
    assert client.put("/besser_api/github/star", headers={"X-GitHub-Session": "sess-1"}).status_code == 200
    assert client.get("/besser_api/github/star/status?session_id=sess-1").status_code == 401
    assert client.put("/besser_api/github/star?session_id=sess-1").status_code == 401
    assert client.delete("/besser_api/github/star?session_id=sess-1").status_code == 401
    assert client.get("/besser_api/github/star/status").status_code == 401


def test_logout_ignores_a_session_sent_as_a_query_parameter(monkeypatch, tmp_path):
    """The editor posts the session in the JSON body; the URL form, which leaks it into logs, is gone."""
    store = _store(monkeypatch, tmp_path)

    r = TestClient(app).post("/besser_api/github/auth/logout?session_id=sess-1")

    assert r.status_code == 422, r.text
    assert store.get("sess-1") is not None
    assert TestClient(app).post("/besser_api/github/auth/logout").status_code == 422


def test_no_route_declares_a_session_id_query_parameter():
    """The OpenAPI contract the editor is generated from offers the GitHub session as a header only
    (``github_session_id`` also guards spec-driven, generation and deploy routes)."""
    for path, operations in app.openapi()["paths"].items():
        for operation in operations.values():
            query = [p["name"] for p in operation.get("parameters", []) if p.get("in") == "query"]
            assert "session_id" not in query, path


def _callback(monkeypatch, tmp_path, login: str = "octocat") -> list[httpx.Request]:
    """``GET /auth/callback`` against a fake GitHub that signs in ``login``; the requests GitHub received."""
    states = SessionStore(store_path=str(tmp_path / "states.enc"), ttl=600)
    states.set("state-1", {"client_ip": "test"})
    monkeypatch.setattr(app.state.github_sessions, "oauth_states", states)
    seen: list[httpx.Request] = []

    def github(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/login/oauth/access_token":
            return httpx.Response(200, json={"access_token": "gho_new"})
        if request.method == "DELETE":
            return httpx.Response(204)
        return httpx.Response(200, json={"login": login, "avatar_url": ""})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(github_oauth.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(github)))
    response = TestClient(app).get("/besser_api/github/auth/callback?code=c&state=state-1", follow_redirects=False)
    seen.append(response)
    return seen


def test_the_oauth_callback_hands_the_session_over_in_the_url_fragment(monkeypatch, tmp_path):
    _store(monkeypatch, tmp_path)
    response = _callback(monkeypatch, tmp_path)[-1]

    location = response.headers["location"]
    base, _, fragment = location.partition("#")
    assert "github_session" not in base and fragment.startswith("github_session=")
    assert fragment.endswith("&username=octocat")


def test_refusal_redirect_carries_login_in_fragment(monkeypatch, tmp_path, route_settings, caplog):
    """D4 test 8: the refusal page names the account, which only the browser sees (never a server log)."""
    route_settings.lab_enabled = True
    route_settings.lab_allowed_logins = "jordi"
    route_settings.deployment_url = "https://lab.example.org"
    store = _store(monkeypatch, tmp_path)
    kept = []
    monkeypatch.setattr(store, "set", lambda key, value: kept.append(key))

    with caplog.at_level(logging.WARNING, logger=github_oauth.logger.name):
        seen = _callback(monkeypatch, tmp_path, login="Mallory Lee&x")
    response = seen[-1]

    assert response.status_code == 302
    assert response.headers["location"] == "https://lab.example.org?error=not_allowed#login=Mallory%20Lee%26x"
    # Nothing of the refused sign-in is kept, and its token is revoked.
    assert kept == []
    assert [r.method for r in seen[:-1]] == ["POST", "GET", "DELETE"]


def test_a_public_instance_signs_in_any_login_unchanged(monkeypatch, tmp_path, route_settings):
    route_settings.lab_enabled = False
    route_settings.lab_allowed_logins = "jordi"
    route_settings.deployment_url = "https://editor.example.org"
    _store(monkeypatch, tmp_path)

    response = _callback(monkeypatch, tmp_path, login="mallory")[-1]

    location = response.headers["location"]
    assert location.startswith("https://editor.example.org#github_session=")
    assert location.endswith("&username=mallory") and "error" not in location


def _login_redirect(route_settings, query: str = "") -> str:
    route_settings.github_client_id = "client-id"
    response = TestClient(app).get(f"/besser_api/github/auth/login{query}", follow_redirects=False)
    assert response.status_code == 307, response.text
    return response.headers["location"]


def test_the_login_passes_prompt_select_account_to_github(route_settings):
    """The lab's refusal page offers "Sign in with another account": GitHub must show its account picker."""
    location = _login_redirect(route_settings, "?prompt=select_account")

    assert location.startswith("https://github.com/login/oauth/authorize?")
    assert "&prompt=select_account" in location


def test_the_login_without_prompt_is_unchanged(route_settings):
    assert "prompt" not in _login_redirect(route_settings)


def test_the_login_refuses_any_other_prompt(route_settings):
    route_settings.github_client_id = "client-id"
    response = TestClient(app).get("/besser_api/github/auth/login?prompt=consent", follow_redirects=False)

    assert response.status_code == 422
