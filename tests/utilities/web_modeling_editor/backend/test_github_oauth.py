"""GitHub sign-in: the session id stays out of URLs, and logout ends the session and revokes the token."""

import base64
import hashlib
import json
import logging
import re
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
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


VERIFIER = "v" * 43
CHALLENGE = base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest()).rstrip(b"=").decode()


@pytest.fixture
def sign_in(monkeypatch, tmp_path, route_settings):
    """``sign_in(challenge)`` goes through login and GitHub's callback; returns the URL the browser lands on."""
    route_settings.github_client_id = "client-id"
    route_settings.github_client_secret = SecretStr("client-secret")
    sessions = app.state.github_sessions
    monkeypatch.setattr(sessions, "user_tokens", SessionStore(store_path=str(tmp_path / "tokens.enc"), ttl=600))
    monkeypatch.setattr(sessions, "oauth_states", SessionStore(store_path=str(tmp_path / "states.enc"), ttl=600))

    def github(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/login/oauth/access_token":
            return httpx.Response(200, json={"access_token": "gho_new"})
        if request.method == "DELETE":
            run.revoked.append((request.url.path, json.loads(request.read())["access_token"]))
            if run.github_is_down:
                raise httpx.ConnectError("down")
            return httpx.Response(204)
        return httpx.Response(200, json={"login": "octocat", "avatar_url": "https://avatars.test/1", "id": 7})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(github_oauth.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(github)))

    def run(challenge=None) -> str:
        client = TestClient(app)
        login = client.get("/besser_api/github/auth/login", params={"challenge": challenge} if challenge else {},
                           follow_redirects=False)
        state = parse_qs(urlsplit(login.headers["location"]).query)["state"][0]
        return client.get(f"/besser_api/github/auth/callback?code=c&state={state}",
                          follow_redirects=False).headers["location"]

    run.revoked, run.github_is_down = [], False
    return run


def _code(landing_url: str) -> str:
    fragment = parse_qs(urlsplit(landing_url).fragment)
    assert list(fragment) == ["github_code"], landing_url
    return fragment["github_code"][0]


def _exchange(code: str, verifier: str = VERIFIER) -> httpx.Response:
    return TestClient(app).post("/besser_api/github/auth/session", json={"code": code, "verifier": verifier})


def test_a_sign_in_with_a_challenge_returns_a_code_the_browser_exchanges(sign_in):
    landing_url = sign_in(CHALLENGE)

    r = _exchange(_code(landing_url))

    assert r.status_code == 200, r.text
    session_id = r.json()["session_id"]
    assert r.json() == {"session_id": session_id, "username": "octocat", "avatar_url": "https://avatars.test/1"}
    assert session_id not in landing_url and "octocat" not in landing_url
    assert sign_in.revoked == []
    assert app.state.github_sessions.user_tokens.get(session_id)["access_token"] == "gho_new"


def test_a_code_opened_in_another_browser_gives_no_session(sign_in):
    """Another browser holds no verifier, or its own; the first attempt uses the code and its session up."""
    code = _code(sign_in(CHALLENGE))

    r = _exchange(code, verifier="w" * 43)

    assert r.status_code == 400 and "session_id" not in r.json()
    assert _exchange(code).status_code == 400
    assert app.state.github_sessions.user_tokens._load() == {}


@pytest.mark.parametrize("github_is_down", [False, True])
def test_a_refused_exchange_revokes_the_github_token(sign_in, github_is_down):
    code = _code(sign_in(CHALLENGE))
    sign_in.github_is_down = github_is_down

    assert _exchange(code, verifier="w" * 43).status_code == 400
    assert _exchange(code).status_code == 400
    assert sign_in.revoked == [("/applications/client-id/token", "gho_new")]


def test_a_code_works_once(sign_in):
    code = _code(sign_in(CHALLENGE))

    assert _exchange(code).status_code == 200
    assert _exchange(code).status_code == 400
    assert sign_in.revoked == []


def test_a_code_expires(sign_in, monkeypatch):
    code = _code(sign_in(CHALLENGE))
    later = time.time() + github_oauth.SIGN_IN_CODE_TTL + 1
    monkeypatch.setattr(time, "time", lambda: later)

    assert _exchange(code).status_code == 400


def test_a_state_and_a_code_are_not_interchangeable(sign_in):
    states = app.state.github_sessions.oauth_states
    states.set("state-1", {"client_ip": "test", "challenge": CHALLENGE})
    assert _exchange("state-1").status_code == 400

    sign_in(CHALLENGE)
    for key in [key for key in states._load() if key != "state-1"]:
        location = TestClient(app).get("/besser_api/github/auth/callback", params={"code": "c", "state": key},
                                       follow_redirects=False).headers["location"]
        assert location.endswith("?error=invalid_state")


@pytest.mark.parametrize("challenge", ["short", "é" * 43, CHALLENGE + "="])
def test_a_malformed_challenge_is_refused(sign_in, challenge):
    r = TestClient(app).get("/besser_api/github/auth/login", params={"challenge": challenge}, follow_redirects=False)

    assert r.status_code == 422


def test_a_login_without_a_challenge_still_gets_the_session_in_the_fragment(sign_in):
    """An editor tab loaded before the update; to be removed after one release."""
    landing_url = sign_in()

    assert re.fullmatch(r"[^#]*#github_session=[\w-]+&username=octocat", landing_url)


@pytest.mark.parametrize("query, error", [
    ("error=access_denied&error_description=The+user+has+denied&state=state-1", "access_denied"),
    ("error=%22%3E%3Cscript%3E&state=state-1", "access_denied"),
    ("error=access_denied&state=unknown", "invalid_state"),
    ("error=access_denied", "invalid_state"),
])
def test_cancelling_the_github_sign_in_returns_to_the_editor(monkeypatch, tmp_path, query, error):
    """Cancel on GitHub's permission page comes back without a code; the user was left on a
    raw 422 JSON page of the backend."""
    states = SessionStore(store_path=str(tmp_path / "states.enc"), ttl=600)
    states.set("state-1", {"client_ip": "test"})
    monkeypatch.setattr(app.state.github_sessions, "oauth_states", states)

    response = TestClient(app).get(f"/besser_api/github/auth/callback?{query}", follow_redirects=False)

    assert response.status_code == 302
    assert response.headers["location"].endswith(f"?error={error}")
    if error == "access_denied":
        assert states.get("state-1") is None  # used up, like a completed sign-in's
