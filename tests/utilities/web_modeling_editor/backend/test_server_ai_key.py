"""AI routes use the server's OpenAI key only for a signed-in caller, within limits; an own key always works.

The OpenAI SDK's client class is replaced by a recorder: no call leaves the process.
"""

import io
import json
import re
import types
import wave
import zipfile

import pytest
from fastapi import APIRouter
from starlette.requests import HTTPConnection

from besser.generators.agents.agent_personalization import DEFAULT_OPENAI_MODEL, call_openai_chat
from besser.utilities.web_modeling_editor.backend.backend import _validate_env_vars, app
from besser.utilities.web_modeling_editor.backend.services.agent_simulation import SlidingWindowRateLimiter
from besser.utilities.web_modeling_editor.backend.services.server_ai_key import ServerAIKeyGuard, ServerAIKeyRefused
from besser.utilities.web_modeling_editor.backend.services.spec_driven import runner as runner_module
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend.spec_driven.test_done_verdict import _cleanup
from tests.utilities.web_modeling_editor.backend.spec_driven.test_run_trace import _ScriptedClient
from tests.utilities.web_modeling_editor.backend.test_api_integration import TestStandaloneChatbotDeploy as _AgentDeploy
from tests.utilities.web_modeling_editor.backend.test_traced_generation_all import (
    AGENT_DIAGRAM,
    CLASS_DIAGRAM,
    GUI_DIAGRAM,
)

pytest.importorskip("openai")

SERVER_KEY = "server-key"
OWN_KEY = "caller-key"
SESSION = {"X-GitHub-Session": "session-1"}
PRINCIPAL = {"X-BESSER-Principal": "p" * 32}

PROFILE = {"version": "4.0.0", "type": "UserDiagram", "nodes": [], "edges": []}
PAGE = {"components": [{"type": "text", "tagName": "p", "content": "Hello there"}], "css": []}
AGENT_CONFIG = {"agentLanguage": "french"}


def _agent_diagram(config):
    model = _AgentDeploy._minimal_agent_diagram()
    model["nodes"][1]["data"]["bodies"] = [{"id": "b1", "name": "Hello", "replyType": "text"}]
    return {"id": "agent-1", "title": "Agent", "model": model, "generator": "agent", "config": config}


def _agent_project(config):
    return {
        "id": "project-1", "type": "BesserProject", "name": "Project", "createdAt": "2026-01-01T00:00:00Z",
        "currentDiagramType": "AgentDiagram", "diagrams": {"AgentDiagram": [_agent_diagram(config)]},
        "settings": {"generator": "agent", "config": config},
    }


#: path -> body, given the fields that carry the caller's own key (none: the server's key is needed).
AI_ROUTES = {
    "personalize-gui-page": lambda own: {"guiPage": PAGE, "userProfileModel": PROFILE, **own},
    "generate-gui-audio": lambda own: {"guiPage": PAGE, **own},
    "recommend-agent-config-llm": lambda own: {"userProfileModel": PROFILE, **own},
    "transform-agent-model-json": lambda own: _agent_diagram({**AGENT_CONFIG, **own}),
    "generate-output": lambda own: _agent_diagram({**AGENT_CONFIG, **own}),
    "generate-output-from-project": lambda own: _agent_project({**AGENT_CONFIG, **own}),
    "traceability/generate-output": lambda own: {**_agent_diagram({**AGENT_CONFIG, **own}), "actorName": "a"},
    "traceability/generate-output-from-project":
        lambda own: {**_agent_project({**AGENT_CONFIG, **own}), "actorName": "a"},
}
every_ai_route = pytest.mark.parametrize("path", AI_ROUTES)


def _wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(8000)
        clip.writeframes(b"\0\0" * 10)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def openai_keys(monkeypatch):
    """The keys OpenAI clients were built with, in order."""
    built = []

    class Client:
        def __init__(self, *, api_key, **_options):
            built.append(api_key)
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._chat))
            self.audio = types.SimpleNamespace(speech=types.SimpleNamespace(create=self._speech))

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        @staticmethod
        def _chat(**call):
            # A numbered list of texts comes back as one; anything else asks for a page.
            numbered = [line for line in call["messages"][-1]["content"].splitlines() if re.match(r"\d+\. ", line)]
            message = types.SimpleNamespace(content="\n".join(numbered) or json.dumps(PAGE))
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

        @staticmethod
        def _speech(**_call):
            return types.SimpleNamespace(content=_wav())

    monkeypatch.setattr("openai.OpenAI", Client)
    monkeypatch.setenv("OPENAI_API_KEY", SERVER_KEY)
    monkeypatch.delenv("BESSER_GUI_TTS_PROVIDER", raising=False)
    return built


@pytest.fixture(autouse=True)
def server(route_settings):
    """The server's settings: GitHub sign-in is configured and nobody uses the key anonymously."""
    route_settings.github_client_id = "client-id"
    route_settings.server_ai_allow_anonymous = False
    return route_settings


@pytest.fixture
def signed_in(app_state):
    app_state.github_sessions.user_tokens.set("session-1", {"access_token": "t", "username": "ada", "user_id": 7})


def _post(client, path, own=None, headers=None, **fields):
    return client.post(f"/besser_api/{path}", json={**AI_ROUTES[path](own or {}), **fields}, headers=headers or {})


# -- Who may use the server's key ------------------------------------------------

@every_ai_route
def test_without_session_or_key_is_401_and_builds_no_client(client, openai_keys, path):
    response = _post(client, path)
    assert response.status_code == 401
    assert "Sign in with GitHub" in response.json()["detail"]
    assert "your own OpenAI API key" in response.json()["detail"]
    assert openai_keys == []


@every_ai_route
def test_an_unknown_session_is_401_and_builds_no_client(client, openai_keys, path):
    response = _post(client, path, headers=SESSION)
    assert response.status_code == 401
    assert "session expired" in response.json()["detail"]
    assert openai_keys == []


@every_ai_route
def test_an_own_key_works_without_a_session(client, openai_keys, path):
    response = _post(client, path, own={"openaiApiKey": OWN_KEY})
    assert response.status_code == 200, response.text
    assert set(openai_keys) == {OWN_KEY}


@every_ai_route
def test_a_session_uses_the_server_key(client, openai_keys, signed_in, path):
    response = _post(client, path, headers=SESSION)
    assert response.status_code == 200, response.text
    assert set(openai_keys) == {SERVER_KEY}


def test_a_profile_adapted_agent_is_refused_not_returned_unadapted(client, openai_keys):
    # This step falls back to the original replies when its LLM call fails.
    config = {"adaptContentToUserProfile": True, "userProfileModel": PROFILE}
    response = client.post("/besser_api/transform-agent-model-json", json=_agent_diagram(config))
    assert response.status_code == 401
    assert openai_keys == []


def test_an_agent_without_ai_personalization_needs_nothing(client, openai_keys):
    response = client.post("/besser_api/generate-output", json=_agent_diagram({"agentPlatform": "websocket"}))
    assert response.status_code == 200, response.text
    assert openai_keys == []


def test_every_route_carries_the_check(client, openai_keys):
    """A route added later is covered without asking for it."""
    router = APIRouter()

    @router.post("/a-later-route")
    def later_route():  # sync: runs in a worker thread
        return call_openai_chat("system", "user")

    routes = list(app.router.routes)
    app.include_router(router)
    try:
        assert client.post("/a-later-route").status_code == 401
    finally:
        app.router.routes[:] = routes
    assert openai_keys == []


# -- A server without GitHub sign-in ---------------------------------------------

@every_ai_route
@pytest.mark.parametrize("headers", [{}, SESSION])
def test_without_github_sign_in_the_answer_names_the_setting(client, openai_keys, server, path, headers):
    """Signing in cannot work there, so it is not a 401: the editor turns that into "Sign in to GitHub"."""
    server.github_client_id = ""
    response = _post(client, path, headers=headers)
    assert response.status_code == 403
    assert "BESSER_SERVER_AI_ALLOW_ANONYMOUS" in response.json()["detail"]
    assert "Sign in" not in response.json()["detail"]
    assert openai_keys == []
    assert _post(client, path, own={"openaiApiKey": OWN_KEY}).status_code == 200


@every_ai_route
@pytest.mark.parametrize("headers", [{}, SESSION])
def test_the_setting_serves_requests_without_a_session(client, openai_keys, server, path, headers):
    server.github_client_id = ""
    server.server_ai_allow_anonymous = True
    response = _post(client, path, headers=headers)
    assert response.status_code == 200, response.text
    assert set(openai_keys) == {SERVER_KEY}


def test_anonymous_requests_keep_the_model_and_size_limits(client, openai_keys, server):
    server.server_ai_allow_anonymous = True
    assert _post(client, "personalize-gui-page", model="gpt-5.5").status_code == 400
    server.server_ai_max_input_chars = 1000
    assert _post(client, "personalize-gui-page").status_code == 413
    assert openai_keys == []


def test_the_rate_limit_counts_anonymous_requests_per_client_address(openai_keys, app_state, server, signed_in):
    server.server_ai_allow_anonymous = True
    app_state.server_ai_limiter = SlidingWindowRateLimiter(3600, 1, 100)

    def status(address, headers=None):
        connection = HTTPConnection({
            "type": "http", "app": app, "client": (address, 1234),
            "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]})
        try:
            ServerAIKeyGuard(connection, server)(None, 10)
        except ServerAIKeyRefused as refused:
            return refused.status_code
        return 200

    assert [status("10.0.0.1"), status("10.0.0.1"), status("10.0.0.2")] == [200, 429, 200]
    # A session nobody knows does not buy a new place; a valid one counts for its account.
    assert status("10.0.0.1", {"X-GitHub-Session": "made-up"}) == 429
    assert status("10.0.0.1", SESSION) == 200


@pytest.mark.parametrize("key,client_id,allow,warns", [
    ("k", "", "", True), ("k", "", "true", False), ("k", "id", "", False), ("", "", "", False),
])
def test_startup_warns_once_when_nobody_can_use_the_key(monkeypatch, caplog, key, client_id, allow, warns):
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("GITHUB_CLIENT_ID", client_id)
    monkeypatch.setenv("BESSER_SERVER_AI_ALLOW_ANONYMOUS", allow)
    with caplog.at_level("WARNING"):
        _validate_env_vars()
    assert sum("BESSER_SERVER_AI_ALLOW_ANONYMOUS" in message for message in caplog.messages) == warns


# -- Limits on the server's key --------------------------------------------------

@pytest.mark.parametrize("model", ["gpt-5.5", "gpt-5-mini", "gpt-5-nano"])
def test_only_the_default_model_runs_on_the_server_key(client, openai_keys, signed_in, model):
    """OpenAI has retired gpt-5-mini, and gpt-5-nano is unchecked: a call that names one may fail there."""
    refused = _post(client, "personalize-gui-page", headers=SESSION, model=model)
    assert refused.status_code == 400
    assert DEFAULT_OPENAI_MODEL in refused.json()["detail"]
    assert "gpt-5" not in refused.json()["detail"]
    assert openai_keys == []

    assert _post(client, "personalize-gui-page", headers=SESSION, model=DEFAULT_OPENAI_MODEL).status_code == 200


def test_an_own_key_may_name_any_model(client, openai_keys):
    response = _post(client, "personalize-gui-page", own={"openai_api_key": OWN_KEY}, model="gpt-5.5")
    assert response.status_code == 200
    assert response.json()["model"] == "gpt-5.5"
    assert openai_keys == [OWN_KEY]


def test_input_over_the_size_limit_is_413(client, openai_keys, signed_in, route_settings):
    route_settings.server_ai_max_input_chars = 1000
    response = _post(client, "personalize-gui-page", headers=SESSION)
    assert response.status_code == 413
    assert "1000 characters" in response.json()["detail"]
    assert openai_keys == []


def test_the_size_limit_covers_all_the_calls_of_a_request(client, openai_keys, signed_in, route_settings):
    page = {"components": [{"type": "text", "tagName": "p", "content": "word " * 100}], "css": []}
    body = {"guiPage": page, "userProfileModel": PROFILE, "adaptFromProfile": False,
            "guiPersonalization": {"presentation": {"languageComplexity": "simple"}}}
    route_settings.server_ai_max_input_chars = 3000
    # One rewriting step fits (its reply cannot be used, hence no 200) ...
    client.post("/besser_api/personalize-gui-page", json=body, headers=SESSION)
    assert len(openai_keys) == 1
    # ... and the variants of one agent add up.
    openai_keys.clear()
    many = _agent_diagram({"configurations": [
        {"name": f"v{i}", "configuration": dict(AGENT_CONFIG)} for i in range(50)]})
    assert client.post("/besser_api/generate-output", json=many, headers=SESSION).status_code == 413
    assert 0 < len(openai_keys) < 50


def test_the_rate_limit_counts_requests_per_account(client, openai_keys, app_state, signed_in):
    app_state.server_ai_limiter = SlidingWindowRateLimiter(3600, 2, 100, subject="AI features")
    # The agent request makes two model calls and counts once.
    assert _post(client, "generate-output", headers=SESSION).status_code == 200
    assert _post(client, "generate-gui-audio", headers=SESSION).status_code == 200
    # Signing in again does not reset it; another account has its own.
    tokens = app_state.github_sessions.user_tokens
    tokens.set("session-2", {"access_token": "t2", "username": "ada", "user_id": 7})
    tokens.set("session-3", {"access_token": "t3", "username": "bob", "user_id": 8})
    calls = len(openai_keys)
    limited = _post(client, "personalize-gui-page", headers={"X-GitHub-Session": "session-2"})
    assert limited.status_code == 429
    assert "AI features" in limited.json()["detail"]
    assert 3590 <= int(limited.headers["Retry-After"]) <= 3600
    assert len(openai_keys) == calls
    assert _post(client, "personalize-gui-page", headers={"X-GitHub-Session": "session-3"}).status_code == 200
    # An own key is not limited.
    assert _post(client, "personalize-gui-page", own={"openaiApiKey": OWN_KEY}).status_code == 200


def test_a_refused_request_does_not_count(client, app_state, signed_in):
    app_state.server_ai_limiter = SlidingWindowRateLimiter(3600, 1, 100)
    assert _post(client, "personalize-gui-page", headers=SESSION, model="gpt-5.5").status_code == 400
    assert _post(client, "personalize-gui-page", headers=SESSION).status_code == 200


# -- Read-aloud audio of the web app export --------------------------------------

def _web_app_project(**config):
    page = {"wrapper": {"attributes": {"id": "home"}, "components": [
        {"type": "text", "tagName": "p", "content": "Hello there", "attributes": {
            "id": "intro", "data-besser-read-aloud": "true"}}]}}
    diagrams = {
        "ClassDiagram": [CLASS_DIAGRAM],
        "GUINoCodeDiagram": [{"id": "gui-1", "title": "GUI", "model": {
            "pages": [{"name": "Home", "id": "home", "frames": [{"component": page["wrapper"]}]}],
            "styles": [], "assets": [], "symbols": []}}],
    }
    return {"id": "project-1", "type": "BesserProject", "name": "Project", "createdAt": "2026-01-01T00:00:00Z",
            "currentDiagramType": "GUINoCodeDiagram", "diagrams": diagrams,
            "settings": {"generator": "web_app", "config": config}}


def test_the_export_offers_to_go_on_without_audio(client, openai_keys):
    """409, not 401: the editor answers it with "generate without audio?", which needs no key."""
    url = "/besser_api/generate-output-from-project"
    refused = client.post(url, json=_web_app_project())
    assert refused.status_code == 409, refused.text
    assert "Sign in with GitHub" in refused.json()["detail"]
    assert openai_keys == []
    assert client.post(url, json=_web_app_project(readAloudAudio=False)).status_code == 200
    assert openai_keys == []


def test_the_export_says_so_when_the_session_expired(client, openai_keys):
    """401, not 409: the editor then marks the sign-in as expired, and the next try has no session."""
    response = client.post(
        "/besser_api/generate-output-from-project", json=_web_app_project(), headers=SESSION)
    assert response.status_code == 401, response.text
    assert "session expired" in response.json()["detail"]
    assert openai_keys == []


def test_the_export_makes_audio_with_a_session_or_an_own_key(client, openai_keys, signed_in):
    url = "/besser_api/generate-output-from-project"
    assert client.post(url, json=_web_app_project(), headers=SESSION).status_code == 200
    assert client.post(url, json=_web_app_project(openaiApiKey=OWN_KEY)).status_code == 200
    assert openai_keys == [SERVER_KEY, OWN_KEY]


# -- Spec-Driven runs ---------------------------------------------------------------

@pytest.fixture
def clean_runs():
    yield
    _cleanup()


def _run_events(client, monkeypatch, **request):
    """The events of a whole run of the web app generator, on a scripted LLM."""
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **_: _ScriptedClient())
    project = _web_app_project()
    project["diagrams"]["GUINoCodeDiagram"] = [GUI_DIAGRAM]
    project["diagrams"]["AgentDiagram"] = [{**AGENT_DIAGRAM, "config": AGENT_CONFIG}]
    response = client.post("/besser_api/spec-driven/generate", json={
        "project": project, "instructions": "Build the web app",
        "target_generator_override": "generate_web_app", "max_runtime_seconds": 60, **request},
        headers=PRINCIPAL)
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


@pytest.mark.parametrize("request_fields,keys", [
    ({"provider": "openai", "api_key": "sk-own-key-1234567890"}, {"sk-own-key-1234567890"}),
    # A key for another service: OpenAI must never see it.
    ({"provider": "anthropic", "api_key": "sk-ant-own-key-1234567890"}, set()),
    ({"provider": "openai", "api_key": "sk-own-key-1234567890", "base_url": "https://8.8.8.8/v1"}, set()),
])
def test_a_run_keeps_its_web_app_and_personalizes_only_with_an_openai_key(
        client, clean_runs, openai_keys, monkeypatch, request_fields, keys):
    monkeypatch.setattr(get_settings(), "llm_allow_custom_base_url", True)
    events = _run_events(client, monkeypatch, **request_fields)
    notes = [e["details"] for e in events if e["event"] == "phase_update" and e["phase"] == "generate"]
    done = [e for e in events if e["event"] == "done"]
    assert done and done[0]["recipe"]["generator_used"] == "generate_web_app", events
    assert set(openai_keys) == keys
    own_key = request_fields["api_key"]
    assert own_key not in json.dumps(events)
    archive = client.get(done[0]["downloadUrl"], headers=PRINCIPAL)
    assert archive.status_code == 200
    with zipfile.ZipFile(io.BytesIO(archive.content)) as files:
        assert not [name for name in files.namelist() if own_key.encode() in files.read(name)]
    assert bool(notes) is not bool(keys)
    if notes:
        assert "personalization" in notes[0] and "Sign in with GitHub" in notes[0]
