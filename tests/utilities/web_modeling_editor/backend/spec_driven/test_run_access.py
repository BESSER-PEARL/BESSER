"""Run ownership (S37): only the principal that started or imported a run may use it.

Two identities, Alice and Bob, each with a principal the backend minted. Alice
starts a run (or imports one); Bob then calls every run-scoped route on it. With
``BESSER_RUN_ACCESS_MODE=enforce`` Bob gets the 404 of an unknown run; with
``log`` (the default, for the rollout) he gets what Alice gets, and the mismatch
is logged and counted. Principals come from ``POST /besser_api/run-principal``:
the GitHub identity when the request is signed in, else an anonymous token.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import time

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.models.spec_driven import (
    ImportGitHubRunResponse,
    PushSmartToGitHubResponse,
)
from besser.utilities.web_modeling_editor.backend.routers import (
    spec_driven_router as router_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven import run_access
from besser.utilities.web_modeling_editor.backend.services.spec_driven import (
    runner as runner_module,
)
from besser.utilities.web_modeling_editor.backend.services.spec_driven.runner import (
    SmartRunEntry,
    create_run_workspace,
    run_download_dir,
)
from besser.utilities.web_modeling_editor.backend.settings import get_settings
from tests.utilities.web_modeling_editor.backend._runtime import current_runtime
from tests.utilities.web_modeling_editor.backend.spec_driven.test_model_assembly import (
    CLASS_DIAGRAM_MODEL,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_runner import (
    _FakeClient,
    _FakeOrchestrator,
    _clear_registry,
)
from tests.utilities.web_modeling_editor.backend.spec_driven.test_spec_driven_router import (
    BASE_URL,
    _build_project_body,
)

API = "/besser_api/spec-driven"
HEADER = run_access.PRINCIPAL_HEADER
ALICE = "alice-principal-" + "a" * 27
BOB = "bob-principal-" + "b" * 29
SESSION = {"X-GitHub-Session": "signed-in"}
REFUSAL = "Spec-driven run not found"


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    """Run workspaces and owner records under ``tmp_path``; the fake orchestrator runs the runs."""
    monkeypatch.setattr(get_settings(), "llm_run_workspace_root", str(tmp_path))
    monkeypatch.setattr(runner_module, "LLMOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(runner_module, "create_llm_client", lambda **kw: _FakeClient())
    monkeypatch.setattr(router_module, "get_user_token", lambda _sessions, sid: "fake-token")
    asyncio.run(_clear_registry())
    yield tmp_path
    asyncio.run(_clear_registry())


@pytest.fixture
def fake_push(monkeypatch):
    """``push_run_to_github`` answering success; ``merged_run`` makes it report a merged base run."""
    state = {"merged_run": None}

    async def push(entry, req, access_token, repo_name, registry):
        return PushSmartToGitHubResponse(
            success=True, repo_url=f"https://github.com/o/{repo_name}", owner="o", repo_name=repo_name,
            is_first_push=True, files_uploaded=1, base_run_id=state["merged_run"],
        )

    monkeypatch.setattr(router_module, "push_run_to_github", push)
    return state


def _as(principal: str | None, extra: dict | None = None) -> dict:
    headers = dict(extra or {})
    if principal is not None:
        headers[HEADER] = principal
    return headers


async def _request(method: str, url: str, **kwargs) -> httpx.Response:
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url=BASE_URL) as ac:
        return await ac.request(method, url, **kwargs)


def _call(method: str, url: str, **kwargs) -> httpx.Response:
    return asyncio.run(_request(method, url, **kwargs))


def _alice_run() -> str:
    """A finished run Alice started, with its download."""
    response = _call("POST", f"{API}/generate", json=_build_project_body(), headers=_as(ALICE))
    assert response.status_code == 200
    run_id = response.headers["X-BESSER-Run-Id"]
    assert asyncio.run(current_runtime().registry.get(run_id)) is not None
    return run_id


def _push_body(run_id: str) -> dict:
    return {"run_id": run_id, "deploy_config": {"repo_name": "my-app"}}


def _run_scoped_routes(run_id: str) -> dict[str, tuple[str, str, dict, int]]:
    """Every run-scoped route: method, path, request, and what Alice gets for her finished run."""
    preview = {"project": _build_project_body()["project"], "instructions": "Update the app",
               "mode": "modify", "base_run_id": run_id}
    return {
        "runs": ("GET", f"{API}/runs/{run_id}", {}, 200),
        "events.json": ("GET", f"{API}/runs/{run_id}/events.json", {}, 200),
        "events": ("GET", f"{API}/runs/{run_id}/events", {}, 200),
        # Finished cleanly: no checkpoint left, so the route's own 404.
        "resume": ("POST", f"{API}/resume/{run_id}", {"json": _build_project_body()}, 404),
        "cancel": ("POST", f"{API}/cancel/{run_id}", {}, 200),
        "finish": ("POST", f"{API}/finish/{run_id}", {}, 200),
        "download": ("GET", f"{API}/download/{run_id}", {}, 200),
        # The run changed no model: the route's own 404.
        "download model": ("GET", f"{API}/download/{run_id}/model", {}, 404),
        "generate from base": ("POST", f"{API}/generate",
                               {"json": _build_project_body(mode="modify", base_run_id=run_id)}, 200),
        "preview": ("POST", f"{API}/preview", {"json": preview}, 200),
        "push": ("POST", f"{API}/push-to-github", {"json": _push_body(run_id), "headers": SESSION}, 200),
    }


def _send(route: tuple, principal: str | None) -> httpx.Response:
    method, url, kwargs, _ = route
    kwargs = dict(kwargs)
    kwargs["headers"] = _as(principal, kwargs.get("headers"))
    return _call(method, url, **kwargs)


def _refused(response: httpx.Response) -> bool:
    return response.status_code == 404 and response.json().get("detail") == REFUSAL


class TestEnforce:
    @pytest.fixture(autouse=True)
    def enforce(self, route_settings, fake_push):
        route_settings.run_access_mode = "enforce"

    def test_only_the_runs_principal_reaches_any_run_scoped_route(self):
        run_id = _alice_run()
        for name, route in _run_scoped_routes(run_id).items():
            assert _refused(_send(route, BOB)), f"{name}: Bob reached Alice's run"
            assert _refused(_send(route, None)), f"{name}: a request without a principal reached the run"
            alice = _send(route, ALICE)
            assert alice.status_code == route[3] and not _refused(alice), f"{name}: Alice was refused"

    def test_a_malformed_principal_is_no_principal(self):
        run_id = _alice_run()
        assert _refused(_call("GET", f"{API}/runs/{run_id}", headers=_as(ALICE + "!")))

    def test_a_run_start_without_a_principal_is_refused(self):
        response = _call("POST", f"{API}/generate", json=_build_project_body())
        assert response.status_code == 401

    def test_a_run_start_with_a_malformed_principal_is_refused(self):
        response = _call("POST", f"{API}/generate", json=_build_project_body(), headers=_as(ALICE + "!"))
        assert response.status_code == 401

    def test_an_idempotent_retry_replays_the_run_only_to_its_principal(self):
        # The key is client-chosen and the body may be a shared template: only the principal tells the retry apart.
        key = {"Idempotency-Key": "editor-key-1"}
        first = _call("POST", f"{API}/generate", json=_build_project_body(), headers=_as(ALICE, key))
        run_id = first.headers["X-BESSER-Run-Id"]
        bob = _call("POST", f"{API}/generate", json=_build_project_body(), headers=_as(BOB, key))
        assert _refused(bob) and run_id not in bob.text, "Bob's retry replayed Alice's run"
        alice = _call("POST", f"{API}/generate", json=_build_project_body(), headers=_as(ALICE, key))
        assert alice.status_code == 200 and alice.headers["X-BESSER-Run-Id"] == run_id

    def test_import_generated_code_assigns_the_importer(self):
        imported = _call("POST", f"{API}/import-generated-code",
                         files={"file": ("schema.sql", b"CREATE TABLE t (id INTEGER);\n")},
                         headers=_as(ALICE, SESSION))
        assert imported.status_code == 200
        run_id = imported.json()["run_id"]
        push = ("POST", f"{API}/push-to-github", {"json": _push_body(run_id), "headers": SESSION}, 200)
        assert _refused(_send(push, BOB))
        assert _send(push, ALICE).status_code == 200

    def test_import_github_run_assigns_the_importer(self, monkeypatch):
        async def import_run(req, access_token, registry):
            run_id = "c" * 32
            await registry.put(run_id, _registered_tree(run_id))
            return ImportGitHubRunResponse(run_id=run_id, has_model=False, owner=req.owner, repo=req.repo,
                                           branch="main")

        monkeypatch.setattr(router_module, "import_run_from_github", import_run)
        imported = _call("POST", f"{API}/import-github-run", json={"owner": "o", "repo": "r"},
                         headers=_as(ALICE, SESSION))
        assert imported.status_code == 200
        run_id = imported.json()["run_id"]
        assert _refused(_call("GET", f"{API}/download/{run_id}", headers=_as(BOB)))
        assert _call("GET", f"{API}/download/{run_id}", headers=_as(ALICE)).status_code == 200

    def test_the_merged_run_a_push_creates_belongs_to_the_pusher(self, fake_push):
        run_id = _alice_run()
        merged = "d" * 32
        fake_push["merged_run"] = merged
        pushed = _call("POST", f"{API}/push-to-github", json=_push_body(run_id), headers=_as(ALICE, SESSION))
        assert pushed.json()["base_run_id"] == merged
        assert _refused(_call("GET", f"{API}/download/{merged}", headers=_as(BOB)))
        # Alice passes the check and meets the route's own 404: the push registered no download.
        mine = _call("GET", f"{API}/download/{merged}", headers=_as(ALICE))
        assert mine.status_code == 404 and not _refused(mine)


class TestEditorClientUnderEnforce:
    """A client that does what the editor does is never refused its own run.

    The editor (``shared/api/runPrincipal.ts``) asks ``/run-principal`` once per tab
    session, with its ``X-GitHub-Session`` when signed in, keeps the answer and sends
    it on every spec-driven call (pinned by the editor's ``runPrincipal.test.ts`` and
    ``specDrivenSseClient.principal.test.ts``). Bob, minted the same way, is refused.
    """

    @pytest.fixture(autouse=True)
    def enforce(self, route_settings, fake_push):
        route_settings.run_access_mode = "enforce"
        route_settings.github_client_secret = type(route_settings.github_client_secret)("oauth-secret")
        app.state.github_sessions.user_tokens.set("signed-in", {"access_token": "t", "username": "a", "user_id": 7})

    @staticmethod
    def _mint(headers: dict | None = None) -> str:
        response = _call("POST", "/besser_api/run-principal", headers=headers or {})
        assert response.status_code == 200
        assert response.json()["kind"] == ("github" if headers else "anonymous")
        return response.json()["principal"]

    @pytest.mark.parametrize("signed_in", [False, True], ids=["anonymous", "github"])
    def test_every_call_on_a_run_it_started(self, signed_in):
        tab = self._mint(SESSION if signed_in else None)
        bob = self._mint()
        started = _call("POST", f"{API}/generate", json=_build_project_body(),
                        headers=_as(tab, {"Idempotency-Key": "editor-tab-key"}))
        assert started.status_code == 200
        run_id = started.headers["X-BESSER-Run-Id"]
        # The editor's retry of the same start, under the same key, rejoins the run.
        again = _call("POST", f"{API}/generate", json=_build_project_body(),
                      headers=_as(tab, {"Idempotency-Key": "editor-tab-key"}))
        assert again.headers["X-BESSER-Run-Id"] == run_id
        for name, route in _run_scoped_routes(run_id).items():
            mine = _send(route, tab)
            assert mine.status_code == route[3] and not _refused(mine), f"{name}: the editor was refused its run"
            assert _refused(_send(route, bob)), f"{name}: another tab reached the run"

    def test_the_runs_it_imported(self, monkeypatch):
        tab = self._mint()

        async def import_run(req, access_token, registry):
            run_id = "9" * 32
            await registry.put(run_id, _registered_tree(run_id))
            return ImportGitHubRunResponse(run_id=run_id, has_model=False, owner=req.owner, repo=req.repo,
                                           branch="main")

        monkeypatch.setattr(router_module, "import_run_from_github", import_run)
        from_repo = _call("POST", f"{API}/import-github-run", json={"owner": "o", "repo": "r"},
                          headers=_as(tab, SESSION)).json()["run_id"]
        from_generator = _call("POST", f"{API}/import-generated-code",
                               files={"file": ("schema.sql", b"CREATE TABLE t (id INTEGER);\n")},
                               headers=_as(tab, SESSION)).json()["run_id"]
        for run_id in (from_repo, from_generator):
            assert _call("GET", f"{API}/download/{run_id}", headers=_as(tab)).status_code == 200
            push = _call("POST", f"{API}/push-to-github", json=_push_body(run_id), headers=_as(tab, SESSION))
            assert push.status_code == 200 and not _refused(push)
            preview = {"project": _build_project_body()["project"], "instructions": "Update the app",
                       "mode": "modify", "base_run_id": run_id}
            assert _call("POST", f"{API}/preview", json=preview, headers=_as(tab)).status_code == 200


class TestLog:
    @pytest.fixture(autouse=True)
    def log_mode(self, route_settings, fake_push):
        assert route_settings.run_access_mode == "log"  # the default

    def test_a_mismatch_is_served_logged_and_counted(self, caplog):
        run_id = _alice_run()
        levels = []
        with caplog.at_level(logging.DEBUG, logger=run_access.logger.name):
            for name, route in _run_scoped_routes(run_id).items():
                caplog.clear()
                bob = _send(route, BOB)
                assert bob.status_code == route[3], f"{name}: log mode changed what Bob gets"
                logged = [r for r in caplog.records if "Run access mismatch" in r.getMessage()]
                assert len(logged) == 1 and run_id in logged[0].getMessage(), name
                assert BOB not in caplog.text and run_access.principal_hash(BOB) not in caplog.text, name
                levels.append(logged[0].levelno)
        # One run, one principal: warned once, at debug level on every other route.
        assert levels == [logging.WARNING] + [logging.DEBUG] * (len(levels) - 1)
        counts = current_runtime().run_access_mismatches
        assert sum(n for (_, reason), n in counts.items() if reason == "other_principal") == 11

    def test_a_mismatch_is_logged_once_per_run_and_principal(self, caplog):
        """A client polling a run it does not own (every 2 s) writes one warning, not one per poll."""
        first, second = _alice_run(), _alice_run()
        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                for run_id in (first, second):
                    _send(("GET", f"{API}/runs/{run_id}/events.json", {}, 200), BOB)
                    _send(("GET", f"{API}/runs/{run_id}/events.json", {}, 200), None)
            _send(("GET", f"{API}/download/{first}", {}, 200), BOB)
        warnings = [r.getMessage() for r in caplog.records if "Run access mismatch" in r.getMessage()]
        assert len(warnings) == 4, warnings  # (first, Bob), (first, none), (second, Bob), (second, none)
        counts = current_runtime().run_access_mismatches
        assert counts[("events", "other_principal")] == 6 and counts[("events", "no_principal")] == 6
        assert counts[("download", "other_principal")] == 1

    def test_the_runs_principal_is_not_counted(self):
        run_id = _alice_run()
        for route in _run_scoped_routes(run_id).values():
            _send(route, ALICE)
        assert not current_runtime().run_access_mismatches

    def test_a_run_start_without_a_principal_is_served(self):
        assert _call("POST", f"{API}/generate", json=_build_project_body()).status_code == 200


def _registered_tree(run_id: str) -> SmartRunEntry:
    workspace = create_run_workspace(run_id)
    artifact = os.path.join(workspace, "out.txt")
    with open(artifact, "w", encoding="utf-8") as handle:
        handle.write("code\n")
    return SmartRunEntry(file_path=artifact, file_name="out.txt", is_zip=False, temp_dir=workspace,
                         created_at=time.time())


class TestMint:
    URL = "/besser_api/run-principal"

    def test_without_a_github_session_each_principal_is_a_new_anonymous_token(self):
        first, second = (_call("POST", self.URL).json() for _ in range(2))
        assert first["kind"] == second["kind"] == "anonymous"
        assert first["principal"] != second["principal"]
        assert run_access.is_principal(first["principal"])

    def test_a_github_session_gives_that_users_principal(self, route_settings):
        route_settings.github_client_secret = type(route_settings.github_client_secret)("oauth-secret")
        tokens = app.state.github_sessions.user_tokens
        tokens.set("s1", {"access_token": "t", "username": "alice", "user_id": 42})
        tokens.set("s2", {"access_token": "t", "username": "alice", "user_id": 42})
        tokens.set("s3", {"access_token": "t", "username": "bob", "user_id": 43})
        mint = [_call("POST", self.URL, headers={"X-GitHub-Session": s}).json() for s in ("s1", "s2", "s3")]
        assert [m["kind"] for m in mint] == ["github"] * 3
        assert mint[0]["principal"] == mint[1]["principal"] != mint[2]["principal"]
        assert run_access.is_principal(mint[0]["principal"])

    def test_without_the_oauth_secret_a_signed_in_session_is_anonymous(self, route_settings):
        route_settings.github_client_secret = type(route_settings.github_client_secret)("")
        app.state.github_sessions.user_tokens.set("s1", {"access_token": "t", "username": "a", "user_id": 42})
        assert _call("POST", self.URL, headers={"X-GitHub-Session": "s1"}).json()["kind"] == "anonymous"


class TestRetention:
    """D10: a principal hash is kept as long as the run's download, and no longer than the archive TTL."""

    def test_an_owner_record_older_than_the_ttl_goes_when_the_run_has_no_download(self, workspace):
        run_access.record_owner("e" * 32, ALICE)
        _age(run_access.owner_record_path("e" * 32), 7200)
        assert run_access.sweep_owner_records(3600) == 1
        assert not os.path.exists(run_access.owner_record_path("e" * 32))

    def test_an_owner_record_stays_while_the_runs_download_does(self, workspace):
        run_id = "f" * 32
        os.makedirs(run_download_dir(create_run_workspace(run_id)))
        run_access.record_owner(run_id, ALICE)
        _age(run_access.owner_record_path(run_id), 7200)
        assert run_access.sweep_owner_records(3600) == 0
        assert os.path.exists(run_access.owner_record_path(run_id))

    def test_a_young_owner_record_stays(self, workspace):
        run_access.record_owner("e" * 32, ALICE)
        assert run_access.sweep_owner_records(3600) == 0

    def test_the_record_holds_a_hash_not_the_principal(self, workspace):
        run_access.record_owner("e" * 32, ALICE)
        with open(run_access.owner_record_path("e" * 32), encoding="utf-8") as handle:
            stored = handle.read()
        assert ALICE not in stored and run_access.principal_hash(ALICE) in stored


class TestOwnerRecordPath:
    """The record's path is built from a request's run id: it never leaves the run workspace root."""

    def test_a_run_id_names_a_file_directly_in_the_root(self, workspace):
        path = run_access.owner_record_path("e" * 32)
        assert path == os.path.join(os.path.abspath(str(workspace)), "besser_llm_" + "e" * 32 + ".owner")

    def test_a_root_that_is_not_normalised_gives_the_same_file(self, workspace, monkeypatch):
        monkeypatch.setattr(get_settings(), "llm_run_workspace_root", os.path.join(str(workspace), "sub", os.pardir))
        assert run_access.owner_record_path("e" * 32) == os.path.join(
            os.path.abspath(str(workspace)), "besser_llm_" + "e" * 32 + ".owner")

    @pytest.mark.parametrize("run_id", ["", "e" * 31, "E" * 32, "../" + "e" * 29, "e" * 32 + "\n", None, 7])
    def test_anything_but_a_run_id_has_no_path(self, run_id):
        assert run_access.owner_record_path(run_id) is None

    @pytest.mark.parametrize("run_id", ["/../../outside", "/../../" + "e" * 32, "x" + os.sep + os.pardir + os.sep + os.pardir + os.sep + "y"])
    def test_a_path_outside_the_root_is_refused_even_if_the_id_check_let_it_through(self, monkeypatch, run_id):
        monkeypatch.setattr(run_access, "_RUN_ID_RE", re.compile(r"(?s).*"))
        assert run_access.owner_record_path(run_id) is None
        assert run_access.owner_record_path("e" * 32) is not None

    def test_a_sibling_folder_whose_name_starts_with_the_roots_is_outside_it(self, workspace, monkeypatch):
        monkeypatch.setattr(run_access, "_RUN_ID_RE", re.compile(r"(?s).*"))
        sibling = os.path.basename(os.path.abspath(str(workspace))) + "x"
        assert run_access.owner_record_path(f"/../../{sibling}/y") is None


def test_a_cross_origin_client_may_send_the_principal_header():
    """The editor's dev server is another origin than the backend: CORS must let the header through."""
    from besser.utilities.web_modeling_editor.backend.backend import ALLOWED_ORIGINS

    response = _call("OPTIONS", f"{API}/runs/{'a' * 32}", headers={
        "Origin": ALLOWED_ORIGINS[0], "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": HEADER.lower()})
    assert response.status_code == 200, response.text
    allowed = response.headers.get("access-control-allow-headers", "").lower()
    assert HEADER.lower() in allowed


@pytest.mark.parametrize("value, mode", [("enforce", "enforce"), (" ENFORCE ", "enforce"), ("log", "log"),
                                         ("strict", "log"), ("", "log")])
def test_the_mode_is_log_unless_set_to_enforce(monkeypatch, value, mode):
    from besser.utilities.web_modeling_editor.backend.settings import BackendSettings

    monkeypatch.setenv("BESSER_RUN_ACCESS_MODE", value)
    assert BackendSettings().run_access_mode == mode


def _age(path: str, seconds: float) -> None:
    old = time.time() - seconds
    os.utime(path, (old, old))
