"""An app with a login component keeps its sign-in through later runs of the Spec-Driven Agent.

The backend of a web app is generated again when the model changes. Whether it has accounts is said by the
screens, not by the class model: without them it came back open to anyone. A scripted client stands in for
the language model; the backend each run leaves is started and asked by somebody who is not signed in.
"""
import os
import shutil

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.gui.dashboard import LoginComponent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.state.generator_output import GENERATOR_OUTPUT_FILENAME
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.sign_in import collect_sign_in_issues
from tests.generators.backend.generated_app import booted
from tests.spec_driven_agent.run_transport import ROUTING, claude_run_client
from tests.spec_driven_agent.scripted_rig import ScriptedAgent

for package in ("argon2", "limits", "jwt", "cryptography"):
    pytest.importorskip(package)

GATE = "<AccountGate>"


@pytest.fixture(autouse=True)
def a_web_app(monkeypatch):
    for name, value in {"target_kind": "web_app", "target_description": "web app", "has_user_interface": True,
                        "generator": "generate_web_app"}.items():
        monkeypatch.setitem(ROUTING, name, value)


@pytest.fixture
def app(tmp_path):
    folder = tmp_path / "app"
    folder.mkdir()
    return folder


def _model(*attributes):
    names = ("title", *attributes)
    return DomainModel(name="Library", types={
        Class(name="Book", attributes={Property(name=name, type=StringType) for name in names})})


def _screens(*components):
    home = Screen("Home", "Home", {Text(name="hello", content="Hello"), *components}, is_main_page=True)
    return GUIModel("App", "app", "1", "1", {Module("m", {home})}, "")


def _login(*providers):
    return _screens(LoginComponent("login", list(providers)))


def _run(folder, model, screens, previous=None, request="Books get a shelf."):
    """One run on the app in ``folder``; the first one makes it."""
    agent = ScriptedAgent(str(folder), [], ["Check the app"])
    client, agent.transport = claude_run_client("claude-sonnet-4-6", agent, with_thinking=False)
    run = agent.orchestrator = LLMOrchestrator(
        llm_client=client, domain_model=model, gui_model=screens, output_dir=str(folder), max_turns=6,
        max_runtime_seconds=200, use_streaming=False, enable_requirements_ledger=False, auto_fix_issues=False,
        previous_domain_model=previous)
    if previous is None:
        run.run("Build a web app for my books.")
    else:
        run.modify(request)
    return run


def _text(folder, rel):
    path = folder / "web_app" / rel
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def _stranger(folder):
    """What somebody who is not signed in is answered: the books, and the providers to sign in with."""
    backend = folder.parent / "started"
    shutil.rmtree(backend, ignore_errors=True)
    shutil.copytree(folder / "web_app" / "backend", backend)
    (backend / "samples.py").touch()  # ``booted`` is for a backend with its tests
    with booted(backend) as (client, _):
        books, providers = client.get("/book/"), client.get("/auth/providers")
        return books.status_code, [row["id"] for row in providers.json()] if providers.status_code == 200 else None


@pytest.fixture
def google(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLIENT_ID", "id")
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "secret")


def _blockers(run):
    return [str(issue) for issue in run._validation_issues if issue.severity == "blocker"]


@pytest.mark.parametrize("stored", [True, False], ids=["merged", "without the stored output"])
def test_a_new_attribute_leaves_the_app_closed(app, google, stored):
    _run(app, _model(), _login("google"))
    assert _stranger(app) == (401, ["google"])
    if not stored:
        (app / GENERATOR_OUTPUT_FILENAME).unlink()

    run = _run(app, _model("shelf"), _login("google"), _model())

    assert "shelf" in _text(app, "backend/sql_alchemy.py")
    assert GATE in _text(app, "frontend/src/index.tsx")
    assert _stranger(app) == (401, ["google"])
    assert run._regeneration.sign_in == "" and _blockers(run) == []


def test_a_run_without_the_screens_leaves_the_app_closed(app, google):
    _run(app, _model(), _login("google"))
    _run(app, _model("shelf"), None, _model())
    assert "shelf" in _text(app, "backend/sql_alchemy.py")
    assert _stranger(app) == (401, ["google"])


def test_a_login_component_added_later_brings_its_server_side(app, google):
    _run(app, _model(), _screens())
    assert _stranger(app) == (200, None)

    run = _run(app, _model(), _login(), _model(), "People sign in.")
    assert GATE in _text(app, "frontend/src/index.tsx")
    assert _stranger(app) == (401, None)
    assert "docker-compose" not in run._regeneration.note() and "`AccountGate`" in run._regeneration.note()

    run = _run(app, _model(), _login("google"), _model(), "Also with Google.")
    assert _stranger(app) == (401, ["google"])
    assert "GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET" in run._regeneration.note()
    assert _blockers(run) == []


def test_the_backend_follows_when_the_login_component_goes(app):
    _run(app, _model(), _login("google"))
    run = _run(app, _model(), _screens(), _model(), "No sign-in any more.")
    assert _stranger(app) == (200, None)
    assert "answers anyone who reaches it" in run._regeneration.note()
    assert not _text(app, "backend/accounts.py") and not _text(app, "backend/sign_in_providers.py")
    assert _blockers(run) == []


def test_without_a_login_component_nothing_about_it_changes(app):
    _run(app, _model(), _screens())
    run = _run(app, _model("shelf"), _screens(), _model())
    assert run._regeneration.sign_in == ""
    run = _run(app, _model("shelf"), _screens(), _model("shelf"), "Another colour.")
    assert run._regeneration is None


def test_accounts_that_are_not_in_use_are_a_blocker(app):
    _run(app, _model(), _login())
    assert collect_sign_in_issues(str(app)) == []

    for rel, line in {"backend/main_api.py": "accounts.install(app)", "frontend/src/index.tsx": GATE}.items():
        path = app / "web_app" / rel
        path.write_text(_text(app, rel).replace(line, ""), encoding="utf-8")
    found = collect_sign_in_issues(str(app))

    assert {os.path.basename(issue.split(" is there")[0]) for issue in found} == {"accounts.py", "AccountGate.tsx"}
    assert {_classify_issue(issue).severity for issue in found} == {"blocker"}


def test_accounts_of_the_apps_own_are_not_judged(app):
    (app / "accounts.py").write_text("ACCOUNTS = ['cash', 'bank']\n", encoding="utf-8")
    assert collect_sign_in_issues(str(app)) == []
