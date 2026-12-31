"""An app with a login component keeps its sign-in through later runs of the Spec-Driven Agent.

The backend of a web app is generated again when the model changes. Whether it has accounts is said by the
screens, not by the class model: without them it came back open to anyone. A scripted client stands in for
the language model; the backend each run leaves is started and asked by somebody who is not signed in.
"""
import os
import re
import shutil

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.gui.dashboard import LoginComponent
from besser.BUML.metamodel.state_machine.agent import Agent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.web_app import WebAppGenerator
from besser.spec_driven_agent.pipeline import regeneration
from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator
from besser.spec_driven_agent.state.generator_output import GENERATOR_OUTPUT_FILENAME
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.sign_in import SIGN_IN_REMOVED, collect_sign_in_issues
from besser.spec_driven_agent.validation.user_wording import user_sentence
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


def _orchestrator(folder, model, screens, previous=None):
    agent = ScriptedAgent(str(folder), [], ["Check the app"])
    client, agent.transport = claude_run_client("claude-sonnet-4-6", agent, with_thinking=False)
    run = agent.orchestrator = LLMOrchestrator(
        llm_client=client, domain_model=model, gui_model=screens, output_dir=str(folder), max_turns=6,
        max_runtime_seconds=200, use_streaming=False, enable_requirements_ledger=False, auto_fix_issues=False,
        previous_domain_model=previous)
    return agent, run


def _run(folder, model, screens, previous=None, request="Books get a shelf."):
    """One run on the app in ``folder``; the first one makes it."""
    _, run = _orchestrator(folder, model, screens, previous)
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


def _notices(run):
    return [issue.message for issue in run._validation_issues if issue.message.startswith("sign-in notice:")]


def _edit(folder, rel, old, new):
    text = _text(folder, rel)
    assert old in text
    (folder / "web_app" / rel).write_text(text.replace(old, new), encoding="utf-8")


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
    assert "`AccountGate`" in run._regeneration.note()
    assert "## Accounts" in _text(app, "README.md")

    run = _run(app, _model(), _login("google"), _model(), "Also with Google.")
    assert _stranger(app) == (401, ["google"])
    assert _blockers(run) == [] and _notices(run) == []


@pytest.mark.parametrize("before", [(), (LoginComponent("login"),), (LoginComponent("login", ["microsoft"]),)],
                         ids=["no sign-in", "password", "Microsoft"])
def test_the_readme_and_the_compose_file_follow_the_sign_in(app, tmp_path, before):
    """The backend's log sends people to the README, and Compose passes only the variables it lists."""
    _run(app, _model(), _screens(*before))
    _edit(app, "README.md", "This needs [Python]", "Call Ada first. This needs [Python]")
    _edit(app, "docker-compose.yml", '"3000:3000"', '"3100:3000"')
    run = _run(app, _model(), _login("google", "microsoft"), _model(), "People sign in with Google and Microsoft.")

    WebAppGenerator(_model(), _login("google", "microsoft"), output_dir=str(tmp_path / "new")).generate()
    for rel, mine, generated in (("README.md", "Call Ada first. This", "This"),
                                 ("docker-compose.yml", '"3100:3000"', '"3000:3000"')):
        assert mine in _text(app, rel)
        assert _text(app, rel).replace(mine, generated) == (tmp_path / "new" / rel).read_text(encoding="utf-8")
        assert f"web_app/{rel}" in run._regenerated_files
    assert _notices(run) == [] and _blockers(run) == []


def test_a_readme_and_a_compose_file_that_do_not_merge_are_named_with_what_they_need(app):
    _run(app, _model(), _screens())
    (app / "web_app" / "README.md").write_text("# Our library\n\nCall Ada.\n", encoding="utf-8")
    _edit(app, "docker-compose.yml", "sqlite:///./data/Library.db", "postgresql://db/library")
    run = _run(app, _model(), _login("google", "microsoft"), _model(), "People sign in.")

    assert _text(app, "README.md") == "# Our library\n\nCall Ada.\n"
    assert {"web_app/README.md", "web_app/docker-compose.yml"} <= {left["path"] for left in run._left_to_agent}
    note = run._regeneration.note()
    for said in ("`web_app/README.md` has to say", "administrator", "forgot", "GOOGLE_CLIENT_SECRET", "MICROSOFT_TENANT",
                 "http://localhost:8000/auth/providers/google/callback", "xms_edov",
                 "`web_app/docker-compose.yml` has to list these variables"):
        assert said in note, said
    # The scripted client does none of it, and the result of the run says so.
    said = " ".join(_notices(run))
    assert said.count("With Docker Compose the button for") == 2 and said.count("No README of the app says") == 2
    assert _blockers(run) == []


def test_without_pygit2_only_an_edited_file_is_left_to_the_agent(app, monkeypatch):
    _run(app, _model(), _screens())
    _edit(app, "README.md", "## Data", "## Our data")
    monkeypatch.setattr("besser.utilities.three_way_merge._load_pygit2", lambda: None)
    run = _run(app, _model(), _login("google"), _model(), "People sign in.")
    assert "## Our data" in _text(app, "README.md") and "`web_app/README.md` has to say" in run._regeneration.note()
    assert "GOOGLE_CLIENT_ID" in _text(app, "docker-compose.yml")


def test_a_readme_that_was_deleted_stays_deleted(app):
    _run(app, _model(), _screens())
    (app / "web_app" / "README.md").unlink()
    run = _run(app, _model(), _login("google"), _model(), "People sign in.")
    assert not (app / "web_app" / "README.md").exists()
    assert run._regeneration.not_restored == ["web_app/README.md"]
    assert ["No README" in notice for notice in _notices(run)] == [True]


def test_the_readme_of_an_app_with_an_agent_says_whom_the_agent_answers(app):
    WebAppGenerator(_model(), _screens(), output_dir=str(app / "web_app"), agent_models=[Agent("Guide")]).generate()
    stored = regeneration._generate("generate_web_app", _model(), "web_app")[0]
    regeneration.store_generator_output(str(app), "web_app", stored, regeneration.get_besser_version())
    result, _ = regeneration.regenerate(str(app), "generate_web_app", _model(), set(), previous_domain_model=_model(),
                                        gui_model=_login(), agent_model=Agent("Guide"))
    assert "An agent of this app answers anyone who reaches its port" in _text(app, "README.md")
    assert result.to_update == []


def test_the_backend_follows_when_the_login_component_goes(app):
    _run(app, _model(), _login("google"))
    run = _run(app, _model(), _screens(), _model(), "No sign-in any more.")
    assert _stranger(app) == (200, None)
    assert "answers anyone who reaches it" in run._regeneration.note()
    assert not _text(app, "backend/accounts.py") and not _text(app, "backend/sign_in_providers.py")
    assert not re.search("administrator|GOOGLE", _text(app, "README.md") + _text(app, "docker-compose.yml"), re.I)
    assert "As generated, everyone who reaches this app can read and change its data" in _text(app, "README.md")
    assert _blockers(run) == []

    # The result of that run says that the data is open, also after a resume; the next run does not say it again.
    assert _notices(run) == [SIGN_IN_REMOVED] and _classify_issue(SIGN_IN_REMOVED).severity == "warning"
    assert "anyone who can reach the app can read and change its data" in user_sentence(SIGN_IN_REMOVED)
    _, resumed = _orchestrator(app, _model(), _screens(), _model())
    resumed._restore_modify_state(run._modify_checkpoint_state())
    assert resumed._sign_in_removed is True
    assert _notices(_run(app, _model("shelf"), _screens(), _model())) == []


def test_a_gate_without_accounts_in_the_backend_is_a_blocker(app):
    """An edited index.tsx keeps the gate when the login component goes: nobody would get into the app."""
    _run(app, _model(), _login("google"))
    _edit(app, "frontend/src/index.tsx", "<App />", "<App  />")
    run = _run(app, _model(), _screens(), _model(), "No sign-in any more.")
    assert _stranger(app) == (200, None) and GATE in _text(app, "frontend/src/index.tsx")
    [found] = [blocker for blocker in _blockers(run) if "sign-in:" in blocker]
    assert "nobody gets in" in found and "src/index.tsx" in found

    # Done as the finding asks, also by a comment: the folder that is left over is no fault.
    _edit(app, "frontend/src/index.tsx", GATE, "{/* <AccountGate> */}")
    _edit(app, "frontend/src/index.tsx", "</AccountGate>", "")
    assert (app / "web_app/frontend/src/accounts/AccountGate.tsx").is_file()
    assert collect_sign_in_issues(str(app)) == []


def test_a_gate_with_accounts_of_the_apps_own_is_not_judged(app):
    _run(app, _model(), _login())
    (app / "web_app/backend/accounts.py").write_text(
        'router = APIRouter()\n\n\n@router.get("/auth/status")\ndef status():\n    return {}\n', encoding="utf-8")
    assert collect_sign_in_issues(str(app)) == []


@pytest.mark.parametrize("environment, missing", [
    ("    environment:\n      GOOGLE_CLIENT_ID:\n      GOOGLE_CLIENT_SECRET: ${SECRET}\n", False),
    ("    environment:\n      - GOOGLE_CLIENT_ID=id\n      - GOOGLE_CLIENT_SECRET\n", False),
    ("    env_file: settings\n", False), ("", True), ("    environment:\n      - GOOGLE_CLIENT_ID\n", True)])
def test_what_a_compose_file_passes_to_the_backend(app, environment, missing):
    WebAppGenerator(_model(), _login("google"), output_dir=str(app / "web_app")).generate()
    (app / "web_app" / "docker-compose.yml").write_text(
        "services:\n  db:\n    image: postgres\n  api:\n    build: ./backend\n" + environment, encoding="utf-8")
    found = collect_sign_in_issues(str(app))
    assert len(found) == missing and all("GOOGLE_CLIENT_SECRET" in issue for issue in found)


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
