"""A login component on a page of the GUI model: the web app has accounts, in its backend and its pages, without being
asked for them."""
import filecmp
import os
import re

import pytest
import yaml

from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
from besser.BUML.metamodel.gui.dashboard import LoginComponent
from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType
from besser.generators.web_app import WebAppGenerator

GOOGLE = ["GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"]
MICROSOFT = ["MICROSOFT_CLIENT_ID", "MICROSOFT_CLIENT_SECRET", "MICROSOFT_TENANT"]
COMMON = ["APP_URL", "API_URL", "SIGN_IN_DOMAINS"]


@pytest.fixture
def generate(tmp_path):
    def run(name, *components, **options):
        model = DomainModel(name="Library", types={Class(name="Book", attributes={Property(name="title", type=StringType)})})
        home = Screen("Home", "Home", {Text(name="hello", content="Hello"), *components}, is_main_page=True)
        gui_model = GUIModel("App", "app", "1", "1", {Module("m", {home})}, "")
        folder = tmp_path / name
        WebAppGenerator(model, gui_model, output_dir=str(folder), **options).generate()
        return folder
    return run


def _tree(folder):
    return {os.path.relpath(os.path.join(root, name), folder) for root, _, names in os.walk(folder) for name in names}


def _environment(folder):
    return yaml.safe_load((folder / "docker-compose.yml").read_text(encoding="utf-8"))["services"]["backend"]["environment"]


@pytest.mark.parametrize("providers, variables", [
    ([], []), (["google"], COMMON + GOOGLE), (["microsoft"], COMMON + MICROSOFT),
    (["microsoft", "google"], COMMON + GOOGLE + MICROSOFT)])
def test_the_component_brings_accounts_and_its_providers(generate, providers, variables):
    folder = generate("app", LoginComponent("login", providers=providers))
    assert (folder / "backend" / "accounts.py").is_file()
    assert "<AccountGate>" in (folder / "frontend" / "src" / "index.tsx").read_text(encoding="utf-8")
    assert (folder / "backend" / "sign_in_providers.py").is_file() is bool(providers)
    assert _environment(folder)[1:] == ["SETUP_CODE"] + variables

    readme = (folder / "README.md").read_text(encoding="utf-8")
    assert "## Accounts" in readme and "whoever is signed out sees only the page to sign in on" in readme
    for variable in COMMON + GOOGLE + MICROSOFT:
        assert bool(re.search(rf"\b{variable}\b", readme)) is (variable in variables), variable
    for provider, where in {"google": "console.cloud.google.com", "microsoft": "entra.microsoft.com"}.items():
        assert (where in readme) is (provider in providers)
        assert (f"http://localhost:8000/auth/providers/{provider}/callback" in readme) is (provider in providers)
    assert max(len(line) for line in readme.splitlines() if not line.startswith(("|", ".venv"))) <= 125


def test_two_components_bring_the_providers_of_both(generate):
    folder = generate("app", LoginComponent("one", ["microsoft"]), LoginComponent("two", ["google"], password=False))
    assert _environment(folder)[1:] == ["SETUP_CODE"] + COMMON + GOOGLE + MICROSOFT


@pytest.mark.parametrize("accounts", [False, True])
def test_without_the_component_nothing_of_it_is_there(generate, accounts):
    folder = generate("app", accounts=accounts)
    names = _tree(folder)
    assert not {name for name in names if "SignInPanel" in name or "providers" in name or "signIn" in name}
    assert (os.path.join("backend", "accounts.py") in names) is accounts
    assert _environment(folder)[1:] == (["SETUP_CODE"] if accounts else [])
    assert "sign in on" not in (folder / "README.md").read_text(encoding="utf-8").lower()


def test_with_the_component_the_option_changes_nothing(generate):
    login = LoginComponent("login", ["google"])
    off, on = generate("off", login, accounts=False), generate("on", login, accounts=True)
    names = sorted(_tree(off))
    assert set(names) == _tree(on)
    assert filecmp.cmpfiles(off, on, names, shallow=False) == (names, [], [])


def test_the_output_of_the_domain_model_alone_is_the_same(generate, tmp_path):
    """What a change of the domain model writes again must not take the accounts out of the backend."""
    folder = generate("app", LoginComponent("login", ["google"]))
    before = (folder / "backend" / "main_api.py").read_bytes()
    model = DomainModel(name="Library", types={Class(name="Book", attributes={Property(name="title", type=StringType)})})
    gui_model = GUIModel("App", "app", "1", "1", {Module("m", {Screen(
        "Home", "Home", {LoginComponent("login", ["google"])}, is_main_page=True)})}, "")
    WebAppGenerator(model, gui_model, output_dir=str(folder)).generate_model_output()
    assert (folder / "backend" / "main_api.py").read_bytes() == before
    assert (folder / "backend" / "sign_in_providers.py").is_file()


def test_an_app_without_a_gui_model_has_its_backend(tmp_path):
    model = DomainModel(name="Library", types={Class(name="Book", attributes={Property(name="title", type=StringType)})})
    WebAppGenerator(model, None, output_dir=str(tmp_path)).generate_model_output()
    assert not (tmp_path / "backend" / "accounts.py").exists()
