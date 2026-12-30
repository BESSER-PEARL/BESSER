"""A check that starts the app starts it with values for the variables it needs.

An app that reads ``os.environ["JWT_SECRET"]`` with no default does not start in the checks' scrubbed
environment. That was a blocker, and the repair that cleared it wrote a default secret into the source.
"""

from __future__ import annotations

import importlib.util

import pytest

from besser.spec_driven_agent.agent.tool_executor import _breaks_module_import
from besser.spec_driven_agent.validation.api_probe import probe_api_scenario
from besser.spec_driven_agent.validation.app_environment import PLACEHOLDER, placeholder_env
from besser.spec_driven_agent.validation.constructibility import collect_constructibility_report
from besser.spec_driven_agent.validation.issues import _classify_issue
from besser.spec_driven_agent.validation.python_imports import _import_smoke_issues

pytest.importorskip("fastapi")

_REQUIRE = """import os
def require(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} must be set")
    return value
SECRET, MAIL = require("JWT_SECRET"), require("MAIL_KEY")
"""
_SETTINGS = """from pydantic_settings import BaseSettings, SettingsConfigDict
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_")
    jwt_secret: str
settings = Settings()
"""
_SIGNED = """
@app.middleware("http")
async def sign(request, call_next):
    response = await call_next(request)
    response.headers["x-sig"] = os.environ["JWT_SECRET"][:3]
    return response
"""


def _app(tmp_path, model, head: str = "", tail: str = ""):
    from besser.generators.backend import BackendGenerator

    BackendGenerator(model=model, output_dir=str(tmp_path / "backend")).generate()
    main = tmp_path / "backend" / "main_api.py"
    main.write_text(head + main.read_text(encoding="utf-8") + tail, encoding="utf-8")
    return str(tmp_path)


def _blockers(issues) -> list[str]:
    return [issue for issue in issues if _classify_issue(issue).severity == "blocker"]


@pytest.mark.parametrize("head, tail", [
    ("import os\nSECRET = os.environ['JWT_SECRET']\n", ""),
    (_REQUIRE, ""),
    pytest.param(_SETTINGS, "", marks=pytest.mark.skipif(
        importlib.util.find_spec("pydantic_settings") is None, reason="pydantic-settings is not installed")),
    ("import os\n", _SIGNED),
], ids=["environ", "helper", "settings class", "in a request"])
def test_an_app_that_needs_a_secret_is_checked_with_one(tmp_path, player_team_domain_model, head, tail):
    report = collect_constructibility_report(_app(tmp_path, player_team_domain_model, head, tail))

    assert report["issues"] == []
    assert report["backends"][0]["entities"], "the app was started and its routes were tried"


def test_a_value_the_check_cannot_guess_is_not_checked_rather_than_broken(tmp_path, player_team_domain_model):
    output = _app(tmp_path, player_team_domain_model, "import os\nPORT = int(os.environ['SMTP_PORT'])\n")

    issues = collect_constructibility_report(output)["issues"]

    assert len(issues) == 1 and "did not run" in issues[0] and "SMTP_PORT" in issues[0]
    assert not _blockers(issues) and PLACEHOLDER not in issues[0]


@pytest.mark.parametrize("head", [
    "import os\nif os.environ['APP_ENV'] not in ('dev', 'prod'):\n    raise ValueError('APP_ENV must be dev or prod')\n",
    pytest.param(_SETTINGS.replace("jwt_secret: str", "smtp_port: int"), marks=pytest.mark.skipif(
        importlib.util.find_spec("pydantic_settings") is None, reason="pydantic-settings is not installed")),
], ids=["named in the error", "settings class"])
def test_a_rejected_placeholder_is_not_checked_rather_than_broken(tmp_path, player_team_domain_model, head):
    issues = collect_constructibility_report(_app(tmp_path, player_team_domain_model, head))["issues"]

    assert len(issues) == 1 and "did not run" in issues[0] and not _blockers(issues)


def test_variables_read_through_a_short_name_get_a_value(tmp_path, player_team_domain_model):
    head = "import os\nenv = os.environ\nSECRET, MAIL = env['JWT_SECRET'], env['MAIL_KEY']\n"

    assert collect_constructibility_report(_app(tmp_path, player_team_domain_model, head))["issues"] == []


@pytest.mark.parametrize("head, error", [
    ("import os\nSECRET = os.environ['JWT_SECRET']\nX = undefined_name\n", "NameError"),
    ("import os\nSECRET = os.environ['JWT_SECRET']\nraise RuntimeError('adapter is broken')\n",
     "RuntimeError: adapter is broken"),
    ("import os\nSECRET = os.environ['JWT_SECRET']\nraise ValueError('invalid adapter')\n",
     "ValueError: invalid adapter"),
    ("import os\nSECRET = os.getenv('JWT_SECRET')\nraise RuntimeError('wrong')\n", "RuntimeError: wrong"),
    ("X = {'a': 1}['b']\n", "KeyError: 'b'"),
    ("import os\nSECRET = os.environ['JWT_SECRET']\nprint(JWT_SECRET)\n", "NameError"),
    ("import os\nSECRET = os.environ['JWT_SECRET']\nX = {}['JWT_SECRET']\n", "KeyError: 'JWT_SECRET'"),
])
def test_a_broken_app_stays_a_blocker(tmp_path, player_team_domain_model, head, error):
    issues = _blockers(collect_constructibility_report(_app(tmp_path, player_team_domain_model, head))["issues"])

    assert len(issues) == 1 and error in issues[0]


def test_an_api_scenario_runs_on_an_app_that_needs_a_secret(tmp_path, player_team_domain_model):
    output = _app(tmp_path, player_team_domain_model, "import os\nSECRET = os.environ['JWT_SECRET']\n")

    assert probe_api_scenario(output, [{"method": "GET", "path": "/openapi.json"}])["status"] == "passed"


def test_an_api_scenario_keeps_the_fault_after_supplying_a_secret(tmp_path, player_team_domain_model):
    output = _app(tmp_path, player_team_domain_model,
                  "import os\nSECRET = os.environ['JWT_SECRET']\nraise RuntimeError('adapter is broken')\n")

    report = probe_api_scenario(output, [{"method": "GET", "path": "/openapi.json"}])

    assert report["boot"] == "boot_error" and "RuntimeError: adapter is broken" in report["error"]


def test_an_orm_module_that_needs_its_database_address_imports(tmp_path):
    before = ("import os\nfrom sqlalchemy import create_engine\nfrom sqlalchemy.orm import declarative_base\n"
              "Base = declarative_base()\n")
    after = before + "engine = create_engine(os.environ['DATABASE_URL'])\n"
    path = tmp_path / "sql_alchemy.py"
    path.write_text(before, encoding="utf-8")

    assert _breaks_module_import(str(path), before, after, str(tmp_path)) is None
    assert "NameError" in _breaks_module_import(str(path), before, after + "nope\n", str(tmp_path))
    path.write_text(after, encoding="utf-8")
    assert _import_smoke_issues(str(tmp_path)) == []


def test_only_variables_with_no_value_get_a_placeholder(tmp_path):
    (tmp_path / "app.py").write_text(
        "import os\nA = os.environ['A_KEY']\nB = os.getenv('B_KEY', 'x')\nC = os.environ.get('C_KEY')\n"
        "D = os.environ['REPORTS_DATABASE_URL']\nE = os.environ['E_KEY']\n", encoding="utf-8")

    assert placeholder_env(str(tmp_path), {"E_KEY": "set"}) == {
        "A_KEY": PLACEHOLDER, "C_KEY": PLACEHOLDER, "REPORTS_DATABASE_URL": "sqlite://"}
