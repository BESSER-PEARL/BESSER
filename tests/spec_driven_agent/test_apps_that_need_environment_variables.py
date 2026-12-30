"""A check that starts the app starts it with values for the variables it needs.

An app that reads ``os.environ["JWT_SECRET"]`` with no default does not start in the checks' scrubbed
environment. That was a blocker, and the repair that cleared it wrote a default secret into the source.
"""

from __future__ import annotations

import importlib.util

import pytest

from besser.spec_driven_agent.agent.tool_executor import _breaks_module_import
from besser.spec_driven_agent.validation.api_probe import probe_api_scenario
from besser.spec_driven_agent.validation.app_environment import (
    PLACEHOLDER, placeholder_env, run_supplied, set_databases)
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


_ADDRESS = "postgresql://{e['DB_USER']}:{e['DB_PASSWORD']}@{e['DB_HOST']}:%s/{e['DB_NAME']}"
_PARTS = "\nfrom sqlalchemy.engine import make_url\ne = os.environ\nmake_url(f\"" + _ADDRESS % "{e['DB_PORT']}" + "\")\n"


@pytest.mark.parametrize("name", ["sql_alchemy.py", "pydantic_classes.py"])
@pytest.mark.parametrize("reads", [
    _PARTS,
    "\nPOOL = int(os.environ['DB_POOL_SIZE'])\n",
    "\nif os.environ['APP_ENV'] not in ('dev', 'prod'):\n    raise RuntimeError('APP_ENV must be dev or prod')\n",
], ids=["address in parts", "number", "one of a list"])
def test_a_module_that_refuses_the_placeholder_is_saved_and_noted_as_not_checked(
        tmp_path, player_team_domain_model, name, reads):
    """Also when they are read through another name (``e``), where each start shows one more variable."""
    output = _app(tmp_path, player_team_domain_model)
    path = tmp_path / "backend" / name
    before = "import os\n" + path.read_text(encoding="utf-8")

    assert _breaks_module_import(str(path), before, before + reads, output) is None
    assert "NameError" in _breaks_module_import(str(path), before, before + "\nnope\n" + reads, output)
    path.write_text(before + reads, encoding="utf-8")
    issues = _import_smoke_issues(output)
    assert len(issues) == 1 and "did not run" in issues[0] and "environment variables" in issues[0]
    assert not _blockers(issues) and PLACEHOLDER not in issues[0]
    path.write_text(before + "\nnope\n" + reads, encoding="utf-8")
    assert "NameError" in _blockers(_import_smoke_issues(output))[0]


def test_an_address_whose_driver_the_server_lacks_can_be_saved(tmp_path):
    """The driver is a package of the app; a module of the app that is not there is still refused."""
    before = "import os\n"
    path = tmp_path / "sql_alchemy.py"
    path.write_text(before, encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("besser-no-such-driver\n", encoding="utf-8")
    read = before + "USER = os.environ['DB_USER']\n"

    assert _breaks_module_import(str(path), before, read + "import besser_no_such_driver\n", str(tmp_path)) is None
    assert "db_helpers" in _breaks_module_import(str(path), before, read + "import db_helpers\n", str(tmp_path))


_LOOP = """import os
REQUIRED = ["DB_USER", "DB_PASSWORD", "DB_HOST"]
for name in REQUIRED:
    if not os.environ.get(name):
        raise RuntimeError(f"{name} must be set")
"""


@pytest.mark.parametrize("tail, error", [("", None), ("KINDS = ['ADAPTER']\nraise RuntimeError('ADAPTER is broken')\n", "ADAPTER")])
def test_names_read_in_a_loop_all_get_a_value(tmp_path, player_team_domain_model, tail, error):
    output = _app(tmp_path, player_team_domain_model, _LOOP + tail)

    issues = collect_constructibility_report(output)["issues"]

    assert issues == [] if error is None else error in _blockers(issues)[0]


_LIMIT = """
@app.middleware("http")
async def limit(request, call_next):
    int(os.environ["MAX_ITEMS"])
    return await call_next(request)
"""


@pytest.mark.parametrize("head, tail", [
    ("import os\nPORT = int(os.environ['SMTP_PORT'])\n", ""),
    ("import os\n", _LIMIT),
    ("from sqlalchemy import create_engine\ncreate_engine('postgresql://u:p@db/shop')\n", ""),
], ids=["at the start", "in a request", "another database"])
def test_an_api_scenario_the_check_has_no_values_for_did_not_run(tmp_path, player_team_domain_model, head, tail):
    output = _app(tmp_path, player_team_domain_model, head, tail)

    report = probe_api_scenario(output, [{"method": "GET", "path": "/openapi.json"}])

    assert report["boot"] == "probe_error" and PLACEHOLDER not in report["error"]


def test_a_failure_before_the_request_that_lacks_a_value_stays_one(tmp_path, player_team_domain_model):
    tail = "\n@app.get('/limit')\nasync def limit():\n    return int(os.environ['MAX_ITEMS'])\n"
    output = _app(tmp_path, player_team_domain_model, "import os\n", tail)

    report = probe_api_scenario(output, [
        {"method": "GET", "path": "/gone", "expected_status": 200}, {"method": "GET", "path": "/limit"}])

    assert (report["boot"], report["status"]) == ("ok", "failed")


_NEEDS = "import os\nSECRET = os.environ['JWT_SECRET']\n"
# Each works without its variable, and stops or crashes with a value that is none.
_FALLBACK = "TTL = int(os.getenv('TTL') or 30)\nLEVEL = {'INFO': 20}[os.environ.get('LOG_LEVEL') or 'INFO']\n"
_SWITCH = ("if os.getenv('REDIS_URL'):\n    raise ConnectionError('no route to the host ' + os.environ['REDIS_URL'][:4])\n"
           "if 'SENTRY_DSN' in os.environ:\n    raise ValueError('Unsupported scheme')\n")
_LATER = "PORT = os.getenv('SMTP_PORT')\nif PORT:\n    PORT = int(PORT)\n"


def _in_a_create(body: str) -> str:
    """``body`` runs in each request that creates something."""
    lines = "".join(f"        {line}\n" for line in body.splitlines())
    return ("\n@app.middleware('http')\nasync def on_create(request, call_next):\n"
            f"    if request.method == 'POST':\n{lines}    return await call_next(request)\n")


@pytest.mark.parametrize("reads", [_FALLBACK, _SWITCH, _LATER, _FALLBACK + _SWITCH + _LATER],
                         ids=["or", "if", "if later", "all"])
def test_variables_the_app_can_do_without_stay_unset(tmp_path, player_team_domain_model, reads):
    """The placeholder for the secret came with one for each of these, and the app did not start any more."""
    output = _app(tmp_path, player_team_domain_model, _NEEDS + reads)

    report = collect_constructibility_report(output)

    assert report["issues"] == []
    supplied = report["backends"][0]["placeholder_environment"].keys()
    assert "JWT_SECRET" in supplied and supplied.isdisjoint({"TTL", "LOG_LEVEL", "REDIS_URL", "SENTRY_DSN", "SMTP_PORT"})
    assert probe_api_scenario(output, [{"method": "GET", "path": "/openapi.json"}])["status"] == "passed"


def test_an_app_that_stops_without_a_variable_it_asks_for_first_is_started_with_it(tmp_path, player_team_domain_model):
    head = "import os\nif os.getenv('JWT_SECRET'):\n    KEY = os.environ['JWT_SECRET']\nelse:\n    raise RuntimeError('no signing key')\n"

    assert collect_constructibility_report(_app(tmp_path, player_team_domain_model, head))["issues"] == []


def test_a_real_fault_beside_optional_variables_stays_a_blocker(tmp_path, player_team_domain_model):
    """A placeholder in ``TTL`` stopped the app before the fault, which was then noted as not checked."""
    head = _NEEDS + _FALLBACK + _SWITCH + "raise RuntimeError('adapter is broken')\n"

    issues = _blockers(collect_constructibility_report(_app(tmp_path, player_team_domain_model, head))["issues"])

    assert len(issues) == 1 and "adapter is broken" in issues[0]


_MAIL = "host = os.getenv('SMTP_HOST')\nif host and request.url.path.startswith('/team'):\n    raise OSError('Name or service not known')\n"
_CRASH = "if request.url.path.startswith('/player'):\n    raise RuntimeError('wrong')\n"


@pytest.mark.parametrize("head, body, crashed", [
    ("import os\n", _MAIL + _CRASH, {"Player"}),
    (_NEEDS, _MAIL + _CRASH, {"Player"}),
    ("import os\n", _MAIL + "os.environ['JWT_SECRET']\n" + _CRASH, {"Player"}),
    ("import os\n", _MAIL + "os.environ['JWT_SECRET']\n", set()),
    # Nothing but trying says that the players need this one and the teams are worse off with the other.
    ("import os\n", _MAIL + "if request.url.path.startswith('/player'):\n    'x' + os.getenv('SALT')\n", set()),
], ids=["a crash", "a secret and a crash", "a secret in the request and a crash", "a secret in the request", "two halves"])
def test_a_create_that_works_without_a_variable_is_not_called_broken(
        tmp_path, player_team_domain_model, head, body, crashed):
    """An app with one crash was run again with every feature switched on, and that run was reported."""
    output = _app(tmp_path, player_team_domain_model, head, _in_a_create(body))

    report = collect_constructibility_report(output)

    blockers = _blockers(report["issues"])
    assert {name for name in ("Player", "Team") for issue in blockers if f"creating {name} " in issue} == crashed
    assert len(blockers) == len(crashed) and all("RuntimeError: wrong" in issue for issue in blockers)
    entities = report["backends"][0]["entities"]
    assert {name for name, entry in entities.items() if entry["verdict"] != "created"} == crashed


def test_which_reads_need_a_value(tmp_path):
    (tmp_path / "app.py").write_text("""import os
A = os.getenv("A_KEY") or "y"
B = os.getenv("B_KEY") or None
if not os.getenv("C_KEY") or not os.getenv("D_KEY"):
    raise RuntimeError("no keys")
E = int(os.getenv("E_KEY")) if os.getenv("E_KEY") else 3
if os.environ.get("F_KEY"):
    F = os.environ["F_KEY"]
elif os.getenv("G_KEY") is not None:
    pass
H = os.environ["H_KEY"]
""", encoding="utf-8")

    assert set(placeholder_env(str(tmp_path), {})) == {"B_KEY", "C_KEY", "D_KEY", "H_KEY"}
    assert set(placeholder_env(str(tmp_path), {}, optional=False)) == {"H_KEY"}
    assert set(placeholder_env(str(tmp_path), {}, "A_KEY must be set", optional=False)) == {"A_KEY", "H_KEY"}


_ENGINE = "import os\nfrom sqlalchemy import create_engine\ncreate_engine(os.environ['%s'])\n"
_KEY = "from cryptography.fernet import Fernet\nBOX = Fernet(os.environ['BOX_KEY'])\n"


def _app_on(tmp_path, model, read: str, head: str = "") -> str:
    """The generated app with its own database behind ``read`` in place of ``DATABASE_URL``."""
    output = _app(tmp_path, model, head)
    path = tmp_path / "backend" / "database.py"
    source = path.read_text(encoding="utf-8")
    assert 'os.getenv("DATABASE_URL", default_url)' in source
    path.write_text(source.replace('os.getenv("DATABASE_URL", default_url)', read), encoding="utf-8")
    return output


@pytest.mark.parametrize("read", ["os.environ['POSTGRES_URL']", "os.environ['ANALYTICS_DB']", "os.getenv('STORE')",
                                  "os.environ['SHOP_DATABASE_URL']"])
def test_the_variable_of_the_database_may_have_any_name(tmp_path, player_team_domain_model, read):
    """Only a name that ends in ``DATABASE_URL`` or ``DB_URL`` got an address, one without a file."""
    output = _app_on(tmp_path, player_team_domain_model, read)

    report = collect_constructibility_report(output)

    assert report["issues"] == []
    assert {entry["verdict"] for entry in report["backends"][0]["entities"].values()} == {"created"}
    assert probe_api_scenario(output, [{"method": "GET", "path": "/openapi.json"}])["status"] == "passed"


@pytest.mark.parametrize("more", [
    _ENGINE % "ANALYTICS_DB",
    pytest.param(_KEY, marks=pytest.mark.skipif(
        importlib.util.find_spec("cryptography") is None, reason="cryptography is not installed")),
    "if ':' in os.environ['BOX_KEY']:\n    raise ValueError('not base64')\nos.mkdir(os.environ['UPLOAD_FOLDER'])\n",
], ids=["two databases", "a key", "a key and a folder"])
def test_only_the_variables_of_a_database_get_an_address(tmp_path, player_team_domain_model, more):
    report = collect_constructibility_report(_app(tmp_path, player_team_domain_model, _ENGINE % "POSTGRES_URL" + more))

    assert report["issues"] == []
    supplied = report["backends"][0]["placeholder_environment"]
    assert {name for name in ("BOX_KEY", "UPLOAD_FOLDER") if supplied.get(name, PLACEHOLDER) != PLACEHOLDER} == set()


@pytest.mark.parametrize("tail, error", [
    ("raise RuntimeError('adapter is broken')\n", "RuntimeError: adapter is broken"),
    ("SECRET = os.environ['JWT_SECRET']\ncreate_engine('no address')\n", "Could not parse SQLAlchemy URL"),
], ids=["a crash", "an address in the code"])
def test_a_broken_app_with_a_database_stays_a_blocker(tmp_path, player_team_domain_model, tail, error):
    output = _app(tmp_path, player_team_domain_model, _ENGINE % "POSTGRES_URL" + tail)

    issues = _blockers(collect_constructibility_report(output)["issues"])

    assert len(issues) == 1 and error in issues[0]


def test_a_crash_in_a_create_is_reported_on_a_database_of_another_name(tmp_path, player_team_domain_model):
    output = _app_on(tmp_path, player_team_domain_model, "os.environ['POSTGRES_URL']")
    with open(tmp_path / "backend" / "main_api.py", "a", encoding="utf-8") as main:
        main.write(_in_a_create(_CRASH))

    blockers = _blockers(collect_constructibility_report(output)["issues"])

    assert len(blockers) == 1 and "creating Player " in blockers[0] and "RuntimeError: wrong" in blockers[0]


def test_a_number_beside_a_database_is_not_checked_rather_than_broken(tmp_path, player_team_domain_model):
    head = _ENGINE % "POSTGRES_URL" + "PORT = int(os.environ['SMTP_PORT'])\n"

    issues = collect_constructibility_report(_app(tmp_path, player_team_domain_model, head))["issues"]

    assert len(issues) == 1 and "did not run" in issues[0] and not _blockers(issues)


def _hidden(name: str, stop: str) -> str:
    """The app opens a database and says in its own words that it cannot."""
    return f"try:\n    create_engine(os.environ['{name}'])\nexcept Exception:\n    {stop}\n"


_IMPORTS = "import os\nimport sys\nfrom sqlalchemy import create_engine\n"
_LONG_KEY = "if len(os.environ['BOX_KEY']) < 32:\n    %s\n"
_EXIT, _RAISE = "sys.exit(1)", "raise RuntimeError('The database could not be opened, see the README')"
_OWN_WORDS = {
    "exit": _hidden("POSTGRES_URL", _EXIT),
    "message": _hidden("ANALYTICS_DB", _RAISE),
    "message with the name": _hidden("POSTGRES_URL", "raise RuntimeError('cannot open POSTGRES_URL')"),
    "check of its own": "if '://' not in os.environ['POSTGRES_URL']:\n    raise ValueError('Invalid address')\n",
    "two databases and a key": _hidden("POSTGRES_URL", _RAISE) + _LONG_KEY % "raise ValueError('key too short')"
    + _hidden("ANALYTICS_DB", "raise RuntimeError('no analytics')"),
    "a key in the same words": _LONG_KEY % _EXIT + _hidden("POSTGRES_URL", _EXIT),
    "optional variables": _hidden("POSTGRES_URL", _EXIT) + _FALLBACK + _SWITCH,
    "only when it is set": "if os.getenv('POSTGRES_URL'):\n    create_engine(os.environ['POSTGRES_URL'] if '://' in "
                           "os.environ['POSTGRES_URL'] else sys.exit(1))\nelse:\n    raise RuntimeError('no address')\n",
}


@pytest.mark.parametrize("reads", _OWN_WORDS.values(), ids=_OWN_WORDS)
def test_an_app_may_say_in_its_own_words_that_the_database_cannot_be_opened(tmp_path, player_team_domain_model, reads):
    """An address was tried only for SQLAlchemy's own words, so the good app was a blocker."""
    output = _app(tmp_path, player_team_domain_model, _IMPORTS + reads)
    module = tmp_path / "backend" / "sql_alchemy.py"
    before = module.read_text(encoding="utf-8")

    assert collect_constructibility_report(output)["issues"] == []
    assert probe_api_scenario(output, [{"method": "GET", "path": "/openapi.json"}])["status"] == "passed"
    assert _breaks_module_import(str(module), before, _IMPORTS + reads + before, output) is None
    module.write_text(_IMPORTS + reads + before, encoding="utf-8")
    assert _import_smoke_issues(output) == []


def test_a_database_opened_in_a_request_may_fail_in_the_words_of_the_app(tmp_path, player_team_domain_model):
    output = _app(tmp_path, player_team_domain_model, _IMPORTS, _in_a_create(_hidden("POSTGRES_URL", _RAISE)))

    assert collect_constructibility_report(output)["issues"] == []


def test_a_number_beside_a_database_with_its_own_words_is_not_checked(tmp_path, player_team_domain_model):
    head = _IMPORTS + _hidden("POSTGRES_URL", _EXIT) + "PORT = int(os.environ['SMTP_PORT'])\n"

    issues = collect_constructibility_report(_app(tmp_path, player_team_domain_model, head))["issues"]

    assert len(issues) == 1 and "did not run" in issues[0] and not _blockers(issues)


@pytest.mark.parametrize("reads, error", [
    (_LONG_KEY % "raise ValueError('BOX_KEY is too short')", "adapter is broken"),
    (_LONG_KEY % _EXIT + "os.environ['MAIL_KEY']\n", "adapter is broken"),
    (_hidden("POSTGRES_URL", _RAISE), "The database could not be opened"),
], ids=["a key that names itself", "two keys", "behind a database"])
def test_an_address_never_hides_a_real_crash(tmp_path, player_team_domain_model, reads, error):
    """A key refuses the address before the fault: that says nothing about the app."""
    output = _app(tmp_path, player_team_domain_model, _IMPORTS + reads + "raise RuntimeError('adapter is broken')\n")

    issues = collect_constructibility_report(output)["issues"]

    assert len(_blockers(issues)) == len(issues) == 1 and error in issues[0]


def test_an_address_that_was_not_tried_for_want_of_time_proves_nothing(tmp_path):
    (tmp_path / "app.py").write_text("import os\nos.environ['JWT_SECRET']\n", encoding="utf-8")

    def run(extra):
        return "" if extra["JWT_SECRET"] != PLACEHOLDER else "RuntimeError: adapter is broken"

    def supplied(**ran):
        return run_supplied(run, str(tmp_path), {}, "KeyError: 'JWT_SECRET'", str, **ran)

    assert supplied(ran=bool) == ("RuntimeError: adapter is broken", {"JWT_SECRET": PLACEHOLDER})
    assert supplied() == ("", {"JWT_SECRET": "sqlite://"})


def test_each_database_has_a_file_of_its_own():
    env = {"POSTGRES_URL": "sqlite://", "JWT_SECRET": PLACEHOLDER, "DATABASE_URL": ""}

    set_databases(env, "sqlite:////work/probe.db")

    assert env == {"POSTGRES_URL": "sqlite:////work/probe.db.POSTGRES_URL", "JWT_SECRET": PLACEHOLDER,
                   "DATABASE_URL": "sqlite:////work/probe.db"}
