"""The option ``accounts`` of the backend: people sign in.

Without it anyone who reaches the address of a generated app reads and changes all its data. With it,
every route needs a signed-in account, whatever the model holds: the accounts are in tables and a file
of their own. Off, which is the default, nothing of it is generated.
"""
import filecmp
import os
import re
import subprocess
import sys

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DateTimeType, DomainModel, Generalization, IntegerType, Method, Multiplicity,
    Parameter, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators import web_app as web_app_package
from besser.generators.registry import get_generator
from besser.generators.runner import GeneratorInputError, run_generator


def _named_like_accounts() -> DomainModel:
    """Classes named like the parts of an account system, with string keys, inheritance and a method."""
    user = Class(name="User", attributes={Property(name="id", type=StringType, is_id=True),
                                          Property(name="username", type=StringType),
                                          Property(name="passwordHash", type=StringType)})
    admin = Class(name="Admin", attributes={Property(name="level", type=StringType)})
    account = Class(name="Account", attributes={Property(name="code", type=StringType, is_id=True),
                                                Property(name="balance", type=IntegerType)})
    session = Class(name="Session", attributes={Property(name="token", type=StringType),
                                                Property(name="expires_at", type=DateTimeType)})
    auth = Class(name="Auth", attributes={Property(name="name", type=StringType)},
                 methods={Method(name="ping", parameters={Parameter(name="times", type=IntegerType)}, code="")})
    accounts = Class(name="Accounts", attributes={Property(name="label", type=StringType)})
    owns = BinaryAssociation(name="owns", ends={
        Property(name="owner", type=user, multiplicity=Multiplicity(1, 1)),
        Property(name="accounts", type=account, multiplicity=Multiplicity(0, "*"))})
    opened = BinaryAssociation(name="opened", ends={
        Property(name="user", type=user, multiplicity=Multiplicity(0, 1)),
        Property(name="sessions", type=session, multiplicity=Multiplicity(0, "*"))})
    return DomainModel(name="Named", types={user, admin, account, session, auth, accounts},
                       associations={owns, opened}, generalizations={Generalization(general=user, specific=admin)})


def _files(folder) -> set[str]:
    return {os.path.relpath(os.path.join(root, name), folder).replace(os.sep, "/")
            for root, _, names in os.walk(folder) for name in names}


def _same_trees(left, right) -> bool:
    compared = filecmp.dircmp(left, right)
    return not (compared.left_only or compared.right_only or compared.funny_files
                or filecmp.cmpfiles(left, right, compared.common_files, shallow=False)[1:] != ([], [])
                ) and all(_same_trees(os.path.join(left, name), os.path.join(right, name))
                          for name in compared.common_dirs)


def _run_generated_tests(folder) -> str:
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    process = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=folder,
                             capture_output=True, text=True, timeout=300, check=False,
                             env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    output = process.stdout + process.stderr
    assert process.returncode == 0, output
    return output.strip().splitlines()[-1]


# ── off, the default ────────────────────────────────────────────────────────


@pytest.mark.parametrize("options", [{}, {"tests": True}, {"docker_image": True}])
def test_without_the_option_nothing_of_it_is_generated(library_book_author_model, tmp_path, options):
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path / "default"), **options).generate()
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path / "off"), accounts=False, **options).generate()
    assert _same_trees(tmp_path / "default", tmp_path / "off")
    for name in _files(tmp_path / "default"):
        assert "accounts" not in name
        text = (tmp_path / "default" / name).read_text(encoding="utf-8")
        assert "import accounts" not in text and "accounts.install" not in text and "argon2" not in text, name
        if name not in ("README.md", "main_api.py"):  # they say that the data is open, and how to change that
            assert "accounts" not in text and "sign-in" not in text, name


def test_the_option_adds_one_file_and_its_requirements(library_book_author_model, tmp_path):
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path / "off"), tests=True).generate()
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path / "on"), tests=True, accounts=True).generate()
    assert _files(tmp_path / "on") - _files(tmp_path / "off") == {"accounts.py", "tests/test_accounts.py"}
    # The routers and the tables of the model are the same files, byte for byte.
    for name in ("sql_alchemy.py", "pydantic_classes.py", "database.py", "bal_stdlib.py",
                 "tests/test_generated_api.py"):
        assert (tmp_path / "on" / name).read_bytes() == (tmp_path / "off" / name).read_bytes(), name
    assert _same_trees(tmp_path / "on" / "routers", tmp_path / "off" / "routers")
    requirements = (tmp_path / "on" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert requirements[-2:] == ["argon2-cffi>=23.1.0", "limits>=3.13"]


def test_the_docker_image_holds_the_accounts(library_book_author_model, tmp_path):
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path), docker_image=True, accounts=True).generate()
    assert "COPY accounts.py ./\n" in (tmp_path / "Dockerfile").read_text(encoding="utf-8")
    pinned = (tmp_path / "requirements.txt").read_text(encoding="utf-8")
    assert "argon2-cffi==" in pinned and "limits==" in pinned


def test_the_option_is_declared_for_the_backend(library_book_author_model, tmp_path):
    run_generator("backend", {"domain": library_book_author_model}, str(tmp_path), {"accounts": True})
    assert (tmp_path / "accounts.py").is_file()
    with pytest.raises(GeneratorInputError, match="accounts"):
        run_generator("backend", {"domain": library_book_author_model}, str(tmp_path), {"accounts": "yes"})
    # Off, but no default that is filled in: left out, a backend that asks people to sign in goes on doing so.
    [option] = [option for option in get_generator("backend").declared if option.name == "accounts"]
    assert option.effective_default is False and "default" not in option.schema()


def test_a_model_table_named_like_the_accounts_table_is_refused(tmp_path):
    model = DomainModel(name="M", types={Class(name="Besser_account", attributes={Property(name="n", type=StringType)})})
    with pytest.raises(ValueError, match="besser_account"):
        BackendGenerator(model, output_dir=str(tmp_path), accounts=True).generate()
    assert not os.listdir(tmp_path)
    BackendGenerator(model, output_dir=str(tmp_path)).generate()


def test_the_readme_tells_how_the_first_account_is_made(library_book_author_model, tmp_path):
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path), accounts=True).generate()
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "## Accounts" in readme and "/auth/sign-up" in readme and "Before you put it online" in readme
    assert '-H "Authorization: Bearer <token>"' in readme.split("## Create a record")[1]


# ── on: the generated app ───────────────────────────────────────────────────


def test_an_administrator_who_forgot_the_password_makes_a_link_with_the_command_of_the_readme(
        library_book_author_model, tmp_path):
    """The only administrator cannot ask another one."""
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path), accounts=True).generate()
    assert "\npython accounts.py <name>\n" in (tmp_path / "README.md").read_text(encoding="utf-8")
    web_app = os.path.join(os.path.dirname(web_app_package.__file__), "templates", "README.md.j2")
    with open(web_app, encoding="utf-8") as readme:
        assert "\n.venv/bin/python accounts.py <name>\n" in readme.read()

    def run(*arguments, code=0):
        done = subprocess.run([sys.executable, *arguments], cwd=tmp_path, capture_output=True, text=True, timeout=120)
        assert done.returncode == code, done.stderr
        return done.stdout + done.stderr

    client = ("import accounts; from fastapi.testclient import TestClient; import main_api; "
              "client = TestClient(main_api.app); ")
    run("-c", client + "client.post('/auth/sign-up', json={'username': 'ada', 'password': 'first-password', "
                       "'setup_code': accounts.SETUP_CODE}).raise_for_status()")
    assert "There is no account bob. The administrators are: ada." in run("accounts.py", "bob", code=1)
    assert "python accounts.py NAME" in run("accounts.py", code=1)
    said = run("accounts.py", "Ada")
    token = re.search(r"http://localhost:3000/#invite=([\w-]+)$", said, re.M)[1]
    answers = run("-c", client + f"""
words = ('first-password', 'second-password')
sign_in = lambda: [client.post('/auth/sign-in', json={{'username': 'ada', 'password': word}}).status_code for word in words]
before = sign_in()
client.post('/auth/invitation/accept', json={{'token': '{token}', 'password': words[1]}}).raise_for_status()
print(before, sign_in())""")
    assert "[200, 401] [401, 200]" in answers


def test_its_own_tests_pass_also_for_classes_named_like_accounts(tmp_path):
    BackendGenerator(_named_like_accounts(), output_dir=str(tmp_path), tests=True, accounts=True).generate()
    assert " passed" in _run_generated_tests(tmp_path) and "failed" not in _run_generated_tests(tmp_path)


@pytest.mark.parametrize("fixture", ["library_book_author_model", "employee_self_assoc_model",
                                     "player_team_domain_model"])
def test_its_own_tests_pass_on_the_shared_models(fixture, request, tmp_path):
    BackendGenerator(request.getfixturevalue(fixture), output_dir=str(tmp_path), tests=True, accounts=True).generate()
    assert "failed" not in _run_generated_tests(tmp_path)


_WALK = """
    import accounts
    anonymous = TestClient(main_api.app, raise_server_exceptions=False)
    opened = client.post("/auth/sign-up", json={"username": "Ada", "password": "a-long-password",
                                                "setup_code": accounts.SETUP_CODE})
    client.headers["Authorization"] = "Bearer " + opened.json()["access_token"]
    paths = client.get("/openapi.json").json()["paths"]
    def call(who, method, path, **options):
        for name in path.split("{")[1:]:
            path = path.replace("{" + name.split("}")[0] + "}", "1")
        return who.request(method, path, **options)
    routes = [(method.upper(), path) for path, operations in sorted(paths.items()) for method in sorted(operations)]
"""


def test_every_route_but_the_named_ones_refuses_a_request_without_a_session(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    answers = {f"{method} {path}": call(anonymous, method, path).status_code for method, path in routes}
    forged = {f"{method} {path}": call(anonymous, method, path, headers={"Authorization": "Bearer " + "A" * 43}).status_code
              for method, path in routes}
    marked = sorted(f"{method.upper()} {path}" for path, operations in paths.items()
                    for method, operation in operations.items() if not operation.get("security"))
    print(json.dumps({"open": sorted(route for route, status in answers.items() if status != 401),
                      "open_to_forged": sorted(route for route, status in forged.items() if status != 401),
                      "marked": marked, "count": len(routes),
                      "scheme": client.get("/openapi.json").json()["components"]["securitySchemes"]}))
    """, accounts=True)
    named = ["GET /", "GET /auth/status", "GET /health", "POST /auth/invitation", "POST /auth/invitation/accept",
             "POST /auth/sign-in", "POST /auth/sign-up"]
    assert result["count"] > 60
    assert result["open"] == named
    assert result["open_to_forged"] == named
    # The OpenAPI document says the same: the open routes carry no security requirement.
    assert result["marked"] == named
    assert result["scheme"] == {"HTTPBearer": {"type": "http", "scheme": "bearer",
                                               "description": "The access_token that POST /auth/sign-in answers."}}


def test_a_signed_in_account_uses_the_model_s_own_user_account_and_session(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    user = client.post("/user/", json={"id": "u1", "username": "model-user", "passwordHash": "x"})
    account = client.post("/account/", json={"code": "a1", "balance": 3, "owner": "u1"})
    session = client.post("/session/", json={"token": "model-token", "expires_at": "2030-01-01T00:00:00"})
    print(json.dumps({"statuses": [user.status_code, account.status_code, session.status_code],
                      "users": len(client.get("/user/").json()), "me": client.get("/auth/account").json(),
                      "accounts": client.get("/auth/accounts").json(),
                      "model_token_opens": anonymous.get("/user/", headers={"Authorization": "Bearer model-token"}).status_code}))
    """, accounts=True)
    assert set(result["statuses"]) <= {200, 201}, result
    assert result["users"] == 1
    # The account that signs in is not the model's User: 'Ada' is stored once, in lower case, as the administrator.
    assert result["me"] == {"id": 1, "username": "ada", "role": "administrator"}
    assert result["accounts"] == [{**result["me"], "waiting": False}]
    assert result["model_token_opens"] == 401


def test_whatever_is_added_by_hand_is_closed_unless_it_is_named_open(run_generated_backend, tmp_path):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    (tmp_path / "files").mkdir()
    (tmp_path / "files" / "report.txt").write_text("private", encoding="utf-8")
    (tmp_path / "extensions.py").write_text('''
from fastapi import APIRouter, Depends, FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from starlette.responses import PlainTextResponse
import accounts

nested = APIRouter(prefix="/reports")

@nested.get("/")
def reports(account: accounts.Account = Depends(accounts.signed_in)):
    return {"for": account.username}

mounted = FastAPI()

@mounted.get("/")
@mounted.get("/health")
def inside():
    return {"inside": True}

async def raw(request):
    return PlainTextResponse("raw")

def before_routers(app):
    @app.get("/early")
    def early():
        return {"early": True}

def setup(app):
    @app.get("/late")
    def late():
        return {"late": True}

    @app.get("/catalog/")
    def catalog():
        return {"catalog": True}

    @app.get("/admin-only", dependencies=[Depends(accounts.administrator)])
    def admin_only():
        return {}

    @app.websocket("/live")
    async def live(socket: WebSocket):
        await socket.accept()
        await socket.send_text("live")
        await socket.close()

    app.include_router(nested)
    app.mount("/sub", mounted)
    app.mount("/files", StaticFiles(directory="files"))
    app.add_route("/raw", raw)
    accounts.PUBLIC_ROUTES.add(("GET", "/catalog/"))
''', encoding="utf-8")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    from starlette.websockets import WebSocketDisconnect
    client.post("/auth/accounts", json={"username": "member", "password": "member-password"})
    member = TestClient(main_api.app, raise_server_exceptions=False)
    token = member.post("/auth/sign-in", json={"username": "member", "password": "member-password"}).json()["access_token"]
    member.headers["Authorization"] = "Bearer " + token
    added = ("/early", "/late", "/catalog/", "/reports/", "/admin-only", "/sub/", "/sub/health", "/files/report.txt",
             "/raw", "/no-such-path")
    def socket(who):
        try:
            with who.websocket_connect("/live") as live:
                return live.receive_text()
        except WebSocketDisconnect as refused:
            return refused.code
    print(json.dumps({
        "anonymous": {path: anonymous.get(path).status_code for path in added},
        "member": {path: member.get(path).status_code for path in added},
        "reports": member.get("/reports/").json(),
        "administrator": client.get("/admin-only").status_code,
        "sockets": [socket(anonymous), socket(member)]}))
    """, accounts=True)
    # Closed: routes added before and after the generated ones, a nested router whose own path is "/", a mounted
    # app with the paths "/" and "/health", static files, a plain Starlette route, and a path nothing answers.
    assert result["anonymous"] == {**dict.fromkeys(result["anonymous"], 401), "/catalog/": 200}
    assert result["member"] == {**dict.fromkeys(result["member"], 200), "/admin-only": 403, "/no-such-path": 404}
    assert result["reports"] == {"for": "member"}
    assert result["administrator"] == 200
    assert result["sockets"] == [1008, "live"]


def test_a_burst_of_guesses_is_counted_before_the_passwords_are_looked_at(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    from concurrent.futures import ThreadPoolExecutor
    def guess(number):
        return anonymous.post("/auth/sign-in", json={"username": "ada", "password": f"guess-{number}"}).status_code
    with ThreadPoolExecutor(20) as pool:
        statuses = list(pool.map(guess, range(20)))
    statuses += [guess(number) for number in range(20, 25)]
    right = anonymous.post("/auth/sign-in", json={"username": "ada", "password": "a-long-password"}).status_code
    print(json.dumps({"looked_at": statuses.count(401), "others": sorted(set(statuses) - {401}), "right_password": right}))
    """, accounts=True)
    # 401: a password was looked at. 429: one attempt too many. 503: told to come back, nothing counted.
    assert result["looked_at"] == 5, result
    assert set(result["others"]) <= {429, 503} and 429 in result["others"]
    assert result["right_password"] == 429


def test_a_session_is_not_opened_with_a_password_changed_meanwhile(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    import accounts
    checked = accounts._password_is
    def checked_while_the_administrator_resets_it(password_hash, password):
        right = checked(password_hash, password)
        client.put("/auth/accounts/1", json={"password": "another-password"})
        return right
    accounts._password_is = checked_while_the_administrator_resets_it
    late = anonymous.post("/auth/sign-in", json={"username": "ada", "password": "a-long-password"})
    accounts._password_is = checked
    with accounts._Sessions() as db:
        sessions = db.query(accounts._SessionRow).count()
    print(json.dumps({"late": late.status_code, "sessions": sessions,
                      "new": anonymous.post("/auth/sign-in", json={"username": "ada", "password": "another-password"}).status_code}))
    """, accounts=True)
    assert result == {"late": 401, "sessions": 0, "new": 200}


def test_a_session_ended_while_the_request_was_on_its_way_is_refused(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    import accounts
    looked_up, looks = accounts._account_of, []
    def ended_after_the_first_look(token):
        account = looked_up(token)
        if not looks:
            with accounts._Sessions() as db:
                db.query(accounts._SessionRow).delete()
                db.commit()
        looks.append(token)
        return account
    accounts._account_of = ended_after_the_first_look
    late = client.post("/auth/accounts", json={"username": "backdoor", "password": "a-long-password", "role": "administrator"})
    accounts._account_of = looked_up
    with accounts._Sessions() as db:
        names = [row.username for row in db.query(accounts._AccountRow)]
    print(json.dumps({"late": late.status_code, "looks": len(looks), "accounts": names}))
    """, accounts=True)
    assert result == {"late": 401, "looks": 2, "accounts": ["ada"]}


def test_sign_ins_that_would_wait_too_long_are_told_to_come_back(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    import accounts
    ada = {"username": "ada", "password": "a-long-password"}
    held = [accounts._in_line.acquire(blocking=False) for _ in range(10)]
    busy = [anonymous.post("/auth/sign-in", json=ada) for _ in range(6)]
    others = client.get("/user/").status_code
    for _ in held:
        accounts._in_line.release()
    print(json.dumps({"held": all(held), "busy": sorted({answer.status_code for answer in busy}),
                      "retry": busy[0].headers.get("retry-after"), "others": others,
                      "after": anonymous.post("/auth/sign-in", json=ada).status_code}))
    """, accounts=True)
    # Being told to come back six times has used up none of the five attempts.
    assert result == {"held": True, "busy": [503], "retry": "1", "others": 200, "after": 200}


def test_a_refused_body_is_not_sent_back(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    refused = [anonymous.post("/auth/sign-in", json={"password": "Sup3rSecretPw!"}),
               client.post("/auth/accounts", json={"username": "x y", "password": "Sup3rSecretPw!"}),
               client.post("/auth/password", json={"current_password": "Sup3rSecretPw!", "new_password": "short"}),
               client.put("/auth/accounts/" + "9" * 23, json={"role": "member"})]
    print(json.dumps({"statuses": [answer.status_code for answer in refused],
                      "texts": " ".join(answer.text for answer in refused) + " ".join(log.lines)}))
    """, accounts=True)
    assert result["statuses"] == [422, 422, 422, 422]
    assert "Sup3rSecretPw!" not in result["texts"] and "$argon2" not in result["texts"]
    assert "A user name has 3 to 254 characters and no spaces" in result["texts"]


def test_a_refusal_reaches_a_browser_app_on_another_origin(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), """
    origin = {"Origin": "http://localhost:3000"}
    refused = client.get("/user/", headers=origin)
    preflight = client.options("/user/", headers={**origin, "Access-Control-Request-Method": "GET",
                                                  "Access-Control-Request-Headers": "authorization"})
    print(json.dumps({"status": refused.status_code, "body": refused.json(), "headers": dict(refused.headers),
                      "preflight": preflight.status_code, "allowed": preflight.headers.get("access-control-allow-headers")}))
    """, accounts=True)
    assert result["status"] == 401
    assert result["body"]["detail"] == "Sign in to continue"
    assert result["headers"]["access-control-allow-origin"] == "*"
    assert result["headers"]["www-authenticate"] == "Bearer"
    assert "set-cookie" not in result["headers"]
    assert result["preflight"] == 200 and "authorization" in result["allowed"].lower()


def test_no_secret_and_no_password_is_in_the_files_or_the_database(run_generated_backend, tmp_path):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    import sqlite3, glob
    token = opened.json()["access_token"]
    rows = []
    for name in glob.glob("data/*.db"):
        db = sqlite3.connect(name)
        rows += [str(row) for table in ("besser_account", "besser_session", "besser_invitation") for row in db.execute(f"select * from {table}")]
    print(json.dumps({"rows": rows, "token": token}))
    """, accounts=True)
    stored = "\n".join(result["rows"])
    assert "a-long-password" not in stored and result["token"] not in stored
    assert "$argon2id$" in stored
    # No key is written into the app: nothing is signed, so there is none to keep.
    sources = "".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("*.py"))
    assert not re.search(r"(?im)^\s*\w*(secret|signing|jwt)\w*\s*=", sources)
    assert "import jwt" not in sources and "itsdangerous" not in sources


def test_regenerating_keeps_the_accounts_and_what_was_changed_in_them(library_book_author_model, tmp_path):
    pytest.importorskip("pygit2")

    def backend(model):
        return BackendGenerator(model, output_dir=str(tmp_path), accounts=True)

    backend(library_book_author_model).regenerate()
    accounts = tmp_path / "accounts.py"
    accounts.write_text(accounts.read_text(encoding="utf-8").replace(
        "SESSION_LIFETIME = timedelta(hours=12)", "SESSION_LIFETIME = timedelta(hours=2)"), encoding="utf-8")
    library_book_author_model.add_type(Class(name="Shelf", attributes={Property(name="label", type=StringType)}))

    report = backend(library_book_author_model).regenerate()

    assert not report.conflicted
    assert "SESSION_LIFETIME = timedelta(hours=2)" in accounts.read_text(encoding="utf-8")
    main_api = (tmp_path / "main_api.py").read_text(encoding="utf-8")
    assert "accounts.install(app)" in main_api and "shelf_router" in main_api


# ── the first account, invitations and attempts ─────────────────────────────


def test_only_who_has_the_setup_code_makes_the_first_account(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), """
    import accounts
    ada = {"username": "ada", "password": "a-long-password"}
    without = client.post("/auth/sign-up", json=ada)
    wrong = client.post("/auth/sign-up", json={**ada, "setup_code": "ABCD-EFGH"})
    status = client.get("/auth/status").json()
    typed = client.post("/auth/sign-up", json={**ada, "setup_code": " " + accounts.SETUP_CODE.lower().replace("-", " ")})
    print(json.dumps({"without": [without.status_code, without.json()["detail"]], "wrong": wrong.status_code,
                      "status": status, "typed": typed.status_code, "kept": typed.headers.get("cache-control"),
                      "said": [line for line in log.lines if accounts.SETUP_CODE in line]}))
    """, accounts=True)
    assert result["without"][0] == result["wrong"] == 403 and "log" in result["without"][1]
    assert result["status"] == {"sign_up_open": True}
    assert result["typed"] == 201 and result["kept"] == "no-store"


def test_the_setup_code_can_be_given_and_is_in_the_log_until_there_is_an_account(library_book_author_model, tmp_path):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path), accounts=True).generate()

    def started(code=None):
        env = {**os.environ, **({"SETUP_CODE": code} if code is not None else {})}
        done = subprocess.run([sys.executable, "-c", "import main_api, accounts; print(accounts.SETUP_CODE)"],
                              cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip(), done.stderr

    code, log = started()
    assert f"use the setup code {code}" in log and started()[0] != code
    assert started("my own code")[0] == "my own code"
    code, log = started("--")  # as good as none: it would let in anybody
    assert code != "--" and "SETUP_CODE has fewer than 8" in log
    subprocess.run([sys.executable, "-c", "import accounts as a; from fastapi.testclient import TestClient; import main_api; "
                    "TestClient(main_api.app).post('/auth/sign-up', json={'username': 'ada', 'password': 'a-long-password', "
                    "'setup_code': a.SETUP_CODE}).raise_for_status()"], cwd=tmp_path, check=True, timeout=120)
    assert "setup code" not in started()[1]


def test_an_invitation_opens_its_account_once_and_ends(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    accept = lambda token, password="four green boats": anonymous.post(
        "/auth/invitation/accept", json={"token": token, "password": password}).status_code
    sign_in = lambda password: anonymous.post("/auth/sign-in", json={"username": "bob", "password": password}).status_code
    waiting = lambda: [account["waiting"] for account in client.get("/auth/accounts").json()]
    bob = client.post("/auth/accounts", json={"username": "Bob"}).json()
    steps = {"first": [waiting(), sign_in("!"), accept(bob["invitation"], "password1"), accept(bob["invitation"]), waiting(),
                       accept(bob["invitation"]), sign_in("four green boats")]}
    old, new = (client.post("/auth/accounts/2/invitation").json()["invitation"] for _ in range(2))
    steps["again"] = [accept(old), sign_in("four green boats"), accept(new, "five green boats"), sign_in("four green boats"),
                      sign_in("five green boats")]
    late = client.post("/auth/accounts/2/invitation").json()["invitation"]
    with accounts._Sessions() as db:
        db.query(accounts._InvitationRow).one().expires_at = accounts._now()
        db.commit()
    steps["late"] = [accept(late), anonymous.post("/auth/invitation", json={"token": late}).status_code]
    removed = client.post("/auth/accounts/2/invitation").json()["invitation"]
    steps["removed"] = [client.delete("/auth/accounts/2").status_code, accept(removed)]
    steps["not for members"] = anonymous.post("/auth/accounts/1/invitation").status_code
    print(json.dumps(steps))
    """, accounts=True)
    assert result == {"first": [[False, True], 401, 422, 200, [False, False], 400, 200], "again": [400, 200, 200, 401, 200],
                      "late": [400, 400], "removed": [204, 400], "not for members": 401}


def test_an_administrator_who_has_not_chosen_a_password_does_not_count_as_one(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    client.post("/auth/accounts", json={"username": "bob", "role": "administrator"})
    print(json.dumps([client.put("/auth/accounts/1", json={"role": "member"}).status_code,
                      client.delete("/auth/accounts/1").status_code]))
    """, accounts=True)
    assert result == [409, 409]


@pytest.mark.parametrize("password, refused", [
    ("password", True), ("P@ssw0rd2026!", True), ("12345678", True), ("qwerty123", True), ("aaaaaaaaaa", True),
    ("abcdefghij", True), ("ada.lovelace1", True), ("passwordpassword", True),
    ("ada.lovelace123", True), ("ada.lovelace1234", False), ("48291057382", True), ("482910573829", False),
    ("four green boats", False), ("Tr0ub4dor&3", False), ("x7!kPq29", False), ("sommerregen im mai", False)])
def test_a_password_that_is_easy_to_guess_is_refused(password, refused, library_book_author_model, tmp_path):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    BackendGenerator(library_book_author_model, output_dir=str(tmp_path), accounts=True).generate()
    done = subprocess.run([sys.executable, "-c", "import sys, accounts; accounts._check_password(*sys.argv[1:])", password,
                           "ada.lovelace@example.org"], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert (done.returncode != 0) == refused, done.stderr
    assert ("easy to guess" in done.stderr) == refused


def test_wrong_passwords_from_one_address_keep_nobody_out_at_another(run_generated_backend):
    pytest.importorskip("argon2")
    pytest.importorskip("limits")
    result = run_generated_backend(_named_like_accounts(), _WALK + """
    def at(address, password):
        who = TestClient(main_api.app, client=(address, 5000))
        return who.post("/auth/sign-in", json={"username": "ada", "password": password}).status_code
    stranger = [at("203.0.113.9", "a-guess") for _ in range(6)]
    network = [at(f"2001:db8::{number}", "a-guess") for number in range(6)]
    print(json.dumps([stranger, network, at("198.51.100.7", "a-long-password"), at("203.0.113.9", "a-long-password")]))
    """, accounts=True)
    assert result == [[401] * 5 + [429], [401] * 5 + [429], 200, 429]
