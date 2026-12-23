"""An attempt that puts routes behind a login is judged by what a signed-in caller can still do.

Production run bf3e7b1d: an authorization finding asked the repair to close the anonymous bulk create
of the account entity. Two attempts closed its create, bulk create and bulk delete, every check passed,
and both were rolled back: the runtime probe's own create of an account was refused, so the account and
the two entities that reference one read as failing (``entities 0 -> 3``).
"""
from __future__ import annotations

import os
import re

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from besser.spec_driven_agent.validation.constructibility import collect_constructibility_report

# The account is a Customer row. Tokens are kept in memory.
_AUTH = '''
import secrets
from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy.orm import Session
from database import get_db
from sql_alchemy import *

TOKENS: dict = {}
bearer = HTTPBearer(auto_error=False)
router = APIRouter()


def signed_in(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if credentials is None or credentials.credentials not in TOKENS:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return TOKENS[credentials.credentials]


def nobody(user=Depends(signed_in)):
    raise HTTPException(status_code=403, detail="Accounts are opened by signing up")


class Credentials(BaseModel):
    email: str
    password: str


@router.post("/customer/register/", status_code=201)
def register(data: Credentials, database: Session = Depends(get_db)):
    customer = Customer(email=data.email, password=data.password)
    database.add(customer)
    database.commit()
    database.refresh(customer)
    return {"id": customer.id, "email": customer.email}


@router.post("/customer/login/")
def login(data: Credentials, database: Session = Depends(get_db)):
    customer = database.query(Customer).filter(
        Customer.email == data.email, Customer.password == data.password).first()
    if customer is None:
        raise HTTPException(status_code=401, detail="bad credentials")
    token = secrets.token_urlsafe(16)
    TOKENS[token] = customer.id
    return {"access_token": token, "token_type": "bearer"}
'''


def shop(tmp_path) -> str:
    """Customer 1 - * Order, Customer 1 - * Review and Book, as generated, beside a login:
    every route open, the state in which the check reports the anonymous writes."""
    from besser.BUML.metamodel.structural import (
        BinaryAssociation, Class, DomainModel, Multiplicity, Property, StringType,
    )
    from besser.generators.backend import BackendGenerator

    customer = Class(name="Customer", attributes={Property(name="email", type=StringType),
                                                  Property(name="password", type=StringType)})
    classes = {name: Class(name=name, attributes={Property(name="label", type=StringType)})
               for name in ("Order", "Review", "Book")}
    links = {BinaryAssociation(name=f"customer_{name.lower()}s", ends={
        Property(name="customer", type=customer, multiplicity=Multiplicity(1, 1)),
        Property(name=f"{name.lower()}s", type=classes[name], multiplicity=Multiplicity(0, "*"))})
        for name in ("Order", "Review")}
    backend = tmp_path / "backend"
    BackendGenerator(model=DomainModel(name="Shop", types={customer, *classes.values()}, associations=links),
                     output_dir=str(backend)).generate()
    (backend / "auth.py").write_text(_AUTH, encoding="utf-8")
    edit(str(tmp_path), "main_api.py", lambda text: "import auth as _auth\n" + text
         + "\napp.include_router(_auth.router)\n")
    return str(tmp_path)


def edit(workspace: str, name: str, change) -> None:
    path = os.path.join(workspace, "backend", name)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    changed = change(text)
    assert changed != text, name
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(changed)


def guard(workspace: str, entity: str, who: str, handlers: str = "create|bulk_create|bulk_delete") -> None:
    """Make the ``handlers`` of one generated router depend on ``auth.<who>``."""
    def change(text: str) -> str:
        text, count = re.subn(rf"(async def (?:{handlers})_{entity}\([^)]*Depends\(get_db\))\)",
                              rf"\1, user=Depends({who}))", text)
        assert count == len(handlers.split("|")), (entity, count)
        return f"from auth import {who}\n" + text
    edit(workspace, f"routers/{entity}.py", change)


def close_accounts(workspace: str) -> None:
    """The repair the finding asks for: accounts are opened by signing up only."""
    guard(workspace, "customer", "nobody")


def entities(workspace: str) -> dict:
    [backend] = collect_constructibility_report(workspace)["backends"]
    assert backend["boot"] == "ok", backend
    return backend["entities"]


# ----------------------------------------------------------------- what the probe can still create


def test_an_account_opened_by_signing_up_is_the_record_its_dependents_need(tmp_path):
    workspace = shop(tmp_path)
    assert {entry["verdict"] for entry in entities(workspace).values()} == {"created"}

    close_accounts(workspace)
    report = collect_constructibility_report(workspace)
    [backend] = report["backends"]
    assert {name: entry["verdict"] for name, entry in backend["entities"].items()} == {
        "Customer": "registered", "Order": "created", "Review": "created", "Book": "created"}
    assert backend["entities"]["Customer"]["registered_by"] == "/customer/register/"
    assert not [issue for issue in report["issues"] if "POST /customer/ -" in issue], report["issues"]


def test_a_route_closed_to_every_account_does_not_end_the_login(tmp_path):
    """The login was tried on the first refusal only: a create refused to the account sent every later
    create anonymously, and each read as refused."""
    workspace = shop(tmp_path)
    guard(workspace, "book", "nobody", "create")
    guard(workspace, "order", "signed_in", "create")
    found = entities(workspace)
    assert found["Order"]["verdict"] == "created" and found["Book"]["verdict"] == "unauthorized"


def test_the_account_is_found_in_the_list_when_registering_names_no_id(tmp_path):
    workspace = shop(tmp_path)
    close_accounts(workspace)
    edit(workspace, "auth.py", lambda text: text.replace(
        'return {"id": customer.id, "email": customer.email}', 'return {"email": customer.email}'))
    assert entities(workspace)["Order"]["verdict"] == "created"


def test_an_account_the_check_cannot_look_up_excuses_nothing(tmp_path):
    """An app on an async engine: its module holds no engine the check can read with, as here."""
    workspace = shop(tmp_path)
    close_accounts(workspace)
    edit(workspace, "sql_alchemy.py", lambda text: text.replace("engine = create_engine(DATABASE_URL)\n", '''
class AsyncEngine:
    def __init__(self, sync_engine):
        self.sync_engine = sync_engine


async_engine = AsyncEngine(create_engine(DATABASE_URL))
''').replace("_configure_sqlite_engine(engine)\n", "_configure_sqlite_engine(async_engine.sync_engine)\n"))
    found = entities(workspace)
    assert {name: entry["verdict"] for name, entry in found.items()} == {
        "Customer": "unauthorized", "Order": "unresolved", "Review": "unresolved", "Book": "created"}


def test_a_lazy_object_in_the_app_does_not_stop_the_check(tmp_path):
    """The account's row is looked up through the engine some module of the app holds."""
    workspace = shop(tmp_path)
    close_accounts(workspace)
    edit(workspace, "auth.py", lambda text: text + '''

class Lazy:
    @property
    def __class__(self):
        raise RuntimeError("not set up yet")


settings = Lazy()
''')
    assert entities(workspace)["Customer"]["verdict"] == "registered"


def test_a_sign_in_the_app_no_longer_knows_is_no_account(tmp_path):
    workspace = shop(tmp_path)
    close_accounts(workspace)
    edit(workspace, "auth.py", lambda text: text.replace("    TOKENS[token] = customer.id\n", ""))
    assert entities(workspace)["Customer"]["verdict"] == "unauthorized"


# ----------------------------------------------------------------- the whole repair cycle


class _Usage:
    estimated_cost = 0.0
    total_tokens = 0

    def summary(self):
        return {}


class _Client:
    model = "test-model"
    usage = _Usage()
    max_tokens = 4096

    def chat(self, system=None, messages=None, tools=None, **kwargs):
        return {"stop_reason": "end_turn", "content": []}


def _repair(workspace: str, *steps, prepare=None):
    """Phase 3 with the real checks; its fix attempts are ``steps``, the next ones do nothing."""
    from besser.BUML.metamodel.structural import Class, DomainModel
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    orchestrator = LLMOrchestrator(
        llm_client=_Client(), domain_model=DomainModel(name="Shop", types={Class(name="Book")}),
        output_dir=workspace, enable_tracing=False, enable_checkpointing=False,
        enable_toolchain_validation=False, auto_fix_issues=True)
    if prepare:
        prepare(orchestrator)
    attempts = []

    def fix(_blockers, _first):
        attempts.append(1)
        if len(attempts) > len(steps):
            return 0
        steps[len(attempts) - 1](orchestrator)
        return 1

    orchestrator._create_snapshot()
    orchestrator._invoke_phase3_fix_loop = fix
    orchestrator._run_phase3_validation()
    orchestrator.attempts = len(attempts)
    return orchestrator


def _findings(orchestrator, start: str) -> list[str]:
    return [issue.message for issue in orchestrator._validation_issues if issue.message.startswith(start)]


def _why_rolled_back(orchestrator) -> str:
    assert orchestrator._phase3_rolled_back, orchestrator._phase3_exit_reason
    return _findings(orchestrator, "validation: Phase 3 fix attempt 1 was rolled back")[0]


def _open_bulk_create(orchestrator) -> list[str]:
    return [message for message in _findings(orchestrator, "authorization:") if "POST /customer/bulk/" in message]


def _scaffold_with_the_finding(tmp_path) -> str:
    """The account's create refuses a caller who is not logged in, its bulk create beside it does not."""
    workspace = shop(tmp_path)
    guard(workspace, "customer", "signed_in", "update")
    return workspace


def _close(orchestrator) -> None:
    close_accounts(orchestrator.output_dir)


def test_closing_the_accounts_bulk_create_is_kept(tmp_path):
    orchestrator = _repair(_scaffold_with_the_finding(tmp_path), _close)
    assert orchestrator.attempts >= 1
    assert not orchestrator._phase3_rolled_back, orchestrator._phase3_exit_reason
    assert _open_bulk_create(orchestrator) == []


def _closes_and(change):
    def attempt(orchestrator):
        close_accounts(orchestrator.output_dir)
        change(orchestrator.output_dir)
    return attempt


def _locks_everybody_out(workspace: str) -> None:
    for entity in ("order", "review", "book"):
        guard(workspace, entity, "nobody", "create")


def _breaks_sign_up(workspace: str) -> None:
    edit(workspace, "auth.py", lambda text: text.replace(
        "    customer = Customer(email=data.email, password=data.password)\n",
        '    raise HTTPException(status_code=403, detail="closed")\n', 1))


def _breaks_sign_in(workspace: str) -> None:
    edit(workspace, "auth.py", lambda text: text.replace("    TOKENS[token] = customer.id\n", ""))
    guard(workspace, "order", "signed_in", "create")


def _forgets_the_login_and_answers_403(workspace: str) -> None:
    """The login still answers 200, its token opens nothing, and the app answers 403 to any bad token."""
    edit(workspace, "auth.py", lambda text: text.replace("    TOKENS[token] = customer.id\n", "").replace(
        'status_code=401, detail="Not authenticated"', 'status_code=403, detail="Not authenticated"'))


def _forgets_the_login_and_words_malformed_tokens_apart(workspace: str) -> None:
    """A made-up credential of another length got another answer than the dead token."""
    _forgets_the_login_and_answers_403(workspace)
    edit(workspace, "auth.py", lambda text: text.replace(
        "    if credentials is None or", "    if credentials is not None and len(credentials.credentials) < 12:\n"
        '        raise HTTPException(status_code=403, detail="Malformed token")\n    if credentials is None or', 1))


def _crashes_behind_the_login(workspace: str) -> None:
    guard(workspace, "order", "signed_in", "create")
    edit(workspace, "routers/order.py", lambda text: re.sub(
        r"(async def create_order\(.*\n)", r'\1    raise RuntimeError("no stock table")\n', text))


@pytest.mark.parametrize("change, why", [
    (_locks_everybody_out, "more entities or actions fail at runtime (entities 0 -> 3"),
    # The check that opens two accounts could not run, so its finding is not settled.
    (_breaks_sign_up, "it retired none of"),
    (_breaks_sign_in, "more entities or actions fail at runtime (entities 0 -> "),
    (_forgets_the_login_and_answers_403, "more entities or actions fail at runtime (entities 0 -> 1"),
    (_forgets_the_login_and_words_malformed_tokens_apart,
     "more entities or actions fail at runtime (entities 0 -> 1"),
    (_crashes_behind_the_login, "it added an observed failure: create contract: backend: POST /order/"),
])
def test_a_repair_that_breaks_the_app_for_signed_in_callers_is_rolled_back(tmp_path, change, why):
    orchestrator = _repair(_scaffold_with_the_finding(tmp_path), _closes_and(change))
    assert why in _why_rolled_back(orchestrator)
    assert _open_bulk_create(orchestrator), "the finding the attempt faced must stay visible"


def _orders_crash(workspace: str) -> None:
    edit(workspace, "routers/order.py", lambda text: re.sub(
        r"(async def create_order\(.*\n)", r'\1    raise RuntimeError("no stock table")\n', text))


def test_a_crash_put_behind_a_refusal_is_not_fixed(tmp_path):
    """The route that crashed now answers 403 to everyone: the finding is gone and nothing works better."""
    workspace = shop(tmp_path)
    _orders_crash(workspace)
    orchestrator = _repair(workspace, lambda run: guard(run.output_dir, "order", "nobody", "create"))
    why = _why_rolled_back(orchestrator)
    assert "the app now refuses /order/ with 401/403" in why and "prove it with a test_api scenario" in why
    assert _findings(orchestrator, "create contract: backend: POST /order/")


def test_a_crash_fixed_for_staff_only_gets_a_second_attempt_to_prove_it(tmp_path):
    """Fixed and closed to ordinary accounts in one attempt: the first is undone, its reason asks for a
    workflow, and the second brings one."""
    workspace = shop(tmp_path)
    router = tmp_path / "backend" / "routers" / "book.py"
    sound = router.read_text(encoding="utf-8")
    edit(workspace, "routers/book.py", lambda text: re.sub(
        r"(async def create_book\(.*\n)", r'\1    raise RuntimeError("no shelf table")\n', text))

    def repairs(orchestrator):
        router.write_text(sound, encoding="utf-8")
        edit(orchestrator.output_dir, "auth.py", lambda text: text.replace(
            "\n\nclass Credentials(BaseModel):", _STAFF, 1))
        guard(orchestrator.output_dir, "book", "staff", "create|bulk_create")

    def proves(orchestrator):
        assert "prove it with a test_api scenario" in orchestrator._repair_last_outcome
        repairs(orchestrator)
        assert orchestrator._test_api(dict(_STAFF_WORKFLOW))["status"] == "passed"

    orchestrator = _repair(workspace, repairs, proves)
    assert not orchestrator._phase3_rolled_back, orchestrator._phase3_exit_reason
    assert not [issue for issue in orchestrator._validation_issues if issue.severity == "blocker"]


def test_a_crashing_list_put_behind_a_refusal_is_not_fixed(tmp_path):
    workspace = shop(tmp_path)
    edit(workspace, "routers/order.py", lambda text: re.sub(
        r"(def get_all_order\(.*\n)", r'\1    raise RuntimeError("no stock table")\n', text))

    def closes_the_list(orchestrator):
        edit(orchestrator.output_dir, "routers/order.py", lambda text: "from auth import nobody\n" + re.sub(
            r"(def get_all_order\([^)]*Depends\(get_db\))\)", r"\1, user=Depends(nobody))", text))

    orchestrator = _repair(workspace, closes_the_list)
    assert "the app now refuses /order/ with 401/403" in _why_rolled_back(orchestrator)
    assert _findings(orchestrator, "read contract: backend: GET /order/")


# ------------------------------------------------- a create only some accounts may send


_STAFF = '''

def staff(customer_id=Depends(signed_in), database: Session = Depends(get_db)):
    customer = database.query(Customer).filter(Customer.id == customer_id).first()
    if customer is None or not customer.email.startswith("staff"):
        raise HTTPException(status_code=403, detail="Staff only")
    return customer_id


class Credentials(BaseModel):'''
_STAFF_WORKFLOW = {"backend": "backend", "scenario_id": "staff-adds-a-book", "requests": [
    {"method": "POST", "path": "/customer/register/", "expected_status": 201,
     "json": {"email": "staff@example.com", "password": "Passw0rd-1"}},
    {"method": "POST", "path": "/customer/login/", "expected_status": 200,
     "json": {"email": "staff@example.com", "password": "Passw0rd-1"}},
    {"method": "POST", "path": "/book/", "expected_status": 200, "json": {"label": "Atlas"},
     "headers": {"Authorization": "Bearer {{1.access_token}}"}},
    {"method": "GET", "path": "/book/", "expected_status": 200},
]}


def _books_by_staff_only(orchestrator) -> None:
    _close(orchestrator)
    edit(orchestrator.output_dir, "auth.py", lambda text: text.replace(
        "\n\nclass Credentials(BaseModel):", _STAFF, 1))
    guard(orchestrator.output_dir, "book", "staff", "create|bulk_create")


def test_a_create_only_staff_may_send_is_kept_when_a_workflow_shows_it_working(tmp_path):
    def attempt(orchestrator):
        _books_by_staff_only(orchestrator)
        answer = orchestrator._test_api(dict(_STAFF_WORKFLOW))
        assert answer["status"] == "passed", answer

    orchestrator = _repair(_scaffold_with_the_finding(tmp_path), attempt)
    assert not orchestrator._phase3_rolled_back, orchestrator._phase3_exit_reason


def test_the_same_create_with_no_evidence_is_rolled_back(tmp_path):
    """A 403 alone does not tell a staff-only route from one nobody can use."""
    orchestrator = _repair(_scaffold_with_the_finding(tmp_path), _books_by_staff_only)
    assert "more entities or actions fail at runtime (entities 0 -> 1" in _why_rolled_back(orchestrator)


# ------------------------------------------------- an account the probe cannot open itself


_OPENS_AN_ACCOUNT = {"backend": "backend", "scenario_id": "a-customer-orders", "requests": [
    {"method": "POST", "path": "/customer/register/", "expected_status": 201,
     "json": {"email": "ana@example.com", "password": "Passw0rd-1", "role": "reader"}},
    {"method": "POST", "path": "/customer/login/", "expected_status": 200,
     "json": {"email": "ana@example.com", "password": "Passw0rd-1", "role": "reader"}},
    *({"method": method, "path": path, "expected_status": 200, **extra}
      for path in ("/order/", "/review/") for method, extra in (
          ("POST", {"json": {"label": "Atlas", "customer": "{{0.id}}"}}), ("GET", {}))),
]}


@pytest.mark.parametrize("workflow, kept", [(_OPENS_AN_ACCOUNT, True), (None, False)])
def test_where_the_probe_cannot_sign_up_a_workflow_has_to(tmp_path, workflow, kept):
    """The register route asks for a role, a choice the probe does not make."""
    workspace = shop(tmp_path)
    edit(workspace, "auth.py", lambda text: text.replace(
        "    password: str\n", "    password: str\n    role: str\n", 1))

    def attempt(orchestrator):
        _close(orchestrator)
        if workflow:
            answer = orchestrator._test_api(dict(workflow))
            assert answer["status"] == "passed", answer

    score = _scores(workspace, attempt)
    assert (score[1] <= score[0]) is kept, score


def _scores(workspace: str, attempt) -> tuple[int, int]:
    """Entities not confirmed created before and after ``attempt``."""
    from besser.BUML.metamodel.structural import Class, DomainModel
    from besser.spec_driven_agent.pipeline.orchestrator import LLMOrchestrator

    orchestrator = LLMOrchestrator(
        llm_client=_Client(), domain_model=DomainModel(name="Shop", types={Class(name="Book")}),
        output_dir=workspace, enable_tracing=False, enable_checkpointing=False, enable_toolchain_validation=False)
    counts = []
    for step in (lambda _run: None, attempt):
        step(orchestrator)
        orchestrator._runtime_probe_issues()
        counts.append(orchestrator._phase3_tree_score([])[2])
    return tuple(counts)


def _registering_starts_a_wish_list(workspace: str) -> None:
    edit(workspace, "auth.py", lambda text: text.replace(
        "    database.refresh(customer)\n",
        '    database.refresh(customer)\n    book = Book(label="Wish list")\n    database.add(book)\n'
        "    database.commit()\n", 1).replace('"id": customer.id, ', ""))


@pytest.mark.parametrize("label", ['"Wish list"', "data.email"])
def test_only_the_row_with_the_login_value_is_the_account(tmp_path, label):
    """Registering also writes a Book: a create of books closed to everyone is not excused by it, whatever it holds."""
    workspace = shop(tmp_path)
    _registering_starts_a_wish_list(workspace)
    edit(workspace, "auth.py", lambda text: text.replace('label="Wish list"', f"label={label} "))
    close_accounts(workspace)
    guard(workspace, "book", "nobody", "create")
    found = entities(workspace)
    assert {name: entry["verdict"] for name, entry in found.items()} == {
        "Customer": "registered", "Book": "unauthorized", "Order": "created", "Review": "created"}
    assert "registered_by" not in found["Book"]


def test_the_account_is_found_when_the_app_lists_accounts_to_nobody(tmp_path):
    workspace = shop(tmp_path)
    close_accounts(workspace)
    edit(workspace, "auth.py", lambda text: text.replace(
        'return {"id": customer.id, "email": customer.email}', 'return {"ok": True}'))
    edit(workspace, "routers/customer.py", lambda text: re.sub(
        r"(def get_all_customer\([^)]*Depends\(get_db\))\)", r"\1, user=Depends(nobody))", text))
    assert entities(workspace)["Order"]["verdict"] == "created"


# --------------------------------------------------- the workflows of an attempt that was undone


_BULK_REFUSED = {"backend": "backend", "scenario_id": "bulk-create-needs-a-login", "requests": [
    {"method": "POST", "path": "/customer/bulk/", "expected_status": 401,
     "json": [{"email": "guest@example.com", "password": "Passw0rd-1"}]}]}
_BOOK_READ_BACK = {"backend": "backend", "scenario_id": "a-book-is-kept", "requests": [
    {"method": "POST", "path": "/book/", "expected_status": 200, "json": {"label": "Atlas"}},
    {"method": "GET", "path": "/book/", "expected_status": 200}]}


def _scenario_ids(orchestrator) -> list[str]:
    return [record["scenario_id"] for record in orchestrator._api_scenarios.values()]


def test_a_workflow_of_an_undone_attempt_is_undone_with_it(tmp_path):
    """The workflow written for the repair stayed after the rollback, failed on the restored code and was
    the run's only blocker; it also kept the requirements from being judged on that code."""
    def attempt(orchestrator):
        _closes_and(_locks_everybody_out)(orchestrator)
        assert orchestrator._test_api(dict(_BULK_REFUSED))["status"] == "passed"

    orchestrator = _repair(_scaffold_with_the_finding(tmp_path), attempt,
                           prepare=lambda run: run._test_api(dict(_BOOK_READ_BACK)))
    assert "undone with it: bulk-create-needs-a-login." in _why_rolled_back(orchestrator)
    assert _scenario_ids(orchestrator) == ["a-book-is-kept"]
    assert not [issue for issue in orchestrator._validation_issues if issue.severity == "blocker"]
    assert _open_bulk_create(orchestrator)


def test_a_workflow_the_undone_attempt_rewrote_or_retired_is_back(tmp_path):
    other = {**_BOOK_READ_BACK, "scenario_id": "books-are-listed",
             "requests": [{"method": "GET", "path": "/book/", "expected_status": 200}]}

    def prepare(run):
        run._test_api(dict(_BOOK_READ_BACK))
        run._test_api(dict(other))

    def attempt(orchestrator):
        _closes_and(_locks_everybody_out)(orchestrator)
        refused = {**_BOOK_READ_BACK, "correction_reason": "creating a book needs a login now", "requests": [
            {"method": "POST", "path": "/book/", "expected_status": 401, "json": {"label": "Atlas"}}]}
        assert orchestrator._test_api(refused)["status"] == "passed"
        orchestrator._retire_api_scenario("books-are-listed", "replaced by a-book-is-kept")
        assert _scenario_ids(orchestrator) == ["a-book-is-kept"]

    orchestrator = _repair(_scaffold_with_the_finding(tmp_path), attempt, prepare=prepare)
    assert "undone with it: a-book-is-kept, books-are-listed." in _why_rolled_back(orchestrator)
    assert sorted(_scenario_ids(orchestrator)) == ["a-book-is-kept", "books-are-listed"]
    assert orchestrator._api_scenarios["named:a-book-is-kept"]["scenario"]["requests"][0]["expected_status"] == 200
    assert orchestrator._retired_api_scenarios == []
    assert not [issue for issue in orchestrator._validation_issues if issue.severity == "blocker"]


def test_a_correction_an_earlier_attempt_made_without_an_edit_stays(tmp_path):
    """Only the tree was snapshotted after a kept attempt that edits: the wrong workflow came back."""
    wrong = {"backend": "backend", "scenario_id": "books-are-listed", "requests": [
        {"method": "GET", "path": "/shelf/", "expected_status": 200}]}
    workspace = shop(tmp_path)
    _orders_crash(workspace)

    def corrects(orchestrator):
        assert orchestrator._test_api({**wrong, "correction_reason": "the route is /book/", "requests": [
            {"method": "GET", "path": "/book/", "expected_status": 200}]})["status"] == "passed"

    orchestrator = _repair(workspace, corrects, lambda run: _locks_everybody_out(run.output_dir),
                           prepare=lambda run: run._test_api(dict(wrong)))
    assert _findings(orchestrator, "validation: Phase 3 fix attempt 2 was rolled back")
    assert orchestrator._api_scenarios["named:books-are-listed"]["scenario"]["requests"][0]["path"] == "/book/"
    assert not _findings(orchestrator, "api scenario:")


def test_a_workflow_that_failed_before_the_undone_attempt_still_fails(tmp_path):
    """Only what the attempt changed is undone: a failure it faced stays a blocker."""
    wrong = {"backend": "backend", "scenario_id": "no-such-route", "requests": [
        {"method": "GET", "path": "/shelf/", "expected_status": 200}]}
    orchestrator = _repair(_scaffold_with_the_finding(tmp_path), _closes_and(_locks_everybody_out),
                           prepare=lambda run: run._test_api(dict(wrong)))
    assert _why_rolled_back(orchestrator)
    assert _findings(orchestrator, "api scenario: no-such-route failed")
