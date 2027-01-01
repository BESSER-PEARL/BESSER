"""Sign-in with Google or Microsoft (``sign_in_providers.py``), against a small OpenID provider on this computer.

Only somebody an administrator added gets in, the first sign-in ties the account to the identity at the provider,
and an ID token that is not exactly the one asked for is refused.
"""
import base64
import dataclasses
import hashlib
import logging
import secrets
import subprocess
import sys
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from besser.generators.backend import BackendGenerator
from tests.generators.backend.generated_app import booted

pytest.importorskip("argon2")
pytest.importorskip("limits")
jwt = pytest.importorskip("jwt")
pytest.importorskip("cryptography")

from tests.generators.backend.openid_server import CLIENT_ID, CLIENT_SECRET, OpenIdServer  # noqa: E402

ADMIN = {"username": "ada", "password": "ada-password"}
TENANT = "11111111-2222-3333-4444-555555555555"
PERSONAL = "9188040d-6c67-4c5b-b112-36a304b66dad"
VARIABLES = {"GOOGLE_CLIENT_ID": CLIENT_ID, "GOOGLE_CLIENT_SECRET": CLIENT_SECRET,
             "MICROSOFT_CLIENT_ID": CLIENT_ID, "MICROSOFT_CLIENT_SECRET": CLIENT_SECRET, "MICROSOFT_TENANT": TENANT}
APP = "http://localhost:3000"


@pytest.fixture(scope="module")
def server():
    with OpenIdServer() as running:
        yield running


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """One generated backend for all tests: each starts it anew on an empty database."""
    from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

    folder = tmp_path_factory.mktemp("backend")
    model = DomainModel(name="Library", types={Class(name="Book", attributes={Property(name="title", type=StringType)})})
    BackendGenerator(model, output_dir=str(folder), tests=True, accounts=True,
                     sign_in_providers=("google", "microsoft")).generate()
    return folder


class App:
    """The backend and one browser with the page of the app in it."""

    def __init__(self, client, server):
        import accounts
        import sign_in_providers

        self.client, self.server, self.accounts, self.module = client, server, accounts, sign_in_providers
        for name, provider in sign_in_providers.PROVIDERS.items():
            sign_in_providers.PROVIDERS[name] = dataclasses.replace(provider, address=server.address)
        self.verifier = secrets.token_urlsafe(32)
        opened = client.post("/auth/sign-up", json={**ADMIN, "setup_code": accounts.SETUP_CODE})
        self.admin = {"Authorization": f"Bearer {opened.json()['access_token']}"}

    def start(self, provider="google"):
        """The address the browser is sent to at the provider."""
        challenge = base64.urlsafe_b64encode(hashlib.sha256(self.verifier.encode()).digest()).rstrip(b"=").decode()
        return self.client.get(f"/auth/providers/{provider}/start", params={"challenge": challenge},
                               follow_redirects=False)

    def at_provider(self, provider="google"):
        """The address the provider sends the browser back to."""
        return httpx.get(self.start(provider).headers["location"]).headers["location"]

    def back(self, address):
        """What the page finds after the # when the browser follows ``address``: (name, value)."""
        parts = urlsplit(address)
        answer = self.client.get(f"{parts.path}?{parts.query}", follow_redirects=False)
        assert answer.status_code == 303, answer.text
        assert answer.headers["location"].startswith(APP + "/#")
        return tuple(answer.headers["location"].partition("#")[2].split("=", 1))

    def exchange(self, code, verifier=None):
        return self.client.post("/auth/exchange", json={"code": code, "verifier": verifier or self.verifier})

    def sign_in(self, provider="google"):
        """The account, or the reason why not."""
        name, value = self.back(self.at_provider(provider))
        if name == "sign-in-problem":
            return value
        opened = self.exchange(value)
        assert opened.status_code == 200, opened.text
        return opened.json()["account"]

    def invite(self, email="bob@example.org", **more):
        return self.client.post("/auth/accounts/by-email", json={"email": email, **more}, headers=self.admin)

    def listed(self):
        return {row["username"]: row for row in self.client.get("/auth/accounts", headers=self.admin).json()}


@pytest.fixture
def boot(folder, server, monkeypatch):
    server.reset()
    opened = []

    def run(**variables):
        for name, value in {**VARIABLES, "APP_URL": "", "API_URL": "", "SIGN_IN_DOMAINS": "", **variables}.items():
            monkeypatch.setenv(name, value)
        (folder / "boot_gate.db").unlink(missing_ok=True)
        opened.append(booted(folder))
        client, _ = opened[-1].__enter__()
        logging.disable(logging.NOTSET)
        return App(client, server)

    yield run
    for running in opened:
        running.__exit__(None, None, None)


@pytest.fixture
def app(boot):
    return boot()


# ── who gets in ─────────────────────────────────────────────────────────────

def test_a_person_the_administrator_added_signs_in_and_uses_the_data(app):
    assert app.invite("Bob@Example.org").json() == {
        "id": 2, "username": "bob@example.org", "role": "member", "provider_only": True,
        "waiting": False, "email": "bob@example.org", "email_used": False}

    code = app.back(app.at_provider())[1]
    opened = app.exchange(code).json()

    assert opened["account"] == {"id": 2, "username": "bob@example.org", "role": "member", "provider_only": True}
    session = {"Authorization": f"Bearer {opened['access_token']}"}
    assert app.client.get("/book/", headers=session).status_code == 200
    assert app.client.get("/auth/accounts", headers=session).status_code == 403
    assert app.listed()["bob@example.org"]["email_used"] is True
    assert app.client.post("/auth/sign-out", headers=session).status_code == 204
    assert app.client.get("/book/", headers=session).status_code == 401
    assert app.sign_in()["id"] == 2  # again, now by the identity


def test_an_account_at_the_provider_alone_does_not_open_the_app(app):
    assert app.sign_in() == "not_invited"
    assert list(app.listed()) == ["ada"]


def test_nobody_signs_in_with_a_provider_before_the_first_account_is_made(app, monkeypatch):
    with app.accounts._Sessions() as db:
        db.query(app.accounts._SessionRow).delete()
        db.query(app.accounts._AccountRow).delete()
        db.commit()
    monkeypatch.setattr(app.module, "DOMAINS", {"example.org"})
    app.server.person["hd"] = "example.org"
    assert app.sign_in() == "not_ready"
    assert app.client.get("/auth/status").json() == {"sign_up_open": True}


def test_the_address_opens_an_account_only_the_first_time(app):
    app.invite()
    assert app.sign_in()["id"] == 2

    app.server.person = {"sub": "2", "email": "bob@example.org", "email_verified": True}
    assert app.sign_in() == "not_invited"  # somebody who has the address now

    app.server.person = {"sub": "1", "email": "robert@example.com", "email_verified": False}
    assert app.sign_in()["id"] == 2  # the same person, with another address


def test_another_provider_does_not_open_the_account_and_only_the_log_says_why(app, caplog):
    """The person read that they have no account, which adding the address again denied."""
    app.invite()
    assert app.sign_in()["id"] == 2
    app.module._documents.clear()
    caplog.clear()
    _microsoft(app, xms_edov=True)
    tied = app.back(app.at_provider("microsoft"))
    assert "Account 2 is tied to another sign-in" in caplog.text and "bob" not in caplog.text
    _microsoft(app, xms_edov=True, sub="m2", email="eve@example.org")
    assert app.back(app.at_provider("microsoft")) == tied == ("sign-in-problem", "not_invited")

    assert "save the address in that account" in app.invite().json()["detail"]
    app.client.put("/auth/accounts/2/email", json={"email": "bob@example.org"}, headers=app.admin)
    _microsoft(app, xms_edov=True)
    assert app.sign_in("microsoft")["id"] == 2
    app.server.reset()
    app.module._documents.clear()
    assert app.sign_in() == "not_invited"  # now it is Google that opens nothing


def test_the_oldest_pyjwt_an_app_accepts_takes_the_keys_it_is_given(folder):
    """2.8 refuses a PyJWK as the key."""
    import configparser
    from pathlib import Path

    setup = configparser.ConfigParser()
    setup.read(Path(__file__).parents[3] / "setup.cfg")
    for named in ((folder / "requirements.txt").read_text(encoding="utf-8"), str(dict(setup["options.extras_require"]))):
        assert "pyjwt[crypto]>=2.9" in named


def test_the_same_subject_at_another_issuer_is_somebody_else(app):
    app.invite()
    assert app.sign_in()["id"] == 2
    app.server.issuer = app.server.address + "/another"
    app.module._documents.clear()
    assert app.sign_in() == "not_invited"


@pytest.mark.parametrize("verified", [False, None, "false", "", 0])
def test_an_address_the_provider_does_not_call_verified_opens_nothing(app, verified):
    app.invite()
    app.server.person["email_verified"] = verified
    assert app.sign_in() == "unverified"


@pytest.mark.parametrize("email", [None, "", 5, ["bob@example.org"], "bob@example.org.evil.example",
                                   "bo\u212a@example.org", "x bob@example.org"])
def test_another_address_does_not_open_the_account(app, email):
    app.invite()
    app.invite("bok@example.org")
    app.server.person["email"] = email
    assert app.sign_in() in ("unverified", "not_invited")


def test_a_user_name_that_is_an_address_is_not_taken_over(app, monkeypatch):
    """Whoever typed the user name proved nothing about the address."""
    app.client.post("/auth/accounts", json={"username": "bob@example.org", "password": "bob-password"},
                    headers=app.admin)
    assert app.sign_in() == "not_invited"
    monkeypatch.setattr(app.module, "DOMAINS", {"example.org"})
    app.server.person["hd"] = "example.org"
    assert app.sign_in() == "not_invited"


def test_the_administrator_gives_an_account_with_a_password_an_address(app):
    changed = app.client.put("/auth/accounts/1/email", json={"email": "bob@example.org"}, headers=app.admin)
    assert changed.json()["email"] == "bob@example.org"
    assert app.client.get("/auth/account", headers=app.admin).status_code == 200
    assert app.sign_in() == {"id": 1, "username": "ada", "role": "administrator", "provider_only": False}
    assert app.client.post("/auth/sign-in", json=ADMIN).status_code == 200


def test_another_address_for_an_account_shuts_out_whoever_used_it(app):
    app.invite()
    session = {"Authorization": f"Bearer {app.exchange(app.back(app.at_provider())[1]).json()['access_token']}"}
    waiting = app.back(app.at_provider())[1]  # a sign-in that the page did not exchange yet
    put = app.client.put("/auth/accounts/2/email", json={"email": "eve@example.org"}, headers=app.admin)
    assert put.status_code == 200
    assert app.client.get("/book/", headers=session).status_code == 401
    assert app.exchange(waiting).status_code == 400
    assert app.sign_in() == "not_invited"


def test_a_removed_account_leaves_nothing_behind(app):
    app.invite()
    waiting = app.back(app.at_provider())[1]
    assert app.client.delete("/auth/accounts/2", headers=app.admin).status_code == 204
    # The next account gets the same number
    app.client.post("/auth/accounts", json={"username": "carol", "password": "carol-password"}, headers=app.admin)
    assert app.exchange(waiting).status_code == 400
    assert app.sign_in() == "not_invited"
    assert app.invite().status_code == 201


def test_only_the_administrator_adds_people_and_an_address_is_used_once(app):
    assert app.client.post("/auth/accounts/by-email", json={"email": "bob@example.org"}).status_code == 401
    app.client.post("/auth/accounts", json={"username": "carol", "password": "carol-password"}, headers=app.admin)
    carol = app.client.post("/auth/sign-in", json={"username": "carol", "password": "carol-password"}).json()
    session = {"Authorization": f"Bearer {carol['access_token']}"}
    email = {"email": "x@example.org"}
    assert app.client.post("/auth/accounts/by-email", json=email, headers=session).status_code == 403
    assert app.client.put("/auth/accounts/2/email", json=email, headers=session).status_code == 403

    assert app.invite().status_code == 201
    assert app.invite("BOB@example.org").status_code == 409
    taken = app.client.put("/auth/accounts/2/email", json={"email": "bob@example.org"}, headers=app.admin)
    assert taken.status_code == 409
    for wrong in ("bob", "bob@example", "a b@example.org", "@example.org"):
        assert app.invite(wrong).status_code == 422, wrong


@pytest.mark.parametrize("password", ["", "!", "a-guess-at-it"])
def test_an_account_without_a_password_has_none_that_is_right(app, password):
    app.invite()
    answer = app.client.post("/auth/sign-in", json={"username": "bob@example.org", "password": password})
    assert answer.status_code == 401


# ── domains ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("person, gets_in", [
    ({"hd": "example.org"}, True),
    ({}, False),  # a Google account made with an address of the domain, not one the organisation manages
    ({"hd": "example.org", "email": "bob@example.com"}, False),
    ({"hd": "example.org", "email": "bob@sub.example.org"}, False),
    ({"hd": "example.org", "email_verified": False}, False),
])
def test_a_domain_lets_in_the_accounts_its_organisation_manages(boot, person, gets_in):
    app = boot(SIGN_IN_DOMAINS="example.com.invalid, Example.org")
    app.server.person.update(person)
    answer = app.sign_in()
    assert (isinstance(answer, dict) and answer["role"] == "member") is gets_in, answer


@pytest.mark.parametrize("person", [
    {}, {"email": "Bob@Example.org"}, {"email": "robert@example.org"}, {"sub": "2"},
], ids=["the same", "another spelling", "a new address", "a new identity"])
def test_a_removed_person_stays_out_until_an_administrator_adds_them(boot, person):
    """With a domain, whoever has an address in it gets an account: not a person whose account was removed."""
    app = boot(SIGN_IN_DOMAINS="example.org")
    app.server.person["hd"] = "example.org"
    account = app.sign_in()["id"]
    assert app.client.delete(f"/auth/accounts/{account}", headers=app.admin).status_code == 204

    app.server.person.update(person)
    assert app.sign_in() == "not_invited" and list(app.listed()) == ["ada"]
    app.server.person.update(sub="3", email="eve@example.org")
    assert app.sign_in()["username"] == "eve@example.org"  # anybody else of the domain gets in as before

    app.server.person = {"sub": "1", "email_verified": True, "hd": "example.org", "email": "bob@example.org", **person}
    assert app.invite(app.server.person["email"]).status_code == 201
    assert app.sign_in()["username"] == app.server.person["email"].lower()


def test_an_account_with_a_password_that_was_removed_counts_by_its_user_name(boot):
    app = boot(SIGN_IN_DOMAINS="example.org")
    app.server.person["hd"] = "example.org"
    app.client.post("/auth/accounts", json={"username": "Bob@example.org", "password": "bob-password"}, headers=app.admin)
    assert app.client.delete("/auth/accounts/2", headers=app.admin).status_code == 204
    assert app.sign_in() == "not_invited"


# ── Microsoft ───────────────────────────────────────────────────────────────

def _microsoft(app, tenant=TENANT, issuer=None, **claims):
    """As Microsoft answers: an issuer per tenant, and no ``email_verified``."""
    app.server.issuer = issuer or f"{app.server.address}/{tenant}/v2.0"
    app.server.person = {"sub": "m1", "tid": tenant, "email": "bob@example.org",
                         "iss": f"{app.server.address}/{tenant}/v2.0", **claims}


def _id_or_reason(answer):
    return answer["id"] if isinstance(answer, dict) else answer


@pytest.mark.parametrize("claims, answer", [
    ({"xms_edov": True}, 2), ({"xms_edov": "1"}, 2), ({"xms_edov": 1}, 2), ({"xms_edov": "true"}, 2),
    ({}, "unverified"), ({"xms_edov": False}, "unverified"), ({"xms_edov": "0"}, "unverified"),
    ({"email_verified": True}, "unverified"),
])
def test_microsoft_has_to_say_that_the_domain_of_the_address_is_verified(app, claims, answer):
    app.invite()
    _microsoft(app, **claims)
    assert _id_or_reason(app.sign_in("microsoft")) == answer


@pytest.mark.parametrize("changed, answer", [
    ({}, 2),
    ({"tid": PERSONAL}, "failed"),  # names one tenant and is issued by another
    ({"tid": None}, "failed"),
    ({"tid": "{tenantid}", "iss": "{address}/{tenantid}/v2.0"}, "failed"),
    ({"tid": "../evil", "iss": "{address}/../evil/v2.0"}, "failed"),
])
def test_for_more_than_one_tenant_a_token_is_held_to_the_tenant_it_names(boot, changed, answer):
    app = boot(MICROSOFT_TENANT="common")
    app.invite()
    changed = {name: value and value.replace("{address}", app.server.address) for name, value in changed.items()}
    _microsoft(app, issuer=app.server.address + "/{tenantid}/v2.0", xms_edov=True, **changed)
    assert _id_or_reason(app.sign_in("microsoft")) == answer


@pytest.mark.parametrize("tenant, answer", [("{tenantid}", 2), (TENANT, 2), (PERSONAL, "failed")])
def test_a_key_signs_only_for_its_own_issuer(boot, tenant, answer):
    app = boot(MICROSOFT_TENANT="common")
    app.invite()
    app.server.key_issuer = f"{app.server.address}/{tenant}/v2.0"
    _microsoft(app, issuer=app.server.address + "/{tenantid}/v2.0", xms_edov=True)
    assert _id_or_reason(app.sign_in("microsoft")) == answer


@pytest.mark.parametrize("tenant, gets_in", [(TENANT, True), ("common", False), ("organizations", False),
                                             ("consumers", False), (PERSONAL.upper(), False)])
def test_a_domain_counts_only_in_the_organisations_own_tenant(boot, tenant, gets_in):
    app = boot(MICROSOFT_TENANT=tenant, SIGN_IN_DOMAINS="example.org")
    _microsoft(app, xms_edov=True)
    assert isinstance(app.sign_in("microsoft"), dict) is gets_in


# ── what is refused ─────────────────────────────────────────────────────────

def _signed_with(key, algorithm="RS256"):
    return lambda claims: jwt.encode(claims, key, algorithm=algorithm, headers={"kid": "k1"})


WRONG = {
    "nonce": lambda server: server.claims.update(nonce="another"),
    "no nonce": lambda server: server.claims.update(nonce=None),
    "audience": lambda server: server.claims.update(aud="another-client"),
    "one audience of several": lambda server: server.claims.update(aud=[CLIENT_ID, "another-client"]),
    "authorized party": lambda server: server.claims.update(azp="another-client"),
    "issuer": lambda server: server.claims.update(iss="https://accounts.google.com.example"),
    "expired": lambda server: server.claims.update(iat=int(time.time()) - 7200, exp=int(time.time()) - 3600),
    "no expiry": lambda server: server.claims.update(exp=None),
    "no subject": lambda server: server.claims.update(sub=None),
    "signature": lambda server: setattr(server, "sign", _signed_with(server.other_key)),
    "unsigned": lambda server: setattr(server, "sign", _signed_with(None, "none")),
    "signed with a shared secret": lambda server: setattr(server, "sign", _signed_with(CLIENT_SECRET * 2, "HS256")),
    "unknown key": lambda server: setattr(server, "sign", lambda claims: jwt.encode(
        claims, server.key, algorithm="RS256", headers={"kid": "k2"})),
    "not a token": lambda server: setattr(server, "sign", lambda claims: "no.token"),
}


@pytest.mark.parametrize("wrong", WRONG)
def test_an_id_token_that_is_not_the_one_asked_for_is_refused(app, wrong):
    app.invite()
    WRONG[wrong](app.server)
    assert app.sign_in() == "failed"
    app.server.reset()
    assert app.sign_in()["id"] == 2  # and the same sign-in without that goes through


def test_a_wrong_state_is_refused(app):
    app.invite()
    address = app.at_provider()
    state = parse_qs(urlsplit(address).query)["state"][0]
    assert app.back(address.replace(state, "A" * 43)) == ("sign-in-problem", "expired")
    assert app.back(address.partition("&state")[0]) == ("sign-in-problem", "expired")


def test_a_sign_in_is_for_the_browser_that_started_it_and_for_its_provider(app):
    app.invite()
    address = app.at_provider()
    app.client.cookies.clear()
    assert app.back(address) == ("sign-in-problem", "expired")

    assert app.back(app.at_provider().replace("/google/", "/microsoft/")) == ("sign-in-problem", "expired")


def test_an_address_the_provider_gave_is_good_once(app):
    app.invite()
    address = app.at_provider()
    cookie = app.client.cookies["besser_sign_in"]
    assert app.back(address)[0] == "sign-in"
    app.client.cookies.set("besser_sign_in", cookie)
    assert app.back(address) == ("sign-in-problem", "expired")


def test_a_code_the_provider_took_before_is_refused(app):
    """The same code in a sign-in of its own: the provider refuses it."""
    app.invite()
    first = app.at_provider()
    code = parse_qs(urlsplit(first).query)["code"][0]
    assert app.back(first)[0] == "sign-in"
    second = app.at_provider()
    unused = parse_qs(urlsplit(second).query)["code"][0]
    assert app.back(second.replace(unused, code)) == ("sign-in-problem", "failed")


def test_the_code_for_the_page_is_good_once_for_a_minute_and_for_that_page(app):
    app.invite()
    code = app.back(app.at_provider())[1]
    assert app.exchange(code).status_code == 200
    assert app.exchange(code).status_code == 400

    code = app.back(app.at_provider())[1]
    assert app.exchange(code, "of-another-page").status_code == 400
    assert app.exchange(code).status_code == 400  # it is used up

    code = app.back(app.at_provider())[1]
    with app.accounts._Sessions() as db:
        for row in db.query(app.accounts._SignInRow):
            assert row.expires_at - app.accounts._now() <= app.module.AT_PAGE
            row.expires_at = app.accounts._now()
        db.commit()
    assert app.exchange(code).status_code == 400

    state = parse_qs(urlsplit(app.start().headers["location"]).query)["state"][0]
    assert app.exchange(state).status_code == 400  # nor is the state a code


def test_the_browser_is_sent_only_to_the_provider_and_the_apps_own_address(boot):
    app = boot(APP_URL="https://app.example.org/shop/", API_URL="https://api.example.org/v1/")
    begun = app.client.get("/auth/providers/google/start", follow_redirects=False,
                           params={"challenge": "A" * 43, "redirect_uri": "https://evil.example",
                                   "next": "//evil.example"},
                           headers={"Host": "evil.example", "X-Forwarded-Host": "evil.example"})
    asked = parse_qs(urlsplit(begun.headers["location"]).query)
    assert begun.headers["location"].startswith(app.server.address + "/authorize?")
    assert asked["redirect_uri"] == ["https://api.example.org/v1/auth/providers/google/callback"]
    assert asked["code_challenge_method"] == ["S256"] and asked["response_type"] == ["code"]
    cookie = begun.headers["set-cookie"]
    assert all(part in cookie for part in ("HttpOnly", "Secure", "SameSite=lax", "Path=/v1/auth/providers"))
    back = app.client.get("/auth/providers/google/callback?state=x", follow_redirects=False)
    assert back.headers["location"] == "https://app.example.org/shop/#sign-in-problem=expired"


def test_a_person_who_cancels_is_back_in_the_app(app, caplog):
    app.server.error = "access_denied"
    assert app.sign_in() == "cancelled"
    app.server.error = "server_error"
    assert app.sign_in() == "failed"
    assert "without a sign-in: server_error" in caplog.text


def test_attempts_are_limited_as_for_passwords(app):
    limit = app.accounts.ATTEMPTS_PER_CLIENT.amount
    answers = [app.start().headers["location"] for _ in range(limit + 1)]
    assert all(address.startswith(app.server.address) for address in answers[:limit])
    assert answers[limit] == APP + "/#sign-in-problem=too_many"
    exchanged = [app.exchange("a-guess").status_code for _ in range(limit + 1)]
    assert exchanged == [400] * limit + [429]
    assert app.client.post("/auth/sign-in", json=ADMIN).status_code == 200  # each step has its own count


def test_a_provider_that_refuses_the_secret_or_does_not_answer(app, monkeypatch, caplog):
    app.invite()
    monkeypatch.setenv("GOOGLE_CLIENT_SECRET", "an-old-secret")
    assert app.sign_in() == "set_up"
    assert "invalid_client" in caplog.text and "an-old-secret" not in caplog.text
    assert "Check GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET" in caplog.text
    app.module._documents.clear()
    app.module.PROVIDERS["google"] = dataclasses.replace(app.module.PROVIDERS["google"], address="http://localhost:1")
    assert app.start().headers["location"] == APP + "/#sign-in-problem=unreachable"


def test_the_keys_are_read_with_the_certificates_everything_else_is(app, monkeypatch, tmp_path, caplog):
    """A Python without root certificates of its own read all but the keys of the provider, which httpx does not ask for."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.x509.oid import NameOID

    import datetime
    import ssl

    with OpenIdServer() as server:
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
        now = datetime.datetime.now(datetime.timezone.utc)
        certificate = (
            x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(server.key.public_key())
            .serial_number(1).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=1))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .sign(server.key, hashes.SHA256()))
        file = tmp_path / "server.txt"
        file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM) + server.key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(file)
        server.socket = context.wrap_socket(server.socket, server_side=True)
        server.address = server.address.replace("http:", "https:")
        server.reset()
        trusted = ssl.create_default_context(cafile=file)
        monkeypatch.setattr(httpx, "create_ssl_context", lambda *_, **__: trusted)
        for call in ("get", "post"):
            ask = getattr(httpx, call)
            monkeypatch.setattr(app.module.httpx, call, lambda *args, ask=ask, **more: ask(*args, verify=trusted, **more))
        app.server = server
        for name, provider in app.module.PROVIDERS.items():
            app.module.PROVIDERS[name] = dataclasses.replace(provider, address=server.address)
        app.invite()

        assert app.sign_in()["username"] == "bob@example.org", caplog.text


def test_keys_that_cannot_be_read_are_no_refused_person(app, monkeypatch, caplog):
    app.invite()
    monkeypatch.setattr(app.module.jwt.PyJWKClient, "fetch_data", lambda _: (_ for _ in ()).throw(
        jwt.PyJWKClientConnectionError("no route")))
    assert app.sign_in() == "unreachable"
    assert "Google does not give its signing keys" in caplog.text


def test_no_secret_and_no_token_reaches_a_browser_a_log_or_the_database(app, folder, caplog):
    caplog.set_level(logging.DEBUG)
    app.invite()
    seen = []
    app.client.event_hooks["response"].append(
        lambda response: seen.append((response.read() or b"").decode() + str(response.headers)))
    address = app.at_provider()
    code = parse_qs(urlsplit(address).query)["code"][0]
    assert app.exchange(app.back(address)[1]).status_code == 200
    # As uvicorn writes its log
    logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5", "GET",
                                             urlsplit(address)._replace(scheme="", netloc="").geturl(), "1.1", 303)
    assert '"GET /auth/providers/google/callback HTTP/1.1" 303' in caplog.text
    app.start()  # is in the database now
    stored = (folder / "boot_gate.db").read_bytes().decode("latin-1")
    # What the backend writes; the test's own client logs the addresses it opens
    ours = "\n".join(record.getMessage() for record in caplog.records
                     if not (record.name.startswith("httpx") and "http://testserver" in record.getMessage())
                     and record.name.partition(".")[0] != "httpcore")
    assert app.server.tokens
    for secret in (CLIENT_SECRET, *app.server.tokens, code):
        assert not any(secret in answer for answer in seen)
        assert secret not in ours
        assert secret not in stored


# ── without the settings ────────────────────────────────────────────────────

@pytest.mark.parametrize("variables, names", [
    ({name: "" for name in VARIABLES}, []),
    ({"GOOGLE_CLIENT_SECRET": ""}, ["microsoft"]),
    ({"MICROSOFT_TENANT": " "}, ["google"]),
    ({"APP_URL": "app.example.org"}, []),
    ({}, ["google", "microsoft"]),
])
def test_a_provider_without_its_settings_is_not_offered_and_the_app_starts(boot, variables, names):
    app = boot(**variables)
    assert [provider["id"] for provider in app.client.get("/auth/providers").json()] == names
    for name in {"google", "microsoft"} - set(names):
        assert app.start(name).status_code == 404
        assert app.client.get(f"/auth/providers/{name}/callback").status_code == 404
    assert app.client.get("/health").status_code == 200
    assert app.client.get("/book/").status_code == 401


def test_its_own_tests_pass(folder):
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=folder,
                            capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_providers_need_accounts_and_are_known(tmp_path):
    from besser.BUML.metamodel.structural import DomainModel

    with pytest.raises(ValueError, match="needs accounts"):
        BackendGenerator(DomainModel(name="M"), output_dir=str(tmp_path), sign_in_providers=("google",))
    with pytest.raises(ValueError, match="not github"):
        BackendGenerator(DomainModel(name="M"), output_dir=str(tmp_path), accounts=True, sign_in_providers=("github",))


def test_an_app_with_accounts_keeps_them_and_their_sessions_when_it_gets_providers(tmp_path, monkeypatch, server):
    from besser.BUML.metamodel.structural import Class, DomainModel, Property, StringType

    for name, value in VARIABLES.items():
        monkeypatch.setenv(name, value)

    def generate(**options):
        model = DomainModel(name="Library",
                            types={Class(name="Book", attributes={Property(name="title", type=StringType)})})
        BackendGenerator(model, output_dir=str(tmp_path), tests=True, accounts=True, **options).generate()

    generate()
    with booted(tmp_path) as (client, _):
        import accounts

        ada = client.post("/auth/sign-up", json={**ADMIN, "setup_code": accounts.SETUP_CODE}).json()["access_token"]
        added = client.post("/auth/accounts", json={"username": "bob", "password": "bob-password", "role": "member"},
                            headers={"Authorization": f"Bearer {ada}"})
        assert added.status_code == 201, added.text

    generate(sign_in_providers=("google",))
    with booted(tmp_path) as (client, _):
        ada = {"Authorization": f"Bearer {ada}"}
        assert client.get("/auth/account", headers=ada).json() == {
            "id": 1, "username": "ada", "role": "administrator", "provider_only": False}
        assert client.post("/auth/sign-in", json={"username": "bob", "password": "bob-password"}).status_code == 200
        assert client.get("/auth/status").json() == {"sign_up_open": False}
        assert client.put("/auth/accounts/2/email", json={"email": "bob@example.org"}, headers=ada).status_code == 200


# ── setting it up ───────────────────────────────────────────────────────────

def test_the_administrator_is_told_what_a_provider_lacks(boot):
    app = boot(GOOGLE_CLIENT_SECRET="", MICROSOFT_CLIENT_ID="...")
    assert app.client.get("/auth/providers").json() == []
    assert app.client.get("/auth/providers/to-set-up").status_code == 401
    assert app.client.get("/auth/providers/to-set-up", headers=app.admin).json() == [
        {"id": "google", "label": "Google", "missing": ["GOOGLE_CLIENT_SECRET"],
         "redirect_address": "http://localhost:8000/auth/providers/google/callback"},
        {"id": "microsoft", "label": "Microsoft", "missing": ["MICROSOFT_CLIENT_ID"],
         "redirect_address": "http://localhost:8000/auth/providers/microsoft/callback"}]


def test_an_address_that_is_none_is_named_too(boot):
    app = boot(APP_URL="app.example.org")
    assert [row["missing"] for row in app.client.get("/auth/providers/to-set-up", headers=app.admin).json()] == [["APP_URL"]] * 2


def test_an_organisation_the_provider_does_not_know_is_a_mistake_in_the_set_up(app, monkeypatch, caplog):
    import httpx

    def unknown(address, **_):
        return httpx.Response(400, json={"error": "invalid_tenant"}, request=httpx.Request("GET", address))
    monkeypatch.setattr(app.module.httpx, "get", unknown)
    assert app.start("microsoft").headers["location"] == APP + "/#sign-in-problem=set_up"
    assert "check MICROSOFT_TENANT" in caplog.text
    assert app.start("google").headers["location"] == APP + "/#sign-in-problem=unreachable"


def test_the_log_names_the_number_of_an_error_at_microsoft_and_no_more(app, monkeypatch, caplog):
    monkeypatch.setattr(app.server, "token", lambda sent: (401, {
        "error": "invalid_client", "error_description": "AADSTS7000222: the secret keys a-secret of the app are expired"}))
    assert app.sign_in("microsoft") == "set_up"
    assert "401, invalid_client (AADSTS7000222)" in caplog.text and "a-secret" not in caplog.text


def test_the_log_says_which_claim_about_the_address_is_missing(app, caplog):
    app.invite()
    app.server.claims = {"email_verified": None}
    assert app.sign_in() == "unverified"
    assert "sent no claim email_verified" in caplog.text
    app.server.claims = {"email": None}
    assert app.sign_in() == "unverified"
    assert "sent no claim email," in caplog.text


def test_domains_are_read_as_people_write_them(boot):
    app = boot(SIGN_IN_DOMAINS="@Example.org example.com; example.net,")
    assert app.module.DOMAINS == {"example.org", "example.com", "example.net"}


def test_the_start_says_the_address_to_register_and_when_domains_do_not_count(boot, folder):
    import os
    import subprocess
    import sys
    done = subprocess.run([sys.executable, "-c", "import main_api"], cwd=folder, capture_output=True, text=True, timeout=120,
                          env={**os.environ, **VARIABLES, "MICROSOFT_TENANT": "common", "SIGN_IN_DOMAINS": "example.org"})
    assert "register there is http://localhost:8000/auth/providers/google/callback" in done.stderr, done.stderr
    assert "SIGN_IN_DOMAINS does not count for Microsoft" in done.stderr


def test_the_readme_helps_with_an_error_on_the_page_of_the_provider(folder):
    """There the app cannot say anything: what to correct is in the README, for the providers of the app only."""
    readme = (folder / "README.md").read_text(encoding="utf-8")
    for error in ("redirect_uri_mismatch", "AADSTS50011", "AADSTS700016"):
        assert error in readme
