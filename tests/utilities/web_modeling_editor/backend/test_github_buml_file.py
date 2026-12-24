"""``GET /github/file``: a ``?buml=`` link to a private repo opens through the user's GitHub sign-in (#884).

The editor read every ``?buml=`` file from raw.githubusercontent.com without a
token, so a private repo's model came back as "file not found".
"""

import asyncio

import httpx
import pytest
from httpx._transports.asgi import ASGITransport

from besser.utilities.web_modeling_editor.backend.backend import app
from besser.utilities.web_modeling_editor.backend.routers import github_deploy_api

SESSION = {"X-GitHub-Session": "sess"}
MODEL = "from besser.BUML.metamodel.structural import DomainModel\n"


def _call(url: str, headers=None) -> httpx.Response:
    async def run():
        async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.get("/besser_api/github/file", params={"url": url}, headers=headers or {})
    return asyncio.run(run())


class _PrivateRepoGitHub:
    """A GitHub where the signed-in user can read ``files`` (``(owner, repo, ref, path)`` -> text)."""

    def __init__(self, files):
        self.files = files
        self.asked = []

    async def get_file_content(self, owner, repo, path, branch="main", ref=None):
        self.asked.append((ref, path))
        content = self.files.get((owner, repo, ref, path))
        return {"content": content, "path": path} if content is not None else None


def _signed_in(monkeypatch, fake):
    monkeypatch.setattr(github_deploy_api, "create_github_service", lambda token: fake)
    monkeypatch.setattr(github_deploy_api, "get_user_token", lambda _sessions, sid: "token" if sid == "sess" else None)


def test_a_private_file_is_read_with_the_users_session(monkeypatch):
    fake = _PrivateRepoGitHub({("ana", "shop", "main", "buml/domain_model.py"): MODEL})
    _signed_in(monkeypatch, fake)

    r = _call("https://github.com/ana/shop/blob/main/buml/domain_model.py", SESSION)

    assert r.status_code == 200, r.text
    assert r.json() == {"path": "buml/domain_model.py", "ref": "main", "content": MODEL}


def test_a_branch_with_a_slash_is_found_by_trying_longer_refs(monkeypatch):
    fake = _PrivateRepoGitHub({("ana", "shop", "feat/x", "buml/domain_model.py"): MODEL})
    _signed_in(monkeypatch, fake)

    r = _call("https://github.com/ana/shop/blob/feat/x/buml/domain_model.py", SESSION)

    assert r.status_code == 200, r.text
    assert (r.json()["ref"], r.json()["path"]) == ("feat/x", "buml/domain_model.py")
    assert fake.asked == [("feat", "x/buml/domain_model.py"), ("feat/x", "buml/domain_model.py")]


def test_a_percent_encoded_branch_name_is_decoded(monkeypatch):
    fake = _PrivateRepoGitHub({("ana", "shop", "feat/a#1&b", "buml/domain_model.py"): MODEL})
    _signed_in(monkeypatch, fake)

    r = _call("https://github.com/ana/shop/blob/feat/a%231%26b/buml/domain_model.py", SESSION)

    assert r.status_code == 200, r.text
    assert r.json()["ref"] == "feat/a#1&b"


def test_a_raw_url_is_read_too(monkeypatch):
    fake = _PrivateRepoGitHub({("ana", "shop", "main", "buml/domain_model.py"): MODEL})
    _signed_in(monkeypatch, fake)

    r = _call("https://raw.githubusercontent.com/ana/shop/main/buml/domain_model.py", SESSION)

    assert r.status_code == 200, r.text
    assert r.json()["content"] == MODEL


@pytest.mark.parametrize("url", [
    "https://example.com/ana/shop/blob/main/buml/domain_model.py",
    "https://github.com.evil.io/ana/shop/blob/main/a.py",
    "http://github.com/ana/shop/blob/main/a.py",
    "https://github.com/ana/shop/tree/main/buml",
    "https://github.com/ana/shop/blob/main/../../x.py",
    "https://user@github.com/ana/shop/blob/main/a.py",
])
def test_a_link_that_is_not_a_github_file_is_refused_without_asking_github(monkeypatch, url):
    fake = _PrivateRepoGitHub({})
    _signed_in(monkeypatch, fake)

    r = _call(url, SESSION)

    assert r.status_code == 400, r.text
    assert fake.asked == []


@pytest.mark.parametrize("headers", [None, {"X-GitHub-Session": "expired"}])
def test_no_session_answers_401(monkeypatch, headers):
    _signed_in(monkeypatch, _PrivateRepoGitHub({}))

    r = _call("https://github.com/ana/shop/blob/main/buml/domain_model.py", headers)

    assert r.status_code == 401, r.text


def test_a_missing_file_answers_404_after_a_bounded_number_of_tries(monkeypatch):
    fake = _PrivateRepoGitHub({})
    _signed_in(monkeypatch, fake)
    deep = "/".join(f"d{i}" for i in range(20))

    r = _call(f"https://github.com/ana/shop/blob/main/{deep}/domain_model.py", SESSION)

    assert r.status_code == 404, r.text
    assert "no access" in r.json()["detail"]
    assert len(fake.asked) == github_deploy_api.MAX_FILE_REF_SPLITS


def test_a_github_error_is_mapped_like_the_other_github_endpoints(monkeypatch):
    class _Revoked(_PrivateRepoGitHub):
        async def get_file_content(self, *args, **kwargs):
            request = httpx.Request("GET", "https://api.github.com/x")
            raise httpx.HTTPStatusError("failed", request=request, response=httpx.Response(
                401, json={"message": "Bad credentials"}, request=request))

    _signed_in(monkeypatch, _Revoked({}))

    r = _call("https://github.com/ana/shop/blob/main/buml/domain_model.py", SESSION)

    assert r.status_code == 401, r.text
    assert "Bad credentials" in r.json()["detail"]
