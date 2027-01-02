"""The runtime probes on a class with an ``is_id`` attribute.

Such a class has no ``id``: its primary key is the modelled attribute, and the create answers
``{"author": {"email": ...}}``. The probes looked for ``id`` only, so on a correct backend they never
read the record back nor called its methods, a class with a required reference to it was a create they
could not verify, and no ``test_api`` read-back could settle that.
"""
from __future__ import annotations

import asyncio
import re
import sys
import types

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, DomainModel, Method, Multiplicity, Property, StringType, UNLIMITED_MAX_MULTIPLICITY,
)
from besser.generators.backend import BackendGenerator
from besser.spec_driven_agent.validation import authorization_probe as authz
from besser.spec_driven_agent.validation.api_probe import (
    _reads_back, confirmed_create_paths, item_url, probe_api_scenario,
)
from besser.spec_driven_agent.validation.constructibility import (
    ACTION_PREFIX, READ_PREFIX, collect_constructibility_report,
)

pytest.importorskip("fastapi")
pytest.importorskip("httpx")


def natural_key_model(key: str = "email") -> DomainModel:
    author = Class("Author", attributes={Property(key, StringType, is_id=True), Property("penName", StringType)},
                   methods={Method("retire", code="def retire(self):\n    self.penName = 'retired'\n")})
    book = Class("Book", attributes={Property("title", StringType)})
    wrote = BinaryAssociation("wrote", ends={
        Property("author", author, multiplicity=Multiplicity(1, 1)),
        Property("books", book, multiplicity=Multiplicity(0, UNLIMITED_MAX_MULTIPLICITY))})
    return DomainModel("Library", types={author, book}, associations={wrote})


def _backend(tmp_path, key: str = "email"):
    model = natural_key_model(key)
    BackendGenerator(model, output_dir=str(tmp_path)).generate()
    return model


def _break(path, handler: str) -> None:
    text = path.read_text(encoding="utf-8")
    head = re.search(rf"def {handler}\([\s\S]*?:\n(?=    \S)", text).group(0)
    path.write_text(text.replace(head, head + '    raise RuntimeError("broken")\n', 1), encoding="utf-8")


# "metadata" is reserved: the attribute is ``metadata_``, the column and the JSON field ``metadata``.
@pytest.mark.parametrize("key", ["email", "metadata"])
def test_a_record_with_a_natural_key_is_created_read_and_acted_on(tmp_path, key):
    report = collect_constructibility_report(str(tmp_path), _backend(tmp_path, key))
    [backend] = report["backends"]
    assert report["issues"] == []
    assert {name: entry["verdict"] for name, entry in backend["entities"].items()} == {
        "Author": "created", "Book": "created"}
    assert [(call["action"], call["verdict"]) for call in backend["action_calls"]] == [("retire", "effective")]


def test_a_broken_item_read_or_method_of_such_a_class_is_reported(tmp_path):
    model = _backend(tmp_path)
    _break(tmp_path / "routers/author.py", "get_author")
    _break(tmp_path / "routers/author_methods.py", "execute_author_retire")
    issues = collect_constructibility_report(str(tmp_path), model)["issues"]
    assert [issue for issue in issues if issue.startswith(READ_PREFIX) and "GET /author/{author_id}/" in issue], issues
    assert [issue for issue in issues if issue.startswith(ACTION_PREFIX) and "retire" in issue], issues


def test_a_scenario_that_reads_a_natural_key_record_back_confirms_the_create(tmp_path):
    _backend(tmp_path)
    author = {"email": "ada@example.org", "penName": "Ada"}
    for read in ("/author/", "/author/ada@example.org/"):
        report = probe_api_scenario(str(tmp_path), [
            {"method": "POST", "path": "/author/", "json": author}, {"method": "GET", "path": read}])
        assert report["status"] == "passed", report
        assert confirmed_create_paths(report) == {"/author"}


@pytest.mark.parametrize("created, observed, confirmed", [
    ({"code": "LU", "name": "Luxembourg"}, [{"code": "LU", "name": "Luxembourg"}], True),
    ({"code": "LU"}, [{"code": "LU", "name": None}], True),              # the client chose the key
    ({"code": "LU", "name": "Luxembourg"}, [{"code": "FR", "name": "Luxembourg"}], False),
    ({"code": "LU", "name": "Luxembourg"}, [{"code": "LU", "name": "France"}], False),
    # An object with a field named like a natural key still has its own records looked at.
    ({"code": "batch", "items": [{"id": 3, "name": "x"}]}, [{"id": 3, "name": "x"}], True),
    ({"id": 3}, [{"id": 3}], False),                                     # a server-made number alone proves nothing
])
def test_what_reads_a_natural_key_record_back(created, observed, confirmed):
    assert _reads_back(created, observed, ("id", "code")) is confirmed


def test_a_key_is_quoted_in_the_url_of_its_record():
    r"""``\1`` in a sampled key was a group reference to ``re.sub``; a ``/`` ended the path segment."""
    assert item_url("/author/{author_id}/methods/{m}/", r"a/b\1@x") == "/author/a%2Fb%5C1%40x/methods/{m}/"


class _Accounts:
    """A fake HTTP layer whose accounts are identified by their e-mail."""

    async def call(self, actor, method, path, **body):
        if method == "POST":
            return 200, {"member": dict(body["json"]), "loans_ids": []}
        return 200, [{"email": "other@example.org"}, {"email": f"{actor}@example.org", "name": actor}]


def test_the_two_account_check_identifies_a_record_by_its_natural_key(monkeypatch):
    """Without an id for either account the check skipped the account record altogether."""
    from sqlalchemy import Column, String
    from sqlalchemy.orm import declarative_base

    module = types.ModuleType("sql_alchemy")
    module.Member = type("Member", (declarative_base(),), {
        "__tablename__": "member", "email": Column(String, primary_key=True), "name": Column(String)})
    monkeypatch.setitem(sys.modules, "sql_alchemy", module)
    schemas = {"MemberCreate": {"properties": {"email": {"type": "string"}, "name": {"type": "string"}},
                                "required": ["email", "name"]}}
    check = authz._Check(_Accounts(), {
        "app": None, "paths": {}, "schemas": schemas, "orm": {"Member": {}}, "unique": {}, "subclasses": {},
        "child_keys": {}, "creates": {"Member": ("/member/", "MemberCreate")}, "auth_routes": {},
        "routes": {"Member": {"collection": "/member/", "item": "/member/{member_id}/", "bulk": None}}})

    assert asyncio.run(check.their_own("Member"))
    check.account_entity = "Member"
    assert asyncio.run(check.account_id("a", {"identity": "a@example.org"})) == "a@example.org"
    assert check.url("/member/{member_id}/", "Member", {"Member": "a@example.org"}) == "/member/a%40example.org/"
