"""The generated backend never answers with a password field, and its PUT never changes one.

Campaign runs b06-a4 and b16-a4 (2026-12-09, a marketplace with login) answered ``GET /user/``,
``POST /user/``, ``?detailed=true`` reads of a Listing's owner and the agent's own
``/register/`` and ``/login/`` with every user's ``passwordHash``. Their generic
``PUT /user/{id}/`` stored whatever ``passwordHash`` it was sent, so a caller who sent a bcrypt
hash of a password they knew took over the account. ``main_api.py`` now answers through a
response class that drops password-named keys at any depth, and PUT takes ``<Class>Update``,
where a password field may be left out and is ignored.
"""

import os

import pytest

from besser.generators.backend import BackendGenerator
from besser.generators.backend.api_contract import build_api_contract, render_api_markdown
from besser.generators.structural_utils import is_password_name

_STORED = "$2b$12$storedstoredstoredstoredstoredstoredstoredstoredstored"
_USER = {"username": "ana", "email": "a@x", "passwordHash": _STORED, "createdAt": "2026-01-01T00:00:00"}

_PASSWORD_NAMES = (
    "password", "Password", "PASSWORD", "PASSWORD_HASH", "passwd", "pwd", "passphrase", "passcode",
    "passwordHash", "password_hash", "PasswordHash", "passwordhash", "hashed_password", "hashedPassword",
    "hashedpassword", "encrypted_password", "password_digest", "password_confirmation", "passwordConfirm",
    "newPassword", "passwordNew", "old_password", "user_password", "pwd_hash", "db_password",
)
_OTHER_NAMES = (
    "password_reset_sent_at", "password_reset_token", "passwordChangedAt", "passwordHint",
    "passwordExpiresAt", "password_salt", "hasPassword", "has_password", "is_password_set", "passwordless",
    "passwords", "password2", "pass", "passed", "passport", "passport_id", "compass", "bypass", "hash",
    "access_token", "refresh_token", "token_type", "token", "secret", "salt", "username", "email",
)


@pytest.mark.parametrize("name", _PASSWORD_NAMES)
def test_password_names(name):
    assert is_password_name(name)


@pytest.mark.parametrize("name", _OTHER_NAMES + (3, None))
def test_other_names_are_returned(name):
    assert not is_password_name(name)


_READS = """
from fastapi import Depends
from database import get_db
from sql_alchemy import User

@main_api.app.post("/login/", response_model=None)
def login(database=Depends(get_db)):  # the agent's register/login answer (b06-a4 routers/user.py:72)
    return {{"access_token": "tok", "token_type": "bearer", "user": database.query(User).first()}}

user = {user}
answers = {{"create": client.post("/user/", json=user).json()}}
user_id = answers["create"]["user"]["id"]
listing_id = client.post("/listing/", json={{"title": "bike", "owner": user_id}}).json()["id"]
for path in ("/user/", "/user/?detailed=true", "/user/paginated/", "/user/search/?username=ana",
             "/listing/?detailed=true"):
    answers[path] = client.get(path).json()
answers["one"] = client.get(f"/user/{{user_id}}/").json()
answers["listing"] = client.get(f"/listing/{{listing_id}}/").json()
answers["/login/"] = client.post("/login/").json()
answers["bulk"] = client.post("/user/bulk/", json=[{{**user, "username": "bo", "email": "b@x"}}]).json()
answers["names"] = [getattr(main_api, "_is_password_key", lambda name: None)(name) for name in {names}]
print(json.dumps(answers))
"""


def test_no_answer_carries_the_password_hash(run_generated_backend, marketplace_user_model):
    """b06-a4 / b16-a4: the hash came back from the generic reads and from the agent's login."""
    names = list(_PASSWORD_NAMES + _OTHER_NAMES)
    answers = run_generated_backend(marketplace_user_model, _READS.format(user=_USER, names=names))
    computed = answers.pop("names")

    for path, answer in answers.items():
        assert "passwordHash" not in str(answer), path
    assert answers["create"]["user"]["username"] == "ana"
    assert answers["/user/"][0]["email"] == "a@x"
    assert answers["/listing/?detailed=true"][0]["owner"]["username"] == "ana"
    assert answers["one"]["user"]["username"] == "ana" and "bike" in str(answers["listing"])
    assert answers["/login/"]["access_token"] == "tok"
    assert answers["/login/"]["user"]["username"] == "ana"
    # The generated app applies the same rule as BESSER, which cannot be imported there.
    assert computed == [is_password_name(name) for name in names]


_PUT = """
from database import get_db
from sql_alchemy import Admin, User

def stored(cls, key):
    database = next(get_db())
    try:
        return database.query(cls).filter(cls.id == key).first().passwordHash
    finally:
        database.close()

user = {user}
user_id = client.post("/user/", json=user).json()["user"]["id"]
results = {{}}
for label, extra in (("absent", {{}}), ("empty", {{"passwordHash": ""}}), ("null", {{"passwordHash": None}}),
                     ("value", {{"passwordHash": "$2b$12$a-hash-of-a-password-the-caller-knows"}})):
    body = {{key: value for key, value in user.items() if key != "passwordHash"}}
    response = client.put(f"/user/{{user_id}}/", json={{**body, "username": "ana-" + label, **extra}})
    results[label] = [response.status_code, response.json().get("user", {{}}).get("username"), stored(User, user_id)]
admin_id = client.post("/admin/", json={{**user, "username": "root", "email": "r@x", "level": "1"}}).json()["admin"]["id"]
response = client.put(f"/admin/{{admin_id}}/", json={{"username": "root2", "email": "r@x", "createdAt": user["createdAt"],
                                                  "level": "2", "passwordHash": "replaced"}})
results["admin"] = [response.status_code, response.json().get("admin", {{}}).get("level"), stored(Admin, admin_id)]
results["create_without_password"] = client.post("/user/", json={{**body, "username": "c", "email": "c@x"}}).status_code
results["create_with_empty_password"] = client.post(
    "/user/", json={{**user, "username": "d", "email": "d@x", "passwordHash": ""}}).status_code
print(json.dumps(results))
"""


def test_put_never_changes_a_stored_password(run_generated_backend, marketplace_user_model):
    """b06-a4 / b16-a4: PUT /user/{id}/ replaced passwordHash, and needed it to update anything else."""
    results = run_generated_backend(marketplace_user_model, _PUT.format(user=_USER))

    for label in ("absent", "empty", "null", "value"):
        assert results[label] == [200, "ana-" + label, _STORED], label
    assert results["admin"] == [200, "2", _STORED]  # inherited from User
    # A create still requires the password.
    assert results["create_without_password"] == 422
    assert results["create_with_empty_password"] == 422


def test_contract_does_not_list_the_password_as_returned(marketplace_user_model):
    contract = build_api_contract(marketplace_user_model)
    user = next(entity for entity in contract["entities"] if entity["name"] == "User")

    assert "passwordHash" not in [field["name"] for field in user["read"]]
    assert {"username", "email"} <= {field["name"] for field in user["read"]}
    assert {field["name"]: field["required"] for field in user["write"]}["passwordHash"] is True
    assert ("- `UserCreate` (POST and PUT body; PUT replaces every field but `passwordHash`, "
            "which it may leave out and never changes)") in render_api_markdown(contract)


def test_an_app_without_passwords_only_gains_the_response_class(tmp_path, library_book_author_model):
    BackendGenerator(model=library_book_author_model, output_dir=str(tmp_path)).generate()
    routers = os.path.join(str(tmp_path), "routers")
    for name in os.listdir(routers):
        with open(os.path.join(routers, name), encoding="utf-8") as handle:
            source = handle.read()
        assert "Update(" not in source and "from typing import Any" not in source, name
    with open(os.path.join(str(tmp_path), "API.md"), encoding="utf-8") as handle:
        assert "PUT replaces every field):" in handle.read()


_LINK_PUT = """
from database import get_db
from sql_alchemy import Enrollment

student = client.post("/student/", json={"name": "s"}).json()
student = student.get("student", student)["id"]
course = client.post("/course/", json={"title": "c"}).json()
course = course.get("course", course)["id"]
created = client.post("/enrollment/", json={"students": student, "courses": course, "grade": 1, "passcode": "kept"})
response = client.put(f"/enrollment/{student}/{course}/", json={"students": student, "courses": course, "grade": 2,
                                                              "passcode": "replaced"})
database = next(get_db())
print(json.dumps({"statuses": [created.status_code, response.status_code], "answer": response.json(),
                  "stored": [database.query(Enrollment).first().passcode, database.query(Enrollment).first().grade]}))
"""


def test_an_association_class_put_keeps_its_password(run_generated_backend):
    from besser.BUML.metamodel.structural import (
        AssociationClass, BinaryAssociation, Class, DomainModel, IntegerType, Multiplicity, Property, StringType,
    )

    student = Class(name="Student", attributes={Property(name="name", type=StringType)})
    course = Class(name="Course", attributes={Property(name="title", type=StringType)})
    takes = BinaryAssociation(name="takes", ends={
        Property(name="students", type=student, multiplicity=Multiplicity(0, "*")),
        Property(name="courses", type=course, multiplicity=Multiplicity(0, "*"))})
    enrollment = AssociationClass(name="Enrollment", association=takes, attributes={
        Property(name="grade", type=IntegerType), Property(name="passcode", type=StringType)})
    result = run_generated_backend(DomainModel(name="School", types={student, course, enrollment},
                                               associations={takes}), _LINK_PUT)

    assert result["statuses"] == [200, 200], result
    assert "passcode" not in str(result["answer"]) and result["stored"] == ["kept", 2]
