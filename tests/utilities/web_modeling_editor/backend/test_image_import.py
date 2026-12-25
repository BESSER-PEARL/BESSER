"""``/get-json-model-from-image`` reads the answer of the language model, which the user paid for."""

import json
from types import SimpleNamespace

import pytest

DIAGRAM = """\
Here it is:
```plantuml
@startuml
class Book {{
  + title: str
  {line}
  + pages: int
}}
class Author {{
  + name: str
}}
Book "*" -- "1..*" Author : writtenBy
@enduml
```"""


@pytest.fixture
def import_image(client, monkeypatch):
    """``import_image(line)``: the response for an answer whose class Book holds ``line``, and what was asked."""
    asked = {}

    def post(line, **data):
        def openai(_url, **options):
            asked.update(options["json"])
            body = {"choices": [{"message": {"content": DIAGRAM.format(line=line)}}]}
            return SimpleNamespace(ok=True, status_code=200, headers={}, text="", json=lambda: body)

        monkeypatch.setattr("requests.post", openai)
        return client.post(
            "/besser_api/get-json-model-from-image",
            files={"image_file": ("diagram.png", b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")},
            data={"api_key": "unused", **data},
        ), asked
    return post


@pytest.mark.parametrize("line, added", [
    ("+ id: int <<PK>>", "id"),
    ("+ price: float(10,2)", "price"),
    ("+ email: str (unique)", "email"),
    ("+ phone: str // mobile", "phone"),
    ("+ status: str | None", "status"),
    ("...", None),
])
def test_a_decoration_does_not_lose_the_answer(import_image, line, added):
    """Each of these was a 400, and the answer was gone."""
    response, _ = import_image(line)

    assert response.status_code == 200, response.text
    model = response.json()["model"]
    classes = {node["data"]["name"]: {row["name"] for row in node["data"]["attributes"]}
               for node in model["nodes"] if node["type"] == "class"}
    assert classes == {"Book": {"title", "pages"} | ({added} if added else set()), "Author": {"name"}}
    assert len(model["edges"]) == 1


@pytest.mark.parametrize("line, attribute", [
    ("private isbn : String", {"name": "isbn", "attributeType": "str", "visibility": "private"}),
    ("+ readonly isbn: string", {"name": "isbn", "attributeType": "str", "visibility": "public", "isReadOnly": True}),
])
def test_a_member_as_java_or_typescript_writes_it(import_image, line, attribute):
    response, _ = import_image(line)

    assert response.status_code == 200, response.text
    book = next(node for node in response.json()["model"]["nodes"] if node["data"]["name"] == "Book")
    row = next(row for row in book["data"]["attributes"] if row["name"] == "isbn")
    assert {key: row[key] for key in attribute} == attribute


@pytest.mark.parametrize("line, said", [
    ("+ prices: Map<str, float>", "'+ prices: Map<str, float>' is not read"),
    ("+ id UUID;; 3", "'+ id UUID;; 3' is not read"),
])
def test_a_line_that_cannot_be_read_is_a_warning(import_image, line, said):
    """It was a 400: the answer is paid for, and the user of the editor never sees it."""
    response, _ = import_image(line)

    assert response.status_code == 200, response.text
    body = response.json()
    assert {node["data"]["name"]: {row["name"] for row in node["data"]["attributes"]}
            for node in body["model"]["nodes"]} == {"Book": {"title", "pages"}, "Author": {"name"}}
    assert len(body["model"]["edges"]) == 1
    [warning] = body["warnings"]
    assert warning["code"] == "image-import"
    assert warning["message"].startswith(f"left out, line 4: {said}")


def test_an_attribute_of_an_unknown_type_is_a_text(import_image):
    """The attribute was left out with its type."""
    response, _ = import_image("+ code: UUID")

    book = next(node for node in response.json()["model"]["nodes"] if node["data"]["name"] == "Book")
    assert {row["name"]: row["attributeType"] for row in book["data"]["attributes"]}["code"] == "str"
    assert [warning["message"] for warning in response.json()["warnings"]] == [
        "the type 'UUID' of Book.code is not in the diagram, read as text (line 4)"]


def test_a_merge_that_would_lose_a_line_is_refused(import_image):
    """The line may be of the diagram the user already had, and the editor replaces that diagram."""
    existing = json.dumps(import_image("+ isbn: str")[0].json()["model"])

    merged, _ = import_image("+ isbn: str", existing_model=existing)
    refused, _ = import_image("+ isbn ~~ str", existing_model=existing)

    assert merged.status_code == 200, merged.text
    assert refused.status_code == 400
    assert "nothing of your diagram is lost" in refused.json()["detail"]


def test_an_answer_with_nothing_to_read_is_an_error(client, monkeypatch):
    body = {"choices": [{"message": {"content": "@startuml\nthis is no diagram\n@enduml"}}]}
    monkeypatch.setattr("requests.post", lambda *_args, **_options: SimpleNamespace(
        ok=True, status_code=200, headers={}, text="", json=lambda: body))
    response = client.post(
        "/besser_api/get-json-model-from-image",
        files={"image_file": ("diagram.png", b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")},
        data={"api_key": "unused"},
    )

    assert response.status_code == 400
    assert "line 2: 'this is no diagram' is not read" in response.json()["detail"]


def test_an_answer_can_be_as_long_as_for_the_command_line(import_image):
    """It was 500 tokens, and the endpoint has no option for it."""
    assert import_image("...")[1]["max_tokens"] == 8000
