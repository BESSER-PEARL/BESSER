"""``/get-json-model-from-image`` reads the answer of the language model, which the user paid for."""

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

    def post(line):
        def openai(_url, json=None, **_options):
            asked.update(json)
            body = {"choices": [{"message": {"content": DIAGRAM.format(line=line)}}]}
            return SimpleNamespace(ok=True, status_code=200, headers={}, text="", json=lambda: body)

        monkeypatch.setattr("requests.post", openai)
        return client.post(
            "/besser_api/get-json-model-from-image",
            files={"image_file": ("diagram.png", b"\x89PNG\r\n\x1a\n" + b"\0" * 16, "image/png")},
            data={"api_key": "unused"},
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


def test_a_type_that_cannot_be_read_is_an_error_with_its_line(import_image):
    response, _ = import_image("+ prices: Map<str, float>")

    assert response.status_code == 400
    assert "line 4" in response.json()["detail"]


def test_an_answer_can_be_as_long_as_for_the_command_line(import_image):
    """It was 500 tokens, and the endpoint has no option for it."""
    assert import_image("...")[1]["max_tokens"] == 8000
