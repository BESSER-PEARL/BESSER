"""``besser convert picture.png --from image``: the model's answer is data, and only --from image asks for one."""

import ast
import json

import pytest

from besser.BUML.metamodel.structural import Class
from besser.cli.loading import load_models
from besser.cli.main import main

KEY = "sk-test-0123456789abcdefghij"
ANSWER = """Here is the diagram:
```plantuml
@startuml
class Library {
    name: str
}
class Book {
    title: str
    pages: int
}
Library "1" -- "*" Book : has
@enduml
```"""


class _Response:
    def __init__(self, content, status=200, body=None):
        self.status_code, self.ok = status, status < 400
        self._body = body or {"choices": [{"message": {"content": content}}]}
        self.text, self.headers = json.dumps(self._body), {}

    def json(self):
        return self._body


@pytest.fixture
def openai(monkeypatch):
    """The HTTP boundary: what is posted, answered with ``answer``."""
    class Fake:
        answer, posts = _Response(ANSWER), []

        def __call__(self, url, headers=None, json=None, timeout=None):  # noqa: A002 (requests' own name)
            self.posts.append((url, headers, json))
            return self.answer

    fake = Fake()
    fake.posts = []
    monkeypatch.setattr("requests.post", fake)
    monkeypatch.delenv("BESSER_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    return fake


@pytest.fixture
def picture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "board.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    return "board.png"


def convert(capsys, *args):
    status = main(["convert", *args, "--json"])
    out, err = capsys.readouterr()
    assert KEY not in out + err
    return status, json.loads(out)


def test_a_picture_becomes_a_model_and_nothing_else_is_written(openai, picture, tmp_path, capsys):
    status, result = convert(capsys, picture, "--from", "image", "-o", "model.py")

    assert status == 0 and result["files"] == ["model.py"]
    assert [model["kind"] for model in result["models"]] == ["domain"]
    assert result["plantuml"].startswith("@startuml") and result["plantuml"].endswith("@enduml")
    assert "compare the model with it" in result["notes"][0]
    # image.txt and buml_model_from_image.py used to be left here.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["board.png", "model.py"]
    (_url, headers, payload), = openai.posts
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")

    assert main(["validate", "model.py"]) == 0


@pytest.mark.parametrize("suffix, media_type", [(".jpg", "jpeg"), (".jpeg", "jpeg"), (".WEBP", "webp")])
def test_a_picture_is_sent_as_what_it_is(openai, picture, tmp_path, capsys, suffix, media_type):
    (tmp_path / f"board{suffix}").write_bytes(b"x")

    assert convert(capsys, f"board{suffix}", "--from", "image", "-o", "model.json")[0] == 0
    assert openai.posts[0][2]["messages"][0]["content"][1]["image_url"]["url"].startswith(f"data:image/{media_type};")


@pytest.mark.parametrize("name", ["Screenshot 2026-12-23 at 10.00.png", "my-board.png"])
def test_a_picture_may_have_any_name(openai, tmp_path, capsys, monkeypatch, name):
    """The project is named after the file, and no model's name holds a space or a hyphen: it failed once paid."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / name).write_bytes(b"x")

    for output in ("model.py", "model.json"):
        assert convert(capsys, name, "--from", "image", "-o", output)[0] == 0
        assert main(["validate", output]) == 0
        capsys.readouterr()


def test_a_paid_answer_is_not_lost_when_the_file_cannot_be_written(openai, picture, capsys, monkeypatch):
    from besser.cli import commands

    def refused(*_args):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setitem(commands._WRITERS, ".py", (".py", refused))
    status = main(["convert", picture, "--from", "image", "-o", "model.py"])
    out, err = capsys.readouterr()

    assert status == 1 and "Permission denied" in err and "class Library" in out


def test_control_characters_of_the_answer_do_not_reach_the_terminal(openai, picture, capsys):
    openai.answer = _Response("@startuml\nclass Book\x1b]0;title\x07 {\n}\n@enduml")
    status = main(["convert", picture, "--from", "image", "-o", "model.py"])
    out, err = capsys.readouterr()

    assert status == 1 and r"\x1b]0;title\x07" in out and not {"\x1b", "\x07"} & set(out + err)


def test_a_key_no_request_can_carry_is_refused_and_not_shown(openai, picture, capsys, monkeypatch, caplog):
    """requests' message repeats the header, and with a line break in it the key was not recognised there."""
    monkeypatch.setenv("OPENAI_API_KEY", f"sk-first\n{KEY}")
    status, result = convert(capsys, picture, "--from", "image", "-o", "model.py")

    assert status == 2 and result["errors"][0].startswith("OPENAI_API_KEY is not an API key")
    assert openai.posts == [] and KEY not in caplog.text


def test_ctrl_c_while_the_model_reads_the_picture(openai, picture, capsys, monkeypatch):
    def interrupted(*_args, **_options):
        raise KeyboardInterrupt

    monkeypatch.setattr("requests.post", interrupted)
    status, result = convert(capsys, picture, "--from", "image", "-o", "model.py")

    assert (status, result["errors"]) == (1, ["stopped with Ctrl-C"])


def test_the_key_of_besser_is_sent_only_without_openai_s(openai, picture, monkeypatch, capsys):
    """BESSER_API_KEY, set for spec-driven (Anthropic by default), went to OpenAI although its own key was set."""
    monkeypatch.setenv("BESSER_API_KEY", "sk-of-besser")
    assert convert(capsys, picture, "--from", "image", "-o", "model.py")[0] == 0
    monkeypatch.delenv("OPENAI_API_KEY")
    assert convert(capsys, picture, "--from", "image", "-o", "model.py")[0] == 0

    assert [post[1]["Authorization"] for post in openai.posts] == [f"Bearer {KEY}", "Bearer sk-of-besser"]


@pytest.mark.parametrize("arguments, message", [
    (["board.png", "-o", "model.py"], "with --from image"),
    (["board.png", "board.png", "--from", "image", "-o", "model.py"], "reads one picture, got 2"),
    (["model.puml", "--from", "image", "-o", "model.py"], "--from image reads .png, .jpg, .jpeg, .webp"),
    (["gone.png", "--from", "image", "-o", "model.py"], "gone.png: no such file"),
    (["board.png", "--from", "image", "-o", "model.ttl"], "written as .py or .json"),
    (["board.png", "--from", "image", "-o", "board.png/model.py"], "board.png is a file"),
    (["board.png", "--from", "image", "-o", "model.py", "--dry-run"], "--dry-run cannot be combined"),
    (["board.png", "--from", "image", "-o", "model.py", "--class-diagram"], "from a knowledge graph"),
])
def test_what_cannot_work_is_refused_before_the_model_is_asked(openai, picture, tmp_path, capsys, arguments, message):
    status, result = convert(capsys, *arguments)

    assert status == 2 and message in result["errors"][0]
    assert openai.posts == [] and [path.name for path in tmp_path.iterdir()] == ["board.png"]


def test_without_a_key_the_error_names_the_variables(openai, picture, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", " ")
    status, result = convert(capsys, picture, "--from", "image", "-o", "model.py")

    assert status == 2 and "set OPENAI_API_KEY or BESSER_API_KEY" in result["errors"][0]
    assert openai.posts == []


def test_a_key_given_as_an_option_is_not_repeated(openai, picture, capsys):
    status = main(["convert", picture, "--from", "image", "-o", "model.py", "--api-key", KEY])
    out, err = capsys.readouterr()

    assert status == 2 and "OPENAI" not in out and KEY not in out + err and "in the environment" in err


@pytest.mark.parametrize("answer, message", [
    ("I see no diagram.", "holds no PlantUML diagram"),
    ("@startuml\nclass Book {\n title: str\n", "cut off before the end"),
    ("@startuml\nclass Book {{{\n@enduml", "line 2"),
    ("@startuml\n\n@enduml", "not a class diagram BESSER reads"),
])
def test_an_answer_that_is_no_model_fails_and_writes_nothing(openai, picture, tmp_path, capsys, answer, message):
    openai.answer = _Response(answer)
    status, result = convert(capsys, picture, "--from", "image", "-o", "model.py")

    assert status == 1 and message in result["errors"][0]
    assert str(tmp_path.parent.parent) not in result["errors"][0].replace(str(tmp_path), "")
    assert [path.name for path in tmp_path.iterdir()] == ["board.png"]


def test_a_refused_key_is_a_failure_that_does_not_show_it(openai, picture, capsys):
    openai.answer = _Response("", 401, {"error": {"message": f"Incorrect API key {KEY}"}})
    status, result = convert(capsys, picture, "--from", "image", "-o", "model.py")

    assert status == 1 and "board.png" in result["errors"][0]


@pytest.mark.parametrize("line", [
    "class Book {\n title: str\n}\nimport os; os.system('touch pwned')",
    "class Book\"); __import__('os').system('touch pwned') # {\n title: str\n}",
])
def test_code_in_the_answer_is_refused(openai, picture, tmp_path, capsys, line):
    openai.answer = _Response(f"@startuml\n{line}\n@enduml")

    assert convert(capsys, picture, "--from", "image", "-o", "model.py")[0] == 1
    assert [path.name for path in tmp_path.iterdir()] == ["board.png"]


def test_code_in_a_default_value_is_a_text_of_the_model(openai, picture, tmp_path, capsys):
    text = "\"\"\"; open('pwned', 'w')"
    openai.answer = _Response(f"@startuml\nclass Book {{\n title: str = {text}\n}}\n@enduml")

    assert convert(capsys, picture, "--from", "image", "-o", "model.py")[0] == 0
    [book] = [kind for kind in load_models("model.py").of_kind("domain")[0].model.types if isinstance(kind, Class)]
    assert [attribute.default_value for attribute in book.attributes] == [text]
    assert not (tmp_path / "pwned").exists()


def test_the_written_model_calls_only_the_metamodel(openai, picture, tmp_path, capsys):
    openai.answer = _Response("@startuml\nclass eval {\n __import__: str\n + system(os: str)\n}\n"
                              "class print {\n exec: int\n}\neval \"1\" -- \"*\" print : open\n@enduml")
    status, _result = convert(capsys, picture, "--from", "image", "-o", "model.py")

    assert status == 0
    tree = ast.parse((tmp_path / "model.py").read_text(encoding="utf-8"))
    called = {ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert called <= {"Class", "Property", "Method", "Parameter", "BinaryAssociation", "Multiplicity",
                      "DomainModel", "Project", "Metadata", "set"}


def test_image_to_buml_leaves_the_current_folder_alone(openai, picture, tmp_path):
    from besser.utilities.image_to_buml import image_to_buml

    model = image_to_buml(image_path=picture, openai_token=KEY)

    assert {cls.name for cls in model.get_classes()} == {"Library", "Book"}
    assert [path.name for path in tmp_path.iterdir()] == ["board.png"]


def test_image_to_buml_says_why_there_is_no_model(openai, picture):
    """It wrote None to a file: "write() argument must be str, not None"."""
    from besser.utilities.image_to_buml import image_to_buml

    openai.answer = _Response("no diagram here")
    with pytest.raises(ValueError, match="holds no PlantUML diagram"):
        image_to_buml(image_path=picture, openai_token=KEY)


def test_image_to_buml_keeps_what_it_can_read(openai, picture, tmp_path, capsys):
    from besser.utilities.image_to_buml import image_to_buml

    text = "@startuml\nclass Book {\n title: str\n id: UUID\n}\n@enduml"
    openai.answer = _Response(text)
    with pytest.warns(UserWarning, match="left out, line 4: the type 'UUID' of 'Book.id'"):
        model = image_to_buml(image_path=picture, openai_token=KEY)
    messages = []
    image_to_buml(image_path=picture, openai_token=KEY, messages=messages)

    assert [attribute.name for attribute in model.get_class_by_name("Book").attributes] == ["title"]
    assert len(messages) == 1
    # A file of the user's own is read whole or not at all.
    (tmp_path / "book.puml").write_text(text, encoding="utf-8")
    assert convert(capsys, "book.puml", "-o", "model.py")[0] == 2 and not (tmp_path / "model.py").exists()
