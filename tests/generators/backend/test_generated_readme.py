"""The generated backend has a README, and what it says to type works."""
import json
import logging
import os
import re
import shlex
from pathlib import Path

import pytest

from besser.BUML.metamodel.structural import (
    BinaryAssociation, Class, Constraint, DateType, DomainModel, Enumeration, EnumerationLiteral, Generalization,
    IntegerType, Multiplicity, Property, StringType,
)
from besser.generators.backend import BackendGenerator
from besser.generators.backend.api_generator import PROVIDER_VARIABLES, PROVIDERS_TABLES
from besser.generators.backend.api_tests import _Planner
from besser.generators.regeneration import preview_output
from tests.generators.backend.generated_app import booted

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

URL = "http://localhost:8000"
REPO_ROOT = Path(__file__).resolve().parents[3]


def _class(name, /, **attributes):
    return Class(name=name, attributes={Property(name=key, type=kind) for key, kind in attributes.items()})


def _requires(source, target):
    """Each ``source`` needs one ``target``."""
    return BinaryAssociation(name=f"{source.name}_{target.name}", ends={
        Property(name=f"{source.name.lower()}s", type=source, multiplicity=Multiplicity(0, "*")),
        Property(name=target.name.lower(), type=target, multiplicity=Multiplicity(1, 1))})


def _library(**more):
    return DomainModel(name="Library", types={_class("Book", title=StringType, pages=IntegerType, **more)})


def _first_class_needs_another():
    book, writer = _class("Book", title=StringType), _class("Writer", name=StringType)
    return DomainModel(name="Library", types={book, writer}, associations={_requires(book, writer)})


def _rules_enumeration_and_date():
    level = Enumeration(name="Level", literals={EnumerationLiteral("GOLD"), EnumerationLiteral("SILVER")})
    member = _class("Member", age=IntegerType, code=StringType, joined=DateType, level=level)
    return DomainModel(name="Club", types={member, level}, constraints={
        Constraint(name="adult", context=member, language="OCL", expression="context Member inv: self.age >= 18"),
        Constraint(name="code_format", context=member, language="OCL",
                   expression="context Member inv: self.code.matches('[A-Z]{3}-[0-9]{4}')")})


def _accented_class():
    return DomainModel(name="Ecole", types={_class("Élève", prénom=StringType)})


def _own_id_below_an_abstract_parent(kind):
    person = Class(name="Person", attributes={Property(name="name", type=StringType)}, is_abstract=True)
    member = Class(name="Member", attributes={Property(name="code", type=kind, is_id=True)})
    return DomainModel(name="Club", types={person, member, _class("Zone", label=StringType)},
                       generalizations={Generalization(general=person, specific=member)})


def _int_id_below_an_abstract_parent():
    return _own_id_below_an_abstract_parent(IntegerType)


def _text_id_below_an_abstract_parent():
    return _own_id_below_an_abstract_parent(StringType)


def _generate(folder, model, **options):
    BackendGenerator(model, output_dir=str(folder), **options).generate()
    return (folder / "README.md").read_text(encoding="utf-8")


def _command_blocks(readme, language="bash"):
    return [block.splitlines() for block in re.findall(rf"^```{language}\n(.*?)^```", readme, re.S | re.M)]


def _curl(client, command):
    """What ``command`` gets from the API: the method, the body and the headers as a shell passes them to curl."""
    program, *words = shlex.split(command)
    assert program == "curl"
    method, address, headers, body = "GET", None, {}, None
    while words:
        word = words.pop(0)
        if word == "-X":
            method = words.pop(0)
        elif word == "-H":
            headers.update([words.pop(0).split(": ")])
        elif word == "-d":
            body = words.pop(0)
        else:
            address = word
    assert address.startswith(URL + "/")
    answer = client.request(method, address[len(URL):], content=body, headers=headers)
    assert answer.status_code == 200, answer.text
    return answer.json()


@pytest.mark.parametrize("nested_creations", [False, True])
@pytest.mark.parametrize("model", [
    _library, _first_class_needs_another, _rules_enumeration_and_date, _accented_class,
    _int_id_below_an_abstract_parent, _text_id_below_an_abstract_parent])
def test_its_commands_create_a_record_and_read_it_back(tmp_path, model, nested_creations):
    readme = _generate(tmp_path, model(), nested_creations=nested_creations, tests=True)
    create, read = _command_blocks(readme)[1]

    with booted(tmp_path) as (client, _):
        assert _curl(client, read) == []
        created = _curl(client, create)
        records = _curl(client, read)

    assert len(records) == 1
    assert created.get("id", next(iter(created.values()))) is not None
    # The docs page lists the route under the name the README gives.
    route = re.search(r"open `POST (.*?)` in the docs", readme).group(1)
    contract = json.loads((tmp_path / "api_contract.json").read_text(encoding="utf-8"))
    assert ("POST", route) in {(entry["method"], entry["path"]) for entry in contract["routes"]}


def test_every_shell_passes_the_record_on_as_it_is(tmp_path):
    title = "Joe's $HOME `id` %PATH% !! a&b|c<d>e^f"
    book = _class("Book", title=StringType)
    rule = Constraint(name="title", context=book, language="OCL", expression=f'context Book inv: self.title = "{title}"')
    readme = _generate(tmp_path, DomainModel(name="Library", types={book}, constraints={rule}), tests=True)
    create, read = _command_blocks(readme)[1]
    with booted(tmp_path) as (client, _):
        _curl(client, create)
        assert [record["title"] for record in _curl(client, read)] == [title]

    # One line for bash, zsh and a Windows command prompt, which knows no single quotes and acts on these characters.
    assert not set(create) & set("'$`%!&|<>^")
    # PowerShell reads \" differently, and in Windows its curl is another program.
    post, get = _command_blocks(readme, "powershell")[0]
    start, body = post.split(" -Body ")
    assert start == f'Invoke-RestMethod -Method Post -Uri {URL}/book/ -ContentType "application/json"'
    assert not set(body[1:-1]) & set("'$`%!&|<>^") and json.loads(body.strip("'")) == {"title": title}
    assert get == f"Invoke-RestMethod -Uri {URL}/book/"


def test_the_record_to_paste_in_the_browser_reads_as_it_is(tmp_path, monkeypatch):
    """No shell reads that one."""
    values = {"title": "Zoë's `c@d.com` & \"co\" \\ \n"}
    monkeypatch.setattr(_Planner, "values", lambda *_: values)
    [[pasted]] = _command_blocks(_generate(tmp_path, _library()), "json")
    assert pasted == r'''{"title": "Zoë's `c@d.com` & \"co\" \\ \n"}'''
    assert json.loads(pasted) == values


def test_a_quote_and_a_backslash_in_the_record_are_json_escapes(tmp_path, monkeypatch):
    title = 'a "b" \\ c\\'
    monkeypatch.setattr(_Planner, "values", lambda *_: {"title": title})
    create = _command_blocks(_generate(tmp_path, _library()))[1][0]
    assert r"a \u0022b\u0022 \u005c c\u005c" in create
    assert json.loads(shlex.split(create)[-1]) == {"title": title}


def test_its_command_for_another_port_starts_the_same_app(tmp_path, monkeypatch):
    """The same words in every shell: no variable to set, which each does in its own way."""
    uvicorn_cli = pytest.importorskip("uvicorn.main")
    readme = _generate(tmp_path, _library())
    command = re.search(r"\*\*Port\*\*: .*?`(python .*?)`", readme).group(1).split()
    assert command[:3] == ["python", "-m", "uvicorn"]

    started = {}
    monkeypatch.setattr(uvicorn_cli, "run", lambda app, **options: started.update(options, app=app))
    uvicorn_cli.main(command[3:], standalone_mode=False)
    assert (started["app"], started["port"]) == ("main_api:app", 8080)
    # As reachable as with `python main_api.py`.
    assert f'uvicorn.run(app, host="{started["host"]}"' in (tmp_path / "main_api.py").read_text(encoding="utf-8")


def test_its_install_and_start_commands_name_files_that_are_there(tmp_path):
    readme = _generate(tmp_path, _library())
    assert _command_blocks(readme)[0] == [
        "python3 -m venv .venv", "source .venv/bin/activate", "pip install -r requirements.txt", "python main_api.py"]
    # Without activating: PowerShell runs no activation script unless its execution policy was changed.
    assert _command_blocks(readme, "bat") == [[
        "py -m venv .venv", r".venv\Scripts\python -m pip install -r requirements.txt",
        r".venv\Scripts\python main_api.py"]]
    for file in ("requirements.txt", "main_api.py", "API.md"):
        assert (tmp_path / file).is_file()
        assert file in readme


def test_it_names_the_api_its_address_and_its_data_file(tmp_path):
    readme = _generate(tmp_path, _library(), port=9100, tests=True)
    assert readme.startswith("# Library API\n")
    assert "http://localhost:9100/docs" in readme and "8000" not in readme

    # The same three facts, from the app itself.
    with booted(tmp_path) as (client, _):
        assert client.get("/openapi.json").json()["info"]["title"] == "Library API"
    assert "9100" in (tmp_path / "main_api.py").read_text(encoding="utf-8")
    folder = re.search(r"a SQLite file in the folder `(.*?)`", readme).group(1)
    assert f"sqlite:///./{folder}/" in (tmp_path / "database.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("name, title", [("My_Shop", "My Shop API"), ("Class_Diagram", "Generated app API")])
def test_its_heading_is_the_title_of_the_docs(tmp_path, name, title):
    model = _library()
    model.name = name
    readme = _generate(tmp_path, model, tests=True)
    with booted(tmp_path) as (client, _):
        assert client.get("/openapi.json").json()["info"]["title"] == title
    assert readme.startswith(f"# {title}\n")
    assert (tmp_path / "API.md").read_text(encoding="utf-8").startswith(f"# {title}\n")


def test_a_name_with_markup_characters_reads_as_it_is(tmp_path):
    readme = _generate(tmp_path / "title", _library(), api_title="# My `draft` *API* for _a_ [x](y) <b>")
    heading = "# \\# My \\`draft\\` \\*API\\* for \\_a\\_ \\[x\\](y) \\<b\\>\n"
    assert readme.startswith(heading)
    assert (tmp_path / "title" / "API.md").read_text(encoding="utf-8").startswith(heading)

    # The model's name, which the data file is called after, breaks nothing else.
    plain, named = _library(), _library()
    named.name = "a`b#c?d"
    texts = [_generate(tmp_path / str(n), model).split("\n", 1)[1] for n, model in enumerate((plain, named))]
    assert texts[0] == texts[1]


@pytest.mark.parametrize("providers", [("google",), ("microsoft",), ("google", "microsoft")])
def test_it_says_how_people_sign_in_with_a_provider(tmp_path, providers):
    """``sign_in_providers.py`` and its log send the reader here."""
    assert "Sign in with" not in _generate(tmp_path / "without", _library(), accounts=True)
    readme = _generate(tmp_path / "with", _library(), accounts=True, sign_in_providers=providers, port=9100)
    code = (tmp_path / "with" / "sign_in_providers.py").read_text(encoding="utf-8")
    for name in ("google", "microsoft"):
        for variable in PROVIDER_VARIABLES[name]:
            assert (f"`{variable}`" in readme) is (variable in code) is (name in providers), variable
        assert (f"`http://localhost:9100/auth/providers/{name}/callback`" in readme) is (name in providers)
    assert ('"name": "xms_edov"' in readme) is ("microsoft" in providers)
    assert "/auth/accounts/by-email" in readme and "Manage accounts" not in readme and "start.py" not in readme
    assert all(f"`{table}`" in readme for table in PROVIDERS_TABLES)
    assert "\n\n\n" not in readme and "8000" not in readme


def test_it_mentions_the_tests_only_when_there_are_some(tmp_path):
    assert "python -m pytest" not in _generate(tmp_path / "without", _library())
    assert "python -m pytest" in _generate(tmp_path / "with", _library(), tests=True)


def test_it_promises_no_record_it_cannot_create(tmp_path):
    readme = _generate(tmp_path / "read_only", _library(), http_methods=["GET"])
    assert "curl" not in readme
    assert "python main_api.py" in readme


def test_two_classes_that_need_each_other_have_an_example_that_works(tmp_path):
    hen, egg = _class("Hen", name=StringType), _class("Egg", size=IntegerType)
    first = DomainModel(name="Farm", types={hen, egg}, associations={_requires(hen, egg), _requires(egg, hen)})
    readme = _generate(tmp_path / "circle", first, tests=True)
    path, body = re.search(r'curl -X POST http://localhost:8000(\S+) .* -d "(.*)"', readme).groups()
    with booted(tmp_path / "circle") as (client, _):
        assert client.post(path, json=json.loads(body.replace('\\"', '"'))).status_code == 200


def test_your_own_readme_is_kept(tmp_path, caplog):
    readme = tmp_path / "README.md"
    readme.write_text("# Ours\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert _generate(tmp_path, _library()) == "# Ours\n"
    assert "README.md was not written by BESSER and is kept as it is" in caplog.text


@pytest.mark.parametrize("name", ["README.rst", "readme.md", "Readme.txt", "README", "README.html", "README.pdf",
                                  "README.a_format_nobody_thought_of"])
def test_your_own_readme_in_another_case_or_format_stays_the_only_one(tmp_path, caplog, name):
    pytest.importorskip("pygit2")
    (tmp_path / name).write_text(OURS, encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        BackendGenerator(_library(), output_dir=str(tmp_path)).generate()
        _regenerate(tmp_path, _library(), adopt=True)
        _regenerate(tmp_path, _library(isbn=StringType))
    assert [path.name for path in tmp_path.iterdir() if path.name.lower().startswith("readme")] == [name]
    assert (tmp_path / name).read_text(encoding="utf-8") == OURS
    assert caplog.text.count(f"{name} was not written by BESSER and is kept as it is") == 3


@pytest.mark.parametrize("name", ["README.fr.md", "README.bak", "README.OLD", "README.orig", "README.tmp",
                                  "README.swp", "README.md~", "README~", "README.md.orig"])
def test_a_readme_folder_translation_or_backup_is_no_readme(tmp_path, name):
    (tmp_path / "readme").mkdir()
    (tmp_path / name).write_text(OURS, encoding="utf-8")
    assert "# Library API" in _generate(tmp_path, _library())
    assert (tmp_path / name).read_text(encoding="utf-8") == OURS


def test_bessers_readme_is_updated_under_the_case_you_gave_its_name(tmp_path, caplog):
    """Also on a disk that tells README.md from readme.md: there is no second one, and it is not taken for yours."""
    pytest.importorskip("pygit2")

    def readmes():
        return {path.name: path.read_text(encoding="utf-8") for path in tmp_path.iterdir()
                if path.name.lower() == "readme.md"}

    _regenerate(tmp_path, _shelf("Book"))
    (tmp_path / "README.md").rename(tmp_path / "readme.md")
    with caplog.at_level(logging.WARNING):
        for name in ("Atlas", "Chart"):  # the record has the old name first, then the new one
            report = _regenerate(tmp_path, _shelf(name))
            assert "readme.md" in report.written
            assert (report.kept_as_yours, report.not_restored, report.kept_removed_from_model) == ([], [], [])
            assert list(readmes()) == ["readme.md"] and f"{URL}/{name.lower()}/" in readmes()["readme.md"]
        assert preview_output(BackendGenerator(_shelf("Chart"), output_dir=str(tmp_path)))["readme.md"] == "unchanged"
        BackendGenerator(_shelf("Diary"), output_dir=str(tmp_path)).generate()
    assert list(readmes()) == ["readme.md"] and f"{URL}/diary/" in readmes()["readme.md"]
    assert "not written by BESSER" not in caplog.text

    (tmp_path / "readme.md").write_text(OURS, encoding="utf-8")
    assert _regenerate(tmp_path, _shelf("Atlas")).kept_as_yours == ["readme.md"]
    assert readmes() == {"readme.md": OURS}


def test_besser_updates_its_readme_beside_one_of_yours(tmp_path):
    _generate(tmp_path, _library())
    (tmp_path / "README.rst").write_text(OURS, encoding="utf-8")
    assert "http://localhost:9100" in _generate(tmp_path, _library(), port=9100)


def test_generating_again_updates_its_own_readme(tmp_path):
    _generate(tmp_path, _library())
    assert "http://localhost:9100" in _generate(tmp_path, _library(), port=9100)


def test_what_it_says_about_a_model_change_is_true(tmp_path):
    pytest.importorskip("pygit2")
    readme, schemas, extensions = (tmp_path / name for name in ("README.md", "pydantic_classes.py", "extensions.py"))

    def add(path, line):
        path.write_text(f"{line}\n" + path.read_text(encoding="utf-8"), encoding="utf-8")

    text = " ".join(_generate(tmp_path, _library()).split())  # as the quickstart does: no record to merge from
    extensions.write_text("# mine\n", encoding="utf-8")

    # The steps are in the guide: adopt the folder with the old model, then regenerate with the new one.
    page, section = re.search(r"can merge those edits instead: follow \[these steps\]\(\S+/(\w+)\.html#([\w-]+)\)\.",
                              text).groups()
    guide = (REPO_ROOT / f"docs/source/generators/{page}.rst").read_text(encoding="utf-8")
    steps = guide.split(f"\n{section.replace('-', ' ').capitalize()}\n---", 1)[1].split("\n---", 1)[0]
    assert steps.index(".regenerate(adopt=True)") < steps.index(".regenerate()")
    add(schemas, "# edited")
    assert _regenerate(tmp_path, _library(), adopt=True).differs_from_model == ["pydantic_classes.py"]
    assert not _regenerate(tmp_path, _library(isbn=StringType)).conflicted
    merged = schemas.read_text(encoding="utf-8")
    assert merged.startswith("# edited\n") and "isbn: str" in merged

    assert "generate the backend again. This replaces the generated files, with any edits you made in them" in text
    _generate(tmp_path, _library())
    assert "# edited" not in schemas.read_text(encoding="utf-8")

    assert "delete the comment on its last line" in text
    add(readme, "Ours.")
    kept = readme.read_text(encoding="utf-8").rstrip().rsplit("\n", 1)[0]
    readme.write_text(kept, encoding="utf-8")
    assert _generate(tmp_path, _shelf("Atlas")) == kept

    assert "BESSER never changes that file" in text
    assert extensions.read_text(encoding="utf-8") == "# mine\n"


def test_what_it_says_about_the_old_data_is_true(tmp_path):
    if not os.environ.get("CI"):
        pytest.importorskip("alembic")
    readme = _generate(tmp_path, _library(), tests=True)
    text = " ".join(readme.split())
    assert "It changes the data to the new model, after a copy of the file, and keeps the records" in text
    with booted(tmp_path) as (client, _):
        _curl(client, _command_blocks(readme)[1][0])
    database = tmp_path / "boot_gate.db"
    before = database.read_bytes()

    assert "where it cannot know what to do, it says so and changes nothing" in text
    _generate(tmp_path, _library(isbn=StringType), tests=True)
    with pytest.raises(SystemExit, match="Book.isbn is new and required, and 1 record has no value for it"):
        with booted(tmp_path):
            pass
    assert database.read_bytes() == before

    model = _library(isbn=StringType)
    [isbn] = [attribute for attribute in model.get_class_by_name("Book").attributes if attribute.name == "isbn"]
    isbn.is_optional = True
    read = _command_blocks(_generate(tmp_path, model, tests=True))[1][1]
    with booted(tmp_path) as (client, _):
        [book] = _curl(client, read)
        assert book["isbn"] is None
    assert (tmp_path / "boot_gate.backup-1.db").read_bytes()


OURS = "# Ours\n\nPrint labels with F8.\n"


def _shelf(*names):
    """The library with one class per name: another README for another first class."""
    return DomainModel(name="Library", types={_class(name, title=StringType) for name in names})


def _regenerate(folder, model, **options):
    return BackendGenerator(model, output_dir=str(folder)).regenerate(**options)


def _recorded_before_there_was_a_readme(folder):
    """A project whose record has no README, as a BESSER without one left it."""
    _regenerate(folder, _shelf("Book"))
    (folder / "README.md").unlink()
    record = folder / ".besser_generated.json"
    content = json.loads(record.read_text(encoding="utf-8"))
    del content["files"]["README.md"]
    record.write_text(json.dumps(content), encoding="utf-8")


def _recorded_with_its_readme(folder):
    _regenerate(folder, _shelf("Book"))
    assert "curl" in (folder / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("project", [_recorded_before_there_was_a_readme, _recorded_with_its_readme, None],
                         ids=["recorded without a README", "README replaced", "folder with only a README"])
def test_regenerating_keeps_your_own_readme(tmp_path, caplog, project):
    pytest.importorskip("pygit2")
    if project:
        project(tmp_path)
    readme = tmp_path / "README.md"
    readme.write_text(OURS, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        for names in (("Atlas", "Book"), ("Book",), ("Atlas", "Book", "Chart")):  # a pending conflict would refuse
            report = _regenerate(tmp_path, _shelf(*names))
            assert not report.conflicted
            assert readme.read_text(encoding="utf-8") == OURS
    assert "README.md was not written by BESSER and is kept as it is" in caplog.text
    assert "Chart" in (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")

    assert _generate(tmp_path, _shelf("Atlas")) == OURS


def test_regenerating_merges_into_the_readme_besser_wrote(tmp_path):
    pytest.importorskip("pygit2")
    _regenerate(tmp_path, _shelf("Book"))
    readme = tmp_path / "README.md"
    title, rest = readme.read_text(encoding="utf-8").split("\n", 1)
    readme.write_text(f"{title} of the reading room\n{rest}", encoding="utf-8")

    assert not _regenerate(tmp_path, _shelf("Atlas", "Book")).conflicted
    text = readme.read_text(encoding="utf-8")
    assert text.startswith(f"{title} of the reading room\n") and f"{URL}/atlas/" in text


def test_a_readme_that_became_yours_is_reported_as_yours_once(tmp_path):
    """The model still has a README: it is kept for what you did to it, not for a change of the model."""
    _regenerate(tmp_path, _shelf("Book"))
    with (tmp_path / "README.md").open("a", encoding="utf-8") as readme:
        readme.write(OURS)
    yours = (tmp_path / "README.md").read_bytes()

    for model in (_shelf("Book"), _shelf("Atlas", "Book")):
        report = _regenerate(tmp_path, model)
        assert report.kept_removed_from_model == []
        assert report.kept_as_yours == (["README.md"] if len(model.get_classes()) == 1 else [])
        assert (tmp_path / "README.md").read_bytes() == yours


@pytest.mark.parametrize("below", ["\nPrint labels with F8.\n", "\n>>>>>>> generated\n"])
def test_text_below_the_last_line_makes_the_readme_yours(tmp_path, below):
    """A README in which BESSER's line is not the last one holds text of yours, a merge conflict's included."""
    yours = _generate(tmp_path, _library()) + below
    (tmp_path / "README.md").write_text(yours, encoding="utf-8")
    assert _generate(tmp_path, _shelf("Atlas")) == yours


def _web_app(model, folder, **options):
    from besser.BUML.metamodel.gui import GUIModel, Module, Screen, Text
    from besser.generators.web_app import WebAppGenerator

    screen = Screen(name="Home", description="", view_elements={Text(name="hello", content="Hello")})
    gui = GUIModel(name="LibraryGUI", package="", versionCode="1", versionName="1.0", description="",
                   modules={Module(name="M", screens={screen})})
    return WebAppGenerator(model=model, gui_model=gui, output_dir=str(folder), **options)


def test_only_a_backend_on_its_own_has_a_readme(tmp_path):
    """A web app says at its root how to run both parts; a README.md in its ``backend`` is the user's."""
    readme = tmp_path / "backend" / "README.md"
    _web_app(_library(), tmp_path).generate()
    assert not readme.exists()
    assert "python main_api.py" in (tmp_path / "README.md").read_text(encoding="utf-8")

    readme.write_text(OURS, encoding="utf-8")
    _web_app(_shelf("Atlas"), tmp_path).generate()
    assert readme.read_text(encoding="utf-8") == OURS


def test_regenerating_a_web_app_leaves_a_backend_readme_alone(tmp_path):
    pytest.importorskip("pygit2")
    readme = tmp_path / "backend" / "README.md"
    assert not _web_app(_shelf("Book"), tmp_path).regenerate().conflicted
    readme.write_text(OURS, encoding="utf-8")
    for names in (("Atlas", "Book"), ("Book",)):
        assert not _web_app(_shelf(*names), tmp_path).regenerate().conflicted
        assert readme.read_text(encoding="utf-8") == OURS


def test_an_agent_run_has_one_readme_at_its_root(tmp_path):
    from besser.spec_driven_agent.agent.tool_executor import ToolExecutor
    from besser.spec_driven_agent.repair.scaffold_repair import ensure_run_instructions

    result = ToolExecutor(str(tmp_path), domain_model=_library()).execute_typed("generate_fastapi_backend", {})
    assert result.status == "ok", result.payload
    assert ensure_run_instructions(str(tmp_path), app_name="Reading") == ["README.md"]
    assert [path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("README.md")] == ["README.md"]
