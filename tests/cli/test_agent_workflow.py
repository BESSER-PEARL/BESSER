"""BESSER's defaults for coding agents: terse output off a terminal, the agent files, init, guide and apply."""

import importlib.util
import json
import os
import re
import sys
import textwrap
import time
import tomllib
from pathlib import Path

import pytest

from besser.cli.agent_files import GUI_GUIDE, GUIDE, guide_text
from besser.generators.regeneration import RECORD_FILENAME

needs_pygit2 = pytest.mark.skipif(importlib.util.find_spec("pygit2") is None,
                                  reason='regenerate merges with pygit2: pip install "besser[regen]"')

# What 'apply' runs: a test command that passes, or fails after printing a line, without a shell.
_PYTHON = Path(sys.executable).as_posix()  # a backslash is an escape in TOML
PASSING_TEST = f'test = "{_PYTHON} -c \\"print(\'3 passed\')\\""\n'
FAILING_TEST = f'test = "{_PYTHON} -c \\"print(\'1 failed\'); raise SystemExit(3)\\""\n'


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def _config(write, test: str = "") -> None:
    write("besser.toml", f'model = "library.py"\n{test}\n[output.api]\ngenerator = "backend"\ndir = "api"\n')


# ── terse output ────────────────────────────────────────────────────────────


def test_a_command_that_writes_files_prints_one_line_off_a_terminal(besser, model):
    run = besser("generate", "backend", model, "-o", "api", output=None)

    assert run.returncode == 0
    assert run.stdout == "Generated 13 files in api with the 'backend' generator.\n"
    assert run.stderr == ""  # no note about the record, nothing the generator printed


def test_a_failure_keeps_its_report_off_a_terminal(besser, write):
    write("broken.py", "from besser.BUML.metamodel.structural import DomainModel\nm = DomainModel(name='')\n")
    run = besser("validate", "broken.py", output=None)

    assert run.returncode == 2 and "broken.py" in run.stderr


def test_a_command_run_for_its_output_prints_all_of_it(besser, model):
    run = besser("info", model, output=None)

    assert "class Book: title:str, pages:int" in run.stdout


def test_besser_output_full_prints_the_report_and_an_unknown_value_is_a_usage_error(besser, model):
    full = besser("generate", "backend", model, "-o", "api", output="full")
    unknown = besser("generators", output="loud")

    assert "  api/main_api.py" in full.stdout and "note: " in full.stderr
    assert unknown.returncode == 2
    assert unknown.stderr.startswith("error: BESSER_OUTPUT must be 'full' or 'terse', not 'loud'")


def test_json_is_complete_off_a_terminal(besser, model):
    result = besser("generate", "backend", model, "-o", "api", "--json", output=None).json

    assert "api/main_api.py" in result["files"] and result["notes"]


# ── new, init and the agent files ───────────────────────────────────────────


def test_new_writes_the_guide_and_the_ignore_rules_beside_the_model_of_a_project(besser, write, tmp_path):
    _config(write)
    run = besser("new", "model.py", output=None)

    assert run.stdout == ("Wrote a starter domain model to model.py, and the agent guide: AGENTS.md, CLAUDE.md, "
                          ".ignore.\n")
    # The guide of this project: what 'besser guide' prints in it.
    assert besser("guide", output=None).stdout in (tmp_path / "AGENTS.md").read_text()
    assert (tmp_path / "CLAUDE.md").read_text() == "@AGENTS.md\n"
    assert "**/.besser_generated.json" in (tmp_path / ".ignore").read_text()


def test_new_without_agent_files_writes_only_the_model(besser, write, tmp_path):
    _config(write)
    run = besser("new", "model.py", "--no-agent-files", "--json")

    assert run.json["files"] == ["model.py"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["besser.toml", "model.py"]


def test_new_outside_a_project_writes_no_guide_for_commands_that_would_fail(besser, tmp_path):
    run = besser("new", "crm.py", "--json")
    edit = besser("model", "add-class", "Invoice", "number:str")

    assert run.returncode == 0 and run.json["files"] == ["crm.py"]
    assert run.json["notes"] == ["no agent guide: . has no besser.toml for it to describe ('besser init' sets one up)"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["crm.py"]
    assert edit.returncode == 2
    assert edit.stderr == "error: model.py: no such file; name the model file with -f FILE\n"


@pytest.mark.parametrize("kind", ["state_machine", "feature"])
def test_init_of_a_kind_without_a_build_writes_no_guide_about_apply(besser, kind, tmp_path):
    run = besser("init", "--kind", kind, "--json")

    assert run.returncode == 0 and run.json["files"] == ["model.py"]
    assert not (tmp_path / "AGENTS.md").exists() and not (tmp_path / "besser.toml").exists()
    # Not "('besser init' sets one up)": that is the command that just ran.
    assert run.json["notes"][-1] == "no agent guide: . has no besser.toml for it to describe"


def test_what_people_wrote_in_the_agent_files_is_kept(besser, write, tmp_path):
    _config(write)
    write("AGENTS.md", "# Shop\n\nRun the shop with make.\n")
    write("CLAUDE.md", "Be brief.\n")
    write(".ignore", "dist/\n")
    besser("new", "model.py")
    again = besser("new", "other.py", "--json")

    agents = (tmp_path / "AGENTS.md").read_text()
    assert agents.startswith("# Shop\n\nRun the shop with make.\n\n<!-- besser-guide:begin -->")
    assert agents.count("besser-guide:begin") == 1
    assert (tmp_path / "CLAUDE.md").read_text() == "Be brief.\n\n@AGENTS.md\n"
    assert (tmp_path / ".ignore").read_text().startswith("dist/\n\n# besser:begin\n")
    assert again.json["files"] == ["other.py"]  # the guide was up to date


@pytest.mark.parametrize("command", ["init", "apply"])
def test_a_block_without_its_end_marker_is_left_alone_with_a_warning(command, besser, tmp_path):
    """Before: a second block was appended, and the next build replaced all from the open marker to its end,
    the user's rules in between included."""
    besser("init")
    agents, ignore = tmp_path / "AGENTS.md", tmp_path / ".ignore"
    agents.write_text(agents.read_text().replace("<!-- besser-guide:end -->\n", "\n# Team\nNever deploy on Friday.\n"))
    ignore.write_text(ignore.read_text().replace("# besser:end\n", "/mine/\n"))
    before = agents.read_text(), ignore.read_text()

    first, second = besser(command, output=None), besser(command, output=None)

    assert (agents.read_text(), ignore.read_text()) == before
    for run in (first, second):
        assert run.returncode == 0
        assert ("AGENTS.md was not updated: its '<!-- besser-guide:begin -->' has no '<!-- besser-guide:end -->' "
                "after it; put that line back where BESSER's block ends") in run.stderr
        assert ".ignore was not updated: its '# besser:begin' has no '# besser:end' after it" in run.stderr


def test_an_open_marker_before_a_whole_block_does_not_take_the_text_between(besser, tmp_path):
    """What an earlier version left of a file whose end marker was missing."""
    besser("init")
    agents = tmp_path / "AGENTS.md"
    whole = agents.read_text()
    kept = "<!-- besser-guide:begin -->\nold guide\n\nNever deploy on Friday.\n\n"
    agents.write_text(kept + whole.replace("## BESSER", "## Old BESSER"))

    assert besser("init").returncode == 0
    assert agents.read_text() == kept + whole


def test_the_agent_files_keep_their_line_endings(besser, write, tmp_path):
    files = {name: f"# {name}\r\nmine\r\n".encode() for name in ("AGENTS.md", "CLAUDE.md", ".ignore")}
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)

    besser("init")
    written = {name: (tmp_path / name).read_bytes() for name in files}
    again = besser("init", "--json")

    for name, content in files.items():
        assert written[name].startswith(content) and len(written[name]) > len(content)
        assert written[name].count(b"\n") == written[name].count(b"\r\n"), name
    assert again.json["files"] == []
    assert {name: (tmp_path / name).read_bytes() for name in files} == written


def test_init_sets_up_a_project_that_apply_builds(besser, tmp_path):
    pytest.importorskip("fastapi")  # without it 'init' says how to run the tests it writes, and runs none
    run = besser("init", "shop", output=None)
    applied = besser("apply", "-c", "shop/besser.toml", output=None)

    assert run.returncode == 0
    assert run.stdout == ("Set up shop: wrote shop/model.py, shop/besser.toml, shop/conftest.py, shop/AGENTS.md, "
                          "shop/CLAUDE.md, shop/.ignore.\n")
    assert (tmp_path / "shop" / ".ignore").read_text() == (
        "# besser:begin\n# Generated by BESSER (besser.toml): a black box, see AGENTS.md.\n"
        "/backend/*\n!/backend/extensions.py\n**/.besser_generated.json\n# besser:end\n")
    assert applied.returncode == 0
    # The generated API tests run (tests/cli/test_api_tests.py has the rest of that story).
    assert re.fullmatch(r"OK: 1 output, 0 failed: \[backend\] Generated 17 files in shop/backend with the "
                        r"'backend' generator; tests: 4 passed(, \d+ warnings?)? in [\d.]+s\n", applied.stdout), applied.stdout
    assert (tmp_path / "shop" / "backend" / "main_api.py").is_file()


@pytest.mark.parametrize("kind, generator, extra", [("domain", "backend", "none"), ("gui", "web_app", "auto")])
def test_init_turns_on_uniform_responses(besser, tmp_path, kind, generator, extra):
    assert besser("init", "--kind", kind).returncode == 0

    config = re.sub(r', docker_name = "[a-z0-9-]+"', "", (tmp_path / "besser.toml").read_text())
    assert config.endswith(f'[output.{generator}]\ngenerator = "{generator}"\ndir = "{generator}"\n'
                           f'options = {{ tests = true, uniform_responses = true, extra_routes = "{extra}" }}\n')


# A class of the starter model without a to-many end answers POST and PUT like GET, in the new project.
UNIFORM_ANSWERS_TEST = """\
def test_answers(client):
    deal = client.post("/deal/", json={"amount": 2}).json()
    assert deal == {"deal": {"id": deal["deal"]["id"], "amount": 2.0}}
    deal_id = deal["deal"]["id"]
    assert client.put(f"/deal/{deal_id}/", json={"amount": 3}).json() == client.get(f"/deal/{deal_id}/").json()
    library = client.post("/library/", json={"name": "City", "address": "Main St"}).json()
    assert set(library) == {"library", "books_ids"}
"""


def test_apply_on_a_new_project_builds_a_backend_whose_post_answers_like_get(besser, write, tmp_path):
    pytest.importorskip("fastapi.testclient")
    besser("init")
    assert besser("model", "add-class", "Deal", "amount:float").returncode == 0
    config = (tmp_path / "besser.toml").read_text()
    write("besser.toml", config.replace('test = "python -m pytest -q"',
                                        f'test = "{sys.executable} -m pytest -q -p no:cacheprovider"'))
    # The project's conftest.py, written by init, gives this test the generated `client` fixture.
    write("tests/test_answers.py", UNIFORM_ANSWERS_TEST)

    run = besser("apply", output=None)

    assert run.returncode == 0, run.stdout + run.stderr
    # The generated test of each class (Library, Book, Author, Deal) and the one written here.
    assert "tests: 6 passed" in run.stdout


def test_init_keeps_a_model_and_a_configuration_that_exist(besser, write, tmp_path):
    write("model.py", "mine = 1\n")
    run = besser("init", "--json")

    assert run.json["files"] == ["besser.toml", "conftest.py", "AGENTS.md", "CLAUDE.md", ".ignore"]
    assert run.json["notes"] == ["kept model.py: it exists"]
    assert (tmp_path / "model.py").read_text() == "mine = 1\n"


@pytest.mark.parametrize("kind, generator", [("agent", "agent"), ("gui", "web_app"), ("domain", "backend"),
                                             ("state_machine", None)])
def test_init_beside_a_model_writes_the_build_of_what_it_holds(besser, tmp_path, kind, generator):
    """Before: an agent in model.py got a 'backend' output, which 'besser apply' refused."""
    assert besser("new", "model.py", "--kind", kind).returncode == 0
    run = besser("init", "--json")

    assert run.returncode == 0 and run.json["kind"] == kind
    config = tmp_path / "besser.toml"
    assert (f'generator = "{generator}"' in config.read_text()) if generator else not config.exists()


def test_init_refuses_a_kind_the_model_does_not_hold(besser, write, tmp_path):
    assert besser("new", "model.py", "--kind", "agent").returncode == 0
    run = besser("init", "--kind", "domain")
    assert run.returncode == 2
    assert run.stderr == ("error: model.py exists and holds no model for --kind domain (it holds: agent): "
                          "use --kind agent\n")
    write("model.py", "x = (\n")
    run = besser("init")
    assert run.returncode == 2 and "besser.toml follows what model.py holds: repair it first" in run.stderr
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model.py"]


@pytest.mark.parametrize("kind, example", [("domain", ["remove Library", "remove Book", "remove Author", "rename Library Shop"]),
                                           ("gui", ["remove Book", "remove Author", "rename Library Shop", "rename LibraryApp ShopApp"])])
def test_nothing_of_the_example_stays_in_a_model_that_replaced_it(besser, tmp_path, kind, example):
    """Before: its texts ("Browse the books and the authors of a library") stayed, and sessions removed them by hand."""
    assert besser("init", "--kind", kind).returncode == 0
    for change in ["add-class Item name:str", *(["add-screen Item"] if kind == "gui" else []), *example]:
        run = besser("model", *change.split())
        assert run.returncode == 0, run.stderr
    said = [line for line in (tmp_path / "model.py").read_text().lower().splitlines()
            if any(word in line for word in ("library", "book", "author"))]
    assert not [line for line in said if "library_" not in line], said


def test_init_makes_a_web_app_project_of_a_class_diagram(besser, tmp_path):
    """Before: it refused ("holds no model for --kind gui"), and a session with an imported diagram set up a
    backend project, then rewrote its besser.toml by hand."""
    assert besser("new", "model.py").returncode == 0
    run = besser("init", "--kind", "gui")
    assert run.returncode == 0, run.stderr
    assert "model.py has no page yet: add them with 'besser model add-screen CLASS'" in run.stdout
    assert 'generator = "web_app"' in (tmp_path / "besser.toml").read_text()
    assert GUI_GUIDE.splitlines()[0] in (tmp_path / "AGENTS.md").read_text()
    assert besser("model", "add-screen", "Book").stderr == ""
    assert besser("build").returncode == 0
    assert (tmp_path / "web_app" / "frontend").is_dir()


def _project_guide(text: str, backend: str) -> str:
    """The guide as a project reads it: its own paths where ``text`` names the file and the database."""
    text = text.replace("`extensions.py` beside `main_api.py`", f"`{backend}/extensions.py`")
    text = text.replace("`extensions.py`", f"`{backend}/extensions.py`")
    return text.replace("(`data/*.db` there)", f"(`{backend}/data/*.db`)")


def test_guide_prints_the_rules_in_little_space(besser):
    run = besser("guide", output=None)

    assert run.stdout == GUIDE
    # Re-read on every turn of every session, so it stays small.
    # (Raised from 4200 bytes and 60 lines for the lines two audited runs showed sessions paying for: the
    # lines rename and remove print, a test's shape, an enumeration in extensions.py, the stale database.)
    # (Raised again, from 4850 bytes and 62 lines, for what sessions read generated code to find or lost
    # calls on: a route with its database imports as code to copy, 14 lines; derived and read-only on an
    # attribute that exists; a rename that runs once.)
    # (Raised from 5700 bytes and 81 lines: what [1] and a default ask of a request, and which class of a
    # many-to-many answers under other keys. A project without pages reads fewer lines than before.)
    assert len(GUIDE.encode("utf-8")) < 5950 and len(GUIDE.splitlines()) <= 84
    assert len(guide_text(pages=False).splitlines()) <= 81
    assert "`set-attribute Deal.total --derived` (or `--read-only`; `--no-derived` undoes it)" in GUIDE
    assert "Run a rename once: again, it fails (the old name is gone)." in GUIDE
    # After hand-written code too: a run that edited extensions.tsx at three steps ran no apply at those
    # steps, so nothing type-checked or built what it wrote.
    assert "`besser apply`, after any change (your own code too)" in GUIDE


def test_the_guide_has_the_lines_on_pages_only_in_a_project_that_builds_a_gui(besser, tmp_path):
    assert besser("init", "--kind", "gui").returncode == 0
    run = besser("guide", output=None)

    # The project's own file for hand-written backend code is named by its path. Before: "extensions.py
    # beside main_api.py", and a small model wrote it in the project folder, where nothing loads it.
    guide = _project_guide(guide_text(gui=True), "web_app/backend").replace(
        "`<dir>/frontend/src/extensions.tsx`", "`web_app/frontend/src/extensions.tsx`")
    assert "`web_app/backend/extensions.py`, with" in guide
    # ... and so are its other mentions and the database beside it (sessions looked for both).
    assert "set it in `web_app/backend/extensions.py`" in guide and "(`web_app/backend/data/*.db`)" in guide
    assert "`extensions.py`" not in guide and "data/*.db` there" not in guide
    gui_lines = GUI_GUIDE.replace("`<dir>/frontend/src/extensions.tsx`", "`web_app/frontend/src/extensions.tsx`")
    assert run.stdout == guide and gui_lines in run.stdout and "add-menu`: a menu" not in GUIDE
    assert guide in (tmp_path / "AGENTS.md").read_text()
    # What a project with a web_app output pays for them, besides the guide's budget above.
    # (Raised from 1950 bytes and 21 lines: how a card, chart, link or page is removed, and how a
    # hand-written screen calls the API, which sessions otherwise read the generated client to find.)
    # (Raised from 2400 bytes: how a page's title is changed, which sessions tried with rename, add-page
    # and add-screen.)
    # (Raised from 2450 bytes: how an existing page becomes the main page, which a session tried with
    # add-page --main on its route some 150 times.)
    assert len(GUI_GUIDE.encode("utf-8")) < 2482 and len(GUI_GUIDE.splitlines()) <= 25
    assert '`remove-card /home "Paid"` (also `remove-chart`,\n  `remove-link`; `remove-page /home`)' in GUI_GUIDE
    assert '`set-title /home "Sales"` changes a page\'s title, `set-main /home` the main page.' in GUI_GUIDE
    # The file for hand-written UI is named by its path, and no line sends the agent to a generated page.
    assert "`web_app/frontend/src/extensions.tsx`, yours (never edit a generated page)." in guide
    assert "src/pages" not in guide


def test_the_guides_route_runs_as_written_on_a_generated_backend(besser, write, tmp_path):
    # Before: the guide named the imports in a sentence, and sessions read generated backend files to see
    # how a route gets its database session.
    pytest.importorskip("fastapi.testclient")
    assert besser("init").returncode == 0
    assert besser("model", "add-attribute", "Book", "archived:bool=false").returncode == 0
    example = GUIDE.split("  ```\n")[1]
    assert example.startswith("  from fastapi import Depends, HTTPException\n  from database import get_db\n")
    code = textwrap.dedent(example)
    for placeholder, name in ((r"\bX\b", "Book"), (r"\bx_id\b", "book_id"), (r"\bx\b", "book")):
        code = re.sub(placeholder, name, code)
    assert '@app.post("/book/{book_id}/archive/")' in code and "book = db.get(Book, book_id)" in code
    generated = int(re.search(r"tests: (\d+) passed", besser("apply", output=None).stdout)[1])
    write("backend/extensions.py", code)
    write("tests/test_archive.py", """
        def test_archive(client):
            library = client.post("/library/", json={"name": "City", "address": "Main St"}).json()["library"]
            author = client.post("/author/", json={"name": "Ada", "email": "ada@x.org"}).json()["author"]
            book = client.post("/book/", json={"title": "T", "pages": 3, "release": "2024-01-31",
                                               "library": library["id"], "authors": [author["id"]]}).json()["book"]
            assert book["archived"] is False
            assert client.post(f"/book/{book['id']}/archive/").json() == {"id": book["id"]}
            assert client.get(f"/book/{book['id']}/").json()["book"]["archived"] is True
            assert client.post("/book/999/archive/").status_code == 404
    """)

    run = besser("apply", output=None)

    assert run.returncode == 0, run.stdout + run.stderr
    assert f"tests: {generated + 1} passed" in run.stdout  # the generated ones, and the one above


def test_the_guide_names_the_api_client_a_hand_written_screen_calls(besser, tmp_path):
    # Before: only API_BASE_URL was named, and a session read the generated client to find how to call it.
    assert besser("init", "--kind", "gui").returncode == 0
    built = besser("build")
    assert built.returncode == 0, built.stdout + built.stderr
    assert ("Call the API with `./api/generated/client`: per class `await bookApi.list()`, `.get(id)`, "
            "`.create(body)`,\n  `.update(id, body)`, `.delete(id)`; a route of yours `await apiRequest<R>(\"POST\", "
            "\"/book/3/archive/\",\n  { body })`; a failure throws `ApiError`. The backend's address: "
            "`API_BASE_URL`.") in besser("guide").stdout
    client = (tmp_path / "web_app" / "frontend" / "src" / "api" / "generated" / "client.ts").read_text(encoding="utf-8")
    book_api = client.split("export const bookApi = {")[1].split("\n};")[0]
    for call in ("list: ()", "get: async (book_id: number)", "create: async (body: T.BookCreate)",
                 "update: async (book_id: number, body: T.BookCreate)", "delete: (book_id: number)"):
        assert f"\n  {call}" in book_api, call
    assert ("export async function apiRequest<R>(method: string, path: string, "
            "options: { query?: object; body?: unknown } = {}): Promise<R>") in client
    assert "export class ApiError extends Error" in client and "export const API_BASE_URL: string" in client


# What the guide says the generated backend answers, as tests that use the guide's own conftest.py.
GUIDE_ANSWERS_TEST = """\
def test_answers(client):
    library = client.post("/library/", json={"name": "City", "address": "Main St"}).json()
    assert set(library) == {"library", "books_ids"}  # one-to-many: "<end>_ids"
    author = client.post("/author/", json={"name": "Ada", "email": "ada@x.org"}).json()["author"]
    library_id = library["library"]["id"]
    book = {"title": "T", "pages": 3, "release": "2024-01-31", "library": library_id}
    assert client.post("/book/", json=book).status_code == 422  # a required end missing
    assert client.post("/book/", json={**book, "authors": []}).status_code == 422
    assert client.post("/book/", json={**book, "authors": [999]}).status_code == 404
    assert client.post("/book/", json={**book, "library": 999, "authors": [author["id"]]}).status_code == 404
    created = client.post("/book/", json={**book, "authors": [author["id"]]}).json()
    assert set(created) == {"book", "author_ids"}  # many-to-many: "<other class>_ids"
    assert created["book"]["library_id"] == library_id  # a to-one end: "<end>_id"
    # A default is not optional: the attribute can be left out, not be null.
    assert client.post("/rating/", json={}).json()["score"] == 0
    assert client.post("/rating/", json={"score": None}).status_code == 422
    assert client.post("/rating/", json={"note": None}).status_code == 200
    deal = client.post("/deal/", json={"amount": 2}).json()  # no to-many end: the object
    assert deal == {"id": deal["id"], "amount": 2.0}
    assert client.put(f"/deal/{deal['id']}/", json={"amount": 3}).json()["amount"] == 3.0
    assert client.get(f"/deal/{deal['id']}/").json() == {"deal": {"id": deal["id"], "amount": 3.0}}
    assert client.get("/deal/").json() == [{"id": deal["id"], "amount": 3.0}]
    # A lower bound of 1 whose link the other class holds is not required: a sale without steps, a seat without badge.
    sale = client.post("/sale/", json={"title": "S"})
    assert sale.status_code == 200 and client.post("/step/", json={"title": "Call"}).status_code == 422
    assert client.post("/step/", json={"title": "Call", "sale": sale.json()["sale"]["id"]}).status_code == 200
    seat = client.post("/seat/", json={"title": "1"}).json()
    assert client.post("/badge/", json={"title": "B"}).status_code == 422
    assert client.post("/badge/", json={"title": "B", "seat": seat["id"]}).status_code == 200
    for body, name in ((deal, "deal"), (created, "book")):  # the guide's way to read either answer
        assert body.get(name, body)["id"] > 0
"""


def test_the_guides_test_fixture_runs_and_its_answers_hold_on_a_generated_backend(besser, write, tmp_path):
    pytest.importorskip("fastapi.testclient")
    besser("init")
    (tmp_path / "conftest.py").unlink()  # init's fixture, from the generated tests this besser.toml turns off
    assert besser("model", "add-class", "Deal", "amount:float").returncode == 0
    linked = besser("model", "batch", "-", stdin="""\
add-class Sale title:str
add-class Step title:str
add-class Seat title:str
add-class Badge title:str
add-class Rating score:int=0 note:str?
add-association sale_steps "sale:Sale[1]" "steps:Step[1..*]" --composite
add-association badge_seat "badge:Badge[1]" "seat:Seat[1]"
""")
    assert linked.returncode == 0, linked.stderr
    assert "Mandatory creation cycle" not in besser("validate", "model.py").stderr
    write("besser.toml", f'model = "model.py"\ntest = "{sys.executable} -m pytest -q -p no:cacheprovider"\n\n'
                         '[output.backend]\ngenerator = "backend"\ndir = "backend"\n')
    # With both options off the project reads the guide's other lines: a fixture to write, two answer shapes.
    guide = besser("guide", output=None).stdout
    plain = guide_text(tests=False, uniform_responses=False, pages=False)
    # The guide of a project names the extension file by its path there.
    assert guide == _project_guide(plain, "backend") != GUIDE
    assert 'read it as `body.get("x", body)`' in guide and "generated tests" not in guide
    write("tests/conftest.py", guide.split("```python\n")[1].split("```")[0])
    write("tests/test_answers.py", GUIDE_ANSWERS_TEST)

    run = besser("apply", output=None)

    assert run.returncode == 0, run.stdout + run.stderr
    assert "tests: 1 passed" in run.stdout
    # What the test above checks.
    assert ("an end with lower bound 1 is required (422 when missing or empty) unless\nthe other class holds the "
            "link (one-to-many, 1:1); an unknown id is 404") in GUIDE


def test_a_backend_project_is_told_nothing_of_a_frontend(besser, tmp_path):
    """Its guide sent the agent to web pages, and info spoke of pages it does not have."""
    assert besser("init").returncode == 0
    applied = besser("apply", "--json").json
    texts = [(tmp_path / "AGENTS.md").read_text(encoding="utf-8"), besser("guide", output=None).stdout,
             besser("info", "model.py").stdout, besser("info", "model.py", "--class", "Book").stdout,
             besser("apply", output="full").stdout, *applied["notes"], *applied["warnings"]]

    assert applied["ok"] and applied["frontend"] is None
    for text in texts:
        text = text.replace("/paginated/", "").replace("pages:int", "").replace("Book.pages", "")
        assert not re.search(r"\b(react|frontend|pages?|screens?|npm|tsx?|vite|web_app|gui|UI)\b", text, re.IGNORECASE), text
    # An added output that has pages brings their lines back.
    config = tmp_path / "besser.toml"
    config.write_text(config.read_text().replace('generator = "backend"', 'generator = "web_app"'))
    assert GUI_GUIDE.splitlines()[0] in besser("guide", output=None).stdout


def test_a_constraint_makes_the_generated_tests_send_values_a_rule_accepts(besser, write, tmp_path):
    """A listener alone refuses the sample values, so the generated test of its class failed for ever."""
    pytest.importorskip("fastapi.testclient")
    assert besser("init").returncode == 0
    assert besser("build").returncode == 0
    write("backend/extensions.py", """
        from fastapi import HTTPException
        from sqlalchemy import event
        from sql_alchemy import Author

        @event.listens_for(Author, "before_insert", propagate=True)
        @event.listens_for(Author, "before_update", propagate=True)
        def staff_only(mapper, connection, author):
            if not author.email.startswith("staff-"):
                raise HTTPException(422, "not a staff address")

        def setup(app):
            pass
    """)
    assert "not a staff address" in besser("apply", output=None).stdout

    added = besser("model", "add-constraint", "Author", "self.email.matches('staff-.*')")
    run = besser("apply", output=None)

    assert "enforces it" in added.stdout
    assert run.returncode == 0 and "passed" in run.stdout, run.stdout + run.stderr


def test_a_build_keeps_the_guide_in_agents_md_in_step_with_the_options(besser, write, tmp_path):
    """AGENTS.md is what an agent reads: turning the generated tests off must not leave it telling the agent
    to use their fixture."""
    besser("init")
    (tmp_path / "conftest.py").unlink()
    config = (tmp_path / "besser.toml").read_text()
    write("besser.toml", config.replace("tests = true, uniform_responses = true", "tests = false"))

    run = besser("build", "--json")

    agents = (tmp_path / "AGENTS.md").read_text()
    expected = _project_guide(guide_text(tests=False, uniform_responses=False, pages=False), "backend")
    assert expected in agents and GUIDE not in agents
    assert "updated AGENTS.md: the guide follows the outputs of besser.toml" in run.json["notes"]
    assert besser("guide", output=None).stdout in agents


def test_the_guide_of_a_new_project_is_the_short_one(besser, tmp_path):
    """'besser init' turns the generated tests and the uniform answers on, so its guide needs neither the
    fixture recipe nor the two answer shapes."""
    assert besser("init").returncode == 0

    guide = besser("guide", output=None).stdout

    # GUIDE without its words on pages, with the project's file for hand-written backend code and its database
    # named by their paths.
    assert guide == _project_guide(guide_text(pages=False), "backend")
    assert guide in (tmp_path / "AGENTS.md").read_text()
    assert "`GET /x/{x_id}/`, `POST` and `PUT` answer" in guide and "```python" not in guide
    assert "generated tests of every" in guide and "body.get" not in guide


@needs_pygit2
def test_build_keeps_the_ignore_rules_in_step_with_the_outputs(besser, model, write, tmp_path):
    besser("init")  # its besser.toml builds 'backend'; the rules name that folder
    _config(write)
    build = besser("build", "--json")

    assert ".ignore" in build.json["files"]
    assert "/api/*\n!/api/extensions.py\n" in (tmp_path / ".ignore").read_text()
    assert ".ignore" not in besser("build", "--json").json["files"]


@needs_pygit2
def test_build_leaves_an_ignore_file_without_a_besser_block_alone(besser, model, write, tmp_path):
    _config(write)
    write(".ignore", "dist/\n")
    besser("build")

    assert (tmp_path / ".ignore").read_text() == "dist/\n"


# ── apply ───────────────────────────────────────────────────────────────────


@needs_pygit2
def test_apply_builds_and_runs_the_tests_in_one_line(besser, model, write):
    _config(write, PASSING_TEST)
    run = besser("apply", output=None)
    again = besser("apply", "--json")

    assert run.returncode == 0
    assert run.stdout == ("OK: 1 output, 0 failed: [api] Generated 13 files in api with the 'backend' generator; "
                          "tests: 3 passed\n")
    assert again.json["command"] == "apply" and again.json["test"]["exit_code"] == 0
    assert again.json["test"]["output_tail"] == ["3 passed"]


@needs_pygit2
def test_apply_says_why_it_keeps_a_readme_you_edited(besser, model, write, tmp_path):
    _config(write, PASSING_TEST)
    besser("apply")
    with (tmp_path / "api" / "README.md").open("a", encoding="utf-8") as readme:
        readme.write("Ask Ana for the key.\n")

    dry = besser("build", "--dry-run", "--json").json
    applied = besser("apply", "--json").json

    assert dry["warnings"] == ["api: dry run: this file is yours since you wrote or edited it; it would be kept, and "
                               "not generated any more: api/README.md"]
    assert applied["warnings"] == ["api: this file is yours since you wrote or edited it; it was kept, and is not "
                                   "generated any more: api/README.md"]
    assert besser("apply", "--json").json["warnings"] == []


@needs_pygit2
def test_apply_prints_the_end_of_the_output_of_tests_that_fail(besser, model, write):
    _config(write, FAILING_TEST)
    run = besser("apply", output=None)

    assert run.returncode == 1
    assert run.stdout.startswith("1 failed\n")
    assert run.stdout.splitlines()[-1].startswith("FAILED: tests (exit status 3); build OK")
    assert run.stderr == ""  # the FAILED line says it once; --json has it in errors


@needs_pygit2
def test_apply_says_once_that_the_tests_failed(besser, model, write):
    _config(write, FAILING_TEST)
    run = besser("apply", output=None)
    as_json = besser("apply", "--json")

    assert run.stderr == "" and run.stdout.count("exit status 3") == 1
    assert as_json.json["errors"][0].startswith("the tests failed (exit status 3): ")


@needs_pygit2
def test_apply_prints_only_the_failing_tests_of_pytest(besser, model, write):
    write("test_app.py", "def test_ok():\n    pass\n\n\ndef test_broken():\n    assert 1 == 2\n")
    _config(write, f'test = "{sys.executable} -m pytest -q -p no:cacheprovider test_app.py"\n')
    run = besser("apply", output=None)

    assert run.returncode == 1
    assert run.stdout.splitlines()[0] == "FAILED test_app.py::test_broken - assert 1 == 2"
    assert "def test_broken" not in run.stdout  # not the traceback
    assert run.stdout.splitlines()[1].startswith("1 failed, 1 passed")


@needs_pygit2
def test_apply_prints_why_a_unittest_test_failed_in_one_call(besser, model, write):
    write("tests/__init__.py", "")
    write("tests/test_app.py", """
        import unittest

        class AppTest(unittest.TestCase):
            def test_ok(self):
                pass

            def test_broken(self):
                self.assertEqual({"a": 1}["a"], 2)

            def test_raises(self):
                raise KeyError("missing")

            def test_raises_while_handling(self):
                try:
                    {}["k"]
                except KeyError:
                    raise ValueError("bad value")
    """)
    _config(write, 'test = "python -m unittest discover -s tests -t ."\n')
    run = besser("apply", output=None)

    assert run.returncode == 1
    assert run.stdout.splitlines()[:7] == [
        "ERROR: test_raises (tests.test_app.AppTest.test_raises)",
        "    KeyError: 'missing'",
        "ERROR: test_raises_while_handling (tests.test_app.AppTest.test_raises_while_handling)",
        "    ValueError: bad value",  # what the test raised, not the exception it was handling
        "FAIL: test_broken (tests.test_app.AppTest.test_broken)",
        "    AssertionError: 1 != 2",
        "FAILED (failures=1, errors=2)",
    ]


def test_apply_runs_no_test_after_a_build_that_fails(besser, write):
    write("library.py", "raise ValueError('broken')\n")
    _config(write, FAILING_TEST)
    run = besser("apply", "--json")

    assert run.returncode == 2 and run.json["test"] is None
    assert "ValueError: broken" in run.json["errors"][0]


def test_apply_whose_test_command_cannot_run_still_reports_what_the_build_wrote(besser, model, write):
    _config(write, 'test = "no-such-test-runner -q"\n')
    run = besser("apply", "--json")
    text = besser("apply", output=None)

    assert run.returncode == 1 and run.json["exit_code"] == 1
    [error] = run.json["errors"]  # the system's own words follow
    assert error.startswith("cannot run the test command 'no-such-test-runner -q': [")
    assert "api/main_api.py" in run.json["files"]  # written by the build: listed, as build lists them
    assert run.json["files"] == run.json["outputs"][0]["files"]
    assert text.stdout.startswith("FAILED: tests not run; build OK: 1 output, 0 failed: [api] ")


# A test command that starts a server (a child process that runs on) and then waits on it.
HANGING_TEST = """
    import subprocess, sys, time
    server = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    with open("server.pid", "w") as pid_file:
        pid_file.write(str(server.pid))
    print("server started", flush=True)
    time.sleep(120)
"""


def _running(pid: int) -> bool:
    """Whether the process ``pid`` still runs after the moment a kill takes: it exists and is not a zombie."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            with open(f"/proc/{pid}/stat", encoding="utf-8") as stat:
                if stat.read().rpartition(")")[2].split()[0] == "Z":
                    return False
        except (FileNotFoundError, ProcessLookupError):
            return False
        time.sleep(0.1)
    return True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc to see the processes left")
def test_apply_stops_tests_that_run_past_test_timeout_and_every_process_they_started(besser, model, write,
                                                                                      tmp_path):
    write("hang.py", HANGING_TEST)
    _config(write, 'test = "python hang.py"\ntest_timeout = 1\n')
    started = time.monotonic()
    run = besser("apply", "--json")
    elapsed = time.monotonic() - started
    server = int((tmp_path / "server.pid").read_text())
    (tmp_path / "server.pid").unlink()
    text = besser("apply", output=None)

    assert elapsed < 60  # not the two minutes the test command and its server sleep
    assert not _running(server)
    assert run.returncode == 1
    assert run.json["errors"] == ["the tests timed out after 1 s (test_timeout in besser.toml) and were stopped, "
                                  "with the processes they started: python hang.py"]
    assert run.json["test"] == {"command": "python hang.py", "exit_code": None, "timed_out": True,
                                "output_tail": ["server started"], "failing": []}
    assert "api/main_api.py" in run.json["files"]  # the build's report is kept
    assert text.returncode == 1 and text.stderr == ""
    assert text.stdout.startswith("FAILED: the tests timed out after 1 s (test_timeout in besser.toml)")
    assert len(text.stdout.splitlines()) == 1
    assert not _running(int((tmp_path / "server.pid").read_text()))


posix_only = pytest.mark.skipif(os.name == "nt", reason="the frontend tools of these tests are shell scripts")


def _frontend(tmp_path, tsc: str = "exit 0", vite: str = "exit 0", folder: str = "api") -> None:
    """A frontend in the output's dir whose installed 'tsc' and 'vite' are the given shell lines."""
    root = tmp_path / folder
    for name in ("package.json", "tsconfig.json"):
        (root / name).write_text("{}\n", encoding="utf-8")
    (root / "vite.config.ts").write_text("export default {}\n", encoding="utf-8")
    tools = root / "node_modules" / ".bin"
    tools.mkdir(parents=True)
    for name, line in (("tsc", tsc), ("vite", vite)):
        (tools / name).write_text(f'#!/bin/sh\necho "{name} $@" >> ran.txt\n{line}\n', encoding="utf-8")
        (tools / name).chmod(0o755)


@needs_pygit2
@posix_only
def test_apply_type_checks_and_builds_a_frontend_before_the_tests(besser, model, write, tmp_path):
    _config(write, PASSING_TEST)
    besser("apply")
    _frontend(tmp_path)
    run = besser("apply", output=None)
    as_json = besser("apply", "--json")

    assert run.returncode == 0
    assert run.stdout.rstrip("\n").endswith("; frontend: ok; tests: 3 passed")
    ran = (tmp_path / "api" / "ran.txt").read_text().splitlines()
    assert ran[0] == "tsc --noEmit -p ." and ran[1].startswith("vite build --logLevel error --emptyOutDir --outDir ")
    assert [(check["dir"], check["check"], check["exit_code"]) for check in as_json.json["frontend"]] == [
        ("api", "type-check", 0), ("api", "build", 0)]


@needs_pygit2
@posix_only
def test_apply_prints_the_errors_of_a_frontend_that_does_not_compile_and_runs_no_test(besser, model, write, tmp_path):
    _config(write, PASSING_TEST)
    besser("apply")
    error = "src/pages/Book.tsx(12,5): error TS1005: '}' expected."
    _frontend(tmp_path, tsc=f'echo "Checking..."; echo "{error}"; exit 2')
    run = besser("apply", output=None)
    as_json = besser("apply", "--json")

    assert run.returncode == 1 and run.stderr == ""
    assert run.stdout.splitlines()[0] == error  # the compiler's error lines only
    assert run.stdout.splitlines()[1].startswith(
        "FAILED: frontend type-check in api (exit status 2); tests not run; build OK")
    assert "vite" not in (tmp_path / "api" / "ran.txt").read_text()  # the first check that fails is the last
    assert as_json.json["errors"] == ["the frontend type-check in api failed (exit status 2)"]
    assert as_json.json["frontend"][-1]["output"] == [error] and as_json.json["test"] is None


@needs_pygit2
@posix_only
def test_apply_prints_the_first_lines_of_a_frontend_build_that_fails(besser, model, write, tmp_path):
    _config(write, PASSING_TEST)
    besser("apply")
    _frontend(tmp_path, vite='for i in $(seq 1 20); do echo "line $i"; done; exit 1')
    run = besser("apply", output=None)

    assert run.returncode == 1
    assert run.stdout.splitlines()[:13] == [*(f"line {i}" for i in range(1, 13)), "... 8 more lines"]
    assert run.stdout.splitlines()[-1].startswith("FAILED: frontend build in api (exit status 1); tests not run")


@needs_pygit2
def test_apply_does_not_check_a_frontend_whose_packages_are_not_installed(besser, model, write, tmp_path):
    _config(write, PASSING_TEST)
    besser("apply")
    for name in ("package.json", "tsconfig.json"):
        write(f"api/{name}", "{}\n")
    run = besser("apply", "--json")

    assert run.returncode == 0 and run.json["frontend"] is None
    assert "frontend not checked: no packages in api (run 'npm install' there)" in run.json["notes"]
    # In the one line too: without -v the notes are not printed, and "OK" alone read as "the pages work".
    assert "; frontend not checked: no packages in api (run 'npm install' there); tests: " in besser("apply", output=None).stdout


@needs_pygit2
@posix_only
def test_frontend_check_false_turns_the_frontend_check_off(besser, model, write, tmp_path):
    _config(write, "frontend_check = false\n" + PASSING_TEST)
    besser("apply")
    _frontend(tmp_path, tsc="exit 2")
    run = besser("apply", output=None)

    assert run.returncode == 0 and "frontend" not in run.stdout
    assert not (tmp_path / "api" / "ran.txt").exists()


def test_apply_without_a_test_command_says_so_in_its_one_line(besser, model, write):
    _config(write)
    run = besser("apply", output=None)
    as_json = besser("apply", "--json")

    assert run.returncode == 0
    assert run.stdout.rstrip("\n").endswith("; tests: none (set 'test' in besser.toml)")
    assert as_json.json["notes"][-1] == "no tests run: besser.toml has no 'test' command"


@needs_pygit2
def test_apply_that_fails_never_reports_ok(besser, model, write):
    _config(write, FAILING_TEST)
    run = besser("apply", output=None)

    last = run.stdout.splitlines()[-1]
    assert run.returncode == 1
    assert last.startswith("FAILED: tests (exit status 3)") and "OK" not in last.split(";")[0]


@needs_pygit2
def test_apply_shows_the_cause_of_a_pytest_collection_error(besser, model, write):
    _config(write, 'test = "python -m pytest -q -p no:cacheprovider tests"\n')
    write("helper.py", "def broken(:\n    pass\n")
    write("tests/test_a.py", """
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        import helper

        def test_a():
            assert helper
    """)
    run = besser("apply", "--json", output=None)
    text = besser("apply", output=None)

    assert run.returncode == 1 and run.json["test"]["failing"] == ["tests/test_a.py"]
    assert "helper.py\", line 1" in text.stdout and "SyntaxError" in text.stdout
    assert text.stdout.splitlines()[-1].startswith("FAILED: tests (exit status 2)")


@needs_pygit2
def test_apply_runs_the_tests_without_besser_s_standard_input(besser, model, write):
    _config(write, 'test = "python -c \\"import sys; print(repr(sys.stdin.read()) + \' passed\')\\""\n')
    run = besser("apply", output=None, stdin="secret")

    assert run.returncode == 0 and run.stdout.rstrip("\n").endswith("; tests: '' passed")


@needs_pygit2
def test_apply_reports_no_collected_test_as_none(besser, model, write):
    write("tests/__init__.py", "")
    _config(write, 'test = "python -m pytest -q -p no:cacheprovider tests"\n')
    run = besser("apply", output=None)

    assert run.returncode == 0
    assert run.stdout.rstrip("\n").endswith("; tests: none collected")


# ── what the agent reads instead of the code ────────────────────────────────


def test_info_shows_optional_attributes_defaults_constraints_and_routes(besser, write):
    write("shop.py", """
        from besser.BUML.metamodel.structural import Class, Constraint, DomainModel, IntegerType, Property, StringType
        price = Property(name="price", type=IntegerType)
        product = Class(name="Product", attributes={
            Property(name="name", type=StringType), price,
            Property(name="code", type=StringType, is_optional=True, default_value="X")})
        positive = Constraint(name="positive", context=product, language="OCL",
                              expression="context Product inv positive: self.price > 0")
        shop = DomainModel(name="Shop", types={product}, constraints={positive})
    """)
    text = besser("info", "shop.py").stdout
    product = besser("info", "shop.py", "--json").json["models"][0]
    code = next(attribute for attribute in product["classes"][0]["attributes"] if attribute["name"] == "code")

    assert "price:int" in text and "code:str?='X'" in text
    assert "constraint positive on Product: self.price > 0" in text
    assert "backend routes per class X: POST|GET /x/, GET|PUT|DELETE /x/{x_id}/" in text
    assert product["backend_endpoints"]["Product"][2] == "GET /product/{product_id}/"
    assert code == {"name": "code", "type": "str", "optional": True, "default": "X", "derived": False, "read_only": False}


@needs_pygit2
def test_generated_files_say_they_are_generated_and_are_listed_in_the_record(besser, model, tmp_path):
    besser("generate", "backend", model, "-o", "api")

    first_line = (tmp_path / "api" / "main_api.py").read_text().splitlines()[0]
    assert first_line == ("# Generated by BESSER: edit the model, not this file. Custom code goes in "
                          "extensions.py.")
    assert (tmp_path / "api" / "requirements.txt").read_text().startswith("fastapi")  # no comment syntax known
    record = json.loads((tmp_path / "api" / ".besser_generated.json").read_text())
    assert "main_api.py" in record["files"]


@needs_pygit2
def test_adopting_output_generated_before_the_header_finds_no_edit(besser, model, tmp_path):
    besser("generate", "python", model, "-o", "out")
    (tmp_path / "out" / ".besser_generated.json").unlink()
    classes = tmp_path / "out" / "classes.py"
    classes.write_text("".join(classes.read_text().splitlines(keepends=True)[1:]))  # as an older BESSER wrote it
    run = besser("regenerate", "python", model, "-o", "out", "--adopt", "--json")

    assert run.returncode == 0 and run.json["differs_from_model"] == []


def test_the_guides_test_fixture_runs_in_a_gui_project_without_generated_tests(besser, write, tmp_path):
    """The fixture's backend folder is the output's dir for a backend, its backend/ for a web_app."""
    pytest.importorskip("fastapi.testclient")
    besser("init", "--kind", "gui")
    (tmp_path / "conftest.py").unlink()
    config = (tmp_path / "besser.toml").read_text().replace("tests = true", "tests = false")
    write("besser.toml", config.replace('test = "python -m pytest -q"',
                                        f'test = "{sys.executable} -m pytest -q -p no:cacheprovider"'))
    guide = besser("guide", output=None).stdout
    assert "(`backend`: the output's `dir`; of a\n  `web_app`, `<dir>/backend`)" in guide
    fixture = guide.split("```python\n")[1].split("```")[0]
    write("tests/conftest.py", fixture.replace("/../backend", "/../web_app/backend"))
    write("tests/test_listed.py", "def test_listed(client):\n    assert client.get('/book/').status_code == 200\n")

    run = besser("apply", output=None)

    assert run.returncode == 0 and "tests: 1 passed" in run.stdout, run.stdout + run.stderr

def test_apply_says_when_the_database_of_the_app_has_the_earlier_tables(besser, write, tmp_path):
    """The generated app changes them when it starts, or stops after a rename: two runs looked for the cause, then
    for the file. The warning does not propose to delete a database the app can go on with."""
    pytest.importorskip("fastapi.testclient")
    besser("init")
    assert besser("apply", output=None).returncode == 0
    write("backend/data/Library.db", "an SQLite file the app wrote")
    write("backend/data/Library.backup-1.db", "what 'besser migrate' keeps, which no app reads")
    assert besser("model", "add-attribute", "Book", "isbn:str?").returncode == 0

    changed = besser("apply", output=None)

    assert changed.returncode == 0, changed.stdout + changed.stderr
    assert ("warning: backend: the tables changed and backend/data/Library.db still has the earlier ones: at "
            "its next start the backend changes it and keeps its rows, or stops and says why; after a rename, "
            "'besser migrate' keeps its rows") in changed.stderr
    assert "still has the earlier ones" not in besser("apply", output=None).stderr  # nothing changed since


def test_every_new_web_app_has_a_name_of_its_own_in_docker(besser_process, tmp_path):
    """Each project has its app in ``web_app/``, so Compose gave all of them one volume and mixed their records."""
    def docker_name(folder):
        root = tmp_path / folder
        root.mkdir(parents=True, exist_ok=True)
        assert besser_process("init", str(root), "--kind", "gui").returncode == 0
        options = tomllib.loads((root / "besser.toml").read_text(encoding="utf-8"))["output"]["web_app"]["options"]
        assert options["tests"] and options["uniform_responses"]
        return options.get("docker_name")

    names = [docker_name(folder) for folder in ("a/shop", "b/shop", "Ma Bibliothèque", "図書館")]
    assert len(set(names)) == 4
    assert [re.sub(r"-[0-9a-f]{6}$", "", name) for name in names] == ["shop", "shop", "ma-biblioth-que", "app"]

    # Set up again beside its app, a project keeps the name it runs under, and an app without one stays without:
    # another name is another volume, without the records.
    web_app = tmp_path / "a" / "shop" / "web_app"
    web_app.mkdir()
    (web_app / RECORD_FILENAME).write_text("{}", encoding="utf-8")
    for compose, kept in (('name: "shop-old"\n\nservices:\n', "shop-old"), ("services:\n", None)):
        (web_app / "docker-compose.yml").write_text(compose, encoding="utf-8")
        (tmp_path / "a" / "shop" / "besser.toml").unlink()
        assert docker_name("a/shop") == kept
