"""BESSER's defaults for coding agents: terse output off a terminal, the agent files, init, guide and apply."""

import importlib.util
import json
import os
import re
import sys
import time
import tomllib
from pathlib import Path

import pytest

from besser.cli.agent_files import guide_text
from besser.cli.operations import OPERATIONS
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
    agents.write_text(kept + whole)
    config = tmp_path / "besser.toml"
    config.write_text(config.read_text().replace('dir = "backend"', 'dir = "api"'))

    assert besser("init").returncode == 0
    text = agents.read_text()
    assert text.startswith(kept) and text.count("besser-guide:begin") == 2
    assert "`api/extensions.py`" in text and "`backend/extensions.py`" not in text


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
        "/backend/*\n!/backend/extensions.py\n!/backend/old_records.py\n**/.besser_generated.json\n# besser:end\n")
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
    assert set(library) == {"library", "books", "books_ids"}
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
    assert "add-screen Invoice --route /invoices" in (tmp_path / "AGENTS.md").read_text()
    assert besser("model", "add-screen", "Book").stderr == ""
    assert besser("build").returncode == 0
    assert (tmp_path / "web_app" / "frontend").is_dir()


def _project_guide(text: str, backend: str) -> str:
    """The guide as a project reads it: its own folder where ``text`` names that of the backend."""
    return text.replace("<backend>", backend).replace("<frontend>", backend.replace("backend", "frontend"))


def test_guide_prints_the_rules_in_little_space(besser):
    run = besser("guide", output=None)

    # Outside a project a line says which folder it speaks of.
    assert run.stdout == guide_text() + "\n`<backend>`: the generated folder with `main_api.py`.\n"
    # After hand-written code too: a run that edited extensions.tsx at three steps ran no apply at those
    # steps, so nothing type-checked or built what it wrote.
    assert "`besser apply`, after any change (your own code too)" in run.stdout


def test_the_guide_has_pages_only_in_a_project_that_builds_a_gui(besser, tmp_path):
    assert besser("init", "--kind", "gui").returncode == 0
    guide = besser("guide", output=None).stdout

    # The project's own files for hand-written code are named by their paths. Before: "extensions.py beside
    # main_api.py", and a small model wrote it in the project folder, where nothing loads it.
    assert guide == _project_guide(guide_text(gui=True, own_ui=True), "web_app/backend")
    assert "`web_app/backend/extensions.py`" in guide and "`web_app/frontend/src/extensions.tsx`" in guide
    assert "add-page" in guide and "add-page" not in guide_text(pages=False)
    assert guide in (tmp_path / "AGENTS.md").read_text()
    # No line sends the agent to a generated page.
    assert "src/pages" not in guide + besser("guide", "ui").stdout + besser("guide", "pages").stdout


def test_the_guide_names_the_api_client_a_hand_written_screen_calls(besser, tmp_path):
    # Before: only API_BASE_URL was named, and a session read the generated client to find how to call it.
    assert besser("init", "--kind", "gui").returncode == 0
    built = besser("build")
    assert built.returncode == 0, built.stdout + built.stderr
    assert ("Call the API with `./api/generated/client`: per class `await invoiceApi.list()`, `.get(id)`, "
            "`.create(body)`,\n`.update(id, body)`, `.delete(id)`; a route of yours `await apiRequest<R>(\"POST\", "
            "\"/invoice/3/pay/\", { body })`; a\nfailure throws `ApiError`. The backend's address: "
            "`API_BASE_URL`.") in besser("guide", "ui").stdout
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
    assert set(library) == {"library", "books", "books_ids"}  # one-to-many: "<end>_ids"
    author = client.post("/author/", json={"name": "Ada", "email": "ada@x.org"}).json()["author"]
    library_id = library["library"]["id"]
    book = {"title": "T", "pages": 3, "release": "2024-01-31", "library": library_id}
    assert client.post("/book/", json=book).status_code == 422  # a required end missing
    assert client.post("/book/", json={**book, "authors": []}).status_code == 422
    assert client.post("/book/", json={**book, "authors": [999]}).status_code == 404
    assert client.post("/book/", json={**book, "library": 999, "authors": [author["id"]]}).status_code == 404
    created = client.post("/book/", json={**book, "authors": [author["id"]]}).json()
    assert set(created) == {"book", "authors", "author_ids"}  # many-to-many: "<other class>_ids"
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
    fixture = besser("guide", "tests", output=None).stdout
    assert 'read it as `body.get("x", body)`' in besser("guide", "api").stdout and "the generated tests of" not in fixture
    write("tests/conftest.py", fixture.split("```python\n")[1].split("```")[0])
    write("tests/test_answers.py", GUIDE_ANSWERS_TEST)

    run = besser("apply", output=None)

    assert run.returncode == 0, run.stdout + run.stderr
    assert "tests: 1 passed" in run.stdout
    # What the test above checks.
    assert ("An end with lower bound 1 is required (422 when missing or empty) unless the other\nclass holds the "
            "link (one-to-many, 1:1). An unknown id is 404.") in besser("guide", "api").stdout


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
    assert "add-screen Invoice --route /invoices" in besser("guide", output=None).stdout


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


def test_a_build_keeps_the_guide_in_agents_md_in_step_with_the_outputs(besser, tmp_path):
    """AGENTS.md is what an agent reads: it must not name a folder the project has no more."""
    besser("init")
    config = tmp_path / "besser.toml"
    config.write_text(config.read_text().replace('dir = "backend"', 'dir = "api"'))

    run = besser("build", "--json")

    agents = (tmp_path / "AGENTS.md").read_text()
    assert _project_guide(guide_text(pages=False), "api") in agents and "`backend/" not in agents
    assert "updated AGENTS.md: the guide follows the outputs of besser.toml" in run.json["notes"]
    assert besser("guide", output=None).stdout in agents


def test_the_topics_follow_the_options_of_the_output(besser, tmp_path):
    """Turning the generated tests off must not leave an agent told to use their fixture."""
    besser("init")
    assert "the generated tests of" in besser("guide", "tests").stdout
    assert "`GET /x/{x_id}/`, `POST` and `PUT` answer" in besser("guide", "api").stdout
    config = tmp_path / "besser.toml"
    config.write_text(config.read_text().replace("tests = true, uniform_responses = true", "tests = false"))
    assert "does not generate its API's tests" in besser("guide", "tests").stdout
    assert "body.get" in besser("guide", "api").stdout


@needs_pygit2
def test_build_keeps_the_ignore_rules_in_step_with_the_outputs(besser, model, write, tmp_path):
    besser("init")  # its besser.toml builds 'backend'; the rules name that folder
    _config(write)
    build = besser("build", "--json")

    assert ".ignore" in build.json["files"]
    assert "/api/*\n!/api/extensions.py\n!/api/old_records.py\n" in (tmp_path / ".ignore").read_text()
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
    lines = run.stdout.splitlines()
    assert lines[:4] == ["test_broken:", ">       assert 1 == 2", "E       assert 1 == 2",
                         "FAILED test_app.py::test_broken - assert 1 == 2"]
    assert "def test_broken" not in run.stdout  # not the traceback
    assert lines[4].startswith("1 failed, 1 passed")


@needs_pygit2
@pytest.mark.parametrize("style", ["long", "short"])
def test_apply_prints_why_the_first_three_tests_failed(besser, model, write, style):
    """Before: the summary alone ('assert 422 == 200'), and agents ran the tests again to see which line it was."""
    write("test_app.py", """
        import pytest

        def same(one, other):
            print("E  printed by the test")
            assert one == other, "they differ"

        class TestApp:
            def test_helper(self):
                same({"a": 1}, {"a": 2})

        def test_chained():
            try:
                {}["k"]
            except KeyError:
                raise ValueError("bad value " + "x" * 300)

        @pytest.fixture
        def broken():
            raise OSError("no such thing")

        def test_setup(broken):
            pass

        def test_fourth():
            assert "fourth" == "4"
    """)
    _config(write, f'test = "{sys.executable} -m pytest -q --tb={style} -p no:cacheprovider test_app.py"\n')
    lines = besser("apply", output=None).stdout.splitlines()

    causes = lines[:next(index for index, line in enumerate(lines) if line.startswith("FAILED "))]
    shown = [line[:-1] for line in causes if not line.startswith((">", "E  "))]
    assert shown == ["ERROR at setup of test_setup", "TestApp.test_helper", "test_chained"]  # pytest's order
    failing = [line[1:].strip() for line in causes if line.startswith(">")]
    assert failing == ['raise OSError("no such thing")', *(['same({"a": 1}, {"a": 2})'] if style == "long" else []),
                       'assert one == other, "they differ"', 'raise ValueError("bad value " + "x" * 300)']
    raised = " ".join(line[1:].strip() for line in causes if line.startswith("E  "))
    assert raised.startswith("OSError: no such thing AssertionError: they differ assert {'a': 1} == {'a': 2}")
    assert "printed by the test" not in raised and "KeyError" not in raised
    assert causes[-1].startswith("E") and len(causes[-1]) == 203 and causes[-1].endswith("x...")
    assert [line for line in lines if line.startswith("FAILED test_app.py::test_fourth")]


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
@pytest.mark.parametrize("check", [True, False])
def test_apply_installs_the_packages_that_a_build_added(besser, model, write, tmp_path, monkeypatch, check):
    """Before: the type check stopped at "Cannot find module 'recharts'", and the page that was open at an error."""
    _config(write, ("" if check else "frontend_check = false\n") + PASSING_TEST)
    besser("apply")
    _frontend(tmp_path)
    write("bin/npm", '#!/bin/sh\necho "npm $@" >> ran.txt\ntouch node_modules/.package-lock.json\nexit $NPM_STATUS\n')
    (tmp_path / "bin" / "npm").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("NPM_STATUS", "0")
    write("api/node_modules/.package-lock.json", "{}")
    os.utime(tmp_path / "api/node_modules/.package-lock.json", (1000, 1000))
    os.utime(tmp_path / "api/vite.config.ts", (1000, 1000))

    def ran():
        steps = (tmp_path / "api" / "ran.txt").read_text().splitlines()
        (tmp_path / "api" / "ran.txt").write_text("")
        return [step.split()[0] for step in steps]

    assert besser("apply").returncode == 0
    assert ran() == ["npm", *(["tsc", "vite"] if check else [])]
    assert (tmp_path / "api/vite.config.ts").stat().st_mtime > 1000  # a dev server that runs starts again
    assert besser("apply").returncode == 0
    assert ran() == (["tsc", "vite"] if check else [])

    monkeypatch.setenv("NPM_STATUS", "1")
    os.utime(tmp_path / "api/node_modules/.package-lock.json", (1000, 1000))
    failed = besser("apply", output=None)
    assert failed.returncode == 1 and "FAILED: frontend install in api (exit status 1); tests not run" in failed.stdout


@needs_pygit2
def test_tests_that_lack_a_package_of_the_app_say_how_to_install_it(besser, model, write, tmp_path):
    _config(write, FAILING_TEST.replace("1 failed", "No module named argon"))
    besser("apply")
    with open(tmp_path / "api" / "requirements.txt", "a", encoding="utf-8") as requirements:
        requirements.write("\nno-such-package-9>=1\n")
    failed = besser("apply", output=None).stdout
    assert "the tests need no-such-package-9: " in failed and "-m pip install -r api/requirements.txt\n" in failed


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
    """The fixture names the backend's folder: the output's dir for a backend, its backend/ for a web_app."""
    pytest.importorskip("fastapi.testclient")
    besser("init", "--kind", "gui")
    (tmp_path / "conftest.py").unlink()
    config = (tmp_path / "besser.toml").read_text().replace("tests = true", "tests = false")
    write("besser.toml", config.replace('test = "python -m pytest -q"',
                                        f'test = "{sys.executable} -m pytest -q -p no:cacheprovider"'))
    write("tests/conftest.py", besser("guide", "tests").stdout.split("```python\n")[1].split("```")[0])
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
            "its next start the backend changes it and keeps its rows, or stops and says why; after a rename by hand, "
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


# ── errors that give the right form, reports that say a thing once ──────────


@pytest.mark.parametrize("words, form", [
    (("model", "remove-screen", "Book"), "'remove-page SCREEN'"),
    (("model", "remove-class", "Book"), "'remove PATH'"),
    (("model", "delete", "Book"), "'remove PATH'"),
    (("model", "add-enum", "Genre", "NOVEL"), "'set-enum NAME LITERAL...'"),
    (("model", "add-field", "Book", "x:str"), "'add-attribute CLASS ATTRIBUTE...'"),
    (("model", "set-rows", "Book", "20"), "'add-screen CLASS --rows N'"),
    (("model", "add-rule", "Book", "x"), "did you mean 'add-constraint CLASS EXPRESSION'?"),
    (("model", "add-entity", "Book"), "did you mean 'add-class NAME [ATTRIBUTE...]'?"),
    (("model", "add-filter", "Book"), "did you mean 'add-screen CLASS --where CONDITION'"),
    (("model", "add-csv", "Book"), "did you mean 'add-export CLASS [COLUMN...]'?"),
    (("model", "add-status-button", "Book"), "did you mean 'add-action CLASS NAME ATTRIBUTE=VALUE...'"),
    (("model", "add-detail-page", "Book"), "did you mean 'add-record-page CLASS'"),
    (("model", "ad-atributes", "Book"), "did you mean 'add-attribute CLASS ATTRIBUTE...'?"),
    (("model", "addclass", "Book"), "did you mean 'add-class NAME [ATTRIBUTE...]'?"),
    (("model", "add-group-by", "Book"), "'add-summary CLASS --by ATTRIBUTE'"),
    (("model", "add-user", "Book"), "'besser guide model'"),  # not add-state, which is spelt like it
    (("model", "list-classes"), "'besser guide model'"),
    (("add-rule", "Book", "x"), "did you mean 'besser model add-constraint CLASS EXPRESSION'?"),
    (("model", "frob"), "'besser guide model'"),
    (("model",), "besser model add-attribute Customer"),
    (("add-field", "Book", "x:str"), "'besser model add-attribute CLASS ATTRIBUTE...'"),
    (("valdate",), "'besser validate'"),
    (("frobnicate",), "choose from new, init"),
    (("model", "add-attribute", "Book"), "write: besser model add-attribute CLASS ATTRIBUTE..."),
    (("model", "add-card", "/home"), "write: besser model add-card SCREEN TITLE sum:CLASS.ATTRIBUTE|count:CLASS"),
    (("model", "set-reply"), "write: besser model set-reply STATE"),
    (("generate", "backend"), "write: besser generate -o DIR generator model"),
])
def test_a_wrong_or_short_command_is_answered_with_the_right_form(words, form, besser):
    """Before: a wrong operation got the names of all 53, a missing argument only its name."""
    run = besser(*words, output=None)
    assert run.returncode == 2 and form in run.stderr and len(run.stderr) < 400, run.stderr


def test_every_operation_has_a_short_form(besser):
    """An operation called without its arguments answers with them, in under 400 characters."""
    for operation in OPERATIONS:
        run = besser("model", operation, output=None)
        if "are required" in run.stderr:
            assert f"write: besser model {operation} " in run.stderr and len(run.stderr) < 400, run.stderr


def test_a_wrong_line_of_a_batch_names_its_line_and_the_right_form(besser, model):
    run = besser("model", "-f", model, "batch", "-", stdin="add-class Shop name:str\nremove-class Book\n", output=None)
    assert run.returncode == 2 and "line 2: 'remove-class' is not an operation: did you mean 'remove PATH'?" in run.stderr
    assert len(run.stderr) < 400


@pytest.mark.parametrize("rule, form", [
    ("self.kind = CAT", "'Kind::CAT'"),
    ("self.kind = cat", "'Kind::CAT'"),
    ("self.kind = Kinds.CAT", "'Kind::CAT'"),
    ("self.kind.name = 'CAT'", "Kind::"),
    ("self.born <> None", "'null'"),
    ("self.kind = none", "'Kind::none'"),
    ("self.born <> NULL", "'null'"),
    ("self.born is not null", "self.due <> null"),
    ("self.born.isDefined()", "'self.born <> null'"),
    ("self.born != null", "'<>'"),
])
def test_a_rule_on_an_enumeration_or_null_is_answered_with_the_right_form(rule, form, besser, tmp_path):
    """Before: several were added as rules that no backend enforces, and '<> None' as one that it does enforce."""
    assert besser("init").returncode == 0
    besser("model", "set-enum", "Kind", "CAT", "DOG", "none")
    besser("model", "add-class", "Pet", "name:str", "born:date?", "kind:Kind=DOG")
    before = (tmp_path / "model.py").read_bytes()

    run = besser("model", "add-constraint", "Pet", rule, output=None)

    assert run.returncode != 0 and form in run.stderr and len(run.stderr) < 400, run.stderr
    assert (tmp_path / "model.py").read_bytes() == before
    right = besser("model", "add-constraint", "Pet", "self.kind = Kind::CAT implies self.born <> null")
    assert right.returncode == 0 and "enforces it" in right.stdout


def test_info_says_the_routes_of_every_class_once(besser, model):
    """Before: each class with a route more than the others listed all of them. Without a besser.toml, all exist."""
    brief, whole = (besser("info", model, output=mode).stdout for mode in (None, "full"))
    assert "Library routes: as X, with GET /library/{library_id}/books/" in brief
    assert "Library routes: POST|GET /library/, " in whole and whole.startswith(brief.split("    Library routes")[0])
    assert besser("info", model, "-v", output=None).stdout == whole
    assert len(brief) < len(whole)


def test_info_names_the_routes_that_a_class_lacks(besser):
    assert besser("init").returncode == 0
    besser("model", "add-class", "Person", "name:str", "--abstract")
    assert "Person routes: as X, without POST /person/\n" in besser("info", output=None).stdout


def test_plan_gives_each_reason_once_and_all_with_verbose(besser):
    assert besser("init").returncode == 0
    planned = besser("plan", "--json").json["outputs"][0]
    brief, whole = (besser("plan", output=mode).stdout for mode in (None, "full"))
    assert besser("plan", "-v", output=None).stdout == whole
    for reason in {item["reason"] for part in ("routes", "packages") for item in planned[part]}:
        assert brief.count(f"    {reason}: ") == 1 < whole.count(reason) + 1
    for item in [*planned["files"], *planned["packages"]]:
        assert item.get("path", item.get("name")) in brief
    assert "GET|POST /book/" in brief and len(brief) < len(whole) / 2

    assert besser("build").returncode == 0
    assert f"unchanged: {len(planned['files'])} ('besser plan -v' lists them)" in besser("plan", output=None).stdout
