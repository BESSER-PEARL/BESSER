"""``besser guide TOPIC``: what the guide leaves out is one command away, and all that both say runs as written."""

import re
import shlex
import tempfile

import pytest

from besser.cli.agent_files import guide_text, guide_topic
from besser.cli.guide_topics import TOPICS
from besser.cli.main import build_parser
from besser.generators.agents.coding_agent_guide import CODING_AGENT_GUIDE
from besser.generators.registry import get_generator


@pytest.fixture
def besser(besser_in_process):
    return besser_in_process


def _operations(text: str) -> list[str]:
    """The lines of the examples in ``text``: operations of 'besser model'."""
    return [line for block in re.findall(r"^```\n(.*?)^```", text, re.M | re.S) for line in block.splitlines()
            if line != "EOF" and not line.startswith("besser model batch")]


def _example_removed(besser) -> None:
    """The first lines of the first batch, as the guide says: those 'besser info' names."""
    said = besser("info").stdout.split("start your 'besser model batch' with ")[1]
    names = re.findall(r"remove (\w+)", said)
    assert names and besser("model", "batch", "-", stdin="".join(f"remove {name}\n" for name in names)).returncode == 0


@pytest.mark.parametrize("kind, topic", [("domain", "model"), ("gui", "model"), ("gui", "pages"), ("agent", "agent")])
def test_every_example_runs_one_by_one_on_a_new_project(kind, topic, besser):
    assert besser("init", "--kind", kind).returncode == 0
    if kind == "domain":
        _example_removed(besser)
    lines = _operations(besser("guide").stdout)
    more = _operations(besser("guide", topic).stdout)
    assert len(lines) >= 4 and len(more) >= 15
    for line in lines + more:
        run = besser("model", *shlex.split(line))
        assert run.returncode == 0 and "no change" not in run.stdout, f"{line}\n{run.stderr}"
    assert besser("validate", "model.py").returncode == 0


@pytest.mark.parametrize("kind", ["domain", "gui"])
def test_the_example_of_the_guide_replaces_the_starter_in_one_batch(kind, besser):
    """Two audited runs wrote model.py by hand, from guessed class names, and repaired it for four rounds."""
    assert besser("init", "--kind", kind).returncode == 0
    removed = "remove Library\nremove Book\nremove Author\n" if kind == "domain" else "remove Book\nremove Author\n"
    run = besser("model", "batch", "-", stdin=removed + "\n".join(_operations(besser("guide").stdout)))
    assert run.returncode == 0, run.stderr
    info = besser("info").stdout
    assert "Book" not in info and "class Invoice" in info
    if kind == "gui":
        assert "screen Overview (main page), /overview" in info and "screen Customers, /customers" in info


def _texts() -> dict[str, str]:
    texts = {topic: guide_topic(topic, []) for topic in TOPICS}
    return {**texts, "": guide_text(gui=True, own_ui=True) + CODING_AGENT_GUIDE}


def test_every_command_that_the_guide_and_its_topics_name_exists(capsys):
    placeholders = {"X": "Invoice", "TOPIC": "model", "{dir}": "agent"}
    seen = set()
    for topic, text in _texts().items():
        for command in re.findall(r"`besser ([^`]+)`", text):
            words = [placeholders.get(word, word) for word in shlex.split(command.replace("\n", " "))]
            if words[0] in ("model", "convert") and len(words) <= 2:
                words = ["model", "add-menu"]  # the command without its operation
            try:
                build_parser().parse_args(words)
            except SystemExit:
                pytest.fail(f"{topic}: besser {command}: {capsys.readouterr().err}")
            seen.add(words[0])
    assert {"info", "model", "apply", "guide", "run", "migrate", "plan", "component", "generators"} <= seen


def test_every_setting_that_a_topic_names_is_an_option_of_both_generators():
    named = {name for text in re.findall(r"^- (.*?):", guide_topic("settings", []), re.M)
             for name in re.findall(r"`(\w+)", text)} | {"http_methods", "remove_left_out", "tests"}
    assert {"extra_routes", "docker", "docs", "launcher", "list_search"} <= named
    for generator in ("backend", "web_app"):
        assert named <= set(get_generator(generator).options)


def test_the_code_of_the_topics_runs_on_the_example_of_the_guide(besser, write, tmp_path):
    pytest.importorskip("fastapi.testclient")
    assert besser("init").returncode == 0
    _example_removed(besser)
    assert besser("model", "batch", "-", stdin="\n".join(_operations(besser("guide").stdout))).returncode == 0
    assert besser("model", "add-attribute", "Invoice", "tax:float?", "--derived").returncode == 0
    code = besser("guide", "code").stdout
    computed = next(line for line in re.findall(r"`besser (model add-constraint [^`]+)`", code) if "tax" in line)
    assert "computes" in besser(*shlex.split(computed)).stdout
    write("backend/extensions.py", code.split("```python\n")[1].split("```")[0])
    write("tests/test_customers.py", besser("guide", "tests").stdout.split("```python\n")[1].split("```")[0])
    write("tests/test_invoices.py", """
        def test_invoices(client):
            assert client.post("/invoice/", json={"number": "1"}).status_code == 422
            assert client.post("/invoice/", json={"number": "1", "customer": 99}).status_code == 404
            customer = client.post("/customer/", json={"name": "Ada"}).json()
            assert set(customer) == {"customer", "invoices", "invoices_ids"}
            body = {"number": "1", "total": 10, "due": "2024-01-31", "customer": customer["customer"]["id"]}
            invoice = client.post("/invoice/", json=body).json()["invoice"]
            assert invoice["tax"] == 2 and invoice["customer_id"] == body["customer"] and invoice["status"] == "OPEN"
            paid = client.post(f"/invoice/{invoice['id']}/pay/").json()
            assert paid == {"id": invoice["id"], "status": "PAID", "customer": "Ada"}
            assert client.post("/invoice/99/pay/").status_code == 404
            assert client.post("/invoice/", json={**body, "total": 0, "status": "PAID"}).status_code == 422
            assert client.post("/customer/check/", json={"name": "Ada", "email": "a@b.org"}).json() == {"ok": True}
    """)

    run = besser("apply", output=None)

    assert run.returncode == 0, run.stdout + run.stderr
    # Three generated tests, and the two above.
    assert "tests: 5 passed" in run.stdout


def test_the_page_of_the_ui_topic_fits_the_generated_app(besser, tmp_path):
    """Each name it imports is exported where it says, and it looks like a generated page. That it compiles and shows
    the linked records needs Node.js, which this test does without."""
    assert besser("init", "--kind", "gui").returncode == 0
    lines = ["remove Book", "remove Author", *_operations(besser("guide").stdout)]
    assert besser("model", "batch", "-", stdin="\n".join(lines)).returncode == 0
    assert besser("build").returncode == 0
    topic = besser("guide", "ui").stdout
    page = topic.split("```tsx\n")[1].split("```")[0]
    source = tmp_path / "web_app" / "frontend" / "src"
    imports = re.findall(r'^import (?:type )?\{ (.+?) \} from "\./(.+?)"', page, re.M)
    assert {path for _, path in imports} == {"api/generated/client", "api/generated/types", "components/Navigation",
                                             "extensions.runtime"}
    for name, path in imports:
        file = next(file for suffix in (".ts", ".tsx") if (file := source / f"{path}{suffix}").is_file())
        assert re.search(rf"^export (const|interface|type) {name}\b", file.read_text(encoding="utf-8"), re.M), name
    types = (source / "api" / "generated" / "types.ts").read_text(encoding="utf-8")
    assert "customer: Customer | null;" in types.split("interface InvoiceDetailed ")[1].split("}")[0]
    generated = (source / "pages" / "Invoices.tsx").read_text(encoding="utf-8")
    for look in re.findall(r'className="[^"]+"', page):
        assert look in generated
    # The rows that add-screen shows unless it is told otherwise, which two runs took for the ten they were asked for.
    assert "5 rows a page unless `--rows 10`" in topic
    assert besser("model", "add-class", "Note", "text:str", "--screen").returncode == 0
    assert besser("build").returncode == 0
    assert '"rowsPerPage": 5,' in (source / "pages" / "Notes.tsx").read_text(encoding="utf-8")


def test_a_topic_names_the_folders_of_the_project(besser):
    outside = besser("guide", "code").stdout
    assert "`<backend>/extensions.py`" in outside
    assert outside.endswith("`<backend>`: the generated folder with `main_api.py`.\n")

    assert besser("init", "--kind", "gui").returncode == 0
    assert "`web_app/backend/extensions.py`" in besser("guide", "code").stdout
    assert "`web_app/backend/data/*.db`" in besser("guide", "run").stdout
    assert "`web_app/frontend/src/extensions.tsx`" in besser("guide", "ui").stdout
    for topic in TOPICS:
        run = besser("guide", topic, "--json")
        assert run.json["topic"] == topic and not re.search(r"<(backend|frontend)>|\{dir\}", run.json["guide"])


@pytest.mark.parametrize("kind, without", [("domain", {"pages", "ui", "agent"}), ("gui", {"agent"})])
def test_the_guide_lists_the_topics_of_the_project(kind, without, besser):
    assert besser("init", "--kind", kind).returncode == 0
    listed = re.findall(r"^- `(\w+)`: ", besser("guide").stdout, re.M)
    assert listed == [topic for topic in TOPICS if topic not in without]


def test_a_topic_that_does_not_exist_is_refused_with_the_list(besser):
    run = besser("guide", "classes")
    assert run.returncode == 2 and "did you mean 'besser guide model'?" in run.stderr
    assert all(topic in run.stderr for topic in TOPICS) and len(run.stderr) < 400
    for word in ("menu", "export", "csv", "button", "record", "summary"):
        assert "did you mean 'besser guide pages'?" in besser("guide", word).stderr, word
    assert "did you mean" not in besser("guide", "zzz").stderr


def test_several_topics_are_read_in_one_call(besser):
    """Before: a call for each, and "unrecognized arguments" for two."""
    assert besser("init").returncode == 0
    both = besser("guide", "code", "tests", "code")
    assert both.stdout == besser("guide", "code").stdout + "\n" + besser("guide", "tests").stdout
    assert besser("guide", "code", "tests", "--json").json["topic"] == "code tests"


# The bytes of AGENTS.md in a new project of 9.1.0 as it was before the command forms were in it.
@pytest.mark.parametrize("kind, before", [("domain", 2469), ("gui", 3145), ("nn", 908)])
def test_the_guide_has_the_frequent_forms_in_no_more_text(kind, before, besser, tmp_path):
    assert besser("init", "--kind", kind).returncode == 0
    guide = (tmp_path / "AGENTS.md").read_text()
    assert len(guide.encode()) <= before
    assert "`OK`" in guide and "is the check" in guide
    if kind == "nn":
        return
    assert "`besser run --check`. Start no server by hand." in guide
    forms = ["besser info --class X", "add-attribute", "set-attribute", "rename", "remove", "add-constraint",
             "besser guide TOPIC", "add-export", "add-summary"]
    pages = ["--rows", "--where", "order-columns", "add-screen Invoice --title Late", "add-action", "add-record-page"]
    for form in forms + (pages if kind == "gui" else []):
        assert form in guide, form


@pytest.mark.parametrize("kind", ["domain", "gui"])
def test_the_one_line_forms_of_the_guide_run_as_written(kind, besser):
    assert besser("init", "--kind", kind).returncode == 0
    if kind == "domain":
        _example_removed(besser)
    guide = besser("guide").stdout
    for line in _operations(guide):
        assert besser("model", *shlex.split(line)).returncode == 0
    single = [form.replace("URL", "http://localhost:8000/").removeprefix("besser model ")
              for form in re.findall(r"`([^`]+)`", guide.split("EOF\n```\n")[1].split("- Then")[0])]
    single = [form for form in single if re.match(r"(add|set|order|rename|remove)[- ]", form)]
    assert len(single) >= 7
    for form in single:
        run = besser("model", *shlex.split(form))
        assert run.returncode == 0, f"{form}\n{run.stderr}"


# The bytes of AGENTS.md in a new project before the topics, each request of an agent paying for all of them.
@pytest.mark.parametrize("kind, before", [("domain", 5580), ("gui", 8133), ("agent", 3743)])
def test_the_guide_in_a_new_project_is_at_most_half_as_long_as_it_was(kind, before, besser, tmp_path):
    assert besser("init", "--kind", kind).returncode == 0
    assert (tmp_path / "AGENTS.md").stat().st_size <= before / 2


# ── a guide the user edited ─────────────────────────────────────────────────


def _off(tmp_path) -> None:
    """Change besser.toml so that BESSER's guide is another one: the output gets a new folder."""
    config = tmp_path / "besser.toml"
    config.write_text(config.read_text().replace('dir = "backend"', 'dir = "api"'))


def test_a_guide_that_was_edited_is_kept(besser, tmp_path):
    assert besser("init").returncode == 0
    agents = tmp_path / "AGENTS.md"
    edited = agents.read_text().replace("- `tests`: ", "- Never deploy on Friday.\n- `tests`: ")
    agents.write_text(edited)

    # Nothing is missed while BESSER's guide is the one it wrote.
    assert besser("init", "--json").json["warnings"] == [] and agents.read_text() == edited
    _off(tmp_path)
    for command in ("init", "build"):
        run = besser(command, "--json").json
        assert agents.read_text() == edited and "AGENTS.md" not in run["files"]
        assert [said for said in run["warnings"] if "AGENTS.md was kept, as it was edited" in said]

    # The way out that the warning names.
    agents.write_text("# Ours\n")
    assert besser("init").returncode == 0
    assert agents.read_text().startswith("# Ours\n") and "`api/extensions.py`" in agents.read_text()


def test_a_guide_nobody_edited_follows_the_project(besser, tmp_path):
    assert besser("init").returncode == 0
    agents = tmp_path / "AGENTS.md"
    agents.write_bytes(agents.read_bytes().replace(b"\n", b"\r\n"))  # what git makes of it on Windows
    _off(tmp_path)

    run = besser("build", "--json").json

    assert "AGENTS.md" in run["files"] and not [said for said in run["warnings"] if "AGENTS.md" in said]
    assert "`api/extensions.py`" in agents.read_text() and "`backend/" not in agents.read_text()
    assert b"\n" not in agents.read_bytes().replace(b"\r\n", b"")


def test_a_guide_from_before_the_digest_is_kept_with_a_warning(besser, tmp_path):
    """Whether its owner edited it cannot be told."""
    assert besser("init").returncode == 0
    agents = tmp_path / "AGENTS.md"
    old = "<!-- besser-guide:begin -->\n## BESSER: model-driven code\n\nAn older guide.\n<!-- besser-guide:end -->\n"
    agents.write_text(old)

    run = besser("build", "--json").json

    assert agents.read_text() == old
    assert [said for said in run["warnings"] if "AGENTS.md was kept, as it may hold your edits" in said]


def test_the_warning_on_a_kept_guide_is_printed_once(besser, tmp_path, monkeypatch):
    """Before: in the output of every build and apply of a session."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    assert besser("init").returncode == 0
    agents = tmp_path / "AGENTS.md"
    agents.write_text(agents.read_text().replace("Never open", "NEVER open"))
    _off(tmp_path)
    edited, said = agents.read_bytes(), "AGENTS.md was kept, as it was edited"

    assert said in besser("build", output=None).stderr
    assert said not in besser("build", output=None).stderr and said not in besser("build").stderr
    assert said in besser("build", "-v").stderr and said in str(besser("build", "--json").json["warnings"])
    assert said in besser("init").stderr  # the command that the warning names
    assert agents.read_bytes() == edited

    agents.write_text(agents.read_text() + "\nOurs.\n")
    assert said in besser("build").stderr  # another file: said again, once
    assert said not in besser("build").stderr

