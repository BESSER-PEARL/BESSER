"""A generator that is not BESSER's, declared in ``besser.toml`` (``[generator.NAME]``)."""

import importlib.util

import pytest

needs_pygit2 = pytest.mark.skipif(importlib.util.find_spec("pygit2") is None,
                                  reason='regenerate merges with pygit2: pip install "besser[regen]"')

# One file per class, the same from run to run; its guide names the output's folder.
GENERATOR = '''
import os

from besser.generators import GeneratorInterface


class NotesGenerator(GeneratorInterface):
    """Writes ``<Class>.txt`` with the class's attribute names."""

    regenerable = True
    agent_guide = """## Notes
`{dir}/` holds one `.txt` per class: never edit them, change the model with `besser model`.
"""

    def __init__(self, model, output_dir=None, shout=False):
        super().__init__(model, output_dir)
        self.shout = shout

    def generate(self):
        folder = self.build_generation_dir()
        for cls in sorted(self.model.get_classes(), key=lambda c: c.name):
            names = ", ".join(sorted(attribute.name for attribute in cls.attributes))
            with open(os.path.join(folder, f"{cls.name}.txt"), "w", encoding="utf-8") as file:
                file.write((names.upper() if self.shout else names) + "\\n")


class NotAGenerator:
    pass
'''

CONFIG = '''
model = "library.py"

[output.notes]
generator = "notes"
dir = "out"

[generator.notes]
class = "my_generators.notes:NotesGenerator"
path = "tools"
label = "one text file per class"
options = { shout = { type = "boolean", default = false, description = "upper case" } }
'''


@pytest.fixture
def project(model, write):
    """The library model, the generator in ``tools/`` and a ``besser.toml`` that declares and uses it."""
    write("tools/my_generators/__init__.py", "")
    write("tools/my_generators/notes.py", GENERATOR)
    write("besser.toml", CONFIG)


def test_a_generator_of_the_project_is_listed_and_built(project, besser, tmp_path):
    # Before: 'unknown generator', so a project with its own generator wrote a second command line
    # beside 'besser' (about 700 lines) to keep the model commands and the apply loop.
    listed = besser("generators")
    assert "notes  [domain]  one text file per class" in listed.stdout
    assert "    --option shout=true|false  (default: false)" in listed.stdout
    assert listed.stdout.splitlines()[-1].endswith("(not looked at: notes)")  # whether it can regenerate
    entry = next(entry for entry in besser("generators", "--json").json["generators"] if entry["id"] == "notes")
    assert entry["supports_regenerate"] is None

    built = besser("build", output=None)
    assert built.returncode == 0, built.stdout + built.stderr
    assert (tmp_path / "out" / "Book.txt").read_text(encoding="utf-8") == "pages, title\n"


def test_its_options_are_those_it_declares(project, besser, write, tmp_path):
    assert besser("generate", "notes", "library.py", "-o", "loud", "--option", "shout=true").returncode == 0
    assert (tmp_path / "loud" / "Book.txt").read_text(encoding="utf-8") == "PAGES, TITLE\n"
    refused = besser("generate", "notes", "library.py", "-o", "other", "--option", "quiet=true")
    assert refused.returncode == 2
    assert "unknown option(s) for the 'notes' generator: quiet (it takes shout)" in refused.stderr


@needs_pygit2
def test_a_model_change_is_merged_into_its_output(project, besser, tmp_path):
    assert besser("build").returncode == 0
    (tmp_path / "out" / "Library.txt").write_text("name\nmine\n", encoding="utf-8")  # a hand edit
    assert besser("model", "-f", "library.py", "add-attribute", "Book", "isbn:str").returncode == 0
    again = besser("build", output=None)
    assert again.returncode == 0, again.stdout + again.stderr
    assert (tmp_path / "out" / "Book.txt").read_text(encoding="utf-8") == "isbn, pages, title\n"
    assert (tmp_path / "out" / "Library.txt").read_text(encoding="utf-8") == "name\nmine\n"


def test_the_guide_is_the_generators_own(project, besser, tmp_path):
    # Before: 'besser build' wrote the lines on BESSER's backend over the guide of a project whose code
    # another generator writes.
    assert besser("init").returncode == 0  # keeps the besser.toml there is, writes AGENTS.md
    before = besser("guide")
    assert before.stdout.startswith("## BESSER") and "how the generator of out works" in before.stderr
    assert besser("build").returncode == 0
    guide = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "## Notes\n`out/` holds one `.txt` per class" in guide
    assert "extensions.py" not in guide and "{dir}" not in guide
    after = besser("guide")
    assert after.stdout.startswith("## Notes\n") and after.stderr == ""
    # ... and it stays when these files are written again without running the generator.
    assert besser("init").returncode == 0
    assert (tmp_path / "AGENTS.md").read_text(encoding="utf-8") == guide


def test_looking_at_a_project_runs_none_of_its_code(project, besser, write, tmp_path):
    # Its generator, and a module of its folder that stands in for one that is not installed.
    mark = "import pathlib\npathlib.Path(__file__).with_name('ran').touch()\n"
    write("tools/my_generators/__init__.py", mark)
    write("tools/bocl.py", mark)
    assert besser("convert", "library.py", "-o", "library.json").returncode == 0
    write("besser.toml", CONFIG.replace('"library.py"', '"library.json"'))
    for command in (["generators"], ["generators", "--json"], ["guide"], ["info", "library.json"],
                    ["info", "library.json", "--class", "Book"], ["validate", "library.json"], ["init"],
                    ["new", "second.py"], ["new", "--list"]):
        run = besser(*command)
        assert run.returncode == 0, run.stderr
    assert not list(tmp_path.rglob("ran"))
    assert besser("build").returncode == 0
    assert (tmp_path / "tools/my_generators/ran").exists()


def test_a_class_that_does_not_load_is_the_projects_to_fix(project, besser, write):
    write("besser.toml", CONFIG.replace("notes:NotesGenerator", "nots:NotesGenerator"))
    missing = besser("build")
    assert missing.returncode == 2 and "Traceback" not in missing.stderr
    assert ("the 'notes' generator of besser.toml cannot be loaded: my_generators.nots:NotesGenerator: "
            "ModuleNotFoundError") in missing.stderr
    write("besser.toml", CONFIG.replace("notes:NotesGenerator", "notes:NotAGenerator"))
    wrong = besser("build")
    assert wrong.returncode == 2
    assert "is not a generator: my_generators.notes:NotAGenerator must be a subclass" in wrong.stderr
    # ... and the commands that only list the generators still answer.
    assert besser("generators").returncode == 0


@needs_pygit2
def test_a_class_that_stops_loading_keeps_the_folder_and_the_guide(project, besser, write, tmp_path):
    # Before: the build said "set 'overwrite = true'", which discards the edits made in the folder, and
    # put the guide to BESSER's backend in AGENTS.md.
    assert besser("init").returncode == 0 and besser("build").returncode == 0
    guide = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    write("besser.toml", CONFIG.replace("notes:NotesGenerator", "notes:Gone"))
    failed = besser("build")
    assert failed.returncode == 2 and "cannot be loaded" in failed.stderr and "overwrite" not in failed.stderr
    assert (tmp_path / "AGENTS.md").read_text(encoding="utf-8") == guide


def test_a_configuration_that_does_not_load_is_named(project, besser, write):
    # Before: only "unknown generator 'notes'", for a typo in its table.
    write("besser.toml", CONFIG + 'optionz = 1\n')
    run = besser("generate", "notes", "library.py", "-o", "g")
    assert run.returncode == 2
    assert ("unknown generator 'notes'" in run.stderr
            and "the generators of besser.toml were not read: besser.toml: [generator.notes]: unknown key optionz"
            in run.stderr)


def test_the_folder_of_a_generator_does_not_replace_a_module_of_python(project, besser, write):
    # Its folder is searched after the installed packages: a pkgutil.py there broke 'validate'.
    write("tools/pkgutil.py", "raise RuntimeError('the project folder stood in for the standard library')\n")
    assert besser("validate", "library.py").returncode == 0
    assert besser("build").returncode == 0


def test_the_configuration_of_another_folder_brings_its_generators(project, besser, tmp_path):
    # However -c is spelled (--config and -cFILE too), with its path read from that file.
    (tmp_path / "project").mkdir()
    for name in ("besser.toml", "library.py", "tools"):
        (tmp_path / name).rename(tmp_path / "project" / name)
    for spelling in (["-c", "project/besser.toml"], ["--config=project/besser.toml"], ["-cproject/besser.toml"]):
        built = besser("build", *spelling, output=None)
        assert built.returncode == 0, built.stdout + built.stderr
    assert (tmp_path / "project" / "out" / "Book.txt").is_file()


def test_another_folder_does_not_know_the_generator(project, besser, write):
    write("elsewhere/besser.toml", 'model = "../library.py"\n[output.a]\ngenerator = "notes"\ndir = "o"\n')
    unknown = besser("build", "-c", "elsewhere/besser.toml")
    assert unknown.returncode == 2 and "unknown generator 'notes'" in unknown.stderr


# ── what a generator says of a model and of a class (check_model, describe_class) ──

# The notes generator, for classes without methods; it names the routes and the code its output has.
STRICT_GENERATOR = '''
from my_generators.notes import NotesGenerator


class StrictGenerator(NotesGenerator):

    @classmethod
    def check_model(cls, model, shout=False):
        if any(c.name == "Crash" for c in model.get_classes()):
            raise RuntimeError("a defect of the generator")
        return [f"class {c.name}: methods are not generated (write the behaviour in custom/backend.py)"
                for c in sorted(model.get_classes(), key=lambda c: c.name) if c.methods]

    @classmethod
    def describe_class(cls, model, class_, shout=False):
        x = class_.name.lower()
        ends = [f"GET /{x}/{{id}}/{end.name}/" for end in sorted(class_.association_ends(), key=lambda e: e.name)
                if end.multiplicity.max > 1]
        return {"routes": [f"POST /{x}/", f"GET /{x}/", f"GET /{x}/{{id}}/", *ends],
                "code": [f"models.{class_.name} (`from app import models`)", "`from app.database import get_db`"]}
'''

STRICT_CONFIG = CONFIG.replace('generator = "notes"', 'generator = "strict"') + '''
[generator.strict]
class = "my_generators.strict:StrictGenerator"
path = "tools"
options = { shout = { type = "boolean", default = false } }
'''


@pytest.fixture
def strict(project, write, tmp_path):
    """The project, built by a generator of its own that checks the model and describes a class."""
    write("tools/my_generators/strict.py", STRICT_GENERATOR)
    write("besser.toml", STRICT_CONFIG)
    return tmp_path / "library.py"


def test_a_generator_refuses_a_change_when_the_model_command_runs(strict, besser):
    # Before: the model command answered "added method ..." and the build refused the model afterwards,
    # with no command to take the change back: one session ran 'git checkout model.py' 23 times.
    before = strict.read_text(encoding="utf-8")
    refused = besser("model", "add-method", "Book", "shorten()")
    assert refused.returncode == 1, refused.stdout + refused.stderr
    assert ("the 'strict' generator (output notes) cannot generate this: class Book: methods are not generated "
            "(write the behaviour in custom/backend.py)") in refused.stderr
    assert "library.py not changed" in refused.stderr and strict.read_text(encoding="utf-8") == before
    # ... in a batch too, whatever its other lines do; what the generator takes is written.
    refused = besser("model", "batch", stdin="add-attribute Book isbn:str\nadd-method Book shorten()\n")
    assert refused.returncode == 1 and strict.read_text(encoding="utf-8") == before
    done = besser("model", "add-attribute", "Book", "isbn:str", output=None)
    assert done.returncode == 0 and done.stdout == "library.py: added Book.isbn:str\n" and done.stderr == ""


def test_a_model_the_generator_refused_already_can_still_be_changed(strict, besser, write):
    # Only what a change adds is refused: otherwise no command could repair the model.
    write("besser.toml", CONFIG)  # the generator without a check takes the method
    assert besser("model", "add-method", "Book", "shorten()").returncode == 0
    write("besser.toml", STRICT_CONFIG)
    other = besser("model", "add-attribute", "Book", "isbn:str")
    assert other.returncode == 0, other.stderr
    assert "warning: the 'strict' generator (output notes) cannot generate this: class Book: methods" in other.stderr
    again = besser("model", "add-method", "Library", "open()")
    assert again.returncode == 1 and "class Library: methods are not generated" in again.stderr
    assert "class Book" not in again.stderr  # not what this change adds
    repaired = besser("model", "remove", "Book.shorten")
    assert repaired.returncode == 0 and repaired.stderr == ""


def test_a_check_that_fails_does_not_stop_the_change(strict, besser):
    run = besser("model", "add-class", "Crash", "name:str")
    assert run.returncode == 0 and "Traceback" not in run.stderr
    assert ("warning: the 'strict' generator (output notes) could not check the model: RuntimeError: "
            "a defect of the generator") in run.stderr


def test_a_generator_without_a_check_takes_every_valid_model(project, besser):
    run = besser("model", "add-method", "Book", "shorten()")
    assert run.returncode == 0 and "warning" not in run.stderr


def test_info_describes_a_class_as_the_projects_generator_writes_it(strict, besser):
    # Before: the routes and the names of BESSER's backend whatever writes the project's code; a session
    # went looking for a pydantic_classes.py that its generator does not write.
    run = besser("info", "library.py", "--class", "Library")
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines()[-2:] == [
        "  strict routes: POST|GET /library/, GET /library/{id}/, GET /library/{id}/books/",
        "  strict code: models.Library (`from app import models`), `from app.database import get_db`",
    ]
    assert "backend" not in run.stdout and "pydantic_classes" not in run.stdout
    entry = besser("info", "library.py", "--class", "Library", "--json").json["classes"][0]
    assert entry["backend_endpoints"] == [] and entry["backend_code"] == []
    assert entry["generators"] == {"strict": {
        "routes": ["POST /library/", "GET /library/", "GET /library/{id}/", "GET /library/{id}/books/"],
        "code": ["models.Library (`from app import models`)", "`from app.database import get_db`"]}}
    # The whole model no longer lists the routes of a backend the project does not have.
    assert "backend routes" not in besser("info", "library.py").stdout


def test_info_keeps_the_backend_of_besser_beside_a_generator_of_the_project(strict, besser, write):
    write("besser.toml", STRICT_CONFIG + '\n[output.api]\ngenerator = "backend"\ndir = "api"\n')
    lines = besser("info", "library.py", "--class", "Book").stdout.splitlines()
    assert lines[-5].startswith("  backend routes: POST|GET /book/, ")
    assert lines[-4] == "  backend code: sql_alchemy.Book (table book), pydantic_classes.BookCreate, database.get_db"
    assert lines[-3].startswith("  backend answers: GET /book/, GET /book/search/: [object, ...]; ")
    assert lines[-2] == "  strict routes: POST|GET /book/, GET /book/{id}/"
    assert "backend routes per class X" in besser("info", "library.py").stdout


def test_info_of_a_generator_that_describes_nothing_has_no_routes(project, besser):
    # Not those of BESSER's backend, which the project does not have.
    run = besser("info", "library.py", "--class", "Book")
    assert run.returncode == 0 and "class Book" in run.stdout and "backend" not in run.stdout
    assert "generators" not in besser("info", "library.py", "--class", "Book", "--json").json["classes"][0]
    assert "backend routes" not in besser("info", "library.py").stdout


# A generator that reads the GUI model too: it draws cards, not their filters.
PAGES_GENERATOR = '''
from besser.BUML.metamodel.gui import MetricCard
from besser.generators import GeneratorInterface


def _elements(container):
    for element in getattr(container, "view_elements", None) or ():
        yield element
        yield from _elements(element)


class PagesGenerator(GeneratorInterface):

    def __init__(self, model, gui_model, output_dir=None):
        super().__init__(model, output_dir)
        self.gui_model = gui_model

    def generate(self):
        self.build_generation_dir()

    @classmethod
    def check_model(cls, model, gui_model):
        return [f"card {element.metric_title!r}: a filter is not drawn"
                for module in gui_model.modules for screen in module.screens for element in _elements(screen)
                if isinstance(element, MetricCard) and element.data_binding.filter_expression]
'''


def test_the_check_reads_the_models_the_generator_reads(besser, write, tmp_path):
    assert besser("init", "--kind", "gui").returncode == 0
    write("tools/pages.py", PAGES_GENERATOR)
    write("besser.toml", 'model = "model.py"\n[output.app]\ngenerator = "pages"\ndir = "app"\n'
                         '[generator.pages]\nclass = "pages:PagesGenerator"\npath = "tools"\n'
                         'models = ["domain", "gui"]\n')
    assert besser("model", "add-page", "Overview", "--route", "/home").returncode == 0
    refused = besser("model", "add-card", "/home", "Long", "count:Book", "--where", "pages > 300")
    assert refused.returncode == 1
    assert "the 'pages' generator (output app) cannot generate this: card 'Long': a filter is not drawn" in refused.stderr
    assert besser("model", "add-card", "/home", "Books", "count:Book").returncode == 0
    assert "card 'Books' (count:Book)" in besser("info", "model.py").stdout


# What 'besser build NAME' says when it left out the generator that writes out/.
GUIDE_LEFT = "the guide in AGENTS.md was left as it is and can be out of date: the generator of out was not run"
BUILD_ALL = ". 'besser build' without a name brings it up to date"
SCHEMAS = '\n[output.schemas]\ngenerator = "jsonschema"\ndir = "schemas"\n'


def test_building_another_output_does_not_run_the_projects_generator(project, besser, write, tmp_path):
    """Before: its class was imported to write the guide."""
    write("tools/my_generators/notes.py", "import pathlib\npathlib.Path('ran').touch()\n"
          + GENERATOR.replace("    regenerable = True\n", "    regenerable = True\n    extension_file = 'own.txt'\n"))
    write("besser.toml", CONFIG + SCHEMAS)
    assert besser("init").returncode == 0
    alone = besser("build", "schemas", output=None)  # as a pipe gets it
    assert alone.returncode == 0 and f"warning: {GUIDE_LEFT}{BUILD_ALL}\n" in alone.stderr
    assert (tmp_path / "schemas").exists() and not (tmp_path / "ran").exists()

    # What a build that ran it wrote about its output stays.
    assert besser("build").returncode == 0 and (tmp_path / "ran").exists()
    written = [(tmp_path / name).read_text(encoding="utf-8") for name in ("AGENTS.md", ".ignore")]
    assert "## Notes" in written[0] and "/out/*\n!/out/own.txt\n" in written[1]
    (tmp_path / "ran").unlink()
    write("besser.toml", (tmp_path / "besser.toml").read_text(encoding="utf-8").replace('"schemas"', '"dto"'))
    assert besser("build", "schemas").returncode == 0 and not (tmp_path / "ran").exists()
    assert (tmp_path / "AGENTS.md").read_text(encoding="utf-8") == written[0]
    assert (tmp_path / ".ignore").read_text(encoding="utf-8") == written[1].replace("/schemas/", "/dto/")


@pytest.mark.parametrize("built_before", [False, True])
@pytest.mark.parametrize("other", ["jsonschema", "backend"])
def test_the_guide_to_the_projects_own_backend_stays(project, besser, write, tmp_path, other, built_before):
    """Before: all it says of the API was gone, without a warning."""
    write("tools/my_generators/notes.py", "from besser.generators.backend.backend_generator import BackendGenerator\n"
          "\n\nclass NotesGenerator(BackendGenerator):\n    pass\n")
    write("besser.toml", CONFIG.replace("options =", "# options =") + SCHEMAS.replace("jsonschema", other))
    assert besser("init").returncode == 0
    if built_before:
        built = besser("build")
        assert built.returncode == 0 and "the guide in" not in built.stderr
    before = (tmp_path / "AGENTS.md").read_bytes()
    assert b"`besser migrate`" in before

    alone = besser("build", "schemas", "--json")
    assert alone.returncode == 0 and alone.json["warnings"] == [GUIDE_LEFT + BUILD_ALL]
    assert (tmp_path / "AGENTS.md").read_bytes() == before


def test_a_generator_that_does_not_load_leaves_the_guide(project, besser, write, tmp_path):
    """Before: it said to run 'besser build', which had just failed."""
    write("besser.toml", CONFIG + SCHEMAS)
    assert besser("init").returncode == 0 and besser("build").returncode == 0
    before = (tmp_path / "AGENTS.md").read_bytes()
    write("tools/my_generators/notes.py", "import not_installed_here\n")
    for names in ([], ["notes"]):
        failed = besser("build", *names, "--json")
        assert failed.returncode == 2 and failed.json["warnings"] == [GUIDE_LEFT]
        assert (tmp_path / "AGENTS.md").read_bytes() == before


def test_a_build_that_ran_every_generator_of_the_project_writes_the_guide(project, besser, write, tmp_path):
    """Its other output needs no build of its own for it."""
    write("besser.toml", CONFIG + SCHEMAS.replace("jsonschema", "notes"))
    assert besser("init").returncode == 0
    assert besser("build", "notes", "--json").json["warnings"] == []
    guide = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "`out/` holds one" in guide and "`schemas/` holds one" in guide


def test_building_one_of_bessers_outputs_brings_the_guide_up_to_date(besser, model, write, tmp_path):
    config = 'model = "library.py"\n[output.api]\ngenerator = "backend"\ndir = "api"\n' + SCHEMAS
    write("besser.toml", config)
    assert besser("init").returncode == 0
    write("besser.toml", config.replace('dir = "api"', 'dir = "service"'))
    alone = besser("build", "schemas", "--json")
    assert alone.returncode == 0 and alone.json["warnings"] == []
    guide = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "`service/extensions.py`" in guide and "`api/" not in guide


_FILL = ('add-class Keeper name:str\nadd-class Animal nickname:str\n'
         'add-association care "animals:Animal[*]" "keeper:Keeper[1]"\n')


@needs_pygit2
@pytest.mark.parametrize("kind, pages", [("domain", ""), ("gui", "add-screen Keeper\nadd-screen Animal\n")])
def test_init_empty_makes_a_project_that_only_commands_fill(besser, tmp_path, kind, pages):
    started = besser("init", "--kind", kind, "--empty", output=None)
    assert started.returncode == 0 and "model.py is empty: fill it with 'besser model batch'" in started.stdout
    assert besser("apply").returncode == 0  # as it is ...
    filled = besser("model", "batch", "-", stdin=_FILL + pages)
    assert filled.returncode == 0, filled.stderr
    assert besser("validate", "--strict").returncode == 0
    applied = besser("apply")  # ... and filled
    assert applied.returncode == 0, applied.stdout + applied.stderr
    assert list(tmp_path.glob("**/main_api.py"))


def test_init_empty_keeps_a_model_and_is_refused_for_a_kind_without_it(besser, tmp_path):
    refused = besser("init", "--kind", "nn", "--empty")
    assert refused.returncode == 2 and "--empty is for --kind domain and gui" in refused.stderr
    assert not list(tmp_path.iterdir())
    besser("init")
    before = (tmp_path / "model.py").read_text()
    kept = besser("init", "--empty")
    assert kept.returncode == 0 and "is empty" not in kept.stdout
    assert (tmp_path / "model.py").read_text() == before


def test_validate_and_apply_warn_about_a_page_that_would_look_broken(besser, tmp_path):
    besser("init", "--kind", "gui")
    model = tmp_path / "model.py"
    model.write_text(model.read_text() + """
from besser.BUML.metamodel.gui import MetricCard

def page(name, route, *elements):
    return Screen(name=name, description=name, route_path=route, view_elements=set(elements))

library_gui.modules = {Module(name="library_module", screens={
    author_screen, book_screen,
    page("Broken", "/a#b", MetricCard(name="total"), Table(name="bare", data_binding=DataBinding(domain_concept=book))),
    page("Query", "/sales?year=1"), page("Bare", "sales"), page("Encoded", "/my%20sales"),
    page("Fine", "/Deal lines/2026", MetricCard(name="ok", title="Books")),
})}
""")
    expected = ["card total shows the placeholder 'Metric Title'", "table bare has no columns",
                "screen Broken: the browser does not find its page at route_path '/a#b'", "'/sales?year=1'", "'sales'",
                "'/my%20sales'"]
    checked = besser("validate", "model.py", output=None)
    assert checked.returncode == 0 and "OK: 0 errors, 6 warnings" in checked.stdout
    applied = besser("apply", output=None)
    for run in (checked, applied):
        assert all(text in run.stderr for text in expected), run.stderr
    assert applied.returncode == 0


@pytest.mark.parametrize("command", [("validate", "model.py"), ("apply",)])
def test_a_hand_written_model_that_fails_names_besser_model_in_one_line(besser, tmp_path, command):
    besser("init", "--kind", "gui")
    model = tmp_path / "model.py"
    model.write_text(model.read_text().replace("    Button,\n", "    Button,\n    Card,\n", 1))
    run = besser(*command, output=None)
    line, = run.stderr.strip().splitlines()
    assert run.returncode == 2 and "cannot import name 'Card'" in line
    assert "'besser init --kind gui --empty'" in line and "with 'besser model'" in line

    # What the line says to do works.
    model.rename(tmp_path / "old.txt")
    assert besser("init", "--kind", "gui", "--empty").returncode == 0
    assert besser("model", "batch", "-", stdin=_FILL).returncode == 0


def test_a_script_that_is_no_model_keeps_its_own_error(besser, write):
    run = besser("validate", write("tool.py", "import nothing_here\n"), output=None)
    assert "No module named 'nothing_here'" in run.stderr and "besser model" not in run.stderr
