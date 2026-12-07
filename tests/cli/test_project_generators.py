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
    assert listed.stdout.splitlines()[-1].endswith(", notes")  # regenerable, by its class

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
    guide = (tmp_path / "AGENTS.md").read_text(encoding="utf-8")
    assert "## Notes\n`out/` holds one `.txt` per class" in guide
    assert "extensions.py" not in guide and "{dir}" not in guide
    assert besser("guide").stdout.startswith("## Notes\n")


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
    # However -c is spelled (argparse takes --conf and -cFILE too), with its path read from that file.
    (tmp_path / "project").mkdir()
    for name in ("besser.toml", "library.py", "tools"):
        (tmp_path / name).rename(tmp_path / "project" / name)
    for spelling in (["-c", "project/besser.toml"], ["--conf=project/besser.toml"], ["-cproject/besser.toml"]):
        built = besser("build", *spelling, output=None)
        assert built.returncode == 0, built.stdout + built.stderr
    assert (tmp_path / "project" / "out" / "Book.txt").is_file()


def test_another_folder_does_not_know_the_generator(project, besser, write):
    write("elsewhere/besser.toml", 'model = "../library.py"\n[output.a]\ngenerator = "notes"\ndir = "o"\n')
    unknown = besser("build", "-c", "elsewhere/besser.toml")
    assert unknown.returncode == 2 and "unknown generator 'notes'" in unknown.stderr
