"""besser view: Mermaid text, an HTML page and an SVG image of a model."""

import json
import os
import re
import time
import webbrowser
from pathlib import Path

import pytest
import requests

import besser.cli
from besser.cli import view_command
from besser.cli.loading import load_models
from besser.cli.mermaid import DRAWN_KINDS, draw, escape

STARTERS = Path(besser.cli.__file__).parent / "starters"
SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>'

HOSTILE = '''
from besser.BUML.metamodel.structural import *
end = Class(name="end", attributes={Property(name="class", type=StringType, default_value='"]</pre><script>x()</script>')})
script = Class(name="</script><img/src=x>")
model = DomainModel(name="names", types={end, script}, associations={BinaryAssociation(name="a|b", ends={
    Property(name="style", type=end, multiplicity=Multiplicity(1, 1)),
    Property(name="click", type=script, multiplicity=Multiplicity(0, "*"))})})
'''


@pytest.fixture(autouse=True)
def nothing_outside(monkeypatch):
    """No browser, no render server and no mmdc, unless a test puts one there."""
    def refused(*_args, **_kwargs):
        raise requests.ConnectionError()

    monkeypatch.setattr(webbrowser, "open", lambda url: pytest.fail(f"opened {url}"))
    monkeypatch.setattr(requests, "post", refused)
    monkeypatch.setattr(view_command.shutil, "which", lambda name: None)
    monkeypatch.delenv("WME_NODE_SERVER_URL", raising=False)


def run(capsys, *arguments):
    """The exit status and the --json result of ``besser view``."""
    status = besser.cli.main(["view", *map(str, arguments), "--json"])
    return status, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("text, escaped", [
    ("Book", "Book"),
    ("a_b-c", "a_b-c"),
    ("__init__", "#95;#95;init#95;#95;"),
    ('say "hi" <b>', "say #34;hi#34; #60;b#62;"),
    ("a]|b;#x", "a#93;#124;b#59;#35;x"),
    ("two\nlines", "two lines"),
    ("école 日本", "école 日本"),
    ("\ud800x", "?x"),
])
def test_escape(text, escaped):
    assert escape(text) == escaped


@pytest.mark.parametrize("kind", DRAWN_KINDS)
def test_every_drawn_kind_has_a_diagram(kind):
    models = load_models(STARTERS / f"{kind}.py").of_kind(kind)
    text = draw(kind, models[0].model).text
    header = {"domain": "classDiagram", "object": "classDiagram", "state_machine": "stateDiagram-v2",
              "agent": "stateDiagram-v2"}.get(kind, "flowchart")
    assert text.startswith(header)
    assert len(text.splitlines()) > 3
    # The same file gives the same text, so a .mmd under version control changes only with its model.
    assert draw(kind, load_models(STARTERS / f"{kind}.py").of_kind(kind)[0].model).text == text


def test_domain_diagram(tmp_path, capsys):
    status, result = run(capsys, STARTERS / "domain.py", "-o", tmp_path / "new" / "library.mmd")
    assert (status, result["files"]) == (0, [(tmp_path / "new" / "library.mmd").as_posix()])
    text = (tmp_path / "new" / "library.mmd").read_text(encoding="utf-8")
    assert '  class n_Book["Book"] {\n    +title: str\n    +pages: int\n' in text
    assert '  n_Library "library 1" -- "books #42;" n_Book : library_books\n' in text


RICH = '''
from besser.BUML.metamodel.structural import *
one = Multiplicity(1, 1)
animal = Class("Animal", is_abstract=True, attributes={
    Property("code", StringType, is_id=True), Property("nick", StringType, is_optional=True),
    Property("tags", StringType, multiplicity=Multiplicity(0, "*"))},
    methods={Method("run", parameters=[Parameter("fast", BooleanType)], type=StringType)})
dog, toy, home = Class("Dog"), Class("Toy"), Class("Home")
toys = BinaryAssociation("toys", ends={Property("dog", dog, multiplicity=one, is_composite=True),
                                       Property("toys", toy, multiplicity=Multiplicity(0, "*"))})
lives = BinaryAssociation("lives", ends={Property("pet", dog, multiplicity=one, is_navigable=False),
                                         Property("home", home, multiplicity=one)})
walk = Association("walk", ends={Property("d", dog, multiplicity=one), Property("t", toy, multiplicity=one),
                                 Property("h", home, multiplicity=one)})
stay = AssociationClass("Stay", {Property("days", IntegerType)}, lives)
model = DomainModel("rich", types={animal, dog, toy, home, stay}, associations={toys, lives, walk},
                    generalizations={Generalization(general=animal, specific=dog)})
'''


def test_class_diagram_notation(tmp_path, write, capsys):
    """Each line was drawn by Mermaid 11, 12 and 13 as UML shows it."""
    status, _ = run(capsys, tmp_path / write("rich.py", RICH), "-o", tmp_path / "rich.mmd")
    text = (tmp_path / "rich.mmd").read_text(encoding="utf-8")
    assert status == 0
    for line in ("    <<abstract>>", "    +code: str #123;id#125;", "    +nick: str [0..1]", "    +tags: str [#42;]",
                 "    +run(fast: bool) str", "  n_Animal <|-- n_Dog", '  n_Dog "dog 1" *-- "toys #42;" n_Toy : toys',
                 '  n_Dog "pet 1" --> "home 1" n_Home : lives', "    <<association>>", '  n_walk -- "h 1" n_Home',
                 "  n_Stay .. n_Dog"):
        assert line in text.splitlines()


def test_a_parent_outside_the_model_shows_its_name(tmp_path, write, capsys):
    model = tmp_path / write("m.py", "from besser.BUML.metamodel.structural import *\nA, B = Class('A'), Class('B')\n"
                                     "g = Generalization(general=A, specific=B)\nm = DomainModel('m', types={B})\n")
    assert run(capsys, model, "-o", tmp_path / "m.mmd")[0] == 0
    assert '  class n_A["A"]' in (tmp_path / "m.mmd").read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize("model", ["DomainModel('m')", "ObjectModel('m')"])
def test_an_empty_class_diagram_has_the_statement_mermaid_needs(model, tmp_path, write, capsys):
    script = tmp_path / write("m.py", "from besser.BUML.metamodel.structural import *\n"
                                      f"from besser.BUML.metamodel.object import *\nm = {model}\n")
    assert run(capsys, script, "-o", tmp_path / "m.mmd")[0] == 0
    assert (tmp_path / "m.mmd").read_text(encoding="utf-8") == "classDiagram\n  direction TB\n"


LINKS = '''
from besser.BUML.metamodel.structural import *
from besser.BUML.metamodel.object import *
A = Class("A")
ends = [Property(f"e{i}", A, multiplicity=Multiplicity(0, "*")) for i in range(3)]
trio = Association("trio", ends=set(ends))
objects = [Object("first", A), Object("second", A), Object(None, A)]
Link("l", trio, [LinkEnd(f"x{i}", ends[i], objects[i]) for i in range(3)])
model = ObjectModel("m", objects=set(objects))
'''


def test_a_link_between_three_objects(tmp_path, write, capsys):
    status, result = run(capsys, tmp_path / write("m.py", LINKS), "-o", tmp_path / "m.mmd")
    assert status == 0, result
    lines = (tmp_path / "m.mmd").read_text(encoding="utf-8").splitlines()
    for line in ('  class n_trio["trio"] {', "    <<link>>", '  class n_A["#58; A"]', '  n_trio -- "x0" n_first_A',
                 '  n_trio -- "x2" n_A'):
        assert line in lines


def test_a_model_from_standard_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", (STARTERS / "domain.py").open(encoding="utf-8"))
    status, _ = run(capsys, "-", "-o", tmp_path / "x.html")
    assert status == 0 and "<h1>model</h1>" in (tmp_path / "x.html").read_text(encoding="utf-8")


def test_hostile_names_are_labels_only(tmp_path, write, capsys):
    model = tmp_path / write("names.py", HOSTILE)
    status, _ = run(capsys, model, "-o", tmp_path / "names.mmd")
    text = (tmp_path / "names.mmd").read_text(encoding="utf-8")
    assert status == 0
    assert 'class n_end["end"]' in text
    assert "<" not in text.replace("<<", "") and "|" not in text
    status, _ = run(capsys, model, "-o", tmp_path / "names.html")
    page = (tmp_path / "names.html").read_text(encoding="utf-8")
    assert status == 0
    assert page.count("<script") == page.count("</script>") == 2 and "<img" not in page


def test_html_draws_every_model_with_a_pinned_mermaid(tmp_path, capsys):
    status, result = run(capsys, STARTERS / "gui.py", "-o", tmp_path / "gui.html")
    page = (tmp_path / "gui.html").read_text(encoding="utf-8")
    assert status == 0
    assert [model["kind"] for model in result["models"]] == ["domain"]
    assert "gui model" in result["warnings"][0]
    assert re.search(r'src="https://cdn\.jsdelivr\.net/npm/mermaid@\d+\.\d+\.\d+/dist/mermaid\.min\.js" '
                     r'integrity="sha384-[\w+/]{64}" crossorigin="anonymous"', page)
    assert '"securityLevel": "strict"' in page
    assert run(capsys, STARTERS / "project.py", "-o", tmp_path / "p.html")[1]["warnings"] == []
    assert (tmp_path / "p.html").read_text(encoding="utf-8").count("<pre>") == 3


def test_one_diagram_per_file_is_chosen_with_use(tmp_path, write, capsys):
    target = tmp_path / "objects.mmd"
    status, result = run(capsys, STARTERS / "object.py", "-o", target)
    assert status == 2 and "--use" in result["errors"][0] and not target.exists()
    status, result = run(capsys, STARTERS / "object.py", "-o", target, "--use", "library_objects")
    assert status == 0 and result["models"][0]["kind"] == "object"
    twins = tmp_path / write("twins.py", "from besser.BUML.metamodel.structural import *\n"
                                         "a, b = DomainModel('same'), DomainModel('same')\n")
    status, result = run(capsys, twins, "-o", tmp_path / "t.mmd", "--use", "same")
    assert status == 2 and "names of their own" in result["errors"][0]
    status, result = run(capsys, STARTERS / "object.py", "-o", target, "--use", "nothing")
    assert status == 2 and "no model named nothing" in result["errors"][0]


def test_use_is_repeated_for_a_page_of_several(tmp_path, write, capsys):
    """Before, the last --use won and the others were dropped without a word."""
    three = tmp_path / write("three.py", "from besser.BUML.metamodel.structural import *\n"
                                         "a, b, c = DomainModel('A'), DomainModel('B'), DomainModel('C')\n")
    status, result = run(capsys, three, "-o", tmp_path / "t.html", "--use", "A", "--use", "C")
    assert status == 0 and [model["name"] for model in result["models"]] == ["a", "c"]
    status, result = run(capsys, three, "-o", tmp_path / "t.mmd", "--use", "A", "--use", "C")
    assert status == 2 and result["errors"][0].startswith("--use names 2 models to draw (a (DomainModel")


def test_refusals(tmp_path, capsys):
    assert run(capsys, STARTERS / "domain.py", "-o", tmp_path / "x.png")[0] == 2
    assert run(capsys, tmp_path / "missing.py")[0] == 2
    # An empty name is a script's unset variable, not a page to open.
    assert run(capsys, STARTERS / "domain.py", "-o", "")[0] == 2
    (tmp_path / "file").touch()
    status, result = run(capsys, STARTERS / "domain.py", "-o", tmp_path / "file" / "x.html")
    assert status == 2 and "file is a file" in result["errors"][0]
    status, result = run(capsys, STARTERS / "gui.py", "--use", "library_gui")
    assert status == 2 and "no model to draw" in result["errors"][0]


def test_without_output_the_page_opens_only_for_a_person(monkeypatch, capsys):
    status, result = run(capsys, STARTERS / "domain.py")  # --json: the fixture fails on a browser
    assert status == 0 and not result["opened"] and Path(result["output"]).is_file()

    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.setenv("CI", "true")
    assert besser.cli.main(["view", str(STARTERS / "domain.py")]) == 0 and opened == []
    monkeypatch.delenv("CI")
    assert besser.cli.main(["view", str(STARTERS / "domain.py")]) == 0
    assert len(opened) == 1 and opened[0].startswith("file://") and opened[0].endswith("/domain.html")
    assert "opened in the browser" in capsys.readouterr().out


def test_svg_without_a_renderer_names_the_ways(tmp_path, capsys):
    status, result = run(capsys, STARTERS / "domain.py", "-o", tmp_path / "x.svg")
    assert status == 2 and not (tmp_path / "x.svg").exists()
    for way in ("WME_NODE_SERVER_URL", "mmdc", ".html"):
        assert way in result["errors"][0]


class Answer:
    status_code = 200

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


@pytest.mark.parametrize("starter, use, kind", [
    ("domain", "library_model", "ClassDiagram"), ("object", "library_objects", "ObjectDiagram"),
    ("agent", "library_agent", "AgentDiagram"), ("state_machine", "order_lifecycle", "StateMachineDiagram"),
    ("bpmn", "order_model", "BPMNDiagram"),
])
def test_svg_from_the_editor_server(starter, use, kind, tmp_path, monkeypatch, capsys):
    pytest.importorskip("fastapi")
    sent = []
    monkeypatch.setenv("WME_NODE_SERVER_URL", "http://render.test:1/")
    monkeypatch.setattr(requests, "post", lambda url, **given: sent.append((url, given["json"])) or Answer({"svg": SVG}))
    status, result = run(capsys, STARTERS / f"{starter}.py", "--use", use, "-o", tmp_path / "x.svg")
    assert (status, result["renderer"], result["warnings"]) == (0, "editor", [])
    assert sent[0][0] == "http://render.test:1/api/svg"
    assert sent[0][1]["model"]["type"] == kind and sent[0][1]["model"]["nodes"]
    assert (tmp_path / "x.svg").read_text(encoding="utf-8") == SVG


def test_svg_from_mmdc_when_the_named_server_fails(tmp_path, monkeypatch, capsys):
    commands = []

    def mmdc(command, cwd, _timeout):
        commands.append(command)
        assert Path(cwd, "in.mmd").read_text(encoding="utf-8").startswith("classDiagram")
        Path(cwd, "out.svg").write_text(SVG, encoding="utf-8")
        return 0, ""

    monkeypatch.setenv("WME_NODE_SERVER_URL", "http://render.test:1")
    monkeypatch.setattr(view_command.shutil, "which", lambda name: "/bin/mmdc")
    monkeypatch.setattr(view_command.commands, "_run_tests", mmdc)
    status, result = run(capsys, STARTERS / "domain.py", "-o", tmp_path / "x.svg")
    assert (status, result["renderer"]) == (0, "mmdc")
    assert "not by the editor's render server" in result["warnings"][0]
    assert commands == [["/bin/mmdc", "-i", "in.mmd", "-o", "out.svg", "-c", "config.json"]]


def test_mmdc_failure_is_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(view_command.shutil, "which", lambda name: "/bin/mmdc")
    monkeypatch.setattr(view_command.commands, "_run_tests", lambda *_args: (1, "no browser"))
    status, result = run(capsys, STARTERS / "kg.py", "-o", tmp_path / "x.svg")
    assert status == 1 and "exit status 1): no browser" in result["errors"][0]


@pytest.mark.skipif(os.name == "nt", reason="the stand-in for mmdc is a shell script")
def test_mmdc_over_its_time_is_stopped_with_its_browser(tmp_path, monkeypatch, capsys):
    """The stand-in's child, as mmdc's browser, writes a file if it outlives it."""
    alive, script = tmp_path / "alive", tmp_path / "mmdc"
    script.write_text(f"#!/bin/sh\n(sleep 3; touch '{alive}') &\nwait\n", encoding="utf-8")
    script.chmod(0o755)
    monkeypatch.setattr(view_command.shutil, "which", lambda name: str(script))
    monkeypatch.setattr(view_command, "_MMDC_TIMEOUT_SECONDS", 1)
    status, result = run(capsys, STARTERS / "kg.py", "-o", tmp_path / "x.svg")
    assert status == 1 and "stopped" in result["errors"][0]
    time.sleep(3)
    assert not alive.exists()


def test_a_big_mmd_warns_about_the_limits(tmp_path, write, capsys):
    model = tmp_path / write("big.py", "from besser.BUML.metamodel.kg import *\n"
                            "n = [KGClass(id=f'n{i}', label=f'n{i}') for i in range(2)]\n"
                            "g = KnowledgeGraph('g', nodes=set(n), edges={KGEdge(id=f'e{i}', source=n[0], "
                            "target=n[1], label='x') for i in range(501)})\n")
    assert "default limits" in run(capsys, model, "-o", tmp_path / "x.mmd")[1]["warnings"][0]
    assert run(capsys, model, "-o", tmp_path / "x.html")[1]["warnings"] == []
