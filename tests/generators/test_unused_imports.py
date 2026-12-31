"""Generated code imports, defines and installs only what it uses, and a project that has more keeps it."""

import ast

import pytest

from besser.BUML.metamodel.gui import GUIModel, Module, Screen
from besser.BUML.metamodel.gui.dashboard import Map
from besser.BUML.metamodel.state_machine import Body
from besser.BUML.metamodel.state_machine.agent import Agent, AgentReply
from besser.BUML.metamodel.structural import (
    Class, DateType, DomainModel, Enumeration, EnumerationLiteral, IntegerType, Method, Multiplicity, Property, StringType,
)
from besser.generators.agents.baf_generator import BAFGenerator
from besser.generators.backend import BackendGenerator
from besser.generators.django import DjangoGenerator
from besser.generators.flutter import FlutterGenerator
from besser.generators.pydantic_classes import PydanticGenerator
from besser.generators.python_classes import PythonGenerator
from besser.generators.rest_api import RESTAPIGenerator
from besser.generators.sql_alchemy import SQLAlchemyGenerator
from besser.utilities import unused_imports
from besser.utilities.three_way_merge import merge_trees
from besser.utilities.unused_imports import with_names_of, without_unused
from tests.generators.regenerable_builders import BUILDERS


def _shop(*attributes, **options) -> DomainModel:
    return DomainModel("Shop", types={Class("Item", attributes={Property("name", StringType), *attributes}, **options)})


def _agent(*providers, code=None) -> Agent:
    agent = Agent("Helper")
    start = agent.new_state("start", initial=True)
    start.set_body(Body("hello", actions=[AgentReply("Hi")]))
    if code:
        start.set_body(Body("hello"))
        start.body.code = code
    for provider in providers:
        agent.new_llm(f"{provider}-model", provider=provider, parameters={})
    return agent


def _imported(path) -> set[str]:
    return {alias.asname or alias.name for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}


def _as_before(monkeypatch, generator):
    """Record the output of a BESSER that left nothing out."""
    with monkeypatch.context() as patch:
        patch.setattr(unused_imports, "without_unused", lambda code, *args, **kwargs: code)
        if isinstance(generator, RESTAPIGenerator):
            patch.setattr(RESTAPIGenerator, "_PACKAGES_OF_BACKEND", ())
        generator.regenerate()


# --- what a new project gets -------------------------------------------------------------------------------------

@pytest.mark.parametrize("providers, classes", [((), set()), (("openai",), {"LLMOpenAI"}),
                                                (("anthropic", "ollama"), {"LLMAnthropic", "LLMOllama"})])
def test_an_agent_imports_the_providers_it_calls(tmp_path, providers, classes):
    BAFGenerator(_agent(*providers), output_dir=str(tmp_path)).generate()
    imported = _imported(tmp_path / "Helper.py")
    assert {type(llm).__name__ for llm in _agent(*Agent._LLM_PROVIDERS).llms} & imported == classes
    assert not {"OpenAISpeech2Text", "OpenAIText2Speech", "operator"} & imported


def test_an_agent_that_listens_and_speaks_imports_both(tmp_path):
    BAFGenerator(_agent("openai"), output_dir=str(tmp_path), generation_mode="code_only",
                 config={"inputModalities": ["speech"], "outputModalities": ["speech"]}).generate()
    assert {"OpenAISpeech2Text", "OpenAIText2Speech"} <= _imported(tmp_path / "Helper.py")


def test_classes_import_the_types_they_have(tmp_path):
    color = Enumeration("Color", {EnumerationLiteral("red")})
    for folder, model in {"plain": _shop(), "typed": _shop(Property("made", DateType), Property("color", color))}.items():
        model.types = model.types | ({color} if folder == "typed" else set())
        PythonGenerator(model, output_dir=str(tmp_path / folder)).generate()
        PydanticGenerator(model, output_dir=str(tmp_path / folder)).generate()
    assert _imported(tmp_path / "plain" / "classes.py") == set()
    assert _imported(tmp_path / "plain" / "pydantic_classes.py") == {"BaseModel"}
    assert _imported(tmp_path / "typed" / "classes.py") == {"date", "Enum"}
    assert _imported(tmp_path / "typed" / "pydantic_classes.py") == {"date", "Enum", "BaseModel"}


@pytest.mark.parametrize("key", [IntegerType, DateType])
def test_a_rest_api_imports_the_type_of_its_ids(tmp_path, monkeypatch, key):
    """It took it from pydantic_classes.py, which has now only what it uses itself."""
    RESTAPIGenerator(_shop(Property("code", key, is_id=True)), output_dir=str(tmp_path)).generate()
    assert ("date" in _imported(tmp_path / "rest_api.py")) == (key is DateType)
    assert (tmp_path / "requirements.txt").read_text(encoding="utf-8").split("\n") == [
        "fastapi>=0.110.0", "uvicorn>=0.15.0", "pydantic>=2.0.0"]
    names = {}
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(__import__("sys").modules, "pydantic_classes", raising=False)
    exec(compile((tmp_path / "rest_api.py").read_text(encoding="utf-8"), "rest_api.py", "exec"), names)
    monkeypatch.delitem(__import__("sys").modules, "pydantic_classes")
    assert "/item/{id}/" in names["app"].openapi()["paths"]


def test_sqlalchemy_keeps_the_names_for_edits_and_drops_the_other_ones(tmp_path):
    SQLAlchemyGenerator(_shop(), output_dir=str(tmp_path)).generate()
    code = (tmp_path / "sql_alchemy.py").read_text(encoding="utf-8")
    imported = _imported(tmp_path / "sql_alchemy.py")
    assert {"Date", "Date_", "Optional", "Optional_", "dt_date"} <= imported
    assert not {"enum", "column_property", "_uuid4", "_sa_Grouping"} & imported and "_new_str_id" not in code
    with_text_id = _shop(Property("id", StringType, is_id=True))
    SQLAlchemyGenerator(with_text_id, output_dir=str(tmp_path / "text")).generate()
    assert "default=_new_str_id" in (tmp_path / "text" / "sql_alchemy.py").read_text(encoding="utf-8")
    assert "_uuid4" in _imported(tmp_path / "text" / "sql_alchemy.py")


def test_a_method_of_a_backend_has_the_names_of_its_other_files(tmp_path):
    method = Method("kinds", code="def kinds(self):\n    return [enum.Enum, Union, date]\n")
    BackendGenerator(_shop(methods={method}), output_dir=str(tmp_path)).generate()
    assert "enum" in _imported(tmp_path / "sql_alchemy.py")
    assert {"Union", "date", "Any"} <= _imported(tmp_path / "pydantic_classes.py")


def test_scripts_import_what_they_use(tmp_path):
    for name in ("qiskit", "pytorch"):
        BUILDERS[name](str(tmp_path / name)).generate()
    circuit = (tmp_path / "qiskit" / "qiskit_circuit.py").read_text(encoding="utf-8")
    assert "import numpy" not in circuit and "GlobalPhaseGate" not in circuit and "library import *" in circuit
    network = next((tmp_path / "pytorch").glob("*.py")).read_text(encoding="utf-8")
    assert "    from torch import nn\n" in network and "functional" not in network


@pytest.mark.parametrize("has_map", [True, False])
def test_flutter_has_the_map_packages_with_a_map(tmp_path, has_map):
    components = {Map(name="Stores", center_latitude=0.0, center_longitude=0.0, zoom=5)} if has_map else set()
    screen = Screen(name="Home", description="", x_dpi="", y_dpi="", screen_size="Medium", view_elements=components)
    module = Module(name="Main", screens={screen})
    gui = GUIModel(name="app", package="p", versionCode="1", versionName="1", description="",
                   screenCompatibility=True, modules={module})
    FlutterGenerator(_shop(), gui, screen, module, output_dir=str(tmp_path)).generate()
    main, pubspec = ((tmp_path / name).read_text(encoding="utf-8") for name in ("main.dart", "pubspec.yaml"))
    assert ("flutter_map.dart" in main, "latlong.dart" in main) == (has_map, has_map)
    assert ("  flutter_map: ^7.0.2\n" in pubspec, "  latlong2: ^0.9.1\n" in pubspec) == (has_map, has_map)
    assert "import 'package:flutter/material.dart';\n" in main and "  sqflite: ^2.3.3\n  logger: ^1.0.0\n" in pubspec


@pytest.mark.parametrize("containerization", [True, False])
def test_django_has_the_postgresql_driver_with_containers(tmp_path, containerization):
    def packages():
        generator = DjangoGenerator(_shop(), project_name="site_", app_name="shop", output_dir=str(tmp_path),
                                    containerization=containerization)
        generator.regenerate()
        return (tmp_path / "site_" / "requirements.txt").read_text(encoding="utf-8")

    assert ("psycopg[binary]" in packages()) is containerization
    assert "Django==" in packages()


def test_a_django_project_keeps_the_driver_it_has(tmp_path):
    generator = DjangoGenerator(_shop(), project_name="site_", app_name="shop", output_dir=str(tmp_path))
    generator.generate()
    lean = (tmp_path / "site_" / "requirements.txt").read_bytes()
    kept = generator._keep_generated_values({"site_/requirements.txt": b"psycopg[binary]==3.2.4\n"},
                                            {"site_/requirements.txt": lean})
    assert b"\npsycopg[binary]==3.2.4\n" in kept["site_/requirements.txt"]


# --- a project that is generated again ---------------------------------------------------------------------------

@pytest.mark.parametrize("make", [
    lambda out: BAFGenerator(_agent("openai"), output_dir=out), lambda out: RESTAPIGenerator(_shop(), output_dir=out),
    lambda out: SQLAlchemyGenerator(_shop(), output_dir=out), BUILDERS["pytorch"], BUILDERS["web_app"],
], ids=["agent", "rest_api", "sqlalchemy", "pytorch", "web_app"])
def test_an_existing_project_keeps_every_line(tmp_path, monkeypatch, make):
    def files():
        return {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file() and path.name[0] != "."}

    _as_before(monkeypatch, make(str(tmp_path)))
    before = files()
    report = make(str(tmp_path)).regenerate()
    assert files() == before
    assert not report.written and not report.merged and not report.conflicted


def test_an_existing_api_keeps_its_packages(tmp_path):
    RESTAPIGenerator(_shop(), output_dir=str(tmp_path)).regenerate()
    lean = (tmp_path / "requirements.txt").read_bytes()
    kept = RESTAPIGenerator(_shop(), output_dir=str(tmp_path / "again"))
    kept.generate()
    before = {"requirements.txt": lean + b"\nsqlalchemy>=1.4\n"}
    after = kept._keep_generated_values(before, {"requirements.txt": lean})
    assert after["requirements.txt"] == lean + b"\nsqlalchemy>=2.0.0"


def test_an_import_that_a_new_project_wrote_stays_too(tmp_path):
    PythonGenerator(_shop(Property("made", DateType)), output_dir=str(tmp_path)).regenerate()
    PythonGenerator(_shop(), output_dir=str(tmp_path)).regenerate()
    assert _imported(tmp_path / "classes.py") == {"date"}


def test_a_merge_brings_back_what_an_edit_uses():
    """The paths that merge without the generator: a push to GitHub, a change by the Spec-Driven Agent."""
    pytest.importorskip("pygit2")
    helper = "\n\ndef key():\n    return uuid4().hex\n"
    middle = "\n\nclass A:\n    x = 1\n    y = 2\n    z = 3\n\n\nclass B:\n    x = 1\n"
    base = "import os\nfrom uuid import uuid4\nfrom typing import Any, List\n" + helper + middle
    ours = base + "    y: List[int] = [key()]\n"
    theirs = "import os\n" + middle
    merged = merge_trees(*({"a.py": text.encode()} for text in (base, ours, theirs))).clean["a.py"].decode()
    assert "Any" not in merged
    names = {}
    exec(compile(merged, "a.py", "exec"), names)
    assert len(names["B"].y[0]) == 32


# --- the step itself ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code", [
    "from os import *\nfrom __future__ import annotations\n",
    "import json\n\ndef f(x):\n    return eval(x)\n",
    "import json\nthis does not parse\n",
    "from datetime import date\n\ndef f(x: 'date'):\n    pass\n",
    "x = 1\nimport json  # the user's\n",
    "",
])
def test_what_stays(code):
    assert without_unused(code) == code


def test_a_name_that_is_only_assigned_is_not_used():
    code = "from datetime import date, time\nimport a.b, c\n\nclass K:\n    date: str\n    at: time = a.b\n"
    assert without_unused(code) == "from datetime import time\nimport a.b\n\nclass K:\n    date: str\n    at: time = a.b\n"


def test_nothing_is_added_that_the_generator_did_not_write():
    assert with_names_of("print(x)\n", "from mine import x\nprint(x)\n", "print(1)\n") == "print(x)\n"


def test_the_shortest_form_of_a_long_import():
    names = ", ".join(f"name_{i} as alias_{i}" for i in range(12))
    code = f"from m import {names}, gone\nprint({', '.join(f'alias_{i}' for i in range(12))})\n"
    lean = without_unused(code)
    assert "gone" not in lean and max(map(len, lean.split("\n")[:4])) <= 110
    assert len(ast.parse(lean).body[0].names) == 12


def test_multiplicity_types_are_kept(tmp_path):
    PydanticGenerator(_shop(Property("tags", StringType, multiplicity=Multiplicity(0, "*"))),
                      output_dir=str(tmp_path)).generate()
    assert "List" in _imported(tmp_path / "pydantic_classes.py")
